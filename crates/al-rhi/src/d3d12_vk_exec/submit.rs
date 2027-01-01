//! Queue resolution, timeline fence tracking, command buffer recording & submission,
//! and batch retirement for [`super::D3d12VkExecutor`].

use super::barriers::{
    append_image_barrier_coalescing, barrier_run_end, image_barrier_aspect_mask,
    layout_stage_access2_for_queue, srv_image_layout_for_res, ImageAppendOutcome, PendingImageQfot,
};
use super::descriptors::{
    for_each_srv_and_uav_buffer_ids, for_each_srv_texture_id, for_each_storage_image_id,
    BatchDsetCache, DescriptorWriteScratch,
};
use super::ffi::{
    clear_color_value_for_vk_format, d3d12_resolve_mode_to_vk, encode_dxgi_clear_texel,
    fill_buffer_uniform_word, resolve_conditional_rendering_params, vk_format_has_stencil,
    VkClearAttachment, VkClearDepthStencilValue, VkClearRect, VkConditionalRenderingBeginInfoEXT,
    VkDescriptorPool, VkImageCopy, VkImageResolve, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
    VK_ATTACHMENT_LOAD_OP_LOAD, VK_IMAGE_ASPECT_STENCIL_BIT,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_INDEX_TYPE_UINT16, VK_INDEX_TYPE_UINT32,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
    VK_RESOLVE_MODE_AVERAGE_BIT, VK_RESOLVE_MODE_NONE,
    VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
};
use super::memory::{GpuBufferRes, InlineUboChunk};
use super::profile::{ProfBatchQueries, ProfBatchRecorder, ProfSpanKind, RhiProfiler};
use super::timestamps::{
    PendingQueryResolve, D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_TIMESTAMP,
};
use super::types::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecIndirectArg, D3d12ExecQueueKind,
    D3d12ExecRenderTarget, D3d12ExecResolveMode,
};
use super::D3d12VkExecutor;
use crate::enhanced_barriers::{
    TranslatedBarrierBatch, VkAccessFlags2, VkImageLayout, VkImageMemoryBarrier2,
    VkImageSubresourceRange as Sync2SubresourceRange, VkPipelineStageFlags2,
};
use crate::vulkan::{
    FnWaitSemaphores, VkBuffer, VkClearColorValue, VkClearValue, VkCommandBuffer,
    VkCommandBufferBeginInfo, VkCommandPool, VkExtent2D, VkFlags, VkImageSubresourceLayers,
    VkImageSubresourceRange, VkPipeline, VkQueue, VkRect2D, VkRenderingAttachmentInfo,
    VkRenderingInfo, VkSemaphore, VkSemaphoreWaitInfo, VkViewport, VK_ATTACHMENT_LOAD_OP_CLEAR,
    VK_ATTACHMENT_STORE_OP_STORE, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TYPE_3D,
    VK_NULL_HANDLE, VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
    VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT, VK_SHARING_MODE_CONCURRENT,
    VK_SHARING_MODE_EXCLUSIVE, VK_STENCIL_FACE_FRONT_AND_BACK,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
    VK_STRUCTURE_TYPE_RENDERING_INFO_VAL, VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, VK_SUCCESS,
};
use al_core::{AlError, ErrorKind};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;

#[derive(Clone, Copy)]
pub struct D3d12ExecFenceWaiter {
    device: usize,
    wait_fn: FnWaitSemaphores,
    semaphore: VkSemaphore,
    target_value: u64,
}

impl D3d12ExecFenceWaiter {
    /// Blocks on the Vulkan timeline semaphore without holding any `D3d12VkExecutor` lock.
    pub fn wait(&self) -> Result<(), AlError> {
        let wait_info = VkSemaphoreWaitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            p_next: ptr::null(),
            flags: 0,
            semaphore_count: 1,
            p_semaphores: &self.semaphore,
            p_values: &self.target_value,
        };
        let res =
            unsafe { (self.wait_fn)(self.device as crate::vulkan::VkDevice, &wait_info, u64::MAX) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkWaitSemaphores({}) failed: {res}", self.target_value),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct InFlightUploadRange {
    pub start: u64,
    pub end: u64,
    pub queue_slot: usize,
    pub timeline_val: u64,
}

const FREE_CMD_RECYCLE_CAP: usize = 32;

/// Reusable scratch storage retained across `record_commands` calls to avoid
/// per-batch heap allocations and frees on the hot recording path.
#[derive(Default)]
pub(super) struct RecordCmdScratch {
    cur_rtvs: Vec<D3d12ExecRenderTarget>,
    cur_rtv_format_overrides: Vec<Option<u32>>,
    deferred_occlusion_begins: Vec<(u64, u32, u32)>,
    active_occlusion_queries: Vec<(u64, u32, u32)>,
    cur_viewports: Vec<[f32; 6]>,
    cur_scissors: Vec<[i32; 4]>,
    cur_vbs: BTreeMap<u32, (u64, u64, u32)>,
    clear_staging_cache: BTreeMap<(u64, [u32; 4], u32), VkBuffer>,
    last_vps: Vec<[u32; 6]>,
    last_scs: Vec<[i32; 4]>,
    vk_vps_scratch: Vec<VkViewport>,
    vk_scs_scratch: Vec<VkRect2D>,
    vp_keys_scratch: Vec<[u32; 6]>,
    sc_keys_scratch: Vec<[i32; 4]>,
    desc_scratch: DescriptorWriteScratch,
    dset_cache: BatchDsetCache,
    last_bound_vbs: super::FxHashMap<u32, (VkBuffer, u64)>,
    pending_rtv_clears: BTreeMap<ClearSubresourceKey, [f32; 4]>,
    pending_dsv_clears: BTreeMap<ClearSubresourceKey, PendingDsvClear>,
    pending_discards: BTreeSet<ClearSubresourceKey>,
    srv_ids_scratch: Vec<u64>,
    uav_ids_scratch: Vec<u64>,
    srv_only_scratch: Vec<u64>,
    buf_hazards_scratch: Vec<(u64, bool)>,
    rt_formats_scratch: Vec<u32>,
    rt_infos_scratch: Vec<VkRenderingAttachmentInfo>,
    stride_scratch: Vec<(u32, u32)>,
    hoisted_barrier_cmds: super::FxHashSet<usize>,
    barrier_batch_scratch: TranslatedBarrierBatch,
    barrier_sub_batch_scratch: TranslatedBarrierBatch,
    pre_pass_hoist_scratch: PrePassHoist,
    hoist_rt_ids_scratch: super::FxHashSet<u64>,
    hoist_touched_ids_scratch: super::FxHashSet<u64>,
    reset_query_scratch: super::timestamps::ResetQueryScratch,
}

impl RecordCmdScratch {
    fn clear(&mut self) {
        self.cur_rtvs.clear();
        self.cur_rtv_format_overrides.clear();
        self.deferred_occlusion_begins.clear();
        self.active_occlusion_queries.clear();
        self.cur_viewports.clear();
        self.cur_scissors.clear();
        self.cur_vbs.clear();
        self.clear_staging_cache.clear();
        self.last_vps.clear();
        self.last_scs.clear();
        self.vk_vps_scratch.clear();
        self.vk_scs_scratch.clear();
        self.vp_keys_scratch.clear();
        self.sc_keys_scratch.clear();
        self.desc_scratch.clear();
        self.dset_cache.clear();
        self.last_bound_vbs.clear();
        self.pending_rtv_clears.clear();
        self.pending_dsv_clears.clear();
        self.pending_discards.clear();
        self.srv_ids_scratch.clear();
        self.uav_ids_scratch.clear();
        self.srv_only_scratch.clear();
        self.buf_hazards_scratch.clear();
        self.rt_formats_scratch.clear();
        self.rt_infos_scratch.clear();
        self.stride_scratch.clear();
        self.hoisted_barrier_cmds.clear();
        self.barrier_batch_scratch.clear();
        self.barrier_sub_batch_scratch.clear();
        self.pre_pass_hoist_scratch.clear();
        self.hoist_rt_ids_scratch.clear();
        self.hoist_touched_ids_scratch.clear();
        self.reset_query_scratch.clear();
    }
}

pub(super) struct PendingTimelineSubmit {
    pub queue_slot: usize,
    pub pool: VkCommandPool,
    pub cmd: VkCommandBuffer,
    pub secondary_cmds: Vec<VkCommandBuffer>,
    pub desc_pool: VkDescriptorPool,
    pub overflow_desc_pools: Vec<VkDescriptorPool>,
    pub inline_ubos: Vec<GpuBufferRes>,
    pub inline_ubo_chunks: Vec<InlineUboChunk>,
    pub completion_val: u64,
    pub prof_query: Option<ProfBatchQueries>,
}

/// A Vulkan submission held briefly when multiple D3D12 queues share a single `VkQueue`
/// (e.g., Mesa `llvmpipe`) and a wait fence has not yet been submitted on another D3D12 queue,
/// preventing FIFO deadlock on the shared `VkQueue`.
pub(super) struct DeferredQueueOp {
    pub queue: D3d12ExecQueueKind,
    pub pool: VkCommandPool,
    pub cmd: VkCommandBuffer,
    pub secondary_cmds: Vec<VkCommandBuffer>,
    pub desc_pool: VkDescriptorPool,
    pub overflow_desc_pools: Vec<VkDescriptorPool>,
    pub inline_ubos: Vec<GpuBufferRes>,
    pub inline_ubo_chunks: Vec<InlineUboChunk>,
    pub wait_fences: Vec<(u64, u64)>,
    pub extra_wait_sems: Vec<(VkSemaphore, u64, VkFlags)>,
    pub signal_fences: Vec<(u64, u64)>,
    pub prof_query: Option<ProfBatchQueries>,
    /// When `Some`, this batch was deferred before command recording so image layouts,
    /// buffer hazards, and QFOT releases are recorded in true timeline execution order
    /// once `wait_fences` have been submitted.
    pub unrecorded_commands: Option<Vec<Vec<D3d12ExecCommand>>>,
}

pub(super) type ClearSubresourceKey = (u64, u32, u32, u32);
pub(super) type PendingDsvClear = (u8, f32, u8);

/// Consumes a pending discard covering `(resource_id, mip, base_layer..base_layer+layer_count)`.
/// Returns `true` when the entire attachment range was discarded so the pass can safely use
/// `VK_ATTACHMENT_LOAD_OP_DONT_CARE`, preserving any remaining discarded sibling slices.
fn consume_pending_discard(
    pending_discards: &mut BTreeSet<ClearSubresourceKey>,
    resource_id: u64,
    mip: u32,
    base_layer: u32,
    layer_count: u32,
) -> bool {
    let target_end = base_layer.saturating_add(layer_count);
    let found = pending_discards
        .iter()
        .copied()
        .find(|&(rid, m, first_l, cnt)| {
            rid == resource_id
                && m == mip
                && first_l <= base_layer
                && target_end <= first_l.saturating_add(cnt)
        });
    let Some(entry @ (rid, m, first_l, cnt)) = found else {
        return false;
    };
    pending_discards.remove(&entry);
    let entry_end = first_l.saturating_add(cnt);
    if first_l < base_layer {
        pending_discards.insert((rid, m, first_l, base_layer - first_l));
    }
    if target_end < entry_end {
        pending_discards.insert((rid, m, target_end, entry_end - target_end));
    }
    true
}
pub(super) type RecordedBatchSummary = (
    usize,
    usize,
    usize,
    Vec<PendingQueryResolve>,
    Vec<PendingImageQfot>,
);
pub(super) type SubmittedBatchSummary =
    (usize, usize, usize, Vec<PendingQueryResolve>, Option<u64>);

pub(super) fn queue_kind_slot(kind: D3d12ExecQueueKind) -> usize {
    match kind {
        D3d12ExecQueueKind::Direct => 0,
        D3d12ExecQueueKind::Compute => 1,
        D3d12ExecQueueKind::Copy => 2,
    }
}

fn flatten_bundle_commands<'a>(cmds: &'a [D3d12ExecCommand], out: &mut Vec<&'a D3d12ExecCommand>) {
    for cmd in cmds {
        if let D3d12ExecCommand::ExecuteBundle(inner) = cmd {
            flatten_bundle_commands(inner, out);
        } else {
            out.push(cmd);
        }
    }
}

impl D3d12VkExecutor {
    pub(super) fn resolve_queue(
        &self,
        kind: D3d12ExecQueueKind,
    ) -> (VkQueue, VkCommandPool, VkFlags) {
        match kind {
            D3d12ExecQueueKind::Direct => (
                self.vk_dev.graphics_queue(),
                self.vk_dev.command_pool(),
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            ),
            D3d12ExecQueueKind::Compute => {
                let mut wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    | VK_PIPELINE_STAGE_TRANSFER_BIT
                    | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
                if self.vk_dev.adapter_info().ray_tracing_supported {
                    wait_stage |= super::rt::VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
                }
                if self.vk_dev.adapter_info().capabilities.ray_tracing_pipeline {
                    wait_stage |= super::rt::VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
                }
                (
                    self.vk_dev.async_compute_queue(),
                    self.vk_dev.compute_command_pool(),
                    wait_stage,
                )
            }
            D3d12ExecQueueKind::Copy => {
                let tq = self.vk_dev.async_transfer_queue();
                let tqf = self.vk_dev.transfer_queue_family();
                if !tq.is_null() {
                    let pool = if tqf == self.vk_dev.graphics_queue_family() {
                        self.vk_dev.command_pool()
                    } else if tqf == self.vk_dev.async_compute_queue_family() {
                        self.vk_dev.compute_command_pool()
                    } else if self.transfer_command_pool != 0 {
                        self.transfer_command_pool
                    } else {
                        self.vk_dev.command_pool()
                    };
                    (tq, pool, VK_PIPELINE_STAGE_TRANSFER_BIT)
                } else {
                    (
                        self.vk_dev.graphics_queue(),
                        self.vk_dev.command_pool(),
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                    )
                }
            }
        }
    }

    pub(super) fn sharing_mode_params(&self) -> (u32, u32, *const u32) {
        if self.queue_family_indices.len() >= 2 {
            (
                VK_SHARING_MODE_CONCURRENT,
                self.queue_family_indices.len() as u32,
                self.queue_family_indices.as_ptr(),
            )
        } else {
            (VK_SHARING_MODE_EXCLUSIVE, 0, ptr::null())
        }
    }

    /// Returns `(sharingMode, queueFamilyIndexCount, pQueueFamilyIndices)` for an image.
    ///
    /// When the executor only uses a single queue family, `VK_SHARING_MODE_EXCLUSIVE` is always
    /// valid and avoids concurrent-sharing DCC overhead. When Direct, Compute, and Copy queues map
    /// to distinct Vulkan queue families without cross-queue ownership-transfer barriers
    /// (`barriers.rs` currently passes `VK_QUEUE_FAMILY_IGNORED`), `VK_SHARING_MODE_CONCURRENT` is
    /// retained across `queue_family_indices` so cross-queue submissions remain spec-valid.
    pub(super) fn image_sharing_mode_params(&self) -> (u32, u32, *const u32) {
        self.sharing_mode_params()
    }

    pub(super) fn acquire_primary_cmd(
        &mut self,
        queue_slot: usize,
        pool: VkCommandPool,
    ) -> Result<VkCommandBuffer, AlError> {
        if queue_slot < 3 && self.free_cmds[queue_slot].0 == pool {
            if let Some(cmd) = self.free_cmds[queue_slot].1.pop() {
                let begin_info = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                // All executor command pools use VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                // so vkBeginCommandBuffer implicitly resets the recycled primary command buffer.
                let res =
                    unsafe { (self.vk_dev.device_fns().begin_command_buffer)(cmd, &begin_info) };
                if res == VK_SUCCESS {
                    return Ok(cmd);
                }
                self.vk_dev.free_cmd_in_pool(pool, cmd);
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12_vk_exec",
                    format!("vkBeginCommandBuffer(recycled) failed: {res}"),
                ));
            }
        }
        self.vk_dev.alloc_and_begin_cmd_in_pool(pool)
    }

    pub(super) fn retire_completed_submissions(&mut self) {
        if self.pending_submits.is_empty()
            && self.pending_res_destroys.is_empty()
            && self.slab_pool.pending_retire_count() == 0
            && self.in_flight_upload_ranges.is_empty()
        {
            return;
        }
        for slot in 0..3 {
            if self.exec_tracker_seqs[slot] > self.last_completed_tracker_seqs[slot] {
                let val = self
                    .vk_dev
                    .timeline_semaphore_value(self.exec_tracker_sems[slot])
                    .unwrap_or(0);
                if val > self.last_completed_tracker_seqs[slot] {
                    self.last_completed_tracker_seqs[slot] = val;
                }
            }
        }
        let completed = self.last_completed_tracker_seqs;
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut overflow_chunks = Vec::new();
        let mut idx = 0usize;
        while idx < self.pending_submits.len() {
            let done = self.pending_submits[idx].completion_val
                <= completed[self.pending_submits[idx].queue_slot];
            if done {
                let sub = if idx == 0 {
                    self.pending_submits.pop_front().unwrap()
                } else {
                    self.pending_submits.remove(idx).unwrap()
                };
                for sec in sub.secondary_cmds {
                    self.vk_dev.free_cmd_in_pool(sub.pool, sec);
                }
                if sub.queue_slot < 3 && sub.pool != 0 {
                    let slot = &mut self.free_cmds[sub.queue_slot];
                    if slot.0 == 0 {
                        slot.0 = sub.pool;
                    }
                    if slot.0 == sub.pool && slot.1.len() < FREE_CMD_RECYCLE_CAP {
                        slot.1.push(sub.cmd);
                    } else {
                        self.vk_dev.free_cmd_in_pool(sub.pool, sub.cmd);
                    }
                } else {
                    self.vk_dev.free_cmd_in_pool(sub.pool, sub.cmd);
                }
                if sub.desc_pool != VK_NULL_HANDLE {
                    unsafe {
                        (self.fns.destroy_descriptor_pool)(dev, sub.desc_pool, ptr::null());
                    }
                }
                for ov in sub.overflow_desc_pools {
                    unsafe {
                        (self.fns.destroy_descriptor_pool)(dev, ov, ptr::null());
                    }
                }
                for b in sub.inline_ubos {
                    unsafe {
                        (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                        if b.owns_memory {
                            if b.mapped_addr != 0 {
                                (dfns.unmap_memory)(dev, b.memory);
                            }
                            (dfns.free_memory)(dev, b.memory, ptr::null());
                        }
                    }
                }
                for mut chunk in sub.inline_ubo_chunks {
                    if self.inline_ubo_free_chunks.len() < self.inline_ubo_free_chunk_cap {
                        chunk.used_bytes = 0;
                        self.inline_ubo_free_chunks.push(chunk);
                    } else {
                        overflow_chunks.push(chunk);
                    }
                }
                if let Some(pq) = sub.prof_query {
                    if let Some(prof) = self.profiler.as_mut() {
                        prof.resolve_and_destroy_batch_queries(
                            dev,
                            self.fns.get_query_pool_results,
                            self.fns.destroy_query_pool,
                            pq,
                        );
                    } else {
                        RhiProfiler::destroy_pending_only(dev, self.fns.destroy_query_pool, pq);
                    }
                }
            } else {
                idx += 1;
            }
        }
        for chunk in overflow_chunks {
            self.destroy_inline_ubo_chunk(chunk);
        }
        let has_deferred = !self.deferred_shared_submits.is_empty();
        if !self.pending_res_destroys.is_empty() {
            let mut d_idx = 0usize;
            while d_idx < self.pending_res_destroys.len() {
                let entry_ref = &self.pending_res_destroys[d_idx];
                let ready = (!entry_ref.blocked_by_deferred || !has_deferred)
                    && completed[0] >= entry_ref.retire_seqs[0]
                    && completed[1] >= entry_ref.retire_seqs[1]
                    && completed[2] >= entry_ref.retire_seqs[2];
                if ready {
                    let entry = self.pending_res_destroys.swap_remove(d_idx);
                    self.destroy_pending_resource_entry(entry);
                } else {
                    d_idx += 1;
                }
            }
        }
        for backing in self.slab_pool.reclaim_completed(completed, has_deferred) {
            if let Some(prof) = self.profiler.as_mut() {
                prof.counters.ensure_res_slab_frees += 1;
            }
            self.free_slab_backing(backing);
        }
        if !self.in_flight_upload_ranges.is_empty() {
            self.in_flight_upload_ranges.retain(|_, ranges| {
                ranges.retain(|r| r.timeline_val > completed[r.queue_slot]);
                !ranges.is_empty()
            });
        }
    }

    pub fn retire_completed(&mut self) {
        self.retire_completed_submissions();
    }

    pub fn wait_queue_submissions(&mut self, queue_slot: usize) -> Result<(), AlError> {
        if queue_slot < 3
            && self.exec_tracker_seqs[queue_slot] > 0
            && self
                .pending_submits
                .iter()
                .any(|s| s.queue_slot == queue_slot)
        {
            self.vk_dev.wait_timeline_semaphore(
                self.exec_tracker_sems[queue_slot],
                self.exec_tracker_seqs[queue_slot],
            )?;
            self.retire_completed_submissions();
        }
        Ok(())
    }

    /// Returns a lock-free waiter for the latest pending submission on `queue`, if any remain
    /// unretired on that specific queue slot, so callers can wait outside `vk_exec.lock()` without
    /// blocking on other queues or risking cross-queue deadlocks.
    pub fn queue_waiter(&self, queue: D3d12ExecQueueKind) -> Option<D3d12ExecFenceWaiter> {
        let queue_slot = queue_kind_slot(queue);
        if queue_slot < 3
            && self.exec_tracker_seqs[queue_slot] > 0
            && self
                .pending_submits
                .iter()
                .any(|s| s.queue_slot == queue_slot)
        {
            Some(D3d12ExecFenceWaiter {
                device: self.vk_dev.vk_device() as usize,
                wait_fn: self.vk_dev.device_fns().wait_semaphores,
                semaphore: self.exec_tracker_sems[queue_slot],
                target_value: self.exec_tracker_seqs[queue_slot],
            })
        } else {
            None
        }
    }

    /// Returns a lock-free waiter for a specific `(queue_slot, target_value)` submission,
    /// returning `None` immediately when that timeline value has already completed on the GPU.
    pub fn queue_timeline_waiter(
        &self,
        queue_slot: usize,
        target_value: u64,
    ) -> Option<D3d12ExecFenceWaiter> {
        if queue_slot >= 3 || target_value == 0 {
            return None;
        }
        let completed = self
            .vk_dev
            .timeline_semaphore_value(self.exec_tracker_sems[queue_slot])
            .unwrap_or(0);
        if completed >= target_value {
            return None;
        }
        Some(D3d12ExecFenceWaiter {
            device: self.vk_dev.vk_device() as usize,
            wait_fn: self.vk_dev.device_fns().wait_semaphores,
            semaphore: self.exec_tracker_sems[queue_slot],
            target_value,
        })
    }

    /// Returns the currently completed GPU timeline value for `queue_slot` (`0=Direct, 1=Compute, 2=Copy`).
    pub fn queue_completed_timeline(&self, queue_slot: usize) -> u64 {
        if queue_slot >= 3 {
            return 0;
        }
        self.vk_dev
            .timeline_semaphore_value(self.exec_tracker_sems[queue_slot])
            .unwrap_or(0)
    }

    /// Waits for a specific `(queue_slot, target_value)` submission if it has not yet completed.
    pub fn wait_queue_timeline(
        &mut self,
        queue_slot: usize,
        target_value: u64,
    ) -> Result<(), AlError> {
        if queue_slot >= 3 || target_value == 0 {
            return Ok(());
        }
        let completed = self
            .vk_dev
            .timeline_semaphore_value(self.exec_tracker_sems[queue_slot])
            .unwrap_or(0);
        if completed < target_value {
            self.vk_dev
                .wait_timeline_semaphore(self.exec_tracker_sems[queue_slot], target_value)?;
            self.retire_completed_submissions();
        }
        Ok(())
    }

    pub(super) fn record_in_flight_upload_range(
        &mut self,
        res_id: u64,
        start: u64,
        end: u64,
        queue_slot: usize,
        timeline_val: u64,
    ) {
        if end <= start || queue_slot >= 3 || timeline_val == 0 {
            return;
        }
        let entries = self.in_flight_upload_ranges.entry(res_id).or_default();
        if let Some(existing) = entries
            .iter_mut()
            .find(|e| e.start == start && e.end == end && e.queue_slot == queue_slot)
        {
            existing.timeline_val = existing.timeline_val.max(timeline_val);
            return;
        }
        entries.push(InFlightUploadRange {
            start,
            end,
            queue_slot,
            timeline_val,
        });
    }

    pub(super) fn compute_upload_hazard_timelines(
        &self,
        upload_slices: &[super::types::D3d12ExecUploadSlice<'_>],
    ) -> [u64; 3] {
        let mut needed = [0u64; 3];
        if upload_slices.is_empty() || self.in_flight_upload_ranges.is_empty() {
            return needed;
        }
        for slice in upload_slices {
            let s_start = slice.offset;
            let s_end = slice.offset.saturating_add(slice.bytes.len() as u64);
            if s_end <= s_start {
                continue;
            }
            if let Some(entries) = self.in_flight_upload_ranges.get(&slice.res_id) {
                for e in entries {
                    if e.start < s_end && s_start < e.end {
                        needed[e.queue_slot] = needed[e.queue_slot].max(e.timeline_val);
                    }
                }
            }
        }
        needed
    }

    /// Returns lock-free timeline waiters for any in-flight GPU submissions whose upload byte
    /// ranges overlap `upload_slices`. Disjoint ring-buffer slices return an empty `Vec` with
    /// zero GPU waits.
    pub fn upload_hazard_waiters(
        &mut self,
        upload_slices: &[super::types::D3d12ExecUploadSlice<'_>],
    ) -> Vec<D3d12ExecFenceWaiter> {
        let mut waiters = Vec::new();
        if upload_slices.is_empty() {
            return waiters;
        }
        if !self.deferred_shared_submits.is_empty() {
            for q in [
                D3d12ExecQueueKind::Direct,
                D3d12ExecQueueKind::Compute,
                D3d12ExecQueueKind::Copy,
            ] {
                if let Some(w) = self.queue_waiter(q) {
                    waiters.push(w);
                }
            }
            return waiters;
        }
        let needed = self.compute_upload_hazard_timelines(upload_slices);
        let mut any_needed = false;
        for (slot, &tv) in needed.iter().enumerate() {
            if tv > 0 {
                any_needed = true;
                if let Some(w) = self.queue_timeline_waiter(slot, tv) {
                    waiters.push(w);
                }
            }
        }
        if any_needed && waiters.is_empty() {
            self.retire_completed_submissions();
        }
        waiters
    }

    pub fn fence_waiter(
        &self,
        fence_id: u64,
        target_value: u64,
    ) -> Result<D3d12ExecFenceWaiter, AlError> {
        let &(sem, _) = self.fences.get(&fence_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown fence {fence_id}"))
        })?;
        Ok(D3d12ExecFenceWaiter {
            device: self.vk_dev.vk_device() as usize,
            wait_fn: self.vk_dev.device_fns().wait_semaphores,
            semaphore: sem,
            target_value,
        })
    }

    pub fn wait_all_pending_submissions(&mut self) -> Result<(), AlError> {
        if !self.pending_submits.is_empty()
            || !self.pending_res_destroys.is_empty()
            || self.slab_pool.pending_retire_count() > 0
        {
            for slot in 0..3 {
                if self.exec_tracker_seqs[slot] > 0 {
                    self.vk_dev.wait_timeline_semaphore(
                        self.exec_tracker_sems[slot],
                        self.exec_tracker_seqs[slot],
                    )?;
                }
            }
            self.retire_completed_submissions();
        }
        // Drivers such as Mesa Lavapipe may signal pSignalSemaphores entries sequentially rather
        // than atomically, so ensure every submitted user fence has visibly reached its signaled
        // value before returning.
        for &(sem, last_submitted) in self.fences.values() {
            if last_submitted > 0 && self.vk_dev.timeline_semaphore_value(sem)? < last_submitted {
                self.vk_dev.wait_timeline_semaphore(sem, last_submitted)?;
            }
        }
        Ok(())
    }

    pub fn create_fence(&mut self, fence_id: u64, initial_value: u64) -> Result<(), AlError> {
        if self.fences.contains_key(&fence_id) {
            return Ok(());
        }
        let sem = self.vk_dev.create_timeline_semaphore(initial_value)?;
        self.fences.insert(fence_id, (sem, initial_value));
        Ok(())
    }

    pub fn destroy_fence(&mut self, fence_id: u64) {
        let _ = self.wait_all_pending_submissions();
        if let Some((sem, _)) = self.fences.remove(&fence_id) {
            self.vk_dev.destroy_semaphore_raw(sem);
        }
    }

    pub fn fence_completed_value(&self, fence_id: u64) -> Result<u64, AlError> {
        let &(sem, _) = self.fences.get(&fence_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown fence {fence_id}"))
        })?;
        self.vk_dev.timeline_semaphore_value(sem)
    }

    pub fn fence_signal_cpu(&mut self, fence_id: u64, value: u64) -> Result<(), AlError> {
        let &(sem, last_submitted) = self.fences.get(&fence_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown fence {fence_id}"))
        })?;
        let cur = self
            .vk_dev
            .timeline_semaphore_value(sem)?
            .max(last_submitted);
        if value > cur {
            self.vk_dev.signal_timeline_semaphore(sem, value)?;
            if let Some(entry) = self.fences.get_mut(&fence_id) {
                entry.1 = value;
            }
        }
        self.flush_ready_deferred_submits()?;
        self.retire_completed_submissions();
        Ok(())
    }

    pub fn fence_wait_cpu(&mut self, fence_id: u64, value: u64) -> Result<(), AlError> {
        let &(sem, _) = self.fences.get(&fence_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown fence {fence_id}"))
        })?;
        self.vk_dev.wait_timeline_semaphore(sem, value)?;
        self.retire_completed_submissions();
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn vk_queue_is_shared(&self, queue: D3d12ExecQueueKind) -> bool {
        self.queue_is_shared[queue_kind_slot(queue)]
    }

    pub(super) fn should_defer_for_queue(
        &self,
        queue: D3d12ExecQueueKind,
        wait_fences: &[(u64, u64)],
    ) -> bool {
        let queue_has_deferred = !self.deferred_shared_submits.is_empty()
            && self
                .deferred_shared_submits
                .iter()
                .any(|d| d.queue == queue);
        queue_has_deferred || !self.deferred_wait_fences_ready(wait_fences)
    }

    pub(super) fn defer_unrecorded_command_lists(
        &mut self,
        queue: D3d12ExecQueueKind,
        command_lists: &[&[D3d12ExecCommand]],
        wait_fences: &[(u64, u64)],
        signal_fences: &[(u64, u64)],
    ) -> Result<(), AlError> {
        for &(fid, _) in wait_fences {
            if !self.fences.contains_key(&fid) {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown wait fence {fid}"),
                ));
            }
        }
        for &(fid, _) in signal_fences {
            if !self.fences.contains_key(&fid) {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown signal fence {fid}"),
                ));
            }
        }
        let (_, pool, _) = self.resolve_queue(queue);
        self.deferred_shared_submits.push(DeferredQueueOp {
            queue,
            pool,
            cmd: ptr::null_mut(),
            secondary_cmds: Vec::new(),
            desc_pool: VK_NULL_HANDLE,
            overflow_desc_pools: Vec::new(),
            inline_ubos: Vec::new(),
            inline_ubo_chunks: Vec::new(),
            wait_fences: wait_fences.to_vec(),
            extra_wait_sems: Vec::new(),
            signal_fences: signal_fences.to_vec(),
            prof_query: None,
            unrecorded_commands: Some(command_lists.iter().map(|cl| cl.to_vec()).collect()),
        });
        Ok(())
    }

    fn deferred_wait_fences_ready(&self, wait_fences: &[(u64, u64)]) -> bool {
        wait_fences.iter().all(|&(fid, val)| {
            self.fences.get(&fid).is_some_and(|&(sem, last_sub)| {
                last_sub >= val
                    || self
                        .vk_dev
                        .timeline_semaphore_value(sem)
                        .is_ok_and(|cur| cur >= val)
            })
        })
    }

    fn submit_ready_op(&mut self, op: DeferredQueueOp) -> Result<u64, AlError> {
        self.submit_ready_op_parts(
            op.queue,
            op.pool,
            op.cmd,
            op.secondary_cmds,
            op.desc_pool,
            op.overflow_desc_pools,
            op.inline_ubos,
            op.inline_ubo_chunks,
            &op.wait_fences,
            &op.extra_wait_sems,
            &op.signal_fences,
            op.prof_query,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_ready_op_parts(
        &mut self,
        queue: D3d12ExecQueueKind,
        op_pool: VkCommandPool,
        op_cmd: VkCommandBuffer,
        op_secondary_cmds: Vec<VkCommandBuffer>,
        op_desc_pool: VkDescriptorPool,
        op_overflow_desc_pools: Vec<VkDescriptorPool>,
        op_inline_ubos: Vec<GpuBufferRes>,
        op_inline_ubo_chunks: Vec<InlineUboChunk>,
        op_wait_fences: &[(u64, u64)],
        op_extra_wait_sems: &[(VkSemaphore, u64, VkFlags)],
        op_signal_fences: &[(u64, u64)],
        op_prof_query: Option<ProfBatchQueries>,
    ) -> Result<u64, AlError> {
        const INLINE_FENCES: usize = 8;
        let queue_slot = queue_kind_slot(queue);
        let (vk_queue, pool, wait_stage) = self.resolve_queue(queue);
        let tracker_val = self.exec_tracker_seqs[queue_slot] + 1;
        let cleanup_op = |this: &Self,
                          op_pool: VkCommandPool,
                          op_cmd: VkCommandBuffer,
                          op_secondary_cmds: Vec<VkCommandBuffer>,
                          op_desc_pool: VkDescriptorPool,
                          op_overflow_desc_pools: Vec<VkDescriptorPool>,
                          op_inline_ubos: Vec<GpuBufferRes>,
                          op_inline_ubo_chunks: Vec<InlineUboChunk>,
                          op_prof_query: Option<ProfBatchQueries>| {
            let dfns = this.vk_dev.device_fns();
            let dev = this.vk_dev.vk_device();
            for sec in op_secondary_cmds {
                this.vk_dev.free_cmd_in_pool(op_pool, sec);
            }
            this.vk_dev.free_cmd_in_pool(op_pool, op_cmd);
            if op_desc_pool != VK_NULL_HANDLE {
                unsafe {
                    (this.fns.destroy_descriptor_pool)(dev, op_desc_pool, ptr::null());
                }
            }
            for ov in op_overflow_desc_pools {
                unsafe {
                    (this.fns.destroy_descriptor_pool)(dev, ov, ptr::null());
                }
            }
            for b in op_inline_ubos {
                unsafe {
                    (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                    if b.owns_memory {
                        if b.mapped_addr != 0 {
                            (dfns.unmap_memory)(dev, b.memory);
                        }
                        (dfns.free_memory)(dev, b.memory, ptr::null());
                    }
                }
            }
            for chunk in op_inline_ubo_chunks {
                this.destroy_inline_ubo_chunk(chunk);
            }
            if let Some(pq) = op_prof_query {
                RhiProfiler::destroy_pending_only(dev, this.fns.destroy_query_pool, pq);
            }
        };

        let use_inline = op_wait_fences.len() + op_extra_wait_sems.len() <= INLINE_FENCES
            && op_signal_fences.len() < INLINE_FENCES;

        let mut inline_sig_fences = [(0u64, 0u64); INLINE_FENCES];
        let mut inline_sig_fence_len = 0usize;
        let mut heap_sig_fences: Vec<(u64, u64)> = Vec::new();

        if use_inline {
            let mut dedup_waits = [(0u64, 0u64); INLINE_FENCES];
            let mut dedup_wait_len = 0usize;
            for &(fid, val) in op_wait_fences {
                if let Some(slot) = dedup_waits[..dedup_wait_len]
                    .iter_mut()
                    .find(|(id, _)| *id == fid)
                {
                    slot.1 = slot.1.max(val);
                } else {
                    dedup_waits[dedup_wait_len] = (fid, val);
                    dedup_wait_len += 1;
                }
            }
            let mut wait_pairs = [(VK_NULL_HANDLE, 0u64, 0 as VkFlags); INLINE_FENCES];
            let mut wait_len = 0usize;
            for &(fid, val) in &dedup_waits[..dedup_wait_len] {
                let Some(&(sem, _)) = self.fences.get(&fid) else {
                    cleanup_op(
                        self,
                        op_pool,
                        op_cmd,
                        op_secondary_cmds,
                        op_desc_pool,
                        op_overflow_desc_pools,
                        op_inline_ubos,
                        op_inline_ubo_chunks,
                        op_prof_query,
                    );
                    return Err(AlError::invalid_input(
                        "rhi::d3d12_vk_exec",
                        format!("unknown wait fence {fid}"),
                    ));
                };
                wait_pairs[wait_len] = (sem, val, wait_stage);
                wait_len += 1;
            }
            for &extra in op_extra_wait_sems {
                wait_pairs[wait_len] = extra;
                wait_len += 1;
            }

            let mut dedup_signals = [(0u64, 0u64); INLINE_FENCES];
            let mut dedup_sig_len = 0usize;
            for &(fid, val) in op_signal_fences {
                if let Some(slot) = dedup_signals[..dedup_sig_len]
                    .iter_mut()
                    .find(|(id, _)| *id == fid)
                {
                    slot.1 = slot.1.max(val);
                } else {
                    dedup_signals[dedup_sig_len] = (fid, val);
                    dedup_sig_len += 1;
                }
            }
            // Signal user fences BEFORE the internal completion tracker so drivers that walk
            // pSignalSemaphores sequentially (e.g. Lavapipe) make user fence values visible before
            // exec_tracker_sems wakes wait_all_pending_submissions().
            let mut signal_pairs = [(VK_NULL_HANDLE, 0u64); INLINE_FENCES];
            let mut sig_len = 0usize;
            for &(fid, val) in &dedup_signals[..dedup_sig_len] {
                let Some(&(sem, last_submitted)) = self.fences.get(&fid) else {
                    cleanup_op(
                        self,
                        op_pool,
                        op_cmd,
                        op_secondary_cmds,
                        op_desc_pool,
                        op_overflow_desc_pools,
                        op_inline_ubos,
                        op_inline_ubo_chunks,
                        op_prof_query,
                    );
                    return Err(AlError::invalid_input(
                        "rhi::d3d12_vk_exec",
                        format!("unknown signal fence {fid}"),
                    ));
                };
                // `self.fences` is strictly private and monotonically tracks every signal
                // issued on `sem` (CPU or GPU), so `last_submitted` avoids a driver call.
                if val > last_submitted {
                    signal_pairs[sig_len] = (sem, val);
                    sig_len += 1;
                    inline_sig_fences[inline_sig_fence_len] = (fid, val);
                    inline_sig_fence_len += 1;
                }
            }
            signal_pairs[sig_len] = (self.exec_tracker_sems[queue_slot], tracker_val);
            sig_len += 1;

            if let Err(e) = self.vk_dev.submit_queue_timeline(
                vk_queue,
                op_cmd,
                &wait_pairs[..wait_len],
                &signal_pairs[..sig_len],
            ) {
                cleanup_op(
                    self,
                    op_pool,
                    op_cmd,
                    op_secondary_cmds,
                    op_desc_pool,
                    op_overflow_desc_pools,
                    op_inline_ubos,
                    op_inline_ubo_chunks,
                    op_prof_query,
                );
                return Err(e);
            }
        } else {
            // Fallback for >8 wait/signal semaphores: deduplicate with BTreeMap.
            let mut dedup_waits: BTreeMap<u64, u64> = BTreeMap::new();
            for &(fid, val) in op_wait_fences {
                dedup_waits
                    .entry(fid)
                    .and_modify(|v| *v = (*v).max(val))
                    .or_insert(val);
            }
            let mut wait_pairs = Vec::with_capacity(dedup_waits.len() + op_extra_wait_sems.len());
            for (fid, val) in dedup_waits {
                let Some(&(sem, _)) = self.fences.get(&fid) else {
                    cleanup_op(
                        self,
                        op_pool,
                        op_cmd,
                        op_secondary_cmds,
                        op_desc_pool,
                        op_overflow_desc_pools,
                        op_inline_ubos,
                        op_inline_ubo_chunks,
                        op_prof_query,
                    );
                    return Err(AlError::invalid_input(
                        "rhi::d3d12_vk_exec",
                        format!("unknown wait fence {fid}"),
                    ));
                };
                wait_pairs.push((sem, val, wait_stage));
            }
            wait_pairs.extend_from_slice(op_extra_wait_sems);

            // Deduplicate signal fences by keeping the highest requested value per fence ID so
            // pSignalSemaphores never repeats the same semaphore (VUID-vkQueueSubmit-pSignalSemaphores-03262).
            let mut dedup_signals: BTreeMap<u64, u64> = BTreeMap::new();
            for &(fid, val) in op_signal_fences {
                dedup_signals
                    .entry(fid)
                    .and_modify(|v| *v = (*v).max(val))
                    .or_insert(val);
            }
            // Signal user fences BEFORE the internal completion tracker (see inline path above).
            let mut signal_pairs = Vec::with_capacity(dedup_signals.len() + 1);
            for (fid, val) in dedup_signals {
                let Some(&(sem, last_submitted)) = self.fences.get(&fid) else {
                    cleanup_op(
                        self,
                        op_pool,
                        op_cmd,
                        op_secondary_cmds,
                        op_desc_pool,
                        op_overflow_desc_pools,
                        op_inline_ubos,
                        op_inline_ubo_chunks,
                        op_prof_query,
                    );
                    return Err(AlError::invalid_input(
                        "rhi::d3d12_vk_exec",
                        format!("unknown signal fence {fid}"),
                    ));
                };
                if val > last_submitted {
                    signal_pairs.push((sem, val));
                    heap_sig_fences.push((fid, val));
                }
            }
            signal_pairs.push((self.exec_tracker_sems[queue_slot], tracker_val));

            if let Err(e) =
                self.vk_dev
                    .submit_queue_timeline(vk_queue, op_cmd, &wait_pairs, &signal_pairs)
            {
                cleanup_op(
                    self,
                    op_pool,
                    op_cmd,
                    op_secondary_cmds,
                    op_desc_pool,
                    op_overflow_desc_pools,
                    op_inline_ubos,
                    op_inline_ubo_chunks,
                    op_prof_query,
                );
                return Err(e);
            }
        }
        self.exec_tracker_seqs[queue_slot] = tracker_val;
        let still_has_deferred = !self.deferred_shared_submits.is_empty();
        if self.pending_res_destroys_blocked {
            for entry in &mut self.pending_res_destroys {
                if entry.blocked_by_deferred {
                    entry.retire_seqs[queue_slot] = entry.retire_seqs[queue_slot].max(tracker_val);
                    if !still_has_deferred {
                        entry.blocked_by_deferred = false;
                    }
                }
            }
            if !still_has_deferred {
                self.pending_res_destroys_blocked = false;
            }
        }
        self.slab_pool
            .on_deferred_submit(queue_slot, tracker_val, still_has_deferred);
        let signaled_slice: &[(u64, u64)] = if use_inline {
            &inline_sig_fences[..inline_sig_fence_len]
        } else {
            &heap_sig_fences
        };
        for &(fid, val) in signaled_slice {
            if let Some(entry) = self.fences.get_mut(&fid) {
                entry.1 = entry.1.max(val);
            }
        }
        self.pending_submits.push_back(PendingTimelineSubmit {
            queue_slot,
            pool,
            cmd: op_cmd,
            secondary_cmds: op_secondary_cmds,
            desc_pool: op_desc_pool,
            overflow_desc_pools: op_overflow_desc_pools,
            inline_ubos: op_inline_ubos,
            inline_ubo_chunks: op_inline_ubo_chunks,
            completion_val: tracker_val,
            prof_query: op_prof_query,
        });
        Ok(tracker_val)
    }

    fn flush_ready_deferred_submits(&mut self) -> Result<(), AlError> {
        loop {
            let mut progressed = false;
            let mut idx = 0usize;
            while idx < self.deferred_shared_submits.len() {
                let q = self.deferred_shared_submits[idx].queue;
                let is_head_for_q = !self.deferred_shared_submits[..idx]
                    .iter()
                    .any(|prior| prior.queue == q);
                if is_head_for_q
                    && self
                        .deferred_wait_fences_ready(&self.deferred_shared_submits[idx].wait_fences)
                {
                    let op = self.deferred_shared_submits.remove(idx);
                    if let Some(cls) = op.unrecorded_commands {
                        let cl_slices: Vec<&[D3d12ExecCommand]> =
                            cls.iter().map(Vec::as_slice).collect();
                        let mut budget = super::BatchDescriptorPoolBudget::default();
                        for cl in &cl_slices {
                            self.accumulate_descriptor_pool_budget(cl, &mut budget);
                        }
                        let mut batch_pool_state = super::descriptors::BatchDescPoolState::new(
                            if budget.set_count > 0 {
                                self.create_descriptor_pool_for_budget(&budget)?
                            } else {
                                VK_NULL_HANDLE
                            },
                            budget,
                        );
                        if let Err(e) = self.record_and_submit_command_lists(
                            op.queue,
                            &mut batch_pool_state,
                            &cl_slices,
                            &op.wait_fences,
                            &op.signal_fences,
                        ) {
                            batch_pool_state.destroy_all(
                                self.vk_dev.vk_device(),
                                self.fns.destroy_descriptor_pool,
                            );
                            self.clear_inline_ubos();
                            return Err(e);
                        }
                    } else {
                        let _ = self.submit_ready_op(op)?;
                    }
                    progressed = true;
                    continue;
                }
                idx += 1;
            }
            if !progressed {
                break;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_or_defer_parts(
        &mut self,
        queue: D3d12ExecQueueKind,
        pool: VkCommandPool,
        cmd: VkCommandBuffer,
        secondary_cmds: Vec<VkCommandBuffer>,
        desc_pool: VkDescriptorPool,
        overflow_desc_pools: Vec<VkDescriptorPool>,
        inline_ubos: Vec<GpuBufferRes>,
        inline_ubo_chunks: Vec<InlineUboChunk>,
        wait_fences: &[(u64, u64)],
        extra_wait_sems: Vec<(VkSemaphore, u64, VkFlags)>,
        signal_fences: &[(u64, u64)],
        prof_query: Option<ProfBatchQueries>,
    ) -> Result<Option<u64>, AlError> {
        let queue_has_deferred = !self.deferred_shared_submits.is_empty()
            && self
                .deferred_shared_submits
                .iter()
                .any(|d| d.queue == queue);
        // Defer out-of-order batches waiting on an unsubmitted timeline fence value even on
        // dedicated multi-queue GPUs, preventing cross-queue FIFO deadlocks (e.g. a later QFOT
        // release or batch queuing behind the blocked consumer on the same VkQueue).
        let must_defer = queue_has_deferred || !self.deferred_wait_fences_ready(wait_fences);
        if must_defer {
            self.deferred_shared_submits.push(DeferredQueueOp {
                queue,
                pool,
                cmd,
                secondary_cmds,
                desc_pool,
                overflow_desc_pools,
                inline_ubos,
                inline_ubo_chunks,
                wait_fences: wait_fences.to_vec(),
                extra_wait_sems,
                signal_fences: signal_fences.to_vec(),
                prof_query,
                unrecorded_commands: None,
            });
            return Ok(None);
        }
        let tracker_val = self.submit_ready_op_parts(
            queue,
            pool,
            cmd,
            secondary_cmds,
            desc_pool,
            overflow_desc_pools,
            inline_ubos,
            inline_ubo_chunks,
            wait_fences,
            &extra_wait_sems,
            signal_fences,
            prof_query,
        )?;
        if !self.deferred_shared_submits.is_empty() {
            self.flush_ready_deferred_submits()?;
        }
        Ok(Some(tracker_val))
    }

    pub(super) fn submit_or_defer_op(
        &mut self,
        op: DeferredQueueOp,
    ) -> Result<Option<u64>, AlError> {
        let queue_has_deferred = !self.deferred_shared_submits.is_empty()
            && self
                .deferred_shared_submits
                .iter()
                .any(|d| d.queue == op.queue);
        // Defer out-of-order ops waiting on an unsubmitted timeline fence value on all adapters
        // (both shared and dedicated multi-queue VkQueues) to avoid cross-queue FIFO deadlocks.
        let must_defer = queue_has_deferred || !self.deferred_wait_fences_ready(&op.wait_fences);
        if must_defer {
            self.deferred_shared_submits.push(op);
            return Ok(None);
        }
        let tracker_val = self.submit_ready_op(op)?;
        if !self.deferred_shared_submits.is_empty() {
            self.flush_ready_deferred_submits()?;
        }
        Ok(Some(tracker_val))
    }

    pub fn queue_signal(
        &mut self,
        queue: D3d12ExecQueueKind,
        wait_fences: &[(u64, u64)],
        signal_fence_id: u64,
        signal_value: u64,
    ) -> Result<(), AlError> {
        self.retire_completed_submissions();
        let (_, pool, _) = self.resolve_queue(queue);
        if !self.fences.contains_key(&signal_fence_id) {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("unknown signal fence {signal_fence_id}"),
            ));
        }
        for &(fid, _) in wait_fences {
            if !self.fences.contains_key(&fid) {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown wait fence {fid}"),
                ));
            }
        }

        let queue_slot = queue_kind_slot(queue);
        let cmd = self.acquire_primary_cmd(queue_slot, pool)?;
        let res = unsafe { (self.vk_dev.device_fns().end_command_buffer)(cmd) };
        if res != VK_SUCCESS {
            self.vk_dev.free_cmd_in_pool(pool, cmd);
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkEndCommandBuffer(queue_signal) failed: {res}"),
            ));
        }
        let _ = self.submit_or_defer_op(DeferredQueueOp {
            queue,
            pool,
            cmd,
            secondary_cmds: Vec::new(),
            desc_pool: VK_NULL_HANDLE,
            overflow_desc_pools: Vec::new(),
            inline_ubos: Vec::new(),
            inline_ubo_chunks: Vec::new(),
            wait_fences: wait_fences.to_vec(),
            extra_wait_sems: Vec::new(),
            signal_fences: vec![(signal_fence_id, signal_value)],
            prof_query: None,
            unrecorded_commands: None,
        })?;
        Ok(())
    }

    pub(super) fn submit_qfot_releases(
        &mut self,
        cur_queue: D3d12ExecQueueKind,
        pending_qfots: &[PendingImageQfot],
    ) -> Result<Vec<(VkSemaphore, u64, VkFlags)>, AlError> {
        if pending_qfots.is_empty() {
            return Ok(Vec::new());
        }
        self.flush_ready_deferred_submits()?;
        let cur_qf = self.resolve_queue_family(cur_queue);
        let cur_wait_stage = self.resolve_queue(cur_queue).2;
        let mut by_prev_qf: BTreeMap<u32, Vec<&PendingImageQfot>> = BTreeMap::new();
        for q in pending_qfots {
            by_prev_qf.entry(q.prev_qf).or_default().push(q);
        }
        let mut waits = Vec::with_capacity(by_prev_qf.len());
        for (prev_qf, items) in by_prev_qf {
            let prev_kind = self.queue_kind_for_family(prev_qf);
            let prev_slot = queue_kind_slot(prev_kind);
            let (prev_vk_queue, prev_pool, _) = self.resolve_queue(prev_kind);
            let (_, prev_caps) = self.enhanced_barrier_queue_and_caps(prev_kind);
            let rel_cmd = self.acquire_primary_cmd(prev_slot, prev_pool)?;
            let mut rel_batch = TranslatedBarrierBatch::default();
            for q in items {
                let (src_stage, src_access) =
                    layout_stage_access2_for_queue(q.old_layout, prev_kind, prev_caps);
                rel_batch.image_barriers.push(VkImageMemoryBarrier2 {
                    s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    p_next: ptr::null(),
                    src_stage_mask: src_stage,
                    src_access_mask: src_access,
                    dst_stage_mask: VkPipelineStageFlags2::NONE,
                    dst_access_mask: VkAccessFlags2::NONE,
                    old_layout: VkImageLayout(q.old_layout),
                    new_layout: VkImageLayout(q.new_layout),
                    src_queue_family_index: prev_qf,
                    dst_queue_family_index: cur_qf,
                    image: q.image,
                    subresource_range: Sync2SubresourceRange {
                        aspect_mask: q.aspect_mask,
                        base_mip_level: q.base_mip_level,
                        level_count: q.mip_levels,
                        base_array_layer: q.base_array_layer,
                        layer_count: q.array_layers,
                    },
                });
            }
            let mut rel_barriers = 0usize;
            self.flush_barrier_batch(rel_cmd, prev_kind, &mut rel_batch, &mut rel_barriers);
            let end_res = unsafe { (self.vk_dev.device_fns().end_command_buffer)(rel_cmd) };
            if end_res != VK_SUCCESS {
                self.vk_dev.free_cmd_in_pool(prev_pool, rel_cmd);
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12_vk_exec",
                    format!("vkEndCommandBuffer(qfot_release) failed: {end_res}"),
                ));
            }
            let rel_val = self.exec_tracker_seqs[prev_slot] + 1;
            let signal_pairs = [(self.exec_tracker_sems[prev_slot], rel_val)];
            if let Err(e) =
                self.vk_dev
                    .submit_queue_timeline(prev_vk_queue, rel_cmd, &[], &signal_pairs)
            {
                self.vk_dev.free_cmd_in_pool(prev_pool, rel_cmd);
                return Err(e);
            }
            self.exec_tracker_seqs[prev_slot] = rel_val;
            self.pending_submits.push_back(PendingTimelineSubmit {
                queue_slot: prev_slot,
                pool: prev_pool,
                cmd: rel_cmd,
                secondary_cmds: Vec::new(),
                desc_pool: VK_NULL_HANDLE,
                overflow_desc_pools: Vec::new(),
                inline_ubos: Vec::new(),
                inline_ubo_chunks: Vec::new(),
                completion_val: rel_val,
                prof_query: None,
            });
            waits.push((self.exec_tracker_sems[prev_slot], rel_val, cur_wait_stage));
        }
        Ok(waits)
    }

    pub(super) fn record_and_submit_command_lists(
        &mut self,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: &mut super::descriptors::BatchDescPoolState,
        command_lists: &[&[D3d12ExecCommand]],
        wait_fences: &[(u64, u64)],
        signal_fences: &[(u64, u64)],
    ) -> Result<SubmittedBatchSummary, AlError> {
        let (_, pool, _) = self.resolve_queue(queue_kind);
        for &(fid, _) in wait_fences {
            if !self.fences.contains_key(&fid) {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown wait fence {fid}"),
                ));
            }
        }
        for &(fid, _) in signal_fences {
            if !self.fences.contains_key(&fid) {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown signal fence {fid}"),
                ));
            }
        }

        let total_cmds: usize = command_lists.iter().map(|cl| cl.len()).sum();
        let queue_slot = queue_kind_slot(queue_kind);
        let vk_cmd = self.acquire_primary_cmd(queue_slot, pool)?;
        let prof_on = self.profiler.is_some();
        let mut prof_rec = if prof_on {
            let ts_bits = self.queue_timestamp_valid_bits(queue_kind);
            ProfBatchRecorder::begin(
                self.vk_dev.vk_device(),
                self.fns.create_query_pool,
                self.fns.cmd_reset_query_pool,
                self.fns.cmd_write_timestamp,
                vk_cmd,
                queue_kind,
                ts_bits,
                (total_cmds as u32).saturating_mul(2).max(64),
            )
        } else {
            None
        };
        let t_rec0 = if prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut secondary_cmds: Vec<VkCommandBuffer> = Vec::new();
        let (draw_calls, compute_dispatches, vk_barriers, pending_queries, pending_qfots) =
            match self.record_command_lists(
                vk_cmd,
                queue_kind,
                pool,
                batch_pool,
                command_lists,
                &mut secondary_cmds,
                &mut prof_rec,
            ) {
                Ok(v) => v,
                Err(e) => {
                    if let Some(pr) = prof_rec {
                        pr.abort(self.vk_dev.vk_device(), self.fns.destroy_query_pool);
                    }
                    for sec in secondary_cmds {
                        self.vk_dev.free_cmd_in_pool(pool, sec);
                    }
                    // `vk_cmd` is still in the Vulkan recording state because
                    // `vkEndCommandBuffer` was never reached. Free it instead of
                    // recycling so the next `vkBeginCommandBuffer` never violates
                    // VUID-vkBeginCommandBuffer-commandBuffer-00049 on strict drivers.
                    self.vk_dev.free_cmd_in_pool(pool, vk_cmd);
                    return Err(e);
                }
            };
        if let (Some(t), Some(prof)) = (t_rec0, self.profiler.as_mut()) {
            prof.counters.cpu_record_commands_ns += t.elapsed().as_nanos() as u64;
        }
        let prof_query = prof_rec.map(|pr| pr.finish(self.fns.cmd_write_timestamp, vk_cmd));
        let end_res = unsafe { (self.vk_dev.device_fns().end_command_buffer)(vk_cmd) };
        if end_res != VK_SUCCESS {
            if let Some(pq) = prof_query {
                RhiProfiler::destroy_pending_only(
                    self.vk_dev.vk_device(),
                    self.fns.destroy_query_pool,
                    pq,
                );
            }
            for sec in secondary_cmds {
                self.vk_dev.free_cmd_in_pool(pool, sec);
            }
            self.vk_dev.free_cmd_in_pool(pool, vk_cmd);
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkEndCommandBuffer failed: {end_res}"),
            ));
        }
        let t_qfot0 = if prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let extra_wait_sems = match self.submit_qfot_releases(queue_kind, &pending_qfots) {
            Ok(w) => w,
            Err(e) => {
                if let Some(pq) = prof_query {
                    RhiProfiler::destroy_pending_only(
                        self.vk_dev.vk_device(),
                        self.fns.destroy_query_pool,
                        pq,
                    );
                }
                for sec in secondary_cmds {
                    self.vk_dev.free_cmd_in_pool(pool, sec);
                }
                self.vk_dev.free_cmd_in_pool(pool, vk_cmd);
                return Err(e);
            }
        };
        if let (Some(t), Some(prof)) = (t_qfot0, self.profiler.as_mut()) {
            prof.counters.cpu_qfot_submit_ns += t.elapsed().as_nanos() as u64;
        }

        let inline_ubos = std::mem::take(&mut self.inline_ubo_bufs);
        let inline_ubo_chunks = std::mem::take(&mut self.inline_ubo_active_chunks);
        // Transfer descriptor pool ownership to DeferredQueueOp before submission so a
        // subsequent flush_ready_deferred_submits error cannot double-free an in-flight pool.
        let owned_pool = std::mem::replace(&mut batch_pool.active_pool, VK_NULL_HANDLE);
        let owned_overflow_pools = std::mem::take(&mut batch_pool.overflow_pools);
        let t_sub0 = if prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let submitted_timeline_val = self.submit_or_defer_parts(
            queue_kind,
            pool,
            vk_cmd,
            secondary_cmds,
            owned_pool,
            owned_overflow_pools,
            inline_ubos,
            inline_ubo_chunks,
            wait_fences,
            extra_wait_sems,
            signal_fences,
            prof_query,
        )?;
        if let (Some(t), Some(prof)) = (t_sub0, self.profiler.as_mut()) {
            prof.counters.cpu_queue_submit_ns += t.elapsed().as_nanos() as u64;
        }
        Ok((
            draw_calls,
            compute_dispatches,
            vk_barriers,
            pending_queries,
            submitted_timeline_val,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_raw_clear_rtv(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        pending_qfots: &mut Vec<PendingImageQfot>,
        vk_barriers: &mut usize,
        resource_id: u64,
        base: u32,
        bl: u32,
        lc: u32,
        color: [f32; 4],
        wrote_gpu_work: &mut bool,
    ) {
        let Some((img_handle, vk_format)) = self
            .images
            .get(&resource_id)
            .map(|i| (i.image, i.vk_format))
        else {
            return;
        };
        let mut batch = TranslatedBarrierBatch::default();
        self.queue_image_transition_into_batch(
            &mut batch,
            pending_qfots,
            resource_id,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            Some(VkPipelineStageFlags2::TRANSFER_BIT),
            Some(VkAccessFlags2::TRANSFER_WRITE_BIT),
            queue_kind,
        );
        self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, vk_barriers);
        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: base,
            level_count: 1,
            base_array_layer: bl,
            layer_count: lc,
        };
        let cv = clear_color_value_for_vk_format(vk_format, color);
        unsafe {
            (self.vk_dev.device_fns().cmd_clear_color_image)(
                vk_cmd,
                img_handle,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                &cv,
                1,
                &range,
            );
        }
        if let Some(img) = self.images.get_mut(&resource_id) {
            img.pending_write_stage2 =
                (VkPipelineStageFlags2::TRANSFER_BIT | VkPipelineStageFlags2::CLEAR_BIT).0;
            img.pending_write_access2 = VkAccessFlags2::TRANSFER_WRITE_BIT.0;
        }
        *wrote_gpu_work = true;
    }

    fn merge_pending_dsv_clear(
        existing: Option<PendingDsvClear>,
        new_flags: u8,
        new_depth: f32,
        new_stencil: u8,
    ) -> PendingDsvClear {
        let norm_flags = |f: u8| if f == 0 { 3u8 } else { f & 3u8 };
        let nf = norm_flags(new_flags);
        let Some((ef, ed, es)) = existing else {
            return (nf, new_depth, new_stencil);
        };
        let ef = norm_flags(ef);
        let merged_flags = ef | nf;
        let merged_depth = if (nf & 1) != 0 { new_depth } else { ed };
        let merged_stencil = if (nf & 2) != 0 { new_stencil } else { es };
        (merged_flags, merged_depth, merged_stencil)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_raw_clear_dsv(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        pending_qfots: &mut Vec<PendingImageQfot>,
        vk_barriers: &mut usize,
        resource_id: u64,
        base: u32,
        bl: u32,
        lc: u32,
        clear_flags: u8,
        depth: f32,
        stencil: u8,
        wrote_gpu_work: &mut bool,
    ) {
        let Some((img_handle, vk_format)) = self
            .images
            .get(&resource_id)
            .map(|i| (i.image, i.vk_format))
        else {
            return;
        };
        let clear_depth = (clear_flags & 1) != 0 || clear_flags == 0;
        let clear_stencil =
            vk_format_has_stencil(vk_format) && ((clear_flags & 2) != 0 || clear_flags == 0);
        let mut aspect_mask = if clear_depth {
            VK_IMAGE_ASPECT_DEPTH_BIT
        } else {
            0
        };
        if clear_stencil {
            aspect_mask |= VK_IMAGE_ASPECT_STENCIL_BIT;
        }
        if aspect_mask == 0 {
            return;
        }
        let mut batch = TranslatedBarrierBatch::default();
        self.queue_image_transition_into_batch(
            &mut batch,
            pending_qfots,
            resource_id,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            Some(VkPipelineStageFlags2::TRANSFER_BIT),
            Some(VkAccessFlags2::TRANSFER_WRITE_BIT),
            queue_kind,
        );
        self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, vk_barriers);
        let range = VkImageSubresourceRange {
            aspect_mask,
            base_mip_level: base,
            level_count: 1,
            base_array_layer: bl,
            layer_count: lc,
        };
        let cd = VkClearDepthStencilValue {
            depth,
            stencil: u32::from(stencil),
        };
        unsafe {
            (self.fns.cmd_clear_depth_stencil_image)(
                vk_cmd,
                img_handle,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                &cd,
                1,
                &range,
            );
        }
        if let Some(img) = self.images.get_mut(&resource_id) {
            img.pending_write_stage2 =
                (VkPipelineStageFlags2::TRANSFER_BIT | VkPipelineStageFlags2::CLEAR_BIT).0;
            img.pending_write_access2 = VkAccessFlags2::TRANSFER_WRITE_BIT.0;
        }
        *wrote_gpu_work = true;
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_rect_clear_dsv(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        resource_id: u64,
        vk_format: u32,
        base: u32,
        mw: u32,
        mh: u32,
        bl: u32,
        lc: u32,
        clear_flags: u8,
        depth: f32,
        stencil: u8,
        clear_rects: &[VkClearRect],
        pending_qfots: &mut Vec<PendingImageQfot>,
        vk_barriers: &mut usize,
        wrote_gpu_work: &mut bool,
    ) -> Result<(), AlError> {
        let clear_depth = (clear_flags & 1) != 0 || clear_flags == 0;
        let clear_stencil =
            vk_format_has_stencil(vk_format) && ((clear_flags & 2) != 0 || clear_flags == 0);
        let mut aspect_mask = if clear_depth {
            VK_IMAGE_ASPECT_DEPTH_BIT
        } else {
            0
        };
        if clear_stencil {
            aspect_mask |= VK_IMAGE_ASPECT_STENCIL_BIT;
        }
        if aspect_mask == 0 || clear_rects.is_empty() {
            return Ok(());
        }
        if let Some(img) = self.images.get_mut(&resource_id) {
            if img.is_uniform_layout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                && img.pending_write_stage2 == 0
            {
                img.pending_write_stage2 = (VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT
                    | VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT)
                    .0;
                img.pending_write_access2 = VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT.0;
            }
        }
        let mut batch = TranslatedBarrierBatch::default();
        self.queue_image_transition_into_batch(
            &mut batch,
            pending_qfots,
            resource_id,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            Some(
                VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT
                    | VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT,
            ),
            Some(
                VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
                    | VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            ),
            queue_kind,
        );
        self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, vk_barriers);
        let clear_ds = VkClearValue {
            depth_stencil: [depth.to_bits(), u32::from(stencil)],
        };
        let depth_att_info = if clear_depth {
            let depth_view = self.get_or_create_aspect_layered_view_for_id(
                resource_id,
                base,
                1,
                bl,
                lc,
                lc > 1,
                false,
                Some(VK_IMAGE_ASPECT_DEPTH_BIT),
            )?;
            Some(VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: depth_view,
                image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                resolve_mode: 0,
                resolve_image_view: 0,
                resolve_image_layout: 0,
                load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                clear_value: clear_ds,
            })
        } else {
            None
        };
        let stencil_att_info = if clear_stencil {
            let st_view = self.get_or_create_aspect_layered_view_for_id(
                resource_id,
                base,
                1,
                bl,
                lc,
                lc > 1,
                false,
                Some(VK_IMAGE_ASPECT_STENCIL_BIT),
            )?;
            Some(VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: st_view,
                image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                resolve_mode: 0,
                resolve_image_view: 0,
                resolve_image_layout: 0,
                load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                clear_value: clear_ds,
            })
        } else {
            None
        };
        let ri = VkRenderingInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            render_area: VkRect2D {
                offset: [0, 0],
                extent: [mw, mh],
            },
            layer_count: lc,
            view_mask: 0,
            color_attachment_count: 0,
            p_color_attachments: ptr::null(),
            p_depth_attachment: depth_att_info.as_ref().map_or(ptr::null(), |d| {
                (d as *const VkRenderingAttachmentInfo).cast::<c_void>()
            }),
            p_stencil_attachment: stencil_att_info.as_ref().map_or(ptr::null(), |s| {
                (s as *const VkRenderingAttachmentInfo).cast::<c_void>()
            }),
        };
        let clear_att = VkClearAttachment {
            aspect_mask,
            color_attachment: 0,
            clear_value: clear_ds,
        };
        unsafe {
            let d = self.vk_dev.device_fns();
            (d.cmd_begin_rendering)(vk_cmd, &ri);
            (self.fns.cmd_clear_attachments)(
                vk_cmd,
                1,
                &clear_att,
                clear_rects.len() as u32,
                clear_rects.as_ptr(),
            );
            (d.cmd_end_rendering)(vk_cmd);
        }
        if let Some(img) = self.images.get_mut(&resource_id) {
            img.pending_write_stage2 = (VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT
                | VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT)
                .0;
            img.pending_write_access2 = VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT.0;
        }
        *wrote_gpu_work = true;
        Ok(())
    }

    fn build_vk_clear_rects(rects: &[[i32; 4]], mw: u32, mh: u32, lc: u32) -> Vec<VkClearRect> {
        let mut clear_rects = Vec::with_capacity(rects.len().max(1));
        let max_w = mw.min(i32::MAX as u32) as i32;
        let max_h = mh.min(i32::MAX as u32) as i32;
        for r in rects {
            let x0 = r[0].clamp(0, max_w);
            let y0 = r[1].clamp(0, max_h);
            let x1 = r[2].clamp(x0, max_w);
            let y1 = r[3].clamp(y0, max_h);
            let w = (x1 - x0) as u32;
            let h = (y1 - y0) as u32;
            if w > 0 && h > 0 {
                clear_rects.push(VkClearRect {
                    rect: VkRect2D {
                        offset: [x0, y0],
                        extent: [w, h],
                    },
                    base_array_layer: 0,
                    layer_count: lc,
                });
            }
        }
        clear_rects
    }

    #[inline]
    fn clear_rects_cover_full_mip(clear_rects: &[VkClearRect], mw: u32, mh: u32) -> bool {
        clear_rects
            .iter()
            .any(|cr| cr.rect.offset == [0, 0] && cr.rect.extent == [mw, mh])
    }

    #[inline]
    fn layer_ranges_overlap(a_bl: u32, a_lc: u32, b_bl: u32, b_lc: u32) -> bool {
        let a_end = a_bl.saturating_add(a_lc);
        let b_end = b_bl.saturating_add(b_lc);
        a_bl < b_end && b_bl < a_end
    }

    #[inline]
    fn layer_range_covers(outer_bl: u32, outer_lc: u32, inner_bl: u32, inner_lc: u32) -> bool {
        outer_bl <= inner_bl
            && inner_bl.saturating_add(inner_lc) <= outer_bl.saturating_add(outer_lc)
    }

    #[allow(clippy::too_many_arguments)]
    fn queue_pending_rtv_clear(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        key: ClearSubresourceKey,
        color: [f32; 4],
        pending_qfots: &mut Vec<PendingImageQfot>,
        pending_rtv_clears: &mut BTreeMap<ClearSubresourceKey, [f32; 4]>,
        vk_barriers: &mut usize,
        wrote_gpu_work: &mut bool,
    ) {
        let (res_id, base, bl, lc) = key;
        if !pending_rtv_clears.is_empty() {
            let has_overlap = pending_rtv_clears.keys().any(|&(eid, ebase, ebl, elc)| {
                eid == res_id
                    && ebase == base
                    && (ebl, elc) != (bl, lc)
                    && Self::layer_ranges_overlap(bl, lc, ebl, elc)
            });
            if has_overlap {
                let overlapping: Vec<ClearSubresourceKey> = pending_rtv_clears
                    .keys()
                    .copied()
                    .filter(|&(eid, ebase, ebl, elc)| {
                        eid == res_id
                            && ebase == base
                            && (ebl, elc) != (bl, lc)
                            && Self::layer_ranges_overlap(bl, lc, ebl, elc)
                    })
                    .collect();
                for ok in overlapping {
                    if Self::layer_range_covers(bl, lc, ok.2, ok.3) {
                        // Fully overwritten by the new clear: drop redundant earlier clear.
                        pending_rtv_clears.remove(&ok);
                    } else if let Some(prev_col) = pending_rtv_clears.remove(&ok) {
                        // Partially overlaps or is wider than the new clear: flush in order first.
                        self.emit_raw_clear_rtv(
                            vk_cmd,
                            queue_kind,
                            pending_qfots,
                            vk_barriers,
                            ok.0,
                            ok.1,
                            ok.2,
                            ok.3,
                            prev_col,
                            wrote_gpu_work,
                        );
                    }
                }
            }
        }
        pending_rtv_clears.insert(key, color);
    }

    #[allow(clippy::too_many_arguments)]
    fn queue_pending_dsv_clear(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        key: ClearSubresourceKey,
        clear_flags: u8,
        depth: f32,
        stencil: u8,
        pending_qfots: &mut Vec<PendingImageQfot>,
        pending_dsv_clears: &mut BTreeMap<ClearSubresourceKey, PendingDsvClear>,
        vk_barriers: &mut usize,
        wrote_gpu_work: &mut bool,
    ) {
        let norm_flags = |f: u8| if f == 0 { 3u8 } else { f & 3u8 };
        let nf = norm_flags(clear_flags);
        let (res_id, base, bl, lc) = key;
        if !pending_dsv_clears.is_empty() {
            let has_overlap = pending_dsv_clears.keys().any(|&(eid, ebase, ebl, elc)| {
                eid == res_id
                    && ebase == base
                    && (ebl, elc) != (bl, lc)
                    && Self::layer_ranges_overlap(bl, lc, ebl, elc)
            });
            if has_overlap {
                let overlapping: Vec<ClearSubresourceKey> = pending_dsv_clears
                    .keys()
                    .copied()
                    .filter(|&(eid, ebase, ebl, elc)| {
                        eid == res_id
                            && ebase == base
                            && (ebl, elc) != (bl, lc)
                            && Self::layer_ranges_overlap(bl, lc, ebl, elc)
                    })
                    .collect();
                for ok in overlapping {
                    let Some(&(ef, ed, es)) = pending_dsv_clears.get(&ok) else {
                        continue;
                    };
                    let ef_n = norm_flags(ef);
                    if Self::layer_range_covers(bl, lc, ok.2, ok.3) && (ef_n & !nf) == 0 {
                        pending_dsv_clears.remove(&ok);
                    } else {
                        pending_dsv_clears.remove(&ok);
                        self.emit_raw_clear_dsv(
                            vk_cmd,
                            queue_kind,
                            pending_qfots,
                            vk_barriers,
                            ok.0,
                            ok.1,
                            ok.2,
                            ok.3,
                            ef,
                            ed,
                            es,
                            wrote_gpu_work,
                        );
                    }
                }
            }
        }
        let existing = pending_dsv_clears.get(&key).copied();
        let merged = Self::merge_pending_dsv_clear(existing, clear_flags, depth, stencil);
        pending_dsv_clears.insert(key, merged);
    }

    #[allow(clippy::too_many_arguments)]
    fn flush_pending_clears_for_id(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        res_id: u64,
        pending_qfots: &mut Vec<PendingImageQfot>,
        pending_rtv_clears: &mut BTreeMap<ClearSubresourceKey, [f32; 4]>,
        pending_dsv_clears: &mut BTreeMap<ClearSubresourceKey, PendingDsvClear>,
        vk_barriers: &mut usize,
        wrote_gpu_work: &mut bool,
    ) {
        if !pending_rtv_clears.is_empty() {
            let keys: Vec<ClearSubresourceKey> = pending_rtv_clears
                .keys()
                .copied()
                .filter(|k| k.0 == res_id)
                .collect();
            for k in keys {
                if let Some(color) = pending_rtv_clears.remove(&k) {
                    self.emit_raw_clear_rtv(
                        vk_cmd,
                        queue_kind,
                        pending_qfots,
                        vk_barriers,
                        k.0,
                        k.1,
                        k.2,
                        k.3,
                        color,
                        wrote_gpu_work,
                    );
                }
            }
        }
        if !pending_dsv_clears.is_empty() {
            let keys: Vec<ClearSubresourceKey> = pending_dsv_clears
                .keys()
                .copied()
                .filter(|k| k.0 == res_id)
                .collect();
            for k in keys {
                if let Some((flags, depth, stencil)) = pending_dsv_clears.remove(&k) {
                    self.emit_raw_clear_dsv(
                        vk_cmd,
                        queue_kind,
                        pending_qfots,
                        vk_barriers,
                        k.0,
                        k.1,
                        k.2,
                        k.3,
                        flags,
                        depth,
                        stencil,
                        wrote_gpu_work,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn flush_all_pending_clears(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        pending_qfots: &mut Vec<PendingImageQfot>,
        pending_rtv_clears: &mut BTreeMap<ClearSubresourceKey, [f32; 4]>,
        pending_dsv_clears: &mut BTreeMap<ClearSubresourceKey, PendingDsvClear>,
        vk_barriers: &mut usize,
        wrote_gpu_work: &mut bool,
    ) {
        if !pending_rtv_clears.is_empty() {
            let items: Vec<(ClearSubresourceKey, [f32; 4])> =
                std::mem::take(pending_rtv_clears).into_iter().collect();
            for ((id, base, bl, lc), color) in items {
                self.emit_raw_clear_rtv(
                    vk_cmd,
                    queue_kind,
                    pending_qfots,
                    vk_barriers,
                    id,
                    base,
                    bl,
                    lc,
                    color,
                    wrote_gpu_work,
                );
            }
        }
        if !pending_dsv_clears.is_empty() {
            let items: Vec<(ClearSubresourceKey, PendingDsvClear)> =
                std::mem::take(pending_dsv_clears).into_iter().collect();
            for ((id, base, bl, lc), (flags, depth, stencil)) in items {
                self.emit_raw_clear_dsv(
                    vk_cmd,
                    queue_kind,
                    pending_qfots,
                    vk_barriers,
                    id,
                    base,
                    bl,
                    lc,
                    flags,
                    depth,
                    stencil,
                    wrote_gpu_work,
                );
            }
        }
    }

    fn end_render_pass_and_prof(
        &mut self,
        vk_cmd: VkCommandBuffer,
        in_render_pass: &mut bool,
        active_occlusion_queries: &mut Vec<(u64, u32, u32)>,
        prof_rec: &mut Option<ProfBatchRecorder>,
    ) {
        if !*in_render_pass {
            return;
        }
        self.end_render_pass_with_queries(vk_cmd, in_render_pass, active_occlusion_queries);
        if let Some(pr) = prof_rec.as_mut() {
            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_command_lists(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        cmd_pool: VkCommandPool,
        batch_pool: &mut super::descriptors::BatchDescPoolState,
        command_lists: &[&[D3d12ExecCommand]],
        secondary_cmds: &mut Vec<VkCommandBuffer>,
        prof_rec: &mut Option<ProfBatchRecorder>,
    ) -> Result<RecordedBatchSummary, AlError> {
        let mut sc = std::mem::take(&mut self.record_scratch);
        let res = self.record_command_lists_inner(
            vk_cmd,
            queue_kind,
            cmd_pool,
            batch_pool,
            command_lists,
            secondary_cmds,
            prof_rec,
            &mut sc,
        );
        sc.clear();
        self.record_scratch = sc;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn record_command_lists_inner(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        cmd_pool: VkCommandPool,
        batch_pool: &mut super::descriptors::BatchDescPoolState,
        command_lists: &[&[D3d12ExecCommand]],
        secondary_cmds: &mut Vec<VkCommandBuffer>,
        prof_rec: &mut Option<ProfBatchRecorder>,
        sc: &mut RecordCmdScratch,
    ) -> Result<RecordedBatchSummary, AlError> {
        let prof_on = self.profiler.is_some();
        let mut vk_barriers = 0usize;
        let mut draw_calls = 0usize;
        let mut compute_dispatches = 0usize;
        let mut rp_broken_continuation = false;

        let ts_valid_bits = self.queue_timestamp_valid_bits(queue_kind);
        let mut reset_query_scratch = std::mem::take(&mut sc.reset_query_scratch);
        self.reset_batch_queries_before_pass(
            vk_cmd,
            command_lists,
            ts_valid_bits,
            &mut reset_query_scratch,
        )?;
        let pre_reset_unused = &mut reset_query_scratch.reset_slots;
        let mut pending_query_resolves = Vec::new();
        let mut wrote_gpu_work = false;

        let mut cur_rtvs = std::mem::take(&mut sc.cur_rtvs);
        let mut cur_rtv_format_overrides = std::mem::take(&mut sc.cur_rtv_format_overrides);
        let mut cur_dsv: Option<D3d12ExecRenderTarget> = None;
        let mut in_render_pass = false;
        let mut cur_pass_view_mask: u32 = 0;
        let mut deferred_occlusion_begins = std::mem::take(&mut sc.deferred_occlusion_begins);
        let mut active_occlusion_queries = std::mem::take(&mut sc.active_occlusion_queries);
        let mut cur_predication: Option<(u64, u64, u32)> = None;
        let mut cur_viewports = std::mem::take(&mut sc.cur_viewports);
        let mut cur_scissors = std::mem::take(&mut sc.cur_scissors);
        let mut cur_shading_rate: (u32, u32, [u32; 2]) = (1, 1, [0, 0]);
        let mut cur_shading_rate_image: Option<u64> = None;
        let mut cur_depth_bounds: (f32, f32) = (0.0, 1.0);
        let mut cur_depth_bias: Option<(f32, f32, f32)> = None;
        let mut cur_line_width: f32 = 1.0;
        let mut cur_stencil_ref: u32 = 0;
        let mut cur_blend_factor: [f32; 4] = [1.0; 4];
        let mut cur_topology: u32 = 4; // TRIANGLELIST
        let mut cur_vbs = std::mem::take(&mut sc.cur_vbs);
        let mut cur_ib: Option<(u64, u64, u32)> = None;
        let mut clear_staging_cache = std::mem::take(&mut sc.clear_staging_cache);
        let (eb_queue, eb_caps) = self.enhanced_barrier_queue_and_caps(queue_kind);
        let mut enhanced_translator =
            crate::enhanced_barriers::EnhancedBarrierTranslator::new(eb_queue, eb_caps);

        let mut last_gfx_pipe: VkPipeline = VK_NULL_HANDLE;
        let mut last_cmp_pipe: VkPipeline = VK_NULL_HANDLE;
        let mut last_vps = std::mem::take(&mut sc.last_vps);
        let mut last_scs = std::mem::take(&mut sc.last_scs);
        let mut vk_vps_scratch = std::mem::take(&mut sc.vk_vps_scratch);
        let mut vk_scs_scratch = std::mem::take(&mut sc.vk_scs_scratch);
        let mut vp_keys_scratch = std::mem::take(&mut sc.vp_keys_scratch);
        let mut sc_keys_scratch = std::mem::take(&mut sc.sc_keys_scratch);
        let max_active_viewports: usize = if self.vk_dev.supports_multi_viewport() {
            (self.vk_dev.max_viewports() as usize).clamp(1, 16)
        } else {
            1
        };
        let mut last_blend: Option<[u32; 4]> = None;
        let mut last_depth_bias: Option<[u32; 3]> = None;
        let mut last_line_width: Option<u32> = None;
        let mut last_stencil_ref: Option<u32> = None;
        let mut last_fsr: Option<(u32, u32, [u32; 2])> = None;
        let mut last_depth_bounds: Option<(u32, u32)> = None;
        let mut last_gfx_dset: (crate::vulkan::VkPipelineLayout, super::ffi::VkDescriptorSet) =
            (VK_NULL_HANDLE, VK_NULL_HANDLE);
        let mut last_cmp_dset: (crate::vulkan::VkPipelineLayout, super::ffi::VkDescriptorSet) =
            (VK_NULL_HANDLE, VK_NULL_HANDLE);
        let mut last_gfx_dset_key: Option<(
            crate::vulkan::VkPipelineLayout,
            &[D3d12ExecBoundSlot],
        )> = None;
        let mut last_cmp_dset_key: Option<(
            crate::vulkan::VkPipelineLayout,
            &[D3d12ExecBoundSlot],
        )> = None;
        let mut desc_scratch = std::mem::take(&mut sc.desc_scratch);
        let mut dset_cache = std::mem::take(&mut sc.dset_cache);
        let mut last_bound_vbs = std::mem::take(&mut sc.last_bound_vbs);
        let mut last_bound_ib: Option<(VkBuffer, u64, u32)> = None;

        let mut pending_qfots: Vec<PendingImageQfot> = Vec::new();
        let mut pending_rtv_clears = std::mem::take(&mut sc.pending_rtv_clears);
        let mut pending_dsv_clears = std::mem::take(&mut sc.pending_dsv_clears);
        let mut pending_discards = std::mem::take(&mut sc.pending_discards);
        let mut srv_ids_scratch = std::mem::take(&mut sc.srv_ids_scratch);
        let mut uav_ids_scratch = std::mem::take(&mut sc.uav_ids_scratch);
        let mut srv_only_scratch = std::mem::take(&mut sc.srv_only_scratch);
        let mut buf_hazards_scratch = std::mem::take(&mut sc.buf_hazards_scratch);
        let mut rt_formats_scratch = std::mem::take(&mut sc.rt_formats_scratch);
        let mut rt_infos_scratch = std::mem::take(&mut sc.rt_infos_scratch);
        let mut stride_scratch = std::mem::take(&mut sc.stride_scratch);
        let mut hoisted_barrier_cmds = std::mem::take(&mut sc.hoisted_barrier_cmds);
        let mut barrier_batch_scratch = std::mem::take(&mut sc.barrier_batch_scratch);
        let mut barrier_sub_batch_scratch = std::mem::take(&mut sc.barrier_sub_batch_scratch);
        let mut pre_pass_hoist_scratch = std::mem::take(&mut sc.pre_pass_hoist_scratch);
        let mut hoist_rt_ids_scratch = std::mem::take(&mut sc.hoist_rt_ids_scratch);
        let mut hoist_touched_ids_scratch = std::mem::take(&mut sc.hoist_touched_ids_scratch);

        let cur_qf = self.resolve_queue_family(queue_kind);
        for (cl_idx, &commands) in command_lists.iter().enumerate() {
            if cl_idx > 0 {
                // D3D12 ExecuteCommandLists guarantees strict sequential execution order across
                // command lists while isolating all per-CL pipeline, IA, RS, OM, and dynamic state.
                self.end_render_pass_and_prof(
                    vk_cmd,
                    &mut in_render_pass,
                    &mut active_occlusion_queries,
                    prof_rec,
                );
                self.end_active_outside_pass_queries(
                    vk_cmd,
                    in_render_pass,
                    &mut active_occlusion_queries,
                );
                deferred_occlusion_begins.clear();
                self.flush_all_pending_clears(
                    vk_cmd,
                    queue_kind,
                    &mut pending_qfots,
                    &mut pending_rtv_clears,
                    &mut pending_dsv_clears,
                    &mut vk_barriers,
                    &mut wrote_gpu_work,
                );
                pending_discards.clear();
                if enhanced_translator.pending_split_count() > 0 {
                    let mut batch = enhanced_translator.flush_pending_splits();
                    let vk_to_id = self
                        .images
                        .iter()
                        .map(|(&id, img)| (img.image, id))
                        .collect();
                    self.flush_translated_barrier_batch(
                        vk_cmd,
                        queue_kind,
                        &mut batch,
                        &vk_to_id,
                        &mut pending_qfots,
                        &mut vk_barriers,
                    );
                }
                cur_rtvs.clear();
                cur_rtv_format_overrides.clear();
                cur_dsv = None;
                cur_pass_view_mask = 0;
                cur_predication = None;
                cur_viewports.clear();
                cur_scissors.clear();
                cur_shading_rate = (1, 1, [0, 0]);
                cur_shading_rate_image = None;
                cur_depth_bounds = (0.0, 1.0);
                cur_depth_bias = None;
                cur_line_width = 1.0;
                cur_stencil_ref = 0;
                cur_blend_factor = [1.0; 4];
                cur_topology = 4; // TRIANGLELIST
                cur_vbs.clear();
                cur_ib = None;
                hoisted_barrier_cmds.clear();
                rp_broken_continuation = false;
                last_gfx_pipe = VK_NULL_HANDLE;
                last_cmp_pipe = VK_NULL_HANDLE;
                last_vps.clear();
                last_scs.clear();
                last_blend = None;
                last_depth_bias = None;
                last_line_width = None;
                last_stencil_ref = None;
                last_fsr = None;
                last_depth_bounds = None;
                last_gfx_dset = (VK_NULL_HANDLE, VK_NULL_HANDLE);
                last_cmp_dset = (VK_NULL_HANDLE, VK_NULL_HANDLE);
                last_gfx_dset_key = None;
                last_cmp_dset_key = None;
                last_bound_vbs.clear();
                last_bound_ib = None;
            }
            let mut cmd_idx = 0usize;
            while cmd_idx < commands.len() {
                if !hoisted_barrier_cmds.is_empty() && hoisted_barrier_cmds.remove(&cmd_idx) {
                    cmd_idx += 1;
                    continue;
                }
                let command = &commands[cmd_idx];
                match command {
                    D3d12ExecCommand::EnhancedBarriers(_)
                    | D3d12ExecCommand::ResourceBarrier { .. } => {
                        let end_idx = barrier_run_end(commands, cmd_idx);
                        let run_len = end_idx - cmd_idx;
                        self.barrier_telemetry.input_barrier_commands += run_len as u64;
                        if run_len > 1 {
                            self.barrier_telemetry.consecutive_runs_coalesced += 1;
                        }
                        if let Some(prof) = self.profiler.as_mut() {
                            for b_cmd in &commands[cmd_idx..end_idx] {
                                match b_cmd {
                                    D3d12ExecCommand::EnhancedBarriers(barriers) => {
                                        prof.counters.explicit_enhanced_barriers +=
                                            barriers.len() as u64;
                                    }
                                    D3d12ExecCommand::ResourceBarrier { .. } => {
                                        prof.counters.explicit_legacy_barriers += 1;
                                    }
                                    _ => {}
                                }
                            }
                        }
                        if !pending_rtv_clears.is_empty() || !pending_dsv_clears.is_empty() {
                            for b_cmd in &commands[cmd_idx..end_idx] {
                                match b_cmd {
                                    D3d12ExecCommand::EnhancedBarriers(barriers) => {
                                        for b in barriers {
                                            if let super::types::D3d12ExecEnhancedBarrier::Texture(
                                                tb,
                                            ) = b
                                            {
                                                let has_pending = pending_rtv_clears
                                                    .keys()
                                                    .any(|k| k.0 == tb.resource_id)
                                                    || pending_dsv_clears
                                                        .keys()
                                                        .any(|k| k.0 == tb.resource_id);
                                                if has_pending {
                                                    if in_render_pass {
                                                        if let Some(prof) = self.profiler.as_mut() {
                                                            prof.counters
                                                                .render_pass_breaks_by_clear += 1;
                                                        }
                                                        rp_broken_continuation = true;
                                                        self.end_render_pass_and_prof(
                                                            vk_cmd,
                                                            &mut in_render_pass,
                                                            &mut active_occlusion_queries,
                                                            prof_rec,
                                                        );
                                                    }
                                                    self.flush_pending_clears_for_id(
                                                        vk_cmd,
                                                        queue_kind,
                                                        tb.resource_id,
                                                        &mut pending_qfots,
                                                        &mut pending_rtv_clears,
                                                        &mut pending_dsv_clears,
                                                        &mut vk_barriers,
                                                        &mut wrote_gpu_work,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                    D3d12ExecCommand::ResourceBarrier { resource_id, .. } => {
                                        let has_pending =
                                            pending_rtv_clears.keys().any(|k| k.0 == *resource_id)
                                                || pending_dsv_clears
                                                    .keys()
                                                    .any(|k| k.0 == *resource_id);
                                        if has_pending {
                                            if in_render_pass {
                                                if let Some(prof) = self.profiler.as_mut() {
                                                    prof.counters.render_pass_breaks_by_clear += 1;
                                                }
                                                rp_broken_continuation = true;
                                                self.end_render_pass_and_prof(
                                                    vk_cmd,
                                                    &mut in_render_pass,
                                                    &mut active_occlusion_queries,
                                                    prof_rec,
                                                );
                                            }
                                            self.flush_pending_clears_for_id(
                                                vk_cmd,
                                                queue_kind,
                                                *resource_id,
                                                &mut pending_qfots,
                                                &mut pending_rtv_clears,
                                                &mut pending_dsv_clears,
                                                &mut vk_barriers,
                                                &mut wrote_gpu_work,
                                            );
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        let t_bar0 = if prof_on {
                            Some(std::time::Instant::now())
                        } else {
                            None
                        };
                        barrier_batch_scratch.clear();
                        let mut span_started = false;
                        let mut emitted_any = false;
                        for b_cmd in &commands[cmd_idx..end_idx] {
                            let incoming = match b_cmd {
                                D3d12ExecCommand::EnhancedBarriers(barriers) => {
                                    let (eb_batch, _) = self.prepare_enhanced_barriers(
                                        &mut enhanced_translator,
                                        queue_kind,
                                        barriers,
                                        &mut pending_qfots,
                                    );
                                    barrier_sub_batch_scratch = eb_batch;
                                    &mut barrier_sub_batch_scratch
                                }
                                D3d12ExecCommand::ResourceBarrier {
                                    resource_id,
                                    before,
                                    after,
                                } => {
                                    barrier_sub_batch_scratch.clear();
                                    self.queue_legacy_barrier_into_batch(
                                        &mut barrier_sub_batch_scratch,
                                        &mut pending_qfots,
                                        queue_kind,
                                        *resource_id,
                                        *before,
                                        *after,
                                    );
                                    barrier_sub_batch_scratch.coalesce();
                                    &mut barrier_sub_batch_scratch
                                }
                                _ => continue,
                            };
                            barrier_batch_scratch
                                .memory_barriers
                                .append(&mut incoming.memory_barriers);
                            barrier_batch_scratch
                                .buffer_barriers
                                .append(&mut incoming.buffer_barriers);
                            for ib in incoming.image_barriers.drain(..) {
                                match append_image_barrier_coalescing(
                                    &mut barrier_batch_scratch,
                                    ib,
                                ) {
                                    ImageAppendOutcome::ChainFolded => {
                                        self.barrier_telemetry.image_chain_folds += 1;
                                    }
                                    ImageAppendOutcome::Appended | ImageAppendOutcome::Merged => {}
                                    ImageAppendOutcome::ConflictMustFlush => {
                                        if in_render_pass {
                                            if let Some(prof) = self.profiler.as_mut() {
                                                prof.counters.render_pass_breaks_by_barrier += 1;
                                            }
                                            rp_broken_continuation = true;
                                            self.end_render_pass_and_prof(
                                                vk_cmd,
                                                &mut in_render_pass,
                                                &mut active_occlusion_queries,
                                                prof_rec,
                                            );
                                        }
                                        if !span_started {
                                            if let Some(pr) = prof_rec.as_mut() {
                                                pr.begin_span(
                                                    self.fns.cmd_write_timestamp,
                                                    vk_cmd,
                                                    ProfSpanKind::Barrier,
                                                );
                                                span_started = true;
                                            }
                                        }
                                        self.barrier_telemetry.conflict_flushes += 1;
                                        self.flush_barrier_batch(
                                            vk_cmd,
                                            queue_kind,
                                            &mut barrier_batch_scratch,
                                            &mut vk_barriers,
                                        );
                                        emitted_any = true;
                                        barrier_batch_scratch.image_barriers.push(ib);
                                    }
                                }
                            }
                        }
                        barrier_batch_scratch.coalesce();
                        if !barrier_batch_scratch.is_empty() {
                            if in_render_pass {
                                if let Some(prof) = self.profiler.as_mut() {
                                    prof.counters.render_pass_breaks_by_barrier += 1;
                                }
                                rp_broken_continuation = true;
                                self.end_render_pass_and_prof(
                                    vk_cmd,
                                    &mut in_render_pass,
                                    &mut active_occlusion_queries,
                                    prof_rec,
                                );
                            }
                            if !span_started {
                                if let Some(pr) = prof_rec.as_mut() {
                                    pr.begin_span(
                                        self.fns.cmd_write_timestamp,
                                        vk_cmd,
                                        ProfSpanKind::Barrier,
                                    );
                                    span_started = true;
                                }
                            }
                            self.flush_barrier_batch(
                                vk_cmd,
                                queue_kind,
                                &mut barrier_batch_scratch,
                                &mut vk_barriers,
                            );
                            emitted_any = true;
                        }
                        if span_started {
                            if let Some(pr) = prof_rec.as_mut() {
                                pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                            }
                        }
                        if emitted_any {
                            last_gfx_dset_key = None;
                            last_cmp_dset_key = None;
                        }
                        if let (Some(t), Some(prof)) = (t_bar0, self.profiler.as_mut()) {
                            prof.counters.cpu_barrier_ns += t.elapsed().as_nanos() as u64;
                        }
                        cmd_idx = end_idx;
                        continue;
                    }
                    D3d12ExecCommand::SetRenderTargets { rtvs, dsv } => {
                        if *rtvs != cur_rtvs || *dsv != cur_dsv {
                            if in_render_pass {
                                if let Some(prof) = self.profiler.as_mut() {
                                    prof.counters.render_pass_breaks_by_rt += 1;
                                }
                                self.end_render_pass_and_prof(
                                    vk_cmd,
                                    &mut in_render_pass,
                                    &mut active_occlusion_queries,
                                    prof_rec,
                                );
                            }
                            rp_broken_continuation = false;
                            cur_rtvs.clone_from(rtvs);
                            cur_dsv = *dsv;
                        }
                    }
                    D3d12ExecCommand::SetRenderTargetFormatOverrides { rtv_dxgi_formats } => {
                        if *rtv_dxgi_formats != cur_rtv_format_overrides {
                            if in_render_pass {
                                if let Some(prof) = self.profiler.as_mut() {
                                    prof.counters.render_pass_breaks_by_rt += 1;
                                }
                                self.end_render_pass_and_prof(
                                    vk_cmd,
                                    &mut in_render_pass,
                                    &mut active_occlusion_queries,
                                    prof_rec,
                                );
                            }
                            rp_broken_continuation = false;
                            cur_rtv_format_overrides.clone_from(rtv_dxgi_formats);
                        }
                    }
                    D3d12ExecCommand::SetViewports(vps) => {
                        if in_render_pass
                            && cur_rtvs.is_empty()
                            && cur_dsv.is_none()
                            && cur_viewports != *vps
                        {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_rt += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        cur_viewports.clone_from(vps);
                    }
                    D3d12ExecCommand::SetScissors(scs) => {
                        if in_render_pass
                            && cur_rtvs.is_empty()
                            && cur_dsv.is_none()
                            && cur_scissors != *scs
                        {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_rt += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        cur_scissors.clone_from(scs);
                    }
                    D3d12ExecCommand::SetShadingRate {
                        width,
                        height,
                        combiners,
                    } => {
                        cur_shading_rate = (*width, *height, *combiners);
                    }
                    D3d12ExecCommand::SetShadingRateImage(img_opt) => {
                        let next = img_opt.filter(|&id| id != 0);
                        if in_render_pass && cur_shading_rate_image != next {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_rt += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        cur_shading_rate_image = next;
                    }
                    D3d12ExecCommand::SetDepthBounds { min, max } => {
                        cur_depth_bounds = (*min, *max);
                    }
                    D3d12ExecCommand::SetDepthBias {
                        constant_factor,
                        clamp,
                        slope_factor,
                    } => {
                        cur_depth_bias = Some((*constant_factor, *clamp, *slope_factor));
                    }
                    D3d12ExecCommand::SetLineWidth(width) => {
                        cur_line_width = *width;
                    }
                    D3d12ExecCommand::SetStencilRef(ref_val) => {
                        cur_stencil_ref = *ref_val;
                    }
                    D3d12ExecCommand::SetBlendFactor(factor) => {
                        cur_blend_factor = *factor;
                    }
                    D3d12ExecCommand::SetTopology(t) => {
                        cur_topology = *t;
                    }
                    D3d12ExecCommand::SetVertexBuffers { start_slot, views } => {
                        for (i, &(res_id, off, stride)) in views.iter().enumerate() {
                            if let Some(slot) = u32::try_from(i)
                                .ok()
                                .and_then(|o| start_slot.checked_add(o))
                            {
                                cur_vbs.insert(slot, (res_id, off, stride));
                            }
                        }
                    }
                    D3d12ExecCommand::SetIndexBuffer(ib) => {
                        cur_ib = *ib;
                    }
                    D3d12ExecCommand::AliasingBarrier {
                        before_id,
                        after_id,
                    } => {
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_barrier += 1;
                            }
                            rp_broken_continuation = true;
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        let alias_targets = self.resolve_aliasing_targets(*before_id, *after_id);
                        for &target_id in &alias_targets {
                            // Contents of aliased targets are invalidated by the aliasing barrier, so
                            // discard any obsolete queued clear/discard targeting them instead of
                            // clearing memory that is immediately marked UNDEFINED.
                            pending_rtv_clears.retain(|k, _| k.0 != target_id);
                            pending_dsv_clears.retain(|k, _| k.0 != target_id);
                            pending_discards.retain(|k| k.0 != target_id);
                        }
                        self.flush_all_pending_clears(
                            vk_cmd,
                            queue_kind,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                        for &target_id in &alias_targets {
                            if let Some(after_img) = self.images.get_mut(&target_id) {
                                after_img.set_whole_layout(VK_IMAGE_LAYOUT_UNDEFINED);
                                after_img.pending_write_stage2 = 0;
                                after_img.pending_write_access2 = 0;
                            }
                            if let Some(after_buf) = self.buffers.get_mut(&target_id) {
                                after_buf.pending_write_stage2 = 0;
                                after_buf.pending_write_access2 = 0;
                                after_buf.pending_read_stage2 = 0;
                                after_buf.visible_read_stage2 = 0;
                                after_buf.visible_read_access2 = 0;
                            }
                        }
                        last_gfx_dset_key = None;
                        last_cmp_dset_key = None;
                    }
                    D3d12ExecCommand::BeginQuery {
                        query_heap_id,
                        query_type,
                        index,
                    } => {
                        let was_in = in_render_pass;
                        self.record_begin_query(
                            vk_cmd,
                            &mut in_render_pass,
                            pre_reset_unused,
                            &mut deferred_occlusion_begins,
                            &mut active_occlusion_queries,
                            *query_heap_id,
                            *query_type,
                            *index,
                        );
                        if was_in && !in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_query += 1;
                            }
                            if let Some(pr) = prof_rec.as_mut() {
                                pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                            }
                        }
                    }
                    D3d12ExecCommand::EndQuery {
                        query_heap_id,
                        query_type,
                        index,
                    } => {
                        let was_in = in_render_pass;
                        self.record_end_query(
                            vk_cmd,
                            &mut in_render_pass,
                            wrote_gpu_work,
                            pre_reset_unused,
                            &mut deferred_occlusion_begins,
                            &mut active_occlusion_queries,
                            *query_heap_id,
                            *query_type,
                            *index,
                            ts_valid_bits,
                        );
                        if was_in && !in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_query += 1;
                            }
                            if let Some(pr) = prof_rec.as_mut() {
                                pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                            }
                        }
                    }
                    D3d12ExecCommand::ResolveQueryData {
                        query_heap_id,
                        query_type,
                        start_index,
                        num_queries,
                        dst_res_id,
                        aligned_dst_offset,
                    } => {
                        if *query_type == D3D12_QUERY_TYPE_OCCLUSION
                            || *query_type == D3D12_QUERY_TYPE_BINARY_OCCLUSION
                        {
                            if in_render_pass {
                                if let Some(prof) = self.profiler.as_mut() {
                                    prof.counters.render_pass_breaks_by_query += 1;
                                }
                                self.end_render_pass_and_prof(
                                    vk_cmd,
                                    &mut in_render_pass,
                                    &mut active_occlusion_queries,
                                    prof_rec,
                                );
                            }
                            self.end_active_outside_pass_queries(
                                vk_cmd,
                                in_render_pass,
                                &mut active_occlusion_queries,
                            );
                            self.record_resolve_queries_to_buffer(
                                vk_cmd,
                                *query_heap_id,
                                (*start_index, *num_queries),
                                *dst_res_id,
                                *aligned_dst_offset,
                                &mut vk_barriers,
                            );
                            if *query_type == D3D12_QUERY_TYPE_BINARY_OCCLUSION {
                                self.record_normalize_binary_occlusion(
                                    vk_cmd,
                                    batch_pool,
                                    *query_heap_id,
                                    (*start_index, *num_queries),
                                    *dst_res_id,
                                    *aligned_dst_offset,
                                    &mut vk_barriers,
                                )?;
                                last_cmp_pipe = VK_NULL_HANDLE;
                                last_cmp_dset = (VK_NULL_HANDLE, VK_NULL_HANDLE);
                                last_cmp_dset_key = None;
                            }
                            wrote_gpu_work = true;
                        } else if *query_type == D3D12_QUERY_TYPE_PIPELINE_STATISTICS {
                            if in_render_pass {
                                if let Some(prof) = self.profiler.as_mut() {
                                    prof.counters.render_pass_breaks_by_query += 1;
                                }
                                self.end_render_pass_and_prof(
                                    vk_cmd,
                                    &mut in_render_pass,
                                    &mut active_occlusion_queries,
                                    prof_rec,
                                );
                            }
                            self.end_active_outside_pass_queries(
                                vk_cmd,
                                in_render_pass,
                                &mut active_occlusion_queries,
                            );
                            if self.query_heap_supports_direct_stats_copy(*query_heap_id) {
                                self.record_resolve_queries_to_buffer(
                                    vk_cmd,
                                    *query_heap_id,
                                    (*start_index, *num_queries),
                                    *dst_res_id,
                                    *aligned_dst_offset,
                                    &mut vk_barriers,
                                );
                                wrote_gpu_work = true;
                            } else {
                                pending_query_resolves.push(PendingQueryResolve {
                                    query_heap_id: *query_heap_id,
                                    query_type: *query_type,
                                    start_index: *start_index,
                                    num_queries: *num_queries,
                                    dst_res_id: *dst_res_id,
                                    aligned_dst_offset: *aligned_dst_offset,
                                    valid_bits: ts_valid_bits,
                                });
                            }
                        } else if *query_type == D3D12_QUERY_TYPE_TIMESTAMP {
                            // When all 64 timestamp bits are valid, `vkCmdCopyQueryPoolResults`
                            // writes exact 64-bit timestamps directly into host-visible READBACK
                            // buffers on the GPU so triple-buffered frames can pipeline
                            // asynchronously without per-frame CPU drains.
                            let device_local_only = ts_valid_bits < 64;
                            if self.can_resolve_queries_on_gpu(
                                *query_heap_id,
                                *start_index,
                                *num_queries,
                                *dst_res_id,
                                device_local_only,
                                ts_valid_bits,
                            ) {
                                if in_render_pass {
                                    if let Some(prof) = self.profiler.as_mut() {
                                        prof.counters.render_pass_breaks_by_query += 1;
                                    }
                                    self.end_render_pass_and_prof(
                                        vk_cmd,
                                        &mut in_render_pass,
                                        &mut active_occlusion_queries,
                                        prof_rec,
                                    );
                                }
                                self.record_resolve_queries_to_buffer(
                                    vk_cmd,
                                    *query_heap_id,
                                    (*start_index, *num_queries),
                                    *dst_res_id,
                                    *aligned_dst_offset,
                                    &mut vk_barriers,
                                );
                                wrote_gpu_work = true;
                            } else {
                                pending_query_resolves.push(PendingQueryResolve {
                                    query_heap_id: *query_heap_id,
                                    query_type: *query_type,
                                    start_index: *start_index,
                                    num_queries: *num_queries,
                                    dst_res_id: *dst_res_id,
                                    aligned_dst_offset: *aligned_dst_offset,
                                    valid_bits: ts_valid_bits,
                                });
                            }
                        }
                    }
                    D3d12ExecCommand::SetPredication {
                        buffer_res_id,
                        offset,
                        op,
                    } => {
                        cur_predication = if *buffer_res_id != 0 {
                            Some((*buffer_res_id, *offset, *op))
                        } else {
                            None
                        };
                    }
                    D3d12ExecCommand::ClearRtv {
                        resource_id,
                        mip_slice,
                        first_array_slice,
                        array_size,
                        color,
                        rects,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.clear_rtv += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_clear += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        let clear_dims = self.images.get(resource_id).map(|img| {
                            let base = (*mip_slice).min(img.mip_levels.saturating_sub(1));
                            let mw = (img.width >> base).max(1);
                            let mh = (img.height >> base).max(1);
                            let is_3d = img.image_type == VK_IMAGE_TYPE_3D;
                            let max_layers = if is_3d {
                                (img.depth >> base).max(1)
                            } else {
                                img.array_layers.max(1)
                            };
                            let bl = (*first_array_slice).min(max_layers.saturating_sub(1));
                            let avail = max_layers.saturating_sub(bl).max(1);
                            let lc = if *array_size == 0 || *array_size == u32::MAX {
                                avail
                            } else {
                                (*array_size).min(avail).max(1)
                            };
                            (
                                img.image,
                                img.vk_format,
                                base,
                                mw,
                                mh,
                                is_3d,
                                max_layers,
                                bl,
                                lc,
                            )
                        });
                        if let Some((
                            _img_handle,
                            vk_format,
                            base,
                            mw,
                            mh,
                            is_3d,
                            max_layers,
                            bl,
                            lc,
                        )) = clear_dims
                        {
                            pending_discards.retain(|&(rid, m, first_l, cnt)| {
                                rid != *resource_id
                                    || m != base
                                    || bl.saturating_add(lc) <= first_l
                                    || first_l.saturating_add(cnt) <= bl
                            });
                            if rects.is_empty() && !is_3d {
                                self.queue_pending_rtv_clear(
                                    vk_cmd,
                                    queue_kind,
                                    (*resource_id, base, bl, lc),
                                    *color,
                                    &mut pending_qfots,
                                    &mut pending_rtv_clears,
                                    &mut vk_barriers,
                                    &mut wrote_gpu_work,
                                );
                            } else if !rects.is_empty() && !is_3d {
                                let clear_rects = Self::build_vk_clear_rects(rects, mw, mh, lc);
                                if Self::clear_rects_cover_full_mip(&clear_rects, mw, mh) {
                                    self.queue_pending_rtv_clear(
                                        vk_cmd,
                                        queue_kind,
                                        (*resource_id, base, bl, lc),
                                        *color,
                                        &mut pending_qfots,
                                        &mut pending_rtv_clears,
                                        &mut vk_barriers,
                                        &mut wrote_gpu_work,
                                    );
                                } else if !clear_rects.is_empty() {
                                    self.flush_pending_clears_for_id(
                                        vk_cmd,
                                        queue_kind,
                                        *resource_id,
                                        &mut pending_qfots,
                                        &mut pending_rtv_clears,
                                        &mut pending_dsv_clears,
                                        &mut vk_barriers,
                                        &mut wrote_gpu_work,
                                    );
                                    let mut batch = TranslatedBarrierBatch::default();
                                    self.queue_image_transition_into_batch(
                                        &mut batch,
                                        &mut pending_qfots,
                                        *resource_id,
                                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                        Some(VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT),
                                        Some(
                                            VkAccessFlags2::COLOR_ATTACHMENT_READ_BIT
                                                | VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT,
                                        ),
                                        queue_kind,
                                    );
                                    self.flush_barrier_batch(
                                        vk_cmd,
                                        queue_kind,
                                        &mut batch,
                                        &mut vk_barriers,
                                    );
                                    let view = self.get_or_create_layered_view_for_id(
                                        *resource_id,
                                        base,
                                        1,
                                        bl,
                                        lc,
                                        lc > 1,
                                        false,
                                    )?;
                                    let att_info = VkRenderingAttachmentInfo {
                                        s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                                        p_next: ptr::null(),
                                        image_view: view,
                                        image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                        resolve_mode: 0,
                                        resolve_image_view: 0,
                                        resolve_image_layout: 0,
                                        load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                                        store_op: VK_ATTACHMENT_STORE_OP_STORE,
                                        clear_value: VkClearValue {
                                            color: clear_color_value_for_vk_format(
                                                vk_format, *color,
                                            ),
                                        },
                                    };
                                    let ri = VkRenderingInfo {
                                        s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                                        p_next: ptr::null(),
                                        flags: 0,
                                        render_area: VkRect2D {
                                            offset: [0, 0],
                                            extent: [mw, mh],
                                        },
                                        layer_count: lc,
                                        view_mask: 0,
                                        color_attachment_count: 1,
                                        p_color_attachments: &att_info,
                                        p_depth_attachment: ptr::null(),
                                        p_stencil_attachment: ptr::null(),
                                    };
                                    let clear_att = VkClearAttachment {
                                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                                        color_attachment: 0,
                                        clear_value: VkClearValue {
                                            color: clear_color_value_for_vk_format(
                                                vk_format, *color,
                                            ),
                                        },
                                    };
                                    unsafe {
                                        let d = self.vk_dev.device_fns();
                                        (d.cmd_begin_rendering)(vk_cmd, &ri);
                                        (self.fns.cmd_clear_attachments)(
                                            vk_cmd,
                                            1,
                                            &clear_att,
                                            clear_rects.len() as u32,
                                            clear_rects.as_ptr(),
                                        );
                                        (d.cmd_end_rendering)(vk_cmd);
                                    }
                                    if let Some(img) = self.images.get_mut(resource_id) {
                                        img.pending_write_stage2 =
                                            VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT.0;
                                        img.pending_write_access2 =
                                            VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT.0;
                                    }
                                    wrote_gpu_work = true;
                                }
                            } else {
                                self.flush_pending_clears_for_id(
                                    vk_cmd,
                                    queue_kind,
                                    *resource_id,
                                    &mut pending_qfots,
                                    &mut pending_rtv_clears,
                                    &mut pending_dsv_clears,
                                    &mut vk_barriers,
                                    &mut wrote_gpu_work,
                                );
                                if rects.is_empty() {
                                    if bl > 0 || lc < max_layers {
                                        // Vulkan forbids per-slice vkCmdClearColorImage on 3D images
                                        // (it always clears all Z slices); use dynamic rendering clear
                                        // on a 2D/2D-array slice view to preserve sibling Z slices.
                                        let mut batch = TranslatedBarrierBatch::default();
                                        self.queue_image_transition_into_batch(
                                            &mut batch,
                                            &mut pending_qfots,
                                            *resource_id,
                                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                            Some(
                                                VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT,
                                            ),
                                            Some(
                                                VkAccessFlags2::COLOR_ATTACHMENT_READ_BIT
                                                    | VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT,
                                            ),
                                            queue_kind,
                                        );
                                        self.flush_barrier_batch(
                                            vk_cmd,
                                            queue_kind,
                                            &mut batch,
                                            &mut vk_barriers,
                                        );
                                        let view = self.get_or_create_layered_view_for_id(
                                            *resource_id,
                                            base,
                                            1,
                                            bl,
                                            lc,
                                            lc > 1,
                                            false,
                                        )?;
                                        let att_info = VkRenderingAttachmentInfo {
                                            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                                            p_next: ptr::null(),
                                            image_view: view,
                                            image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                            resolve_mode: 0,
                                            resolve_image_view: 0,
                                            resolve_image_layout: 0,
                                            load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                                            store_op: VK_ATTACHMENT_STORE_OP_STORE,
                                            clear_value: VkClearValue {
                                                color: clear_color_value_for_vk_format(
                                                    vk_format, *color,
                                                ),
                                            },
                                        };
                                        let ri = VkRenderingInfo {
                                            s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                                            p_next: ptr::null(),
                                            flags: 0,
                                            render_area: VkRect2D {
                                                offset: [0, 0],
                                                extent: [mw, mh],
                                            },
                                            layer_count: lc,
                                            view_mask: 0,
                                            color_attachment_count: 1,
                                            p_color_attachments: &att_info,
                                            p_depth_attachment: ptr::null(),
                                            p_stencil_attachment: ptr::null(),
                                        };
                                        unsafe {
                                            let d = self.vk_dev.device_fns();
                                            (d.cmd_begin_rendering)(vk_cmd, &ri);
                                            (d.cmd_end_rendering)(vk_cmd);
                                        }
                                        if let Some(img) = self.images.get_mut(resource_id) {
                                            img.pending_write_stage2 =
                                                VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT
                                                    .0;
                                            img.pending_write_access2 =
                                                VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT.0;
                                        }
                                        wrote_gpu_work = true;
                                    } else {
                                        self.emit_raw_clear_rtv(
                                            vk_cmd,
                                            queue_kind,
                                            &mut pending_qfots,
                                            &mut vk_barriers,
                                            *resource_id,
                                            base,
                                            0,
                                            1,
                                            *color,
                                            &mut wrote_gpu_work,
                                        );
                                    }
                                } else {
                                    let clear_rects = Self::build_vk_clear_rects(rects, mw, mh, lc);
                                    if !clear_rects.is_empty() {
                                        let mut batch = TranslatedBarrierBatch::default();
                                        self.queue_image_transition_into_batch(
                                            &mut batch,
                                            &mut pending_qfots,
                                            *resource_id,
                                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                            Some(
                                                VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT,
                                            ),
                                            Some(
                                                VkAccessFlags2::COLOR_ATTACHMENT_READ_BIT
                                                    | VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT,
                                            ),
                                            queue_kind,
                                        );
                                        self.flush_barrier_batch(
                                            vk_cmd,
                                            queue_kind,
                                            &mut batch,
                                            &mut vk_barriers,
                                        );
                                        let view = self.get_or_create_layered_view_for_id(
                                            *resource_id,
                                            base,
                                            1,
                                            bl,
                                            lc,
                                            lc > 1,
                                            false,
                                        )?;
                                        let att_info = VkRenderingAttachmentInfo {
                                            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                                            p_next: ptr::null(),
                                            image_view: view,
                                            image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                            resolve_mode: 0,
                                            resolve_image_view: 0,
                                            resolve_image_layout: 0,
                                            load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                                            store_op: VK_ATTACHMENT_STORE_OP_STORE,
                                            clear_value: VkClearValue {
                                                color: clear_color_value_for_vk_format(
                                                    vk_format, *color,
                                                ),
                                            },
                                        };
                                        let ri = VkRenderingInfo {
                                            s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                                            p_next: ptr::null(),
                                            flags: 0,
                                            render_area: VkRect2D {
                                                offset: [0, 0],
                                                extent: [mw, mh],
                                            },
                                            layer_count: lc,
                                            view_mask: 0,
                                            color_attachment_count: 1,
                                            p_color_attachments: &att_info,
                                            p_depth_attachment: ptr::null(),
                                            p_stencil_attachment: ptr::null(),
                                        };
                                        let clear_att = VkClearAttachment {
                                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                                            color_attachment: 0,
                                            clear_value: VkClearValue {
                                                color: clear_color_value_for_vk_format(
                                                    vk_format, *color,
                                                ),
                                            },
                                        };
                                        unsafe {
                                            let d = self.vk_dev.device_fns();
                                            (d.cmd_begin_rendering)(vk_cmd, &ri);
                                            (self.fns.cmd_clear_attachments)(
                                                vk_cmd,
                                                1,
                                                &clear_att,
                                                clear_rects.len() as u32,
                                                clear_rects.as_ptr(),
                                            );
                                            (d.cmd_end_rendering)(vk_cmd);
                                        }
                                        if let Some(img) = self.images.get_mut(resource_id) {
                                            img.pending_write_stage2 =
                                                VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT
                                                    .0;
                                            img.pending_write_access2 =
                                                VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT.0;
                                        }
                                        wrote_gpu_work = true;
                                    }
                                }
                            }
                        }
                    }
                    D3d12ExecCommand::ClearDsv {
                        resource_id,
                        mip_slice,
                        first_array_slice,
                        array_size,
                        clear_flags,
                        depth,
                        stencil,
                        rects,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.clear_dsv += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_clear += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        let dsv_dims = self.images.get(resource_id).map(|img| {
                            let base = (*mip_slice).min(img.mip_levels.saturating_sub(1));
                            let mw = (img.width >> base).max(1);
                            let mh = (img.height >> base).max(1);
                            let is_3d = img.image_type == VK_IMAGE_TYPE_3D;
                            let (bl, lc) = if is_3d {
                                (0u32, 1u32)
                            } else {
                                let max_layers = img.array_layers.max(1);
                                let bl = (*first_array_slice).min(max_layers.saturating_sub(1));
                                let avail = max_layers.saturating_sub(bl).max(1);
                                let lc = if *array_size == 0 || *array_size == u32::MAX {
                                    avail
                                } else {
                                    (*array_size).min(avail).max(1)
                                };
                                (bl, lc)
                            };
                            (img.vk_format, base, mw, mh, is_3d, bl, lc)
                        });
                        if let Some((vk_format, base, mw, mh, is_3d, bl, lc)) = dsv_dims {
                            pending_discards.retain(|&(rid, m, first_l, cnt)| {
                                rid != *resource_id
                                    || m != base
                                    || bl.saturating_add(lc) <= first_l
                                    || first_l.saturating_add(cnt) <= bl
                            });
                            if rects.is_empty() && !is_3d {
                                self.queue_pending_dsv_clear(
                                    vk_cmd,
                                    queue_kind,
                                    (*resource_id, base, bl, lc),
                                    *clear_flags,
                                    *depth,
                                    *stencil,
                                    &mut pending_qfots,
                                    &mut pending_dsv_clears,
                                    &mut vk_barriers,
                                    &mut wrote_gpu_work,
                                );
                            } else if !rects.is_empty() && !is_3d {
                                let clear_rects = Self::build_vk_clear_rects(rects, mw, mh, lc);
                                if Self::clear_rects_cover_full_mip(&clear_rects, mw, mh) {
                                    self.queue_pending_dsv_clear(
                                        vk_cmd,
                                        queue_kind,
                                        (*resource_id, base, bl, lc),
                                        *clear_flags,
                                        *depth,
                                        *stencil,
                                        &mut pending_qfots,
                                        &mut pending_dsv_clears,
                                        &mut vk_barriers,
                                        &mut wrote_gpu_work,
                                    );
                                } else {
                                    self.flush_pending_clears_for_id(
                                        vk_cmd,
                                        queue_kind,
                                        *resource_id,
                                        &mut pending_qfots,
                                        &mut pending_rtv_clears,
                                        &mut pending_dsv_clears,
                                        &mut vk_barriers,
                                        &mut wrote_gpu_work,
                                    );
                                    self.emit_rect_clear_dsv(
                                        vk_cmd,
                                        queue_kind,
                                        *resource_id,
                                        vk_format,
                                        base,
                                        mw,
                                        mh,
                                        bl,
                                        lc,
                                        *clear_flags,
                                        *depth,
                                        *stencil,
                                        &clear_rects,
                                        &mut pending_qfots,
                                        &mut vk_barriers,
                                        &mut wrote_gpu_work,
                                    )?;
                                }
                            } else {
                                self.flush_pending_clears_for_id(
                                    vk_cmd,
                                    queue_kind,
                                    *resource_id,
                                    &mut pending_qfots,
                                    &mut pending_rtv_clears,
                                    &mut pending_dsv_clears,
                                    &mut vk_barriers,
                                    &mut wrote_gpu_work,
                                );
                                if rects.is_empty() {
                                    self.emit_raw_clear_dsv(
                                        vk_cmd,
                                        queue_kind,
                                        &mut pending_qfots,
                                        &mut vk_barriers,
                                        *resource_id,
                                        base,
                                        bl,
                                        lc,
                                        *clear_flags,
                                        *depth,
                                        *stencil,
                                        &mut wrote_gpu_work,
                                    );
                                } else {
                                    let clear_rects = Self::build_vk_clear_rects(rects, mw, mh, lc);
                                    self.emit_rect_clear_dsv(
                                        vk_cmd,
                                        queue_kind,
                                        *resource_id,
                                        vk_format,
                                        base,
                                        mw,
                                        mh,
                                        bl,
                                        lc,
                                        *clear_flags,
                                        *depth,
                                        *stencil,
                                        &clear_rects,
                                        &mut pending_qfots,
                                        &mut vk_barriers,
                                        &mut wrote_gpu_work,
                                    )?;
                                }
                            }
                        }
                    }
                    D3d12ExecCommand::CopyBufferRegion {
                        dst_id,
                        dst_offset,
                        src_id,
                        src_offset,
                        num_bytes,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.copies += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_copy += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(self.fns.cmd_write_timestamp, vk_cmd, ProfSpanKind::Copy);
                        }
                        let use_predicated_copy = queue_kind != D3d12ExecQueueKind::Copy
                            && self.vk_dev.supports_conditional_rendering()
                            && cur_predication.is_some_and(|(pred_id, pred_off, pred_op)| {
                                self.buffers.get(&pred_id).is_some_and(|b| {
                                    resolve_conditional_rendering_params(
                                        pred_off,
                                        b.size_bytes,
                                        pred_op,
                                    )
                                    .is_some()
                                })
                            });
                        let mut batch = TranslatedBarrierBatch::default();
                        if use_predicated_copy {
                            if let Some((pred_id, _, _)) = cur_predication {
                                self.queue_buffer_hazard_into_batch(
                                    &mut batch,
                                    pred_id,
                                    VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT,
                                    VkAccessFlags2::CONDITIONAL_RENDERING_READ_BIT_EXT,
                                );
                            }
                            self.queue_buffer_hazard_into_batch(
                                &mut batch,
                                *src_id,
                                VkPipelineStageFlags2::COMPUTE_SHADER_BIT
                                    | VkPipelineStageFlags2::TRANSFER_BIT,
                                VkAccessFlags2::SHADER_READ_BIT | VkAccessFlags2::TRANSFER_READ_BIT,
                            );
                            self.queue_buffer_hazard_into_batch(
                                &mut batch,
                                *dst_id,
                                VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
                                VkAccessFlags2::SHADER_READ_BIT | VkAccessFlags2::SHADER_WRITE_BIT,
                            );
                        } else {
                            self.queue_buffer_hazard_into_batch(
                                &mut batch,
                                *src_id,
                                VkPipelineStageFlags2::TRANSFER_BIT,
                                VkAccessFlags2::TRANSFER_READ_BIT,
                            );
                            self.queue_buffer_hazard_into_batch(
                                &mut batch,
                                *dst_id,
                                VkPipelineStageFlags2::TRANSFER_BIT,
                                VkAccessFlags2::TRANSFER_WRITE_BIT,
                            );
                        }
                        self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, &mut vk_barriers);
                        let copy_info = if let (Some(dst), Some(src)) =
                            (self.buffers.get(dst_id), self.buffers.get(src_id))
                        {
                            let avail_src = src.size_bytes.saturating_sub(*src_offset);
                            let avail_dst = dst.size_bytes.saturating_sub(*dst_offset);
                            let copy_sz = (*num_bytes).min(avail_src).min(avail_dst);
                            let plan = classify_buffer_copy(
                                src.buffer == dst.buffer,
                                *src_offset,
                                *dst_offset,
                                copy_sz,
                            );
                            Some((
                                src.buffer,
                                src.size_bytes,
                                dst.buffer,
                                dst.size_bytes,
                                copy_sz,
                                plan,
                            ))
                        } else {
                            None
                        };
                        if let Some((src_vk, src_size, dst_vk, dst_size, copy_sz, plan)) = copy_info
                        {
                            match plan {
                                BufferCopyPlan::NoOp => {}
                                BufferCopyPlan::Direct => {
                                    if use_predicated_copy {
                                        // Vulkan excludes vkCmdCopyBuffer from VK_EXT_conditional_rendering;
                                        // dispatch a predicated compute copy so CopyBufferRegion honors
                                        // D3D12 SetPredication faithfully.
                                        self.record_predicated_copy_buffer(
                                            vk_cmd,
                                            batch_pool,
                                            cur_predication,
                                            src_vk,
                                            src_size,
                                            *src_offset,
                                            dst_vk,
                                            dst_size,
                                            *dst_offset,
                                            copy_sz,
                                        )?;
                                        last_cmp_pipe = VK_NULL_HANDLE;
                                        last_cmp_dset = (VK_NULL_HANDLE, VK_NULL_HANDLE);
                                        last_cmp_dset_key = None;
                                        if let Some(d) = self.buffers.get_mut(dst_id) {
                                            d.pending_write_stage2 =
                                                VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0;
                                            d.pending_write_access2 =
                                                VkAccessFlags2::SHADER_WRITE_BIT.0;
                                            d.pending_read_stage2 = 0;
                                            d.visible_read_stage2 = 0;
                                            d.visible_read_access2 = 0;
                                        }
                                        if *src_id != *dst_id {
                                            self.mark_buffer_read_stage2(
                                                *src_id,
                                                VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0,
                                            );
                                        }
                                        if let Some((pred_id, _, _)) = cur_predication {
                                            if pred_id != *dst_id {
                                                self.mark_buffer_read_stage2(
                                                pred_id,
                                                VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT.0,
                                            );
                                            }
                                        }
                                    } else {
                                        let region = [*src_offset, *dst_offset, copy_sz];
                                        unsafe {
                                            (self.vk_dev.device_fns().cmd_copy_buffer)(
                                                vk_cmd, src_vk, dst_vk, 1, &region,
                                            );
                                        }
                                        if let Some(d) = self.buffers.get_mut(dst_id) {
                                            d.pending_write_stage2 =
                                                VkPipelineStageFlags2::TRANSFER_BIT.0;
                                            d.pending_write_access2 =
                                                VkAccessFlags2::TRANSFER_WRITE_BIT.0;
                                            d.pending_read_stage2 = 0;
                                            d.visible_read_stage2 = 0;
                                            d.visible_read_access2 = 0;
                                        }
                                        if *src_id != *dst_id {
                                            self.mark_buffer_read_stage2(
                                                *src_id,
                                                VkPipelineStageFlags2::TRANSFER_BIT.0,
                                            );
                                        }
                                    }
                                    wrote_gpu_work = true;
                                }
                                BufferCopyPlan::OverlapBounce => {
                                    // VUID-vkCmdCopyBuffer-pRegions-00117 forbids overlapping regions
                                    // within the same VkBuffer; bounce through a transient buffer for
                                    // exact memmove semantics.
                                    let bounce = self.alloc_transient_bounce_buffer(copy_sz)?;
                                    let r_to_bounce = [*src_offset, 0, copy_sz];
                                    unsafe {
                                        (self.vk_dev.device_fns().cmd_copy_buffer)(
                                            vk_cmd,
                                            src_vk,
                                            bounce,
                                            1,
                                            &r_to_bounce,
                                        );
                                    }
                                    self.emit_global_rw_barrier_for_queue(
                                        vk_cmd,
                                        queue_kind,
                                        &mut vk_barriers,
                                    );
                                    if use_predicated_copy {
                                        self.record_predicated_copy_buffer(
                                            vk_cmd,
                                            batch_pool,
                                            cur_predication,
                                            bounce,
                                            copy_sz.max(256),
                                            0,
                                            dst_vk,
                                            dst_size,
                                            *dst_offset,
                                            copy_sz,
                                        )?;
                                        last_cmp_pipe = VK_NULL_HANDLE;
                                        last_cmp_dset = (VK_NULL_HANDLE, VK_NULL_HANDLE);
                                        last_cmp_dset_key = None;
                                        if let Some(d) = self.buffers.get_mut(dst_id) {
                                            d.pending_write_stage2 =
                                                VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0;
                                            d.pending_write_access2 =
                                                VkAccessFlags2::SHADER_WRITE_BIT.0;
                                            d.pending_read_stage2 = 0;
                                            d.visible_read_stage2 = 0;
                                            d.visible_read_access2 = 0;
                                        }
                                        if let Some((pred_id, _, _)) = cur_predication {
                                            if pred_id != *dst_id {
                                                self.mark_buffer_read_stage2(
                                                pred_id,
                                                VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT.0,
                                            );
                                            }
                                        }
                                    } else {
                                        let r_from_bounce = [0, *dst_offset, copy_sz];
                                        unsafe {
                                            (self.vk_dev.device_fns().cmd_copy_buffer)(
                                                vk_cmd,
                                                bounce,
                                                dst_vk,
                                                1,
                                                &r_from_bounce,
                                            );
                                        }
                                        if let Some(d) = self.buffers.get_mut(dst_id) {
                                            d.pending_write_stage2 =
                                                VkPipelineStageFlags2::TRANSFER_BIT.0;
                                            d.pending_write_access2 =
                                                VkAccessFlags2::TRANSFER_WRITE_BIT.0;
                                            d.pending_read_stage2 = 0;
                                            d.visible_read_stage2 = 0;
                                            d.visible_read_access2 = 0;
                                        }
                                    }
                                    wrote_gpu_work = true;
                                }
                            }
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                    }
                    D3d12ExecCommand::CopyBufferToTexture {
                        dst_tex_id,
                        dst_mip,
                        dst_array_slice,
                        dst_x,
                        dst_y,
                        dst_z,
                        src_buf_id,
                        src_offset,
                        row_pitch,
                        width,
                        height,
                        depth,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.copies += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_copy += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(self.fns.cmd_write_timestamp, vk_cmd, ProfSpanKind::Copy);
                        }
                        self.flush_pending_clears_for_id(
                            vk_cmd,
                            queue_kind,
                            *dst_tex_id,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        let src_buf = self
                            .buffers
                            .get(src_buf_id)
                            .map(|b| (b.buffer, b.size_bytes));
                        let dst_meta = self.images.get(dst_tex_id).map(|i| {
                            (
                                i.image,
                                i.dxgi_format,
                                i.vk_format,
                                i.width,
                                i.height,
                                i.depth,
                                i.array_layers,
                                i.mip_levels,
                                i.is_depth,
                                i.image_type,
                            )
                        });
                        if let (
                            Some((sb, s_sz)),
                            Some((
                                di,
                                dxgi,
                                vk_fmt,
                                iw,
                                ih,
                                idepth,
                                ilayers,
                                imips,
                                is_d,
                                img_type,
                            )),
                        ) = (src_buf, dst_meta)
                        {
                            let mut batch = TranslatedBarrierBatch::default();
                            self.queue_buffer_hazard_into_batch(
                                &mut batch,
                                *src_buf_id,
                                VkPipelineStageFlags2::TRANSFER_BIT,
                                VkAccessFlags2::TRANSFER_READ_BIT,
                            );
                            self.queue_image_transition_into_batch(
                                &mut batch,
                                &mut pending_qfots,
                                *dst_tex_id,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                Some(VkPipelineStageFlags2::TRANSFER_BIT),
                                Some(VkAccessFlags2::TRANSFER_WRITE_BIT),
                                queue_kind,
                            );
                            self.flush_barrier_batch(
                                vk_cmd,
                                queue_kind,
                                &mut batch,
                                &mut vk_barriers,
                            );
                            let mip = (*dst_mip).min(imips.saturating_sub(1));
                            let mw = (iw >> mip).max(1);
                            let mh = (ih >> mip).max(1);
                            let is_3d = img_type == VK_IMAGE_TYPE_3D;
                            let md = if is_3d { (idepth >> mip).max(1) } else { 1 };
                            let cw = (*width).max(1).min(mw.saturating_sub(*dst_x));
                            let ch = (*height).max(1).min(mh.saturating_sub(*dst_y));
                            let dz = if is_3d { *dst_z } else { 0 };
                            let cd = if is_3d {
                                (*depth).max(1).min(md.saturating_sub(dz))
                            } else {
                                1
                            };
                            let base_layer = if is_3d {
                                0
                            } else {
                                (*dst_array_slice).min(ilayers.saturating_sub(1))
                            };
                            let (row_len_texels, buf_img_h, min_copy_bytes) =
                                if let Some(block_bytes) = super::ffi::bc_block_bytes(dxgi) {
                                    let blocks_x = cw.div_ceil(4);
                                    let blocks_y = ch.div_ceil(4);
                                    let min_row_bytes =
                                        u64::from(blocks_x).saturating_mul(u64::from(block_bytes));
                                    let row_blocks = if block_bytes > 0
                                        && u64::from(*row_pitch) >= min_row_bytes
                                        && (*row_pitch % block_bytes) == 0
                                    {
                                        *row_pitch / block_bytes
                                    } else {
                                        blocks_x
                                    };
                                    let row_stride_bytes =
                                        u64::from(row_blocks) * u64::from(block_bytes);
                                    let slice_bytes =
                                        u64::from(blocks_y).saturating_mul(row_stride_bytes);
                                    let single_min_b = if blocks_y == 0 {
                                        0
                                    } else {
                                        u64::from(blocks_y - 1)
                                            .saturating_mul(row_stride_bytes)
                                            .saturating_add(
                                                u64::from(blocks_x) * u64::from(block_bytes),
                                            )
                                    };
                                    let min_b = u64::from(cd.saturating_sub(1))
                                        .saturating_mul(slice_bytes)
                                        .saturating_add(single_min_b);
                                    (
                                        row_blocks.saturating_mul(4),
                                        blocks_y.saturating_mul(4),
                                        min_b,
                                    )
                                } else {
                                    let bpp =
                                        super::ffi::copy_aspect_texel_bytes(dxgi, is_d, vk_fmt)
                                            .max(1);
                                    let min_row_bytes =
                                        u64::from(cw).saturating_mul(u64::from(bpp));
                                    let row_len = if u64::from(*row_pitch) >= min_row_bytes
                                        && (*row_pitch % bpp) == 0
                                    {
                                        *row_pitch / bpp
                                    } else {
                                        cw
                                    };
                                    let row_stride_bytes = u64::from(row_len) * u64::from(bpp);
                                    let slice_bytes =
                                        u64::from(ch).saturating_mul(row_stride_bytes);
                                    let single_min_b = if ch == 0 {
                                        0
                                    } else {
                                        u64::from(ch - 1)
                                            .saturating_mul(row_stride_bytes)
                                            .saturating_add(u64::from(cw) * u64::from(bpp))
                                    };
                                    let min_b = u64::from(cd.saturating_sub(1))
                                        .saturating_mul(slice_bytes)
                                        .saturating_add(single_min_b);
                                    (row_len, ch, min_b)
                                };
                            if cw > 0
                                && ch > 0
                                && cd > 0
                                && *src_offset < s_sz
                                && src_offset.saturating_add(min_copy_bytes) <= s_sz
                            {
                                let bic = crate::vulkan::VkBufferImageCopy {
                                    buffer_offset: *src_offset,
                                    buffer_row_length: row_len_texels,
                                    buffer_image_height: buf_img_h,
                                    image_subresource: VkImageSubresourceLayers {
                                        aspect_mask: if is_d {
                                            VK_IMAGE_ASPECT_DEPTH_BIT
                                        } else {
                                            VK_IMAGE_ASPECT_COLOR_BIT
                                        },
                                        mip_level: mip,
                                        base_array_layer: base_layer,
                                        layer_count: 1,
                                    },
                                    image_offset: [*dst_x as i32, *dst_y as i32, dz as i32],
                                    image_extent: [cw, ch, cd],
                                };
                                unsafe {
                                    (self.vk_dev.device_fns().cmd_copy_buffer_to_image)(
                                        vk_cmd,
                                        sb,
                                        di,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        1,
                                        &bic,
                                    );
                                }
                                if let Some(img) = self.images.get_mut(dst_tex_id) {
                                    img.pending_write_stage2 =
                                        VkPipelineStageFlags2::TRANSFER_BIT.0;
                                    img.pending_write_access2 =
                                        VkAccessFlags2::TRANSFER_WRITE_BIT.0;
                                }
                                self.mark_buffer_read_stage2(
                                    *src_buf_id,
                                    VkPipelineStageFlags2::TRANSFER_BIT.0,
                                );
                                wrote_gpu_work = true;
                            }
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                    }
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id,
                        dst_offset,
                        row_pitch,
                        width,
                        height,
                        src_tex_id,
                        src_mip,
                        src_array_slice,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.copies += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_copy += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(self.fns.cmd_write_timestamp, vk_cmd, ProfSpanKind::Copy);
                        }
                        self.flush_pending_clears_for_id(
                            vk_cmd,
                            queue_kind,
                            *src_tex_id,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        let dst_buf = self
                            .buffers
                            .get(dst_buf_id)
                            .map(|b| (b.buffer, b.size_bytes));
                        let src_meta = self.images.get(src_tex_id).map(|i| {
                            (
                                i.image,
                                i.dxgi_format,
                                i.vk_format,
                                i.width,
                                i.height,
                                i.depth,
                                i.array_layers,
                                i.mip_levels,
                                i.is_depth,
                                i.image_type,
                            )
                        });
                        if let (
                            Some((db, d_sz)),
                            Some((
                                si,
                                dxgi,
                                vk_fmt,
                                iw,
                                ih,
                                idepth,
                                ilayers,
                                imips,
                                is_d,
                                img_type,
                            )),
                        ) = (dst_buf, src_meta)
                        {
                            let mut batch = TranslatedBarrierBatch::default();
                            self.queue_image_transition_into_batch(
                                &mut batch,
                                &mut pending_qfots,
                                *src_tex_id,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                Some(VkPipelineStageFlags2::TRANSFER_BIT),
                                Some(VkAccessFlags2::TRANSFER_READ_BIT),
                                queue_kind,
                            );
                            self.queue_buffer_hazard_into_batch(
                                &mut batch,
                                *dst_buf_id,
                                VkPipelineStageFlags2::TRANSFER_BIT,
                                VkAccessFlags2::TRANSFER_WRITE_BIT,
                            );
                            self.flush_barrier_batch(
                                vk_cmd,
                                queue_kind,
                                &mut batch,
                                &mut vk_barriers,
                            );
                            let mip = (*src_mip).min(imips.saturating_sub(1));
                            let mw = iw.checked_shr(mip).unwrap_or(0).max(1);
                            let mh = ih.checked_shr(mip).unwrap_or(0).max(1);
                            let cw = (*width).max(1).min(mw);
                            let ch = (*height).max(1).min(mh);
                            let is_3d = img_type == VK_IMAGE_TYPE_3D;
                            let (base_layer, src_z) = if is_3d {
                                let md = idepth.checked_shr(mip).unwrap_or(0).max(1);
                                (0, (*src_array_slice).min(md.saturating_sub(1)) as i32)
                            } else {
                                ((*src_array_slice).min(ilayers.saturating_sub(1)), 0)
                            };
                            let (row_len_texels, buf_img_h, min_copy_bytes) =
                                if let Some(block_bytes) = super::ffi::bc_block_bytes(dxgi) {
                                    let blocks_x = cw.div_ceil(4);
                                    let blocks_y = ch.div_ceil(4);
                                    let min_row_bytes =
                                        u64::from(blocks_x).saturating_mul(u64::from(block_bytes));
                                    let row_blocks = if block_bytes > 0
                                        && u64::from(*row_pitch) >= min_row_bytes
                                        && (*row_pitch % block_bytes) == 0
                                    {
                                        *row_pitch / block_bytes
                                    } else {
                                        blocks_x
                                    };
                                    let row_stride_bytes =
                                        u64::from(row_blocks) * u64::from(block_bytes);
                                    let min_b = if blocks_y == 0 {
                                        0
                                    } else {
                                        u64::from(blocks_y - 1)
                                            .saturating_mul(row_stride_bytes)
                                            .saturating_add(
                                                u64::from(blocks_x) * u64::from(block_bytes),
                                            )
                                    };
                                    (
                                        row_blocks.saturating_mul(4),
                                        blocks_y.saturating_mul(4),
                                        min_b,
                                    )
                                } else {
                                    let bpp =
                                        super::ffi::copy_aspect_texel_bytes(dxgi, is_d, vk_fmt)
                                            .max(1);
                                    let min_row_bytes =
                                        u64::from(cw).saturating_mul(u64::from(bpp));
                                    let row_len = if u64::from(*row_pitch) >= min_row_bytes
                                        && (*row_pitch % bpp) == 0
                                    {
                                        *row_pitch / bpp
                                    } else {
                                        cw
                                    };
                                    let row_stride_bytes = u64::from(row_len) * u64::from(bpp);
                                    let min_b = if ch == 0 {
                                        0
                                    } else {
                                        u64::from(ch - 1)
                                            .saturating_mul(row_stride_bytes)
                                            .saturating_add(u64::from(cw) * u64::from(bpp))
                                    };
                                    (row_len, ch, min_b)
                                };
                            if cw > 0
                                && ch > 0
                                && *dst_offset < d_sz
                                && dst_offset.saturating_add(min_copy_bytes) <= d_sz
                            {
                                let bic = crate::vulkan::VkBufferImageCopy {
                                    buffer_offset: *dst_offset,
                                    buffer_row_length: row_len_texels,
                                    buffer_image_height: buf_img_h,
                                    image_subresource: VkImageSubresourceLayers {
                                        aspect_mask: if is_d {
                                            VK_IMAGE_ASPECT_DEPTH_BIT
                                        } else {
                                            VK_IMAGE_ASPECT_COLOR_BIT
                                        },
                                        mip_level: mip,
                                        base_array_layer: base_layer,
                                        layer_count: 1,
                                    },
                                    image_offset: [0, 0, src_z],
                                    image_extent: [cw, ch, 1],
                                };
                                unsafe {
                                    (self.vk_dev.device_fns().cmd_copy_image_to_buffer)(
                                        vk_cmd,
                                        si,
                                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        db,
                                        1,
                                        &bic,
                                    );
                                }
                                if let Some(d) = self.buffers.get_mut(dst_buf_id) {
                                    d.pending_write_stage2 = VkPipelineStageFlags2::TRANSFER_BIT.0;
                                    d.pending_write_access2 = VkAccessFlags2::TRANSFER_WRITE_BIT.0;
                                    d.pending_read_stage2 = 0;
                                    d.visible_read_stage2 = 0;
                                    d.visible_read_access2 = 0;
                                }
                                wrote_gpu_work = true;
                            }
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                    }
                    D3d12ExecCommand::CopyTextureToTexture {
                        dst_id,
                        src_id,
                        dst_mip,
                        dst_array_slice,
                        src_mip,
                        src_array_slice,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.copies += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_copy += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(self.fns.cmd_write_timestamp, vk_cmd, ProfSpanKind::Copy);
                        }
                        self.flush_pending_clears_for_id(
                            vk_cmd,
                            queue_kind,
                            *src_id,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        self.flush_pending_clears_for_id(
                            vk_cmd,
                            queue_kind,
                            *dst_id,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        self.record_copy_image_region(
                            vk_cmd,
                            queue_kind,
                            &mut pending_qfots,
                            &mut vk_barriers,
                            *dst_id,
                            *dst_mip,
                            *dst_array_slice,
                            [0, 0, 0],
                            *src_id,
                            *src_mip,
                            *src_array_slice,
                            [0, 0, 0],
                            None,
                            &mut wrote_gpu_work,
                        );
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                    }
                    D3d12ExecCommand::CopyTextureToTextureRegion {
                        dst_id,
                        dst_mip,
                        dst_array_slice,
                        dst_offset,
                        src_id,
                        src_mip,
                        src_array_slice,
                        src_offset,
                        extent,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.copies += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_copy += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(self.fns.cmd_write_timestamp, vk_cmd, ProfSpanKind::Copy);
                        }
                        self.flush_pending_clears_for_id(
                            vk_cmd,
                            queue_kind,
                            *src_id,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        self.flush_pending_clears_for_id(
                            vk_cmd,
                            queue_kind,
                            *dst_id,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        self.record_copy_image_region(
                            vk_cmd,
                            queue_kind,
                            &mut pending_qfots,
                            &mut vk_barriers,
                            *dst_id,
                            *dst_mip,
                            *dst_array_slice,
                            *dst_offset,
                            *src_id,
                            *src_mip,
                            *src_array_slice,
                            *src_offset,
                            Some(*extent),
                            &mut wrote_gpu_work,
                        );
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                    }
                    D3d12ExecCommand::FillBuffer {
                        dst_id,
                        dst_offset,
                        num_bytes,
                        pattern,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.copies += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_copy += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(self.fns.cmd_write_timestamp, vk_cmd, ProfSpanKind::Copy);
                        }
                        self.record_fill_buffer(
                            vk_cmd,
                            queue_kind,
                            &mut vk_barriers,
                            *dst_id,
                            *dst_offset,
                            *num_bytes,
                            pattern,
                            &mut wrote_gpu_work,
                        )?;
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                    }
                    D3d12ExecCommand::ClearTextureRegion {
                        dst_id,
                        mip_slice,
                        array_slice,
                        color_bits,
                        dst_box,
                    } => {
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_clear += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(
                                self.fns.cmd_write_timestamp,
                                vk_cmd,
                                ProfSpanKind::Clear,
                            );
                        }
                        self.flush_pending_clears_for_id(
                            vk_cmd,
                            queue_kind,
                            *dst_id,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        self.record_clear_texture_region(
                            vk_cmd,
                            queue_kind,
                            &mut pending_qfots,
                            &mut vk_barriers,
                            &mut clear_staging_cache,
                            *dst_id,
                            *mip_slice,
                            *array_slice,
                            *color_bits,
                            *dst_box,
                            &mut wrote_gpu_work,
                        )?;
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                    }
                    D3d12ExecCommand::ResolveSubresource {
                        dst_id,
                        dst_mip,
                        dst_array_slice,
                        dst_offset,
                        src_id,
                        src_mip,
                        src_array_slice,
                        src_offset,
                        extent,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.copies += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_copy += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(self.fns.cmd_write_timestamp, vk_cmd, ProfSpanKind::Copy);
                        }
                        self.flush_pending_clears_for_id(
                            vk_cmd,
                            queue_kind,
                            *src_id,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        self.flush_pending_clears_for_id(
                            vk_cmd,
                            queue_kind,
                            *dst_id,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        self.record_resolve_subresource_with_mode(
                            vk_cmd,
                            queue_kind,
                            &mut pending_qfots,
                            &mut vk_barriers,
                            *dst_id,
                            *dst_mip,
                            *dst_array_slice,
                            *dst_offset,
                            *src_id,
                            *src_mip,
                            *src_array_slice,
                            *src_offset,
                            *extent,
                            D3d12ExecResolveMode::Average,
                            &mut wrote_gpu_work,
                        );
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                    }
                    D3d12ExecCommand::ResolveSubresourceRegion {
                        dst_id,
                        dst_mip,
                        dst_array_slice,
                        dst_offset,
                        src_id,
                        src_mip,
                        src_array_slice,
                        src_offset,
                        extent,
                        mode,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.copies += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_copy += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(self.fns.cmd_write_timestamp, vk_cmd, ProfSpanKind::Copy);
                        }
                        self.flush_pending_clears_for_id(
                            vk_cmd,
                            queue_kind,
                            *src_id,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        self.flush_pending_clears_for_id(
                            vk_cmd,
                            queue_kind,
                            *dst_id,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        self.record_resolve_subresource_with_mode(
                            vk_cmd,
                            queue_kind,
                            &mut pending_qfots,
                            &mut vk_barriers,
                            *dst_id,
                            *dst_mip,
                            *dst_array_slice,
                            *dst_offset,
                            *src_id,
                            *src_mip,
                            *src_array_slice,
                            *src_offset,
                            *extent,
                            *mode,
                            &mut wrote_gpu_work,
                        );
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                    }
                    D3d12ExecCommand::DiscardResource {
                        resource_id,
                        mip_slice,
                        mip_count,
                        first_array_slice,
                        array_count,
                    } => {
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_barrier += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        self.record_discard_resource(
                            vk_cmd,
                            queue_kind,
                            *resource_id,
                            *mip_slice,
                            *mip_count,
                            *first_array_slice,
                            *array_count,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut pending_discards,
                            &mut vk_barriers,
                        );
                    }
                    D3d12ExecCommand::Dispatch {
                        pso_id,
                        bindings,
                        x,
                        y,
                        z,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.dispatches += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_dispatch += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(
                                self.fns.cmd_write_timestamp,
                                vk_cmd,
                                ProfSpanKind::Compute { pso_id: *pso_id },
                            );
                        }
                        srv_ids_scratch.clear();
                        for_each_srv_texture_id(bindings, |id| srv_ids_scratch.push(id));
                        uav_ids_scratch.clear();
                        for_each_storage_image_id(bindings, |id| uav_ids_scratch.push(id));
                        for id in srv_ids_scratch.iter().chain(uav_ids_scratch.iter()) {
                            self.flush_pending_clears_for_id(
                                vk_cmd,
                                queue_kind,
                                *id,
                                &mut pending_qfots,
                                &mut pending_rtv_clears,
                                &mut pending_dsv_clears,
                                &mut vk_barriers,
                                &mut wrote_gpu_work,
                            );
                        }
                        let pred_buf_id = cur_predication.map(|(id, _, _)| id);
                        self.bind_compute_pso_and_descriptors(
                            vk_cmd,
                            queue_kind,
                            batch_pool,
                            *pso_id,
                            bindings,
                            None,
                            pred_buf_id,
                            &mut pending_qfots,
                            &mut last_cmp_pipe,
                            &mut last_cmp_dset,
                            &mut last_cmp_dset_key,
                            &mut desc_scratch,
                            &mut dset_cache,
                            &mut srv_ids_scratch,
                            &mut uav_ids_scratch,
                            &mut buf_hazards_scratch,
                            &mut vk_barriers,
                        )?;
                        self.flush_deferred_pipeline_stats_for_dispatch(
                            vk_cmd,
                            pre_reset_unused,
                            &mut deferred_occlusion_begins,
                            &mut active_occlusion_queries,
                        );
                        let pred_active =
                            self.begin_conditional_rendering_if_active(vk_cmd, cur_predication);
                        unsafe {
                            (self.fns.cmd_dispatch)(vk_cmd, (*x).max(1), (*y).max(1), (*z).max(1));
                        }
                        if let Some(end_cr) = pred_active {
                            unsafe { end_cr(vk_cmd) };
                        }
                        self.mark_compute_uav_writes(bindings);
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                        compute_dispatches += 1;
                        wrote_gpu_work = true;
                    }
                    D3d12ExecCommand::DispatchIndirect {
                        pso_id,
                        bindings,
                        arg_buf_id,
                        arg_offset,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.dispatches += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_dispatch += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(
                                self.fns.cmd_write_timestamp,
                                vk_cmd,
                                ProfSpanKind::Compute { pso_id: *pso_id },
                            );
                        }
                        srv_ids_scratch.clear();
                        for_each_srv_texture_id(bindings, |id| srv_ids_scratch.push(id));
                        uav_ids_scratch.clear();
                        for_each_storage_image_id(bindings, |id| uav_ids_scratch.push(id));
                        for id in srv_ids_scratch.iter().chain(uav_ids_scratch.iter()) {
                            self.flush_pending_clears_for_id(
                                vk_cmd,
                                queue_kind,
                                *id,
                                &mut pending_qfots,
                                &mut pending_rtv_clears,
                                &mut pending_dsv_clears,
                                &mut vk_barriers,
                                &mut wrote_gpu_work,
                            );
                        }
                        let pred_buf_id = cur_predication.map(|(id, _, _)| id);
                        self.bind_compute_pso_and_descriptors(
                            vk_cmd,
                            queue_kind,
                            batch_pool,
                            *pso_id,
                            bindings,
                            Some(*arg_buf_id),
                            pred_buf_id,
                            &mut pending_qfots,
                            &mut last_cmp_pipe,
                            &mut last_cmp_dset,
                            &mut last_cmp_dset_key,
                            &mut desc_scratch,
                            &mut dset_cache,
                            &mut srv_ids_scratch,
                            &mut uav_ids_scratch,
                            &mut buf_hazards_scratch,
                            &mut vk_barriers,
                        )?;
                        self.flush_deferred_pipeline_stats_for_dispatch(
                            vk_cmd,
                            pre_reset_unused,
                            &mut deferred_occlusion_begins,
                            &mut active_occlusion_queries,
                        );
                        let pred_active =
                            self.begin_conditional_rendering_if_active(vk_cmd, cur_predication);
                        self.record_dispatch_indirect(vk_cmd, *arg_buf_id, *arg_offset);
                        if let Some(end_cr) = pred_active {
                            unsafe { end_cr(vk_cmd) };
                        }
                        self.mark_compute_uav_writes(bindings);
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                        compute_dispatches += 1;
                        wrote_gpu_work = true;
                    }
                    D3d12ExecCommand::DispatchIndirectCounted {
                        pso_id,
                        bindings,
                        arg_buf_id,
                        arg_offset,
                        count_buf_id,
                        count_offset,
                        max_count,
                        stride,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.dispatches += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_dispatch += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(
                                self.fns.cmd_write_timestamp,
                                vk_cmd,
                                ProfSpanKind::Compute { pso_id: *pso_id },
                            );
                        }
                        let prepared = self.prepare_dispatch_indirect_counted(
                            vk_cmd,
                            batch_pool,
                            *arg_buf_id,
                            *arg_offset,
                            *count_buf_id,
                            *count_offset,
                            *max_count,
                            *stride,
                            &mut vk_barriers,
                        )?;
                        if count_buf_id.is_some_and(|id| id != 0) && prepared.is_some() {
                            last_cmp_pipe = VK_NULL_HANDLE;
                            last_cmp_dset = (VK_NULL_HANDLE, VK_NULL_HANDLE);
                            last_cmp_dset_key = None;
                        }
                        if let Some((indirect_vk, indirect_base, count, eff_stride)) = prepared {
                            srv_ids_scratch.clear();
                            for_each_srv_texture_id(bindings, |id| srv_ids_scratch.push(id));
                            uav_ids_scratch.clear();
                            for_each_storage_image_id(bindings, |id| uav_ids_scratch.push(id));
                            for id in srv_ids_scratch.iter().chain(uav_ids_scratch.iter()) {
                                self.flush_pending_clears_for_id(
                                    vk_cmd,
                                    queue_kind,
                                    *id,
                                    &mut pending_qfots,
                                    &mut pending_rtv_clears,
                                    &mut pending_dsv_clears,
                                    &mut vk_barriers,
                                    &mut wrote_gpu_work,
                                );
                            }
                            let pred_buf_id = cur_predication.map(|(id, _, _)| id);
                            let indirect_barrier_id = if count_buf_id.is_some_and(|id| id != 0) {
                                None
                            } else {
                                Some(*arg_buf_id)
                            };
                            self.bind_compute_pso_and_descriptors(
                                vk_cmd,
                                queue_kind,
                                batch_pool,
                                *pso_id,
                                bindings,
                                indirect_barrier_id,
                                pred_buf_id,
                                &mut pending_qfots,
                                &mut last_cmp_pipe,
                                &mut last_cmp_dset,
                                &mut last_cmp_dset_key,
                                &mut desc_scratch,
                                &mut dset_cache,
                                &mut srv_ids_scratch,
                                &mut uav_ids_scratch,
                                &mut buf_hazards_scratch,
                                &mut vk_barriers,
                            )?;
                            self.flush_deferred_pipeline_stats_for_dispatch(
                                vk_cmd,
                                pre_reset_unused,
                                &mut deferred_occlusion_begins,
                                &mut active_occlusion_queries,
                            );
                            let pred_active =
                                self.begin_conditional_rendering_if_active(vk_cmd, cur_predication);
                            for i in 0..count {
                                let off = indirect_base + u64::from(i) * u64::from(eff_stride);
                                unsafe {
                                    (self.fns.cmd_dispatch_indirect)(vk_cmd, indirect_vk, off);
                                }
                            }
                            if let Some(end_cr) = pred_active {
                                unsafe { end_cr(vk_cmd) };
                            }
                            self.mark_compute_uav_writes(bindings);
                            if let Some(cid) = count_buf_id.filter(|&id| id != 0) {
                                let indirect_read_stage =
                                    (VkPipelineStageFlags2::COMPUTE_SHADER_BIT
                                        | VkPipelineStageFlags2::DRAW_INDIRECT_BIT)
                                        .0;
                                self.mark_buffer_read_stage2(*arg_buf_id, indirect_read_stage);
                                self.mark_buffer_read_stage2(cid, indirect_read_stage);
                            }
                            compute_dispatches += 1;
                            wrote_gpu_work = true;
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                    }
                    D3d12ExecCommand::ExecuteIndirect {
                        pso_id,
                        bindings,
                        args,
                        arg_buf_id,
                        arg_offset,
                        count_buf_id,
                        count_offset,
                        max_count,
                        stride,
                    } if args
                        .iter()
                        .any(|a| matches!(a, D3d12ExecIndirectArg::Dispatch)) =>
                    {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.dispatches += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_dispatch += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(
                                self.fns.cmd_write_timestamp,
                                vk_cmd,
                                ProfSpanKind::Compute { pso_id: *pso_id },
                            );
                        }
                        // Route pure `[Dispatch]` signatures (D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)
                        // directly to GPU vkCmdDispatchIndirect so device-local GPU-written indirect
                        // argument buffers work without CPU map/readback.
                        if args.as_slice() == [D3d12ExecIndirectArg::Dispatch] {
                            let prepared = self.prepare_dispatch_indirect_counted(
                                vk_cmd,
                                batch_pool,
                                *arg_buf_id,
                                *arg_offset,
                                *count_buf_id,
                                *count_offset,
                                *max_count,
                                *stride,
                                &mut vk_barriers,
                            )?;
                            if count_buf_id.is_some_and(|id| id != 0) && prepared.is_some() {
                                last_cmp_pipe = VK_NULL_HANDLE;
                                last_cmp_dset = (VK_NULL_HANDLE, VK_NULL_HANDLE);
                                last_cmp_dset_key = None;
                            }
                            if let Some((indirect_vk, indirect_base, count, eff_stride)) = prepared
                            {
                                srv_ids_scratch.clear();
                                for_each_srv_texture_id(bindings, |id| srv_ids_scratch.push(id));
                                uav_ids_scratch.clear();
                                for_each_storage_image_id(bindings, |id| uav_ids_scratch.push(id));
                                for id in srv_ids_scratch.iter().chain(uav_ids_scratch.iter()) {
                                    self.flush_pending_clears_for_id(
                                        vk_cmd,
                                        queue_kind,
                                        *id,
                                        &mut pending_qfots,
                                        &mut pending_rtv_clears,
                                        &mut pending_dsv_clears,
                                        &mut vk_barriers,
                                        &mut wrote_gpu_work,
                                    );
                                }
                                let pred_buf_id = cur_predication.map(|(id, _, _)| id);
                                let indirect_barrier_id = if count_buf_id.is_some_and(|id| id != 0)
                                {
                                    None
                                } else {
                                    Some(*arg_buf_id)
                                };
                                self.bind_compute_pso_and_descriptors(
                                    vk_cmd,
                                    queue_kind,
                                    batch_pool,
                                    *pso_id,
                                    bindings,
                                    indirect_barrier_id,
                                    pred_buf_id,
                                    &mut pending_qfots,
                                    &mut last_cmp_pipe,
                                    &mut last_cmp_dset,
                                    &mut last_cmp_dset_key,
                                    &mut desc_scratch,
                                    &mut dset_cache,
                                    &mut srv_ids_scratch,
                                    &mut uav_ids_scratch,
                                    &mut buf_hazards_scratch,
                                    &mut vk_barriers,
                                )?;
                                self.flush_deferred_pipeline_stats_for_dispatch(
                                    vk_cmd,
                                    pre_reset_unused,
                                    &mut deferred_occlusion_begins,
                                    &mut active_occlusion_queries,
                                );
                                let pred_active = self
                                    .begin_conditional_rendering_if_active(vk_cmd, cur_predication);
                                for i in 0..count {
                                    let off = indirect_base + u64::from(i) * u64::from(eff_stride);
                                    unsafe {
                                        (self.fns.cmd_dispatch_indirect)(vk_cmd, indirect_vk, off);
                                    }
                                }
                                if let Some(end_cr) = pred_active {
                                    unsafe { end_cr(vk_cmd) };
                                }
                                self.mark_compute_uav_writes(bindings);
                                if let Some(cid) = count_buf_id.filter(|&id| id != 0) {
                                    let indirect_read_stage =
                                        (VkPipelineStageFlags2::COMPUTE_SHADER_BIT
                                            | VkPipelineStageFlags2::DRAW_INDIRECT_BIT)
                                            .0;
                                    self.mark_buffer_read_stage2(*arg_buf_id, indirect_read_stage);
                                    self.mark_buffer_read_stage2(cid, indirect_read_stage);
                                }
                                compute_dispatches += 1;
                                wrote_gpu_work = true;
                            }
                            if let Some(pr) = prof_rec.as_mut() {
                                pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                            }
                        } else {
                            srv_ids_scratch.clear();
                            for_each_srv_texture_id(bindings, |id| srv_ids_scratch.push(id));
                            uav_ids_scratch.clear();
                            for_each_storage_image_id(bindings, |id| uav_ids_scratch.push(id));
                            for id in srv_ids_scratch.iter().chain(uav_ids_scratch.iter()) {
                                self.flush_pending_clears_for_id(
                                    vk_cmd,
                                    queue_kind,
                                    *id,
                                    &mut pending_qfots,
                                    &mut pending_rtv_clears,
                                    &mut pending_dsv_clears,
                                    &mut vk_barriers,
                                    &mut wrote_gpu_work,
                                );
                            }
                            let mut batch = TranslatedBarrierBatch::default();
                            for &rid in uav_ids_scratch.iter() {
                                self.queue_image_transition_into_batch(
                                    &mut batch,
                                    &mut pending_qfots,
                                    rid,
                                    super::ffi::VK_IMAGE_LAYOUT_GENERAL,
                                    Some(VkPipelineStageFlags2::COMPUTE_SHADER_BIT),
                                    Some(
                                        VkAccessFlags2::SHADER_READ_BIT
                                            | VkAccessFlags2::SHADER_WRITE_BIT,
                                    ),
                                    queue_kind,
                                );
                            }
                            for &rid in srv_ids_scratch.iter() {
                                if uav_ids_scratch.contains(&rid) {
                                    continue;
                                }
                                let Some(is_depth) = self.images.get(&rid).map(|i| i.is_depth)
                                else {
                                    continue;
                                };
                                let target_layout = if is_depth {
                                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                } else {
                                    super::ffi::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                };
                                self.queue_image_transition_into_batch(
                                    &mut batch,
                                    &mut pending_qfots,
                                    rid,
                                    target_layout,
                                    Some(VkPipelineStageFlags2::COMPUTE_SHADER_BIT),
                                    Some(VkAccessFlags2::SHADER_READ_BIT),
                                    queue_kind,
                                );
                            }
                            buf_hazards_scratch.clear();
                            for_each_srv_and_uav_buffer_ids(bindings, |id, is_uav| {
                                buf_hazards_scratch.push((id, is_uav));
                            });
                            for &(id, is_uav) in buf_hazards_scratch.iter() {
                                let dst_access = if is_uav {
                                    VkAccessFlags2::SHADER_READ_BIT
                                        | VkAccessFlags2::SHADER_WRITE_BIT
                                } else {
                                    VkAccessFlags2::SHADER_READ_BIT
                                        | VkAccessFlags2::UNIFORM_READ_BIT
                                };
                                self.queue_buffer_hazard_into_batch(
                                    &mut batch,
                                    id,
                                    VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
                                    dst_access,
                                );
                            }
                            if !batch.is_empty() {
                                self.flush_barrier_batch(
                                    vk_cmd,
                                    queue_kind,
                                    &mut batch,
                                    &mut vk_barriers,
                                );
                            }
                            last_cmp_dset_key = None;
                            self.flush_deferred_pipeline_stats_for_dispatch(
                                vk_cmd,
                                pre_reset_unused,
                                &mut deferred_occlusion_begins,
                                &mut active_occlusion_queries,
                            );
                            let pred_active =
                                self.begin_conditional_rendering_if_active(vk_cmd, cur_predication);
                            let emitted = self.record_execute_indirect_compute(
                                vk_cmd,
                                batch_pool,
                                *pso_id,
                                bindings,
                                args,
                                *arg_buf_id,
                                *arg_offset,
                                *count_buf_id,
                                *count_offset,
                                *max_count,
                                *stride,
                                &mut desc_scratch,
                                &mut dset_cache,
                                &mut last_cmp_pipe,
                                &mut last_cmp_dset,
                            )?;
                            if let Some(end_cr) = pred_active {
                                unsafe { end_cr(vk_cmd) };
                            }
                            self.mark_compute_uav_writes(bindings);
                            if let Some(pr) = prof_rec.as_mut() {
                                pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                            }
                            compute_dispatches += emitted;
                            if emitted > 0 {
                                wrote_gpu_work = true;
                            }
                        }
                    }
                    D3d12ExecCommand::BuildRaytracingAs {
                        dst_res_id,
                        dst_offset,
                        scratch_res_id,
                        scratch_offset,
                        inputs,
                    } => {
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_dispatch += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(
                                self.fns.cmd_write_timestamp,
                                vk_cmd,
                                ProfSpanKind::Other,
                            );
                        }
                        self.flush_all_pending_clears(
                            vk_cmd,
                            queue_kind,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        self.record_build_raytracing_as(
                            vk_cmd,
                            (*dst_res_id, *dst_offset),
                            (*scratch_res_id, *scratch_offset),
                            inputs,
                            &mut vk_barriers,
                        )?;
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                        wrote_gpu_work = true;
                    }
                    D3d12ExecCommand::BuildRaytracingAsEx {
                        dst_res_id,
                        dst_offset,
                        scratch_res_id,
                        scratch_offset,
                        src_res_id,
                        src_offset,
                        build_flags,
                        inputs,
                    } => {
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_dispatch += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(
                                self.fns.cmd_write_timestamp,
                                vk_cmd,
                                ProfSpanKind::Other,
                            );
                        }
                        self.flush_all_pending_clears(
                            vk_cmd,
                            queue_kind,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        self.record_build_raytracing_as_ex(
                            vk_cmd,
                            (*dst_res_id, *dst_offset),
                            (*scratch_res_id, *scratch_offset),
                            src_res_id.map(|id| (id, *src_offset)),
                            *build_flags,
                            inputs,
                            &mut vk_barriers,
                        )?;
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                        wrote_gpu_work = true;
                    }
                    D3d12ExecCommand::TraceRays {
                        pso_id,
                        bindings,
                        raygen,
                        miss,
                        hit_group,
                        callable,
                        width,
                        height,
                        depth,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.dispatches += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_dispatch += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(
                                self.fns.cmd_write_timestamp,
                                vk_cmd,
                                ProfSpanKind::Compute { pso_id: *pso_id },
                            );
                        }
                        self.flush_all_pending_clears(
                            vk_cmd,
                            queue_kind,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        // Vulkan spec excludes vkCmdTraceRaysKHR from VK_EXT_conditional_rendering.
                        // When predication is active, stage [width, height, depth] into a zeroed
                        // transient indirect arg buffer via a predicated compute copy, then dispatch
                        // through vkCmdTraceRaysIndirectKHR (0,0,0 launches zero rays).
                        let use_pred_rt = self.vk_dev.supports_conditional_rendering()
                            && self.rt_fns.cmd_trace_rays_indirect.is_some()
                            && cur_predication.is_some_and(|(pred_id, pred_off, pred_op)| {
                                self.buffers.get(&pred_id).is_some_and(|b| {
                                    resolve_conditional_rendering_params(
                                        pred_off,
                                        b.size_bytes,
                                        pred_op,
                                    )
                                    .is_some()
                                })
                            });
                        if use_pred_rt {
                            let (tmp_vk, tmp_sz) = self.alloc_transient_predicated_rt_args()?;
                            unsafe {
                                (self.fns.cmd_fill_buffer)(vk_cmd, tmp_vk, 0, 12, 0);
                                (self.fns.cmd_fill_buffer)(vk_cmd, tmp_vk, 256, 4, *width);
                                (self.fns.cmd_fill_buffer)(vk_cmd, tmp_vk, 260, 4, *height);
                                (self.fns.cmd_fill_buffer)(vk_cmd, tmp_vk, 264, 4, *depth);
                            }
                            let mut pre_batch = TranslatedBarrierBatch::default();
                            if let Some((pred_id, _, _)) = cur_predication {
                                self.queue_buffer_hazard_into_batch(
                                    &mut pre_batch,
                                    pred_id,
                                    VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT,
                                    VkAccessFlags2::CONDITIONAL_RENDERING_READ_BIT_EXT,
                                );
                            }
                            pre_batch
                            .buffer_barriers
                            .push(crate::enhanced_barriers::VkBufferMemoryBarrier2 {
                            s_type:
                                crate::enhanced_barriers::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                            p_next: ptr::null(),
                            src_stage_mask: VkPipelineStageFlags2::TRANSFER_BIT,
                            src_access_mask: VkAccessFlags2::TRANSFER_WRITE_BIT,
                            dst_stage_mask: VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
                            dst_access_mask: VkAccessFlags2::SHADER_READ_BIT
                                | VkAccessFlags2::SHADER_WRITE_BIT,
                            src_queue_family_index:
                                crate::enhanced_barriers::VK_QUEUE_FAMILY_IGNORED,
                            dst_queue_family_index:
                                crate::enhanced_barriers::VK_QUEUE_FAMILY_IGNORED,
                            buffer: tmp_vk,
                            offset: 0,
                            size: tmp_sz,
                        });
                            self.flush_barrier_batch(
                                vk_cmd,
                                queue_kind,
                                &mut pre_batch,
                                &mut vk_barriers,
                            );
                            self.record_predicated_copy_buffer(
                                vk_cmd,
                                batch_pool,
                                cur_predication,
                                tmp_vk,
                                tmp_sz,
                                256,
                                tmp_vk,
                                tmp_sz,
                                0,
                                12,
                            )?;
                            last_cmp_pipe = VK_NULL_HANDLE;
                            last_cmp_dset = (VK_NULL_HANDLE, VK_NULL_HANDLE);
                            last_cmp_dset_key = None;
                            let mut post_batch = TranslatedBarrierBatch::default();
                            post_batch
                            .buffer_barriers
                            .push(crate::enhanced_barriers::VkBufferMemoryBarrier2 {
                            s_type:
                                crate::enhanced_barriers::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                            p_next: ptr::null(),
                            src_stage_mask: VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
                            src_access_mask: VkAccessFlags2::SHADER_WRITE_BIT,
                            dst_stage_mask: VkPipelineStageFlags2::DRAW_INDIRECT_BIT,
                            dst_access_mask: VkAccessFlags2::INDIRECT_COMMAND_READ_BIT,
                            src_queue_family_index:
                                crate::enhanced_barriers::VK_QUEUE_FAMILY_IGNORED,
                            dst_queue_family_index:
                                crate::enhanced_barriers::VK_QUEUE_FAMILY_IGNORED,
                            buffer: tmp_vk,
                            offset: 0,
                            size: 16,
                        });
                            self.flush_barrier_batch(
                                vk_cmd,
                                queue_kind,
                                &mut post_batch,
                                &mut vk_barriers,
                            );
                            let tmp_bda = self.buffer_device_address(tmp_vk)?;
                            self.record_trace_rays_indirect_bda(
                                vk_cmd,
                                queue_kind,
                                batch_pool,
                                *pso_id,
                                bindings,
                                raygen,
                                miss,
                                hit_group,
                                callable,
                                tmp_bda,
                                &mut vk_barriers,
                            )?;
                        } else {
                            self.record_trace_rays(
                                vk_cmd,
                                queue_kind,
                                batch_pool,
                                *pso_id,
                                bindings,
                                raygen,
                                miss,
                                hit_group,
                                callable,
                                *width,
                                *height,
                                *depth,
                                &mut vk_barriers,
                            )?;
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                        compute_dispatches += 1;
                        wrote_gpu_work = true;
                    }
                    D3d12ExecCommand::DispatchRaysIndirect {
                        pso_id,
                        bindings,
                        raygen,
                        miss,
                        hit_group,
                        callable,
                        arg_buf_id,
                        arg_offset,
                    } => {
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.dispatches += 1;
                        }
                        if in_render_pass {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_dispatch += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.begin_span(
                                self.fns.cmd_write_timestamp,
                                vk_cmd,
                                ProfSpanKind::Compute { pso_id: *pso_id },
                            );
                        }
                        self.flush_all_pending_clears(
                            vk_cmd,
                            queue_kind,
                            &mut pending_qfots,
                            &mut pending_rtv_clears,
                            &mut pending_dsv_clears,
                            &mut vk_barriers,
                            &mut wrote_gpu_work,
                        );
                        // Vulkan spec excludes vkCmdTraceRaysIndirectKHR from VK_EXT_conditional_rendering.
                        // Gate indirect ray launches by copying 12 B into a zeroed transient arg buffer
                        // inside a predicated compute dispatch.
                        let use_pred_rt_ind = self.vk_dev.supports_conditional_rendering()
                            && self.rt_fns.cmd_trace_rays_indirect.is_some()
                            && cur_predication.is_some_and(|(pred_id, pred_off, pred_op)| {
                                self.buffers.get(&pred_id).is_some_and(|b| {
                                    resolve_conditional_rendering_params(
                                        pred_off,
                                        b.size_bytes,
                                        pred_op,
                                    )
                                    .is_some()
                                })
                            });
                        if use_pred_rt_ind {
                            let (src_vk, src_sz) =
                                self.validate_trace_rays_indirect_args(*arg_buf_id, *arg_offset)?;
                            let (tmp_vk, tmp_sz) = self.alloc_transient_predicated_rt_args()?;
                            unsafe {
                                (self.fns.cmd_fill_buffer)(vk_cmd, tmp_vk, 0, 12, 0);
                            }
                            let mut pre_batch = TranslatedBarrierBatch::default();
                            if let Some((pred_id, _, _)) = cur_predication {
                                self.queue_buffer_hazard_into_batch(
                                    &mut pre_batch,
                                    pred_id,
                                    VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT,
                                    VkAccessFlags2::CONDITIONAL_RENDERING_READ_BIT_EXT,
                                );
                            }
                            self.queue_buffer_hazard_into_batch(
                                &mut pre_batch,
                                *arg_buf_id,
                                VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
                                VkAccessFlags2::SHADER_READ_BIT,
                            );
                            pre_batch
                            .buffer_barriers
                            .push(crate::enhanced_barriers::VkBufferMemoryBarrier2 {
                            s_type:
                                crate::enhanced_barriers::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                            p_next: ptr::null(),
                            src_stage_mask: VkPipelineStageFlags2::TRANSFER_BIT,
                            src_access_mask: VkAccessFlags2::TRANSFER_WRITE_BIT,
                            dst_stage_mask: VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
                            dst_access_mask: VkAccessFlags2::SHADER_WRITE_BIT,
                            src_queue_family_index:
                                crate::enhanced_barriers::VK_QUEUE_FAMILY_IGNORED,
                            dst_queue_family_index:
                                crate::enhanced_barriers::VK_QUEUE_FAMILY_IGNORED,
                            buffer: tmp_vk,
                            offset: 0,
                            size: 16,
                        });
                            self.flush_barrier_batch(
                                vk_cmd,
                                queue_kind,
                                &mut pre_batch,
                                &mut vk_barriers,
                            );
                            self.record_predicated_copy_buffer(
                                vk_cmd,
                                batch_pool,
                                cur_predication,
                                src_vk,
                                src_sz,
                                *arg_offset,
                                tmp_vk,
                                tmp_sz,
                                0,
                                12,
                            )?;
                            last_cmp_pipe = VK_NULL_HANDLE;
                            last_cmp_dset = (VK_NULL_HANDLE, VK_NULL_HANDLE);
                            last_cmp_dset_key = None;
                            let mut post_batch = TranslatedBarrierBatch::default();
                            post_batch
                            .buffer_barriers
                            .push(crate::enhanced_barriers::VkBufferMemoryBarrier2 {
                            s_type:
                                crate::enhanced_barriers::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                            p_next: ptr::null(),
                            src_stage_mask: VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
                            src_access_mask: VkAccessFlags2::SHADER_WRITE_BIT,
                            dst_stage_mask: VkPipelineStageFlags2::DRAW_INDIRECT_BIT,
                            dst_access_mask: VkAccessFlags2::INDIRECT_COMMAND_READ_BIT,
                            src_queue_family_index:
                                crate::enhanced_barriers::VK_QUEUE_FAMILY_IGNORED,
                            dst_queue_family_index:
                                crate::enhanced_barriers::VK_QUEUE_FAMILY_IGNORED,
                            buffer: tmp_vk,
                            offset: 0,
                            size: 16,
                        });
                            self.flush_barrier_batch(
                                vk_cmd,
                                queue_kind,
                                &mut post_batch,
                                &mut vk_barriers,
                            );
                            let tmp_bda = self.buffer_device_address(tmp_vk)?;
                            self.record_trace_rays_indirect_bda(
                                vk_cmd,
                                queue_kind,
                                batch_pool,
                                *pso_id,
                                bindings,
                                raygen,
                                miss,
                                hit_group,
                                callable,
                                tmp_bda,
                                &mut vk_barriers,
                            )?;
                        } else {
                            self.record_trace_rays_indirect(
                                vk_cmd,
                                queue_kind,
                                batch_pool,
                                *pso_id,
                                bindings,
                                raygen,
                                miss,
                                hit_group,
                                callable,
                                *arg_buf_id,
                                *arg_offset,
                                &mut vk_barriers,
                            )?;
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.end_span(self.fns.cmd_write_timestamp, vk_cmd);
                        }
                        compute_dispatches += 1;
                        wrote_gpu_work = true;
                    }
                    D3d12ExecCommand::DrawInstanced {
                        pso_id, bindings, ..
                    }
                    | D3d12ExecCommand::DrawIndexedInstanced {
                        pso_id, bindings, ..
                    }
                    | D3d12ExecCommand::DrawIndirect {
                        pso_id, bindings, ..
                    }
                    | D3d12ExecCommand::DrawIndexedIndirect {
                        pso_id, bindings, ..
                    }
                    | D3d12ExecCommand::ExecuteIndirect {
                        pso_id, bindings, ..
                    }
                    | D3d12ExecCommand::DispatchMesh {
                        pso_id, bindings, ..
                    }
                    | D3d12ExecCommand::DispatchMeshIndirect {
                        pso_id, bindings, ..
                    } => {
                        let draw_view_mask =
                            self.gfx_pso_ext.get(pso_id).map_or(0, |e| e.view_mask);
                        if in_render_pass && cur_pass_view_mask != draw_view_mask {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_rt += 1;
                            }
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }
                        srv_ids_scratch.clear();
                        for_each_srv_texture_id(bindings, |id| srv_ids_scratch.push(id));
                        uav_ids_scratch.clear();
                        for_each_storage_image_id(bindings, |id| uav_ids_scratch.push(id));
                        srv_only_scratch.clear();
                        for &id in &srv_ids_scratch {
                            if !uav_ids_scratch.contains(&id) {
                                srv_only_scratch.push(id);
                            }
                        }

                        if !pending_rtv_clears.is_empty() || !pending_dsv_clears.is_empty() {
                            for &id in srv_only_scratch.iter().chain(uav_ids_scratch.iter()) {
                                let is_bound_rtv = cur_rtvs.iter().any(|r| r.resource_id == id);
                                let is_bound_dsv = cur_dsv.is_some_and(|d| d.resource_id == id);
                                if !is_bound_rtv
                                    && (!is_bound_dsv || srv_only_scratch.contains(&id))
                                {
                                    if in_render_pass {
                                        if let Some(prof) = self.profiler.as_mut() {
                                            prof.counters.render_pass_breaks_by_clear += 1;
                                        }
                                        rp_broken_continuation = true;
                                        self.end_render_pass_and_prof(
                                            vk_cmd,
                                            &mut in_render_pass,
                                            &mut active_occlusion_queries,
                                            prof_rec,
                                        );
                                    }
                                    self.flush_pending_clears_for_id(
                                        vk_cmd,
                                        queue_kind,
                                        id,
                                        &mut pending_qfots,
                                        &mut pending_rtv_clears,
                                        &mut pending_dsv_clears,
                                        &mut vk_barriers,
                                        &mut wrote_gpu_work,
                                    );
                                }
                            }
                        }

                        if !pending_rtv_clears.is_empty() {
                            let mut rtv_mismatch_keys: Vec<ClearSubresourceKey> = Vec::new();
                            for rtv in &cur_rtvs {
                                if let Some(img) = self.images.get(&rtv.resource_id) {
                                    let base = rtv.mip_slice.min(img.mip_levels.saturating_sub(1));
                                    let max_layers = if img.image_type == VK_IMAGE_TYPE_3D {
                                        (img.depth >> base).max(1)
                                    } else {
                                        img.array_layers.max(1)
                                    };
                                    let bl =
                                        rtv.first_array_slice.min(max_layers.saturating_sub(1));
                                    let avail = max_layers.saturating_sub(bl).max(1);
                                    let lc = if rtv.array_size == 0 || rtv.array_size == u32::MAX {
                                        avail
                                    } else {
                                        rtv.array_size.min(avail).max(1)
                                    };
                                    let active_key = (rtv.resource_id, base, bl, lc);
                                    let sparse_mv = draw_view_mask != 0 && {
                                        let full_mask =
                                            if lc >= 32 { u32::MAX } else { (1u32 << lc) - 1 };
                                        (draw_view_mask & full_mask) != full_mask
                                    };
                                    for &k in pending_rtv_clears.keys() {
                                        if k.0 == rtv.resource_id
                                            && (k != active_key || sparse_mv)
                                            && !rtv_mismatch_keys.contains(&k)
                                        {
                                            rtv_mismatch_keys.push(k);
                                        }
                                    }
                                }
                            }
                            if !rtv_mismatch_keys.is_empty() {
                                if in_render_pass {
                                    if let Some(prof) = self.profiler.as_mut() {
                                        prof.counters.render_pass_breaks_by_clear += 1;
                                    }
                                    rp_broken_continuation = true;
                                    self.end_render_pass_and_prof(
                                        vk_cmd,
                                        &mut in_render_pass,
                                        &mut active_occlusion_queries,
                                        prof_rec,
                                    );
                                }
                                for k in rtv_mismatch_keys {
                                    if let Some(color) = pending_rtv_clears.remove(&k) {
                                        self.emit_raw_clear_rtv(
                                            vk_cmd,
                                            queue_kind,
                                            &mut pending_qfots,
                                            &mut vk_barriers,
                                            k.0,
                                            k.1,
                                            k.2,
                                            k.3,
                                            color,
                                            &mut wrote_gpu_work,
                                        );
                                    }
                                }
                            }
                        }

                        let dsv_is_sampled_srv =
                            cur_dsv.is_some_and(|dsv| srv_only_scratch.contains(&dsv.resource_id));
                        if !pending_dsv_clears.is_empty() && !dsv_is_sampled_srv {
                            if let Some(dsv) = cur_dsv {
                                let mismatch_keys: Vec<ClearSubresourceKey> = if let Some(img) =
                                    self.images.get(&dsv.resource_id)
                                {
                                    let base = dsv.mip_slice.min(img.mip_levels.saturating_sub(1));
                                    let max_layers = if img.image_type == VK_IMAGE_TYPE_3D {
                                        (img.depth >> base).max(1)
                                    } else {
                                        img.array_layers.max(1)
                                    };
                                    let bl =
                                        dsv.first_array_slice.min(max_layers.saturating_sub(1));
                                    let avail = max_layers.saturating_sub(bl).max(1);
                                    let lc = if dsv.array_size == 0 || dsv.array_size == u32::MAX {
                                        avail
                                    } else {
                                        dsv.array_size.min(avail).max(1)
                                    };
                                    let active_key = (dsv.resource_id, base, bl, lc);
                                    let sparse_mv = draw_view_mask != 0 && {
                                        let full_mask =
                                            if lc >= 32 { u32::MAX } else { (1u32 << lc) - 1 };
                                        (draw_view_mask & full_mask) != full_mask
                                    };
                                    pending_dsv_clears
                                        .keys()
                                        .copied()
                                        .filter(|k| {
                                            k.0 == dsv.resource_id
                                                && (*k != active_key || sparse_mv)
                                        })
                                        .collect()
                                } else {
                                    Vec::new()
                                };
                                if !mismatch_keys.is_empty() {
                                    if in_render_pass {
                                        if let Some(prof) = self.profiler.as_mut() {
                                            prof.counters.render_pass_breaks_by_clear += 1;
                                        }
                                        rp_broken_continuation = true;
                                        self.end_render_pass_and_prof(
                                            vk_cmd,
                                            &mut in_render_pass,
                                            &mut active_occlusion_queries,
                                            prof_rec,
                                        );
                                    }
                                    for k in mismatch_keys {
                                        if let Some((flags, depth, stencil)) =
                                            pending_dsv_clears.remove(&k)
                                        {
                                            self.emit_raw_clear_dsv(
                                                vk_cmd,
                                                queue_kind,
                                                &mut pending_qfots,
                                                &mut vk_barriers,
                                                k.0,
                                                k.1,
                                                k.2,
                                                k.3,
                                                flags,
                                                depth,
                                                stencil,
                                                &mut wrote_gpu_work,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        let need_srv_bar = srv_only_scratch.iter().any(|id| {
                            self.images.get(id).is_some_and(|i| {
                                !i.is_uniform_layout(srv_image_layout_for_res(i))
                                    || i.pending_write_stage2 != 0
                                    || (i.is_exclusive
                                        && !i.is_uniform_layout(VK_IMAGE_LAYOUT_UNDEFINED)
                                        && i.owner_queue_family.is_some_and(|pq| pq != cur_qf))
                            })
                        });
                        let need_uav_bar = uav_ids_scratch.iter().any(|id| {
                            self.images.get(id).is_some_and(|i| {
                                !i.is_uniform_layout(super::ffi::VK_IMAGE_LAYOUT_GENERAL)
                                    || i.pending_write_stage2 != 0
                                    || (i.is_exclusive
                                        && !i.is_uniform_layout(VK_IMAGE_LAYOUT_UNDEFINED)
                                        && i.owner_queue_family.is_some_and(|pq| pq != cur_qf))
                            })
                        });
                        let need_dsv_bar = cur_dsv.is_some_and(|dsv| {
                            let dsv_target_layout = if dsv_is_sampled_srv {
                                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                            } else {
                                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                            };
                            self.images.get(&dsv.resource_id).is_some_and(|i| {
                                !i.is_uniform_layout(dsv_target_layout)
                                    || i.pending_write_stage2 != 0
                                    || (i.is_exclusive
                                        && !i.is_uniform_layout(VK_IMAGE_LAYOUT_UNDEFINED)
                                        && i.owner_queue_family.is_some_and(|pq| pq != cur_qf))
                            })
                        });

                        buf_hazards_scratch.clear();
                        for_each_srv_and_uav_buffer_ids(bindings, |id, is_uav| {
                            buf_hazards_scratch.push((id, is_uav));
                        });
                        let mut need_buf_bar = buf_hazards_scratch.iter().any(|&(id, is_uav)| {
                            self.buffers.get(&id).is_some_and(|b| {
                                b.pending_write_stage2 != 0
                                    || (is_uav && b.pending_read_stage2 != 0)
                            })
                        });
                        if !need_buf_bar
                            && !matches!(
                                command,
                                D3d12ExecCommand::DispatchMesh { .. }
                                    | D3d12ExecCommand::DispatchMeshIndirect { .. }
                            )
                        {
                            need_buf_bar = cur_vbs.values().any(|&(vb_id, _, _)| {
                                self.buffers
                                    .get(&vb_id)
                                    .is_some_and(|b| b.pending_write_stage2 != 0)
                            });
                        }
                        if !need_buf_bar {
                            if let Some((ib_id, _, _)) = cur_ib {
                                if self
                                    .buffers
                                    .get(&ib_id)
                                    .is_some_and(|b| b.pending_write_stage2 != 0)
                                {
                                    need_buf_bar = true;
                                }
                            }
                        }
                        if !need_buf_bar && self.vk_dev.supports_conditional_rendering() {
                            if let Some((pred_id, _, _)) = cur_predication {
                                if self
                                    .buffers
                                    .get(&pred_id)
                                    .is_some_and(|b| b.pending_write_stage2 != 0)
                                {
                                    need_buf_bar = true;
                                }
                            }
                        }
                        if !need_buf_bar {
                            match command {
                                D3d12ExecCommand::DispatchMeshIndirect {
                                    arg_buf_id,
                                    count_buf_id,
                                    ..
                                }
                                | D3d12ExecCommand::DrawIndirect {
                                    arg_buf_id,
                                    count_buf_id,
                                    ..
                                }
                                | D3d12ExecCommand::DrawIndexedIndirect {
                                    arg_buf_id,
                                    count_buf_id,
                                    ..
                                }
                                | D3d12ExecCommand::ExecuteIndirect {
                                    arg_buf_id,
                                    count_buf_id,
                                    ..
                                } if self
                                    .buffers
                                    .get(arg_buf_id)
                                    .is_some_and(|b| b.pending_write_stage2 != 0)
                                    || count_buf_id.is_some_and(|cid| {
                                        self.buffers
                                            .get(&cid)
                                            .is_some_and(|b| b.pending_write_stage2 != 0)
                                    }) =>
                                {
                                    need_buf_bar = true;
                                }
                                _ => {}
                            }
                        }

                        if !need_buf_bar {
                            if let Some(sri_id) = cur_shading_rate_image {
                                if self.vk_dev.supports_fragment_shading_rate_attachment()
                                && self.images.get(&sri_id).is_some_and(|img| {
                                    img.has_fsr_attachment_usage
                                        && (!img.is_uniform_layout(
                                            crate::vulkan::VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
                                        ) || img.pending_write_stage2 != 0)
                                })
                            {
                                need_buf_bar = true;
                            }
                            }
                        }
                        if (need_srv_bar || need_uav_bar || need_dsv_bar || need_buf_bar)
                            && in_render_pass
                        {
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_pass_breaks_by_barrier += 1;
                            }
                            rp_broken_continuation = true;
                            self.end_render_pass_and_prof(
                                vk_cmd,
                                &mut in_render_pass,
                                &mut active_occlusion_queries,
                                prof_rec,
                            );
                        }

                        rt_formats_scratch.clear();
                        rt_infos_scratch.clear();
                        let mut area_w = u32::MAX;
                        let mut area_h = u32::MAX;
                        let mut min_att_layers = u32::MAX;
                        let mut att_sample_count = 0u32;

                        if !in_render_pass {
                            let t_bar0 = if prof_on {
                                Some(std::time::Instant::now())
                            } else {
                                None
                            };
                            self.collect_pre_pass_hoist_into(
                                commands,
                                cmd_idx,
                                &cur_rtvs,
                                cur_dsv,
                                &cur_vbs,
                                cur_ib,
                                cur_predication,
                                &srv_only_scratch,
                                &uav_ids_scratch,
                                &buf_hazards_scratch,
                                &pending_rtv_clears,
                                &pending_dsv_clears,
                                &mut pre_pass_hoist_scratch,
                                &mut hoist_rt_ids_scratch,
                                &mut hoist_touched_ids_scratch,
                            );
                            let hoisted = &pre_pass_hoist_scratch;
                            barrier_batch_scratch.clear();
                            let pass_batch = &mut barrier_batch_scratch;
                            let hoisted_count = hoisted.eb_cmds.len() + hoisted.legacy_cmds.len();
                            if hoisted_count > 1 {
                                self.barrier_telemetry.consecutive_runs_coalesced += 1;
                            }
                            self.barrier_telemetry.input_barrier_commands += hoisted_count as u64;
                            for &j in &hoisted.eb_cmds {
                                if let D3d12ExecCommand::EnhancedBarriers(b_list) = &commands[j] {
                                    let (mut eb_batch, _) = self.prepare_enhanced_barriers(
                                        &mut enhanced_translator,
                                        queue_kind,
                                        b_list,
                                        &mut pending_qfots,
                                    );
                                    pass_batch
                                        .memory_barriers
                                        .append(&mut eb_batch.memory_barriers);
                                    pass_batch
                                        .buffer_barriers
                                        .append(&mut eb_batch.buffer_barriers);
                                    for ib in eb_batch.image_barriers.drain(..) {
                                        match append_image_barrier_coalescing(pass_batch, ib) {
                                            ImageAppendOutcome::ChainFolded => {
                                                self.barrier_telemetry.image_chain_folds += 1;
                                            }
                                            ImageAppendOutcome::Appended
                                            | ImageAppendOutcome::Merged => {}
                                            ImageAppendOutcome::ConflictMustFlush => {
                                                self.barrier_telemetry.conflict_flushes += 1;
                                                self.flush_barrier_batch(
                                                    vk_cmd,
                                                    queue_kind,
                                                    pass_batch,
                                                    &mut vk_barriers,
                                                );
                                                pass_batch.image_barriers.push(ib);
                                            }
                                        }
                                    }
                                }
                                hoisted_barrier_cmds.insert(j);
                            }
                            for &j in &hoisted.legacy_cmds {
                                if let D3d12ExecCommand::ResourceBarrier {
                                    resource_id,
                                    before,
                                    after,
                                } = &commands[j]
                                {
                                    self.queue_legacy_barrier_into_batch(
                                        pass_batch,
                                        &mut pending_qfots,
                                        queue_kind,
                                        *resource_id,
                                        *before,
                                        *after,
                                    );
                                }
                                hoisted_barrier_cmds.insert(j);
                            }
                            for &rid in srv_only_scratch.iter().chain(hoisted.srvs.iter()) {
                                let Some(is_depth) = self.images.get(&rid).map(|i| i.is_depth)
                                else {
                                    continue;
                                };
                                self.queue_image_transition_into_batch(
                                    pass_batch,
                                    &mut pending_qfots,
                                    rid,
                                    if is_depth {
                                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                    } else {
                                        super::ffi::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                    },
                                    None,
                                    None,
                                    queue_kind,
                                );
                            }
                            for &rid in &uav_ids_scratch {
                                self.queue_image_transition_into_batch(
                                    pass_batch,
                                    &mut pending_qfots,
                                    rid,
                                    super::ffi::VK_IMAGE_LAYOUT_GENERAL,
                                    None,
                                    None,
                                    queue_kind,
                                );
                            }
                            for rtv in &cur_rtvs {
                                self.queue_image_transition_into_batch(
                                    pass_batch,
                                    &mut pending_qfots,
                                    rtv.resource_id,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                    None,
                                    None,
                                    queue_kind,
                                );
                            }
                            if let Some(dsv) = cur_dsv {
                                let dsv_layout = if dsv_is_sampled_srv {
                                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                } else {
                                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                };
                                self.queue_image_transition_into_batch(
                                    pass_batch,
                                    &mut pending_qfots,
                                    dsv.resource_id,
                                    dsv_layout,
                                    None,
                                    None,
                                    queue_kind,
                                );
                            }
                            if let Some(sri_id) = cur_shading_rate_image {
                                if self.vk_dev.supports_fragment_shading_rate_attachment()
                                    && self
                                        .images
                                        .get(&sri_id)
                                        .is_some_and(|img| img.has_fsr_attachment_usage)
                                {
                                    self.queue_image_transition_into_batch(
                                    pass_batch,
                                    &mut pending_qfots,
                                    sri_id,
                                    crate::vulkan::VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
                                    Some(VkPipelineStageFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR),
                                    Some(VkAccessFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR),
                                    queue_kind,
                                );
                                }
                            }
                            if need_buf_bar || !hoisted.bufs_empty() {
                                let is_mesh_draw = matches!(
                                    command,
                                    D3d12ExecCommand::DispatchMesh { .. }
                                        | D3d12ExecCommand::DispatchMeshIndirect { .. }
                                );
                                let mut shader_dst_stage = VkPipelineStageFlags2::VERTEX_SHADER_BIT
                                    | VkPipelineStageFlags2::FRAGMENT_SHADER_BIT;
                                if is_mesh_draw && self.vk_dev.supports_mesh_shader() {
                                    shader_dst_stage = VkPipelineStageFlags2::MESH_SHADER_BIT_EXT
                                        | VkPipelineStageFlags2::FRAGMENT_SHADER_BIT;
                                    if self.vk_dev.supports_task_shader() {
                                        shader_dst_stage |=
                                            VkPipelineStageFlags2::TASK_SHADER_BIT_EXT;
                                    }
                                }
                                for &(id, is_uav) in &buf_hazards_scratch {
                                    let dst_access = if is_uav {
                                        VkAccessFlags2::SHADER_READ_BIT
                                            | VkAccessFlags2::SHADER_WRITE_BIT
                                    } else {
                                        VkAccessFlags2::SHADER_READ_BIT
                                            | VkAccessFlags2::UNIFORM_READ_BIT
                                    };
                                    self.queue_buffer_hazard_into_batch(
                                        pass_batch,
                                        id,
                                        shader_dst_stage,
                                        dst_access,
                                    );
                                }
                                for &id in &hoisted.ro_bufs {
                                    self.queue_buffer_hazard_into_batch(
                                        pass_batch,
                                        id,
                                        shader_dst_stage,
                                        VkAccessFlags2::SHADER_READ_BIT
                                            | VkAccessFlags2::UNIFORM_READ_BIT,
                                    );
                                }
                                if !matches!(
                                    command,
                                    D3d12ExecCommand::DispatchMesh { .. }
                                        | D3d12ExecCommand::DispatchMeshIndirect { .. }
                                ) {
                                    for &(vb_id, _, _) in cur_vbs.values() {
                                        self.queue_buffer_hazard_into_batch(
                                            pass_batch,
                                            vb_id,
                                            VkPipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT_BIT,
                                            VkAccessFlags2::VERTEX_ATTRIBUTE_READ_BIT,
                                        );
                                    }
                                }
                                for &vb_id in &hoisted.vbs {
                                    self.queue_buffer_hazard_into_batch(
                                        pass_batch,
                                        vb_id,
                                        VkPipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT_BIT,
                                        VkAccessFlags2::VERTEX_ATTRIBUTE_READ_BIT,
                                    );
                                }
                                if let Some((ib_id, _, _)) = cur_ib {
                                    self.queue_buffer_hazard_into_batch(
                                        pass_batch,
                                        ib_id,
                                        VkPipelineStageFlags2::INDEX_INPUT_BIT,
                                        VkAccessFlags2::INDEX_READ_BIT,
                                    );
                                }
                                for &ib_id in &hoisted.ibs {
                                    self.queue_buffer_hazard_into_batch(
                                        pass_batch,
                                        ib_id,
                                        VkPipelineStageFlags2::INDEX_INPUT_BIT,
                                        VkAccessFlags2::INDEX_READ_BIT,
                                    );
                                }
                                if self.vk_dev.supports_conditional_rendering() {
                                    if let Some((pred_id, _, _)) = cur_predication {
                                        self.queue_buffer_hazard_into_batch(
                                            pass_batch,
                                            pred_id,
                                            VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT,
                                            VkAccessFlags2::CONDITIONAL_RENDERING_READ_BIT_EXT,
                                        );
                                    }
                                    for &pred_id in &hoisted.preds {
                                        self.queue_buffer_hazard_into_batch(
                                            pass_batch,
                                            pred_id,
                                            VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT,
                                            VkAccessFlags2::CONDITIONAL_RENDERING_READ_BIT_EXT,
                                        );
                                    }
                                }
                                match command {
                                    D3d12ExecCommand::DispatchMeshIndirect {
                                        arg_buf_id,
                                        count_buf_id,
                                        ..
                                    }
                                    | D3d12ExecCommand::DrawIndirect {
                                        arg_buf_id,
                                        count_buf_id,
                                        ..
                                    }
                                    | D3d12ExecCommand::DrawIndexedIndirect {
                                        arg_buf_id,
                                        count_buf_id,
                                        ..
                                    }
                                    | D3d12ExecCommand::ExecuteIndirect {
                                        arg_buf_id,
                                        count_buf_id,
                                        ..
                                    } => {
                                        self.queue_buffer_hazard_into_batch(
                                            pass_batch,
                                            *arg_buf_id,
                                            VkPipelineStageFlags2::DRAW_INDIRECT_BIT,
                                            VkAccessFlags2::INDIRECT_COMMAND_READ_BIT,
                                        );
                                        if let Some(cid) = count_buf_id {
                                            self.queue_buffer_hazard_into_batch(
                                                pass_batch,
                                                *cid,
                                                VkPipelineStageFlags2::DRAW_INDIRECT_BIT,
                                                VkAccessFlags2::INDIRECT_COMMAND_READ_BIT,
                                            );
                                        }
                                    }
                                    _ => {}
                                }
                                for &ind_id in &hoisted.ind_bufs {
                                    self.queue_buffer_hazard_into_batch(
                                        pass_batch,
                                        ind_id,
                                        VkPipelineStageFlags2::DRAW_INDIRECT_BIT,
                                        VkAccessFlags2::INDIRECT_COMMAND_READ_BIT,
                                    );
                                }
                            }
                            if !pass_batch.is_empty() {
                                if let Some(prof) = self.profiler.as_mut() {
                                    prof.counters.draw_time_barriers +=
                                        pass_batch.total_barriers() as u64;
                                }
                                self.flush_barrier_batch(
                                    vk_cmd,
                                    queue_kind,
                                    pass_batch,
                                    &mut vk_barriers,
                                );
                                last_gfx_dset_key = None;
                                last_cmp_dset_key = None;
                            }
                            if let (Some(t), Some(prof)) = (t_bar0, self.profiler.as_mut()) {
                                prof.counters.cpu_barrier_ns += t.elapsed().as_nanos() as u64;
                            }
                        }

                        for (rtv_idx, rtv) in cur_rtvs.iter().enumerate() {
                            let rtv_id = rtv.resource_id;
                            let (base_fmt, is_mutable, w, h, base, bl, lc, sc_cnt) = {
                                let img = self.images.get(&rtv_id).ok_or_else(|| {
                                    AlError::invalid_input(
                                        "rhi::d3d12_vk_exec",
                                        format!("unknown RTV image {rtv_id}"),
                                    )
                                })?;
                                let base = rtv.mip_slice.min(img.mip_levels.saturating_sub(1));
                                let mw = (img.width >> base).max(1);
                                let mh = (img.height >> base).max(1);
                                let max_layers = if img.image_type == VK_IMAGE_TYPE_3D {
                                    (img.depth >> base).max(1)
                                } else {
                                    img.array_layers.max(1)
                                };
                                let bl = rtv.first_array_slice.min(max_layers.saturating_sub(1));
                                let avail = max_layers.saturating_sub(bl).max(1);
                                let lc = if rtv.array_size == 0 || rtv.array_size == u32::MAX {
                                    avail
                                } else {
                                    rtv.array_size.min(avail).max(1)
                                };
                                (
                                    img.vk_format,
                                    img.is_mutable,
                                    mw,
                                    mh,
                                    base,
                                    bl,
                                    lc,
                                    img.sample_count,
                                )
                            };
                            let override_vk_fmt = cur_rtv_format_overrides
                                .get(rtv_idx)
                                .copied()
                                .flatten()
                                .filter(|&dxgi| dxgi != 0)
                                .map(|dxgi| super::ffi::dxgi_to_vk_image_format(dxgi, false))
                                .filter(|&vk| is_mutable && vk != base_fmt && lc == 1);
                            let fmt = override_vk_fmt.unwrap_or(base_fmt);
                            att_sample_count = att_sample_count.max(sc_cnt);
                            let view = if override_vk_fmt.is_some() {
                                self.get_or_create_color_view_with_format_for_id(
                                    rtv_id,
                                    base,
                                    1,
                                    bl,
                                    lc,
                                    override_vk_fmt,
                                )?
                            } else {
                                self.get_or_create_layered_view_for_id(
                                    rtv_id,
                                    base,
                                    1,
                                    bl,
                                    lc,
                                    lc > 1,
                                    false,
                                )?
                            };
                            area_w = area_w.min(w);
                            area_h = area_h.min(h);
                            min_att_layers = min_att_layers.min(lc);
                            rt_formats_scratch.push(fmt);
                            let (load_op, clear_col) = if !in_render_pass {
                                if let Some(c) = pending_rtv_clears.remove(&(rtv_id, base, bl, lc))
                                {
                                    pending_discards.remove(&(rtv_id, base, bl, lc));
                                    (VK_ATTACHMENT_LOAD_OP_CLEAR, c)
                                } else if consume_pending_discard(
                                    &mut pending_discards,
                                    rtv_id,
                                    base,
                                    bl,
                                    lc,
                                ) {
                                    (VK_ATTACHMENT_LOAD_OP_DONT_CARE, [0.0; 4])
                                } else {
                                    (VK_ATTACHMENT_LOAD_OP_LOAD, [0.0; 4])
                                }
                            } else {
                                (VK_ATTACHMENT_LOAD_OP_LOAD, [0.0; 4])
                            };
                            rt_infos_scratch.push(VkRenderingAttachmentInfo {
                                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                                p_next: ptr::null(),
                                image_view: view,
                                image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                resolve_mode: 0,
                                resolve_image_view: 0,
                                resolve_image_layout: 0,
                                load_op,
                                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                                clear_value: VkClearValue {
                                    color: clear_color_value_for_vk_format(fmt, clear_col),
                                },
                            });
                        }
                        let mut depth_format = 0u32;
                        let (depth_att, stencil_att) = if let Some(dsv) = cur_dsv {
                            let dsv_id = dsv.resource_id;
                            let dsv_layout = if dsv_is_sampled_srv {
                                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                            } else {
                                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                            };
                            let (fmt, w, h, base, bl, lc, sc_cnt) = {
                                let img = self.images.get(&dsv_id).ok_or_else(|| {
                                    AlError::invalid_input(
                                        "rhi::d3d12_vk_exec",
                                        format!("unknown DSV image {dsv_id}"),
                                    )
                                })?;
                                let base = dsv.mip_slice.min(img.mip_levels.saturating_sub(1));
                                let mw = (img.width >> base).max(1);
                                let mh = (img.height >> base).max(1);
                                let max_layers = if img.image_type == VK_IMAGE_TYPE_3D {
                                    (img.depth >> base).max(1)
                                } else {
                                    img.array_layers.max(1)
                                };
                                let bl = dsv.first_array_slice.min(max_layers.saturating_sub(1));
                                let avail = max_layers.saturating_sub(bl).max(1);
                                let lc = if dsv.array_size == 0 || dsv.array_size == u32::MAX {
                                    avail
                                } else {
                                    dsv.array_size.min(avail).max(1)
                                };
                                (img.vk_format, mw, mh, base, bl, lc, img.sample_count)
                            };
                            att_sample_count = att_sample_count.max(sc_cnt);
                            let depth_view = self.get_or_create_aspect_layered_view_for_id(
                                dsv_id,
                                base,
                                1,
                                bl,
                                lc,
                                lc > 1,
                                false,
                                Some(VK_IMAGE_ASPECT_DEPTH_BIT),
                            )?;
                            let pending_dsv = if !in_render_pass && !dsv_is_sampled_srv {
                                pending_dsv_clears.remove(&(dsv_id, base, bl, lc))
                            } else {
                                None
                            };
                            let (d_load_op, s_load_op, clear_d, clear_s) =
                                if let Some((flags, d_val, s_val)) = pending_dsv {
                                    pending_discards.remove(&(dsv_id, base, bl, lc));
                                    let cd = (flags & 1) != 0 || flags == 0;
                                    let cs = (flags & 2) != 0 || flags == 0;
                                    (
                                        if cd {
                                            VK_ATTACHMENT_LOAD_OP_CLEAR
                                        } else {
                                            VK_ATTACHMENT_LOAD_OP_LOAD
                                        },
                                        if cs {
                                            VK_ATTACHMENT_LOAD_OP_CLEAR
                                        } else {
                                            VK_ATTACHMENT_LOAD_OP_LOAD
                                        },
                                        d_val,
                                        u32::from(s_val),
                                    )
                                } else if !in_render_pass
                                    && !dsv_is_sampled_srv
                                    && consume_pending_discard(
                                        &mut pending_discards,
                                        dsv_id,
                                        base,
                                        bl,
                                        lc,
                                    )
                                {
                                    (
                                        VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                        VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                        1.0,
                                        0,
                                    )
                                } else {
                                    (
                                        VK_ATTACHMENT_LOAD_OP_LOAD,
                                        VK_ATTACHMENT_LOAD_OP_LOAD,
                                        1.0,
                                        0,
                                    )
                                };
                            let stencil_att_info = if vk_format_has_stencil(fmt) {
                                let st_view = self.get_or_create_aspect_layered_view_for_id(
                                    dsv_id,
                                    base,
                                    1,
                                    bl,
                                    lc,
                                    lc > 1,
                                    false,
                                    Some(VK_IMAGE_ASPECT_STENCIL_BIT),
                                )?;
                                Some(VkRenderingAttachmentInfo {
                                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                                    p_next: ptr::null(),
                                    image_view: st_view,
                                    image_layout: dsv_layout,
                                    resolve_mode: 0,
                                    resolve_image_view: 0,
                                    resolve_image_layout: 0,
                                    load_op: s_load_op,
                                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                                    clear_value: VkClearValue {
                                        depth_stencil: [clear_d.to_bits(), clear_s],
                                    },
                                })
                            } else {
                                None
                            };
                            area_w = area_w.min(w);
                            area_h = area_h.min(h);
                            min_att_layers = min_att_layers.min(lc);
                            depth_format = fmt;
                            (
                                Some(VkRenderingAttachmentInfo {
                                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                                    p_next: ptr::null(),
                                    image_view: depth_view,
                                    image_layout: dsv_layout,
                                    resolve_mode: 0,
                                    resolve_image_view: 0,
                                    resolve_image_layout: 0,
                                    load_op: d_load_op,
                                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                                    clear_value: VkClearValue {
                                        depth_stencil: [clear_d.to_bits(), clear_s],
                                    },
                                }),
                                stencil_att_info,
                            )
                        } else {
                            (None, None)
                        };
                        if area_w == u32::MAX {
                            let (w, h) = attachmentless_render_area(&cur_viewports, &cur_scissors);
                            area_w = w;
                            area_h = h;
                        }
                        let pass_layers = if min_att_layers == u32::MAX {
                            1
                        } else {
                            min_att_layers.max(1)
                        };
                        if draw_view_mask != 0 && min_att_layers != u32::MAX {
                            let required_layers = u32::BITS - draw_view_mask.leading_zeros();
                            if min_att_layers < required_layers {
                                return Err(AlError::invalid_input(
                                "rhi::d3d12_vk_exec",
                                format!(
                                    "PSO {pso_id} multiview mask 0x{draw_view_mask:x} requires {required_layers} array layers, but bound attachment has only {min_att_layers}"
                                ),
                            ));
                            }
                        }

                        if !in_render_pass {
                            let t_rp0 = if prof_on {
                                Some(std::time::Instant::now())
                            } else {
                                None
                            };
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.render_passes += 1;
                            }
                            if let Some(pr) = prof_rec.as_mut() {
                                pr.begin_span(
                                    self.fns.cmd_write_timestamp,
                                    vk_cmd,
                                    ProfSpanKind::RenderPass {
                                        width: area_w,
                                        height: area_h,
                                        rt_count: rt_infos_scratch.len() as u32,
                                        has_dsv: depth_att.is_some(),
                                        draws: 0,
                                        continuation_after_break: rp_broken_continuation,
                                    },
                                );
                            }
                            rp_broken_continuation = false;
                            let fsr_att_info = if let Some(sri_id) = cur_shading_rate_image {
                                if self.vk_dev.supports_fragment_shading_rate_attachment() {
                                    let sri_dims = self.images.get(&sri_id).and_then(|img| {
                                        img.has_fsr_attachment_usage
                                            .then_some((img.width.max(1), img.height.max(1)))
                                    });
                                    if let Some((sri_w, sri_h)) = sri_dims {
                                        let (min_tx, max_tx, max_aspect) = self
                                            .vk_dev
                                            .fragment_shading_rate_attachment_texel_size_limits();
                                        if let Some(texel_size) = resolve_shading_rate_texel_size(
                                            area_w, area_h, sri_w, sri_h, min_tx, max_tx,
                                            max_aspect,
                                        ) {
                                            let sri_view = self
                                                .get_or_create_aspect_layered_view_for_id(
                                                    sri_id,
                                                    0,
                                                    1,
                                                    0,
                                                    1,
                                                    false,
                                                    false,
                                                    Some(VK_IMAGE_ASPECT_COLOR_BIT),
                                                )?;
                                            Some(super::ffi::VkRenderingFragmentShadingRateAttachmentInfoKHR {
                                            s_type: crate::vulkan::VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR,
                                            p_next: ptr::null(),
                                            image_view: sri_view,
                                            image_layout: crate::vulkan::VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
                                            shading_rate_attachment_texel_size: VkExtent2D {
                                                width: texel_size[0],
                                                height: texel_size[1],
                                            },
                                        })
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            let ri = VkRenderingInfo {
                            s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                            p_next: fsr_att_info.as_ref().map_or(ptr::null(), |info| {
                                (info as *const super::ffi::VkRenderingFragmentShadingRateAttachmentInfoKHR)
                                    .cast::<c_void>()
                            }),
                            flags: 0,
                            render_area: VkRect2D {
                                offset: [0, 0],
                                extent: [area_w, area_h],
                            },
                            layer_count: if draw_view_mask != 0 { 1 } else { pass_layers },
                            view_mask: draw_view_mask,
                            color_attachment_count: rt_infos_scratch.len() as u32,
                            p_color_attachments: if rt_infos_scratch.is_empty() {
                                ptr::null()
                            } else {
                                rt_infos_scratch.as_ptr()
                            },
                            p_depth_attachment: depth_att.as_ref().map_or(ptr::null(), |d| {
                                (d as *const VkRenderingAttachmentInfo).cast::<c_void>()
                            }),
                            p_stencil_attachment: stencil_att.as_ref().map_or(ptr::null(), |s| {
                                (s as *const VkRenderingAttachmentInfo).cast::<c_void>()
                            }),
                        };
                            self.end_active_outside_pass_queries(
                                vk_cmd,
                                in_render_pass,
                                &mut active_occlusion_queries,
                            );
                            unsafe { (self.vk_dev.device_fns().cmd_begin_rendering)(vk_cmd, &ri) };
                            in_render_pass = true;
                            cur_pass_view_mask = draw_view_mask;
                            self.flush_deferred_occlusion_queries_in_pass(
                                vk_cmd,
                                pre_reset_unused,
                                &mut deferred_occlusion_begins,
                                &mut active_occlusion_queries,
                            );
                            if let (Some(t), Some(prof)) = (t_rp0, self.profiler.as_mut()) {
                                prof.counters.cpu_render_pass_ns += t.elapsed().as_nanos() as u64;
                            }
                        } else if !deferred_occlusion_begins.is_empty() {
                            self.flush_deferred_occlusion_queries_in_pass(
                                vk_cmd,
                                pre_reset_unused,
                                &mut deferred_occlusion_begins,
                                &mut active_occlusion_queries,
                            );
                        }

                        let t_pso0 = if prof_on {
                            Some(std::time::Instant::now())
                        } else {
                            None
                        };
                        stride_scratch.clear();
                        for (&slot, &(_, _, stride)) in &cur_vbs {
                            stride_scratch.push((slot, stride));
                        }
                        let cur_ib_fmt = match command {
                            D3d12ExecCommand::DrawIndexedInstanced { .. }
                            | D3d12ExecCommand::DrawIndexedIndirect { .. }
                            | D3d12ExecCommand::ExecuteIndirect { .. } => cur_ib.map(|(_, _, f)| f),
                            _ => None,
                        };
                        let (
                            pipe,
                            pipe_layout,
                            set_layout,
                            binding_defs,
                            uses_push_descriptor,
                            pso_meta,
                        ) = self.get_or_create_graphics_pipeline_sorted(
                            *pso_id,
                            &stride_scratch,
                            cur_topology,
                            &rt_formats_scratch,
                            depth_format,
                            att_sample_count.max(1),
                            cur_ib_fmt,
                        )?;
                        if let (Some(t), Some(prof)) = (t_pso0, self.profiler.as_mut()) {
                            prof.counters.cpu_pso_lookup_ns += t.elapsed().as_nanos() as u64;
                        }

                        let with_count_fns = self
                            .fns
                            .cmd_set_viewport_with_count
                            .zip(self.fns.cmd_set_scissor_with_count);
                        let use_with_count = with_count_fns.is_some();
                        fill_multi_viewports_and_scissors(
                            &cur_viewports,
                            &cur_scissors,
                            area_w,
                            area_h,
                            max_active_viewports,
                            use_with_count,
                            &mut vk_vps_scratch,
                            &mut vk_scs_scratch,
                            &mut vp_keys_scratch,
                            &mut sc_keys_scratch,
                        );

                        unsafe {
                            let d = self.vk_dev.device_fns();
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.bind_pipeline += 1;
                                if last_gfx_pipe == pipe {
                                    prof.counters.bind_pipeline_skipped += 1;
                                }
                            }
                            if last_gfx_pipe != pipe {
                                last_gfx_pipe = pipe;
                                (d.cmd_bind_pipeline)(
                                    vk_cmd,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    pipe,
                                );
                            }
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.bind_viewport += 1;
                                if last_vps == vp_keys_scratch {
                                    prof.counters.bind_viewport_skipped += 1;
                                }
                            }
                            if last_vps != vp_keys_scratch {
                                last_vps.clear();
                                last_vps.extend_from_slice(&vp_keys_scratch);
                                if let Some((set_vp_wc, _)) = with_count_fns {
                                    (set_vp_wc)(
                                        vk_cmd,
                                        vk_vps_scratch.len() as u32,
                                        vk_vps_scratch.as_ptr(),
                                    );
                                } else {
                                    (d.cmd_set_viewport)(vk_cmd, 0, 1, vk_vps_scratch.as_ptr());
                                }
                            }
                            if let Some(prof) = self.profiler.as_mut() {
                                prof.counters.bind_scissor += 1;
                                if last_scs == sc_keys_scratch {
                                    prof.counters.bind_scissor_skipped += 1;
                                }
                            }
                            if last_scs != sc_keys_scratch {
                                last_scs.clear();
                                last_scs.extend_from_slice(&sc_keys_scratch);
                                if let Some((_, set_sc_wc)) = with_count_fns {
                                    (set_sc_wc)(
                                        vk_cmd,
                                        vk_scs_scratch.len() as u32,
                                        vk_scs_scratch.as_ptr(),
                                    );
                                } else {
                                    (d.cmd_set_scissor)(vk_cmd, 0, 1, vk_scs_scratch.as_ptr());
                                }
                            }
                            let lw = sanitize_line_width(
                                cur_line_width,
                                self.vk_dev.supports_wide_lines(),
                            );
                            let lw_key = lw.to_bits();
                            if last_line_width != Some(lw_key) {
                                last_line_width = Some(lw_key);
                                (self.fns.cmd_set_line_width)(vk_cmd, lw);
                            }
                            let desc_hit = !binding_defs.is_empty()
                                && super::descriptors::descriptors_match_cached(
                                    &last_gfx_dset_key,
                                    pipe_layout,
                                    bindings,
                                );
                            let pso_db = pso_meta.depth_bias;
                            let pso_db_clamp = pso_meta.depth_bias_clamp;
                            let pso_slope_db = pso_meta.slope_scaled_depth_bias;
                            let pso_uses_depth_bounds = pso_meta.depth_bounds_test_enable;
                            let need_extra_layout = !desc_hit
                                && !binding_defs.is_empty()
                                && (pso_meta.has_storage_image_kinds
                                    || pso_meta.has_binding_counts);
                            let (gfx_storage_kinds, gfx_binding_counts) = if need_extra_layout {
                                match self.gfx_pso_data.get(pso_id) {
                                    Some(d) => (
                                        if pso_meta.has_storage_image_kinds {
                                            Some(std::sync::Arc::clone(
                                                &d.layout.storage_image_kinds,
                                            ))
                                        } else {
                                            None
                                        },
                                        if pso_meta.has_binding_counts {
                                            Some(std::sync::Arc::clone(&d.layout.binding_counts))
                                        } else {
                                            None
                                        },
                                    ),
                                    None => (None, None),
                                }
                            } else {
                                (None, None)
                            };
                            let raw_bias =
                                cur_depth_bias.unwrap_or((pso_db, pso_db_clamp, pso_slope_db));
                            let (db_const, db_clamp, db_slope) = sanitize_depth_bias(
                                raw_bias.0,
                                raw_bias.1,
                                raw_bias.2,
                                self.vk_dev.supports_depth_bias_clamp(),
                            );
                            let bias_key =
                                [db_const.to_bits(), db_clamp.to_bits(), db_slope.to_bits()];
                            if last_depth_bias != Some(bias_key) {
                                last_depth_bias = Some(bias_key);
                                (self.fns.cmd_set_depth_bias)(vk_cmd, db_const, db_clamp, db_slope);
                            }
                            let blend_key = cur_blend_factor.map(f32::to_bits);
                            if last_blend != Some(blend_key) {
                                last_blend = Some(blend_key);
                                (self.fns.cmd_set_blend_constants)(
                                    vk_cmd,
                                    cur_blend_factor.as_ptr(),
                                );
                            }
                            if last_stencil_ref != Some(cur_stencil_ref) {
                                last_stencil_ref = Some(cur_stencil_ref);
                                (self.fns.cmd_set_stencil_reference)(
                                    vk_cmd,
                                    VK_STENCIL_FACE_FRONT_AND_BACK,
                                    cur_stencil_ref,
                                );
                            }
                            if let Some(set_fsr) = self.fns.cmd_set_fragment_shading_rate_khr {
                                if last_fsr != Some(cur_shading_rate) {
                                    last_fsr = Some(cur_shading_rate);
                                    let max_size =
                                        self.vk_dev.adapter_info().fragment_shading_rate_max_size;
                                    let (w, h) = super::ffi::d3d12_shading_rate_to_vk_extent(
                                        cur_shading_rate.0,
                                        cur_shading_rate.1,
                                        max_size,
                                    );
                                    let extent = VkExtent2D {
                                        width: w,
                                        height: h,
                                    };
                                    let non_trivial = self
                                        .vk_dev
                                        .supports_fragment_shading_rate_non_trivial_combiners();
                                    let combiners = [
                                        super::ffi::d3d12_shading_rate_combiner_to_vk(
                                            cur_shading_rate.2[0],
                                            self.vk_dev.supports_fragment_shading_rate_primitive(),
                                            non_trivial,
                                        ),
                                        super::ffi::d3d12_shading_rate_combiner_to_vk(
                                            cur_shading_rate.2[1],
                                            self.vk_dev.supports_fragment_shading_rate_attachment(),
                                            non_trivial,
                                        ),
                                    ];
                                    set_fsr(vk_cmd, &extent, combiners.as_ptr());
                                }
                            }
                            if self.vk_dev.supports_depth_bounds() && pso_uses_depth_bounds {
                                if let Some(set_db) = self.fns.cmd_set_depth_bounds {
                                    let lo = if cur_depth_bounds.0.is_finite() {
                                        cur_depth_bounds.0.clamp(0.0, 1.0)
                                    } else {
                                        0.0
                                    };
                                    let hi = if cur_depth_bounds.1.is_finite() {
                                        cur_depth_bounds.1.clamp(lo, 1.0)
                                    } else {
                                        1.0
                                    };
                                    let db_key = (lo.to_bits(), hi.to_bits());
                                    if last_depth_bounds != Some(db_key) {
                                        last_depth_bounds = Some(db_key);
                                        set_db(vk_cmd, lo, hi);
                                    }
                                }
                            } else {
                                // Binding a PSO without VK_DYNAMIC_STATE_DEPTH_BOUNDS invalidates
                                // prior dynamic depth bounds state per Vulkan spec.
                                last_depth_bounds = None;
                            }
                            if !matches!(
                                command,
                                D3d12ExecCommand::ExecuteIndirect { args, .. }
                                    if args.as_slice()
                                        != [D3d12ExecIndirectArg::DrawIndexedInstanced]
                            ) {
                                let t_desc0 = if prof_on {
                                    Some(std::time::Instant::now())
                                } else {
                                    None
                                };
                                self.bind_or_push_descriptors(
                                    vk_cmd,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    batch_pool,
                                    pipe_layout,
                                    set_layout,
                                    &binding_defs,
                                    gfx_storage_kinds.as_deref(),
                                    gfx_binding_counts.as_deref(),
                                    uses_push_descriptor,
                                    bindings,
                                    &mut desc_scratch,
                                    &mut dset_cache,
                                    &mut last_gfx_dset_key,
                                    &mut last_gfx_dset,
                                )?;
                                if let (Some(t), Some(prof)) = (t_desc0, self.profiler.as_mut()) {
                                    prof.counters.cpu_descriptor_ns +=
                                        t.elapsed().as_nanos() as u64;
                                }
                            }
                        }

                        if !matches!(
                            command,
                            D3d12ExecCommand::DispatchMesh { .. }
                                | D3d12ExecCommand::DispatchMeshIndirect { .. }
                        ) {
                            for (&slot, &(vb_id, vb_off, _)) in &cur_vbs {
                                if let Some(buf) = self.buffers.get(&vb_id) {
                                    let vb_key = (buf.buffer, vb_off);
                                    let already_bound =
                                        last_bound_vbs.get(&slot).copied() == Some(vb_key);
                                    if let Some(prof) = self.profiler.as_mut() {
                                        prof.counters.bind_vb += 1;
                                        if already_bound {
                                            prof.counters.bind_vb_skipped += 1;
                                        }
                                    }
                                    if !already_bound {
                                        last_bound_vbs.insert(slot, vb_key);
                                        unsafe {
                                            (self.vk_dev.device_fns().cmd_bind_vertex_buffers)(
                                                vk_cmd,
                                                slot,
                                                1,
                                                &buf.buffer,
                                                &vb_off,
                                            );
                                        }
                                    }
                                }
                            }
                        }

                        let pred_active = if let (
                            Some((pred_buf_id, pred_off, pred_op)),
                            Some(begin_cr),
                            Some(end_cr),
                        ) = (
                            cur_predication,
                            self.fns.cmd_begin_conditional_rendering_ext,
                            self.fns.cmd_end_conditional_rendering_ext,
                        ) {
                            if let Some(pred_buf) = self.buffers.get(&pred_buf_id) {
                                if let Some((aligned_off, cr_flags)) =
                                    resolve_conditional_rendering_params(
                                        pred_off,
                                        pred_buf.size_bytes,
                                        pred_op,
                                    )
                                {
                                    let info = VkConditionalRenderingBeginInfoEXT {
                                        s_type:
                                            VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
                                        p_next: ptr::null(),
                                        buffer: pred_buf.buffer,
                                        offset: aligned_off,
                                        flags: cr_flags,
                                    };
                                    unsafe { begin_cr(vk_cmd, &info) };
                                    Some(end_cr)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        match command {
                            D3d12ExecCommand::DrawInstanced {
                                vertex_count,
                                instance_count,
                                first_vertex,
                                first_instance,
                                ..
                            } => unsafe {
                                (self.vk_dev.device_fns().cmd_draw)(
                                    vk_cmd,
                                    *vertex_count,
                                    (*instance_count).max(1),
                                    *first_vertex,
                                    *first_instance,
                                );
                            },
                            D3d12ExecCommand::DrawIndexedInstanced {
                                index_count,
                                instance_count,
                                first_index,
                                vertex_offset,
                                first_instance,
                                ..
                            } => {
                                if let Some((ib_id, ib_off, ib_fmt)) = cur_ib {
                                    if let Some(buf) = self.buffers.get(&ib_id) {
                                        let idx_ty = if ib_fmt == 42 {
                                            VK_INDEX_TYPE_UINT32
                                        } else {
                                            VK_INDEX_TYPE_UINT16
                                        };
                                        unsafe {
                                            let d = self.vk_dev.device_fns();
                                            let ib_key = (buf.buffer, ib_off, idx_ty);
                                            if let Some(prof) = self.profiler.as_mut() {
                                                prof.counters.bind_ib += 1;
                                                if last_bound_ib == Some(ib_key) {
                                                    prof.counters.bind_ib_skipped += 1;
                                                }
                                            }
                                            if last_bound_ib != Some(ib_key) {
                                                last_bound_ib = Some(ib_key);
                                                (d.cmd_bind_index_buffer)(
                                                    vk_cmd, buf.buffer, ib_off, idx_ty,
                                                );
                                            }
                                            (d.cmd_draw_indexed)(
                                                vk_cmd,
                                                *index_count,
                                                (*instance_count).max(1),
                                                *first_index,
                                                *vertex_offset,
                                                *first_instance,
                                            );
                                        }
                                    }
                                }
                            }
                            D3d12ExecCommand::DrawIndirect {
                                arg_buf_id,
                                arg_offset,
                                count_buf_id,
                                count_offset,
                                max_count,
                                stride,
                                ..
                            } => {
                                self.record_draw_indirect(
                                    vk_cmd,
                                    *arg_buf_id,
                                    *arg_offset,
                                    *count_buf_id,
                                    *count_offset,
                                    *max_count,
                                    *stride,
                                );
                            }
                            D3d12ExecCommand::DrawIndexedIndirect {
                                arg_buf_id,
                                arg_offset,
                                count_buf_id,
                                count_offset,
                                max_count,
                                stride,
                                ..
                            } => {
                                self.record_draw_indexed_indirect(
                                    vk_cmd,
                                    cur_ib,
                                    &mut last_bound_ib,
                                    *arg_buf_id,
                                    *arg_offset,
                                    *count_buf_id,
                                    *count_offset,
                                    *max_count,
                                    *stride,
                                );
                            }
                            D3d12ExecCommand::ExecuteIndirect {
                                pso_id,
                                bindings,
                                args,
                                arg_buf_id,
                                arg_offset,
                                count_buf_id,
                                count_offset,
                                max_count,
                                stride,
                            } => {
                                // Route pure `[DrawIndexedInstanced]` signatures directly to GPU
                                // vkCmdDrawIndexedIndirect(Count) so device-local GPU-written
                                // indirect argument buffers work without CPU map/readback.
                                if args.as_slice() == [D3d12ExecIndirectArg::DrawIndexedInstanced] {
                                    self.record_draw_indexed_indirect(
                                        vk_cmd,
                                        cur_ib,
                                        &mut last_bound_ib,
                                        *arg_buf_id,
                                        *arg_offset,
                                        *count_buf_id,
                                        *count_offset,
                                        *max_count,
                                        *stride,
                                    );
                                } else {
                                    last_gfx_dset_key = None;
                                    let (ei_storage_kinds, ei_binding_counts) = match self
                                        .gfx_pso_data
                                        .get(pso_id)
                                    {
                                        Some(d) => (
                                            Some(std::sync::Arc::clone(
                                                &d.layout.storage_image_kinds,
                                            )),
                                            Some(std::sync::Arc::clone(&d.layout.binding_counts)),
                                        ),
                                        None => (None, None),
                                    };
                                    let emitted = self.record_execute_indirect_multi_arg(
                                        vk_cmd,
                                        batch_pool,
                                        pipe_layout,
                                        set_layout,
                                        &binding_defs,
                                        ei_storage_kinds.as_deref(),
                                        ei_binding_counts.as_deref(),
                                        uses_push_descriptor,
                                        bindings,
                                        args,
                                        cur_ib,
                                        &mut last_bound_ib,
                                        *arg_buf_id,
                                        *arg_offset,
                                        *count_buf_id,
                                        *count_offset,
                                        *max_count,
                                        *stride,
                                        &mut desc_scratch,
                                        &mut dset_cache,
                                        &mut last_gfx_dset,
                                    )?;
                                    draw_calls += emitted.saturating_sub(1);
                                }
                            }
                            D3d12ExecCommand::DispatchMesh { x, y, z, .. } => {
                                super::mesh::record_draw_mesh_tasks(self, vk_cmd, *x, *y, *z)?;
                            }
                            D3d12ExecCommand::DispatchMeshIndirect {
                                arg_buf_id,
                                arg_offset,
                                count_buf_id,
                                count_offset,
                                draw_count,
                                stride,
                                ..
                            } => {
                                if let Some(cid) = count_buf_id {
                                    super::mesh::record_draw_mesh_tasks_indirect_count(
                                        self,
                                        vk_cmd,
                                        *arg_buf_id,
                                        *arg_offset,
                                        *cid,
                                        *count_offset,
                                        *draw_count,
                                        *stride,
                                    )?;
                                } else {
                                    super::mesh::record_draw_mesh_tasks_indirect(
                                        self,
                                        vk_cmd,
                                        *arg_buf_id,
                                        *arg_offset,
                                        *draw_count,
                                        *stride,
                                    )?;
                                }
                            }
                            _ => unreachable!(),
                        }
                        if let Some(end_cr) = pred_active {
                            unsafe { end_cr(vk_cmd) };
                        }
                        for rtv in &cur_rtvs {
                            if let Some(img) = self.images.get_mut(&rtv.resource_id) {
                                img.pending_write_stage2 |=
                                    VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT.0;
                                img.pending_write_access2 |=
                                    VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT.0;
                            }
                        }
                        let mut gfx_uav_stage = VkPipelineStageFlags2::VERTEX_SHADER_BIT
                            | VkPipelineStageFlags2::FRAGMENT_SHADER_BIT;
                        if matches!(
                            command,
                            D3d12ExecCommand::DispatchMesh { .. }
                                | D3d12ExecCommand::DispatchMeshIndirect { .. }
                        ) && self.vk_dev.supports_mesh_shader()
                        {
                            gfx_uav_stage = VkPipelineStageFlags2::MESH_SHADER_BIT_EXT
                                | VkPipelineStageFlags2::FRAGMENT_SHADER_BIT;
                            if self.vk_dev.supports_task_shader() {
                                gfx_uav_stage |= VkPipelineStageFlags2::TASK_SHADER_BIT_EXT;
                            }
                        }
                        self.mark_shader_uav_writes(bindings, gfx_uav_stage.0);
                        if !matches!(
                            command,
                            D3d12ExecCommand::DispatchMesh { .. }
                                | D3d12ExecCommand::DispatchMeshIndirect { .. }
                        ) {
                            for &(vb_id, _, _) in cur_vbs.values() {
                                self.mark_buffer_read_stage2(
                                    vb_id,
                                    VkPipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT_BIT.0,
                                );
                            }
                        }
                        if matches!(
                            command,
                            D3d12ExecCommand::DrawIndexedInstanced { .. }
                                | D3d12ExecCommand::DrawIndexedIndirect { .. }
                                | D3d12ExecCommand::ExecuteIndirect { .. }
                        ) {
                            if let Some((ib_id, _, _)) = cur_ib {
                                self.mark_buffer_read_stage2(
                                    ib_id,
                                    VkPipelineStageFlags2::INDEX_INPUT_BIT.0,
                                );
                            }
                        }
                        if self.vk_dev.supports_conditional_rendering() {
                            if let Some((pred_id, _, _)) = cur_predication {
                                self.mark_buffer_read_stage2(
                                    pred_id,
                                    VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT.0,
                                );
                            }
                        }
                        if let D3d12ExecCommand::DrawIndirect {
                            arg_buf_id,
                            count_buf_id,
                            ..
                        }
                        | D3d12ExecCommand::DrawIndexedIndirect {
                            arg_buf_id,
                            count_buf_id,
                            ..
                        }
                        | D3d12ExecCommand::DispatchMeshIndirect {
                            arg_buf_id,
                            count_buf_id,
                            ..
                        } = command
                        {
                            self.mark_buffer_read_stage2(
                                *arg_buf_id,
                                VkPipelineStageFlags2::DRAW_INDIRECT_BIT.0,
                            );
                            if let Some(cid) = count_buf_id {
                                self.mark_buffer_read_stage2(
                                    *cid,
                                    VkPipelineStageFlags2::DRAW_INDIRECT_BIT.0,
                                );
                            }
                        }
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.draws += 1;
                        }
                        if let Some(pr) = prof_rec.as_mut() {
                            pr.mark_rp_draw();
                        }
                        draw_calls += 1;
                        wrote_gpu_work = true;
                    }
                    D3d12ExecCommand::ExecuteBundle(bundle_cmds) => {
                        if !bundle_cmds.is_empty() {
                            let mut flat_cmds: Vec<&D3d12ExecCommand> = Vec::new();
                            flatten_bundle_commands(bundle_cmds, &mut flat_cmds);
                            if !flat_cmds.is_empty() {
                                if in_render_pass {
                                    rp_broken_continuation = true;
                                    self.end_render_pass_and_prof(
                                        vk_cmd,
                                        &mut in_render_pass,
                                        &mut active_occlusion_queries,
                                        prof_rec,
                                    );
                                }
                                let res = self.execute_bundle_secondary(
                                    vk_cmd,
                                    queue_kind,
                                    cmd_pool,
                                    batch_pool,
                                    &flat_cmds,
                                    &cur_rtvs,
                                    &cur_rtv_format_overrides,
                                    cur_dsv,
                                    &mut cur_viewports,
                                    &mut cur_scissors,
                                    &mut cur_shading_rate,
                                    &mut cur_depth_bounds,
                                    &mut cur_depth_bias,
                                    &mut cur_line_width,
                                    &mut cur_stencil_ref,
                                    &mut cur_blend_factor,
                                    &mut cur_topology,
                                    &mut cur_vbs,
                                    &mut cur_ib,
                                    &mut cur_predication,
                                    max_active_viewports,
                                    &mut pending_qfots,
                                    &mut pending_rtv_clears,
                                    &mut pending_dsv_clears,
                                    &mut pending_discards,
                                    &mut desc_scratch,
                                    &mut dset_cache,
                                    secondary_cmds,
                                    &mut vk_barriers,
                                );
                                let bundle_draws = match res {
                                    Ok(n) => n,
                                    Err(e) => {
                                        for sec in secondary_cmds.drain(..) {
                                            self.vk_dev.free_cmd_in_pool(cmd_pool, sec);
                                        }
                                        return Err(e);
                                    }
                                };
                                draw_calls += bundle_draws;
                                if bundle_draws > 0 {
                                    wrote_gpu_work = true;
                                }
                                // Secondary command buffer execution invalidates primary dynamic state
                                // and bound pipeline/descriptor/vertex/index state per Vulkan spec.
                                last_gfx_pipe = VK_NULL_HANDLE;
                                last_vps.clear();
                                last_scs.clear();
                                last_blend = None;
                                last_depth_bias = None;
                                last_line_width = None;
                                last_stencil_ref = None;
                                last_fsr = None;
                                last_depth_bounds = None;
                                last_gfx_dset = (VK_NULL_HANDLE, VK_NULL_HANDLE);
                                last_gfx_dset_key = None;
                                last_bound_vbs.clear();
                                last_bound_ib = None;
                            }
                        }
                    }
                }
                cmd_idx += 1;
            }
        }

        self.end_render_pass_and_prof(
            vk_cmd,
            &mut in_render_pass,
            &mut active_occlusion_queries,
            prof_rec,
        );
        self.end_active_outside_pass_queries(vk_cmd, in_render_pass, &mut active_occlusion_queries);
        self.flush_all_pending_clears(
            vk_cmd,
            queue_kind,
            &mut pending_qfots,
            &mut pending_rtv_clears,
            &mut pending_dsv_clears,
            &mut vk_barriers,
            &mut wrote_gpu_work,
        );
        if enhanced_translator.pending_split_count() > 0 {
            let mut batch = enhanced_translator.flush_pending_splits();
            let vk_to_id = self
                .images
                .iter()
                .map(|(&id, img)| (img.image, id))
                .collect();
            self.flush_translated_barrier_batch(
                vk_cmd,
                queue_kind,
                &mut batch,
                &vk_to_id,
                &mut pending_qfots,
                &mut vk_barriers,
            );
        }
        sc.cur_rtvs = cur_rtvs;
        sc.cur_rtv_format_overrides = cur_rtv_format_overrides;
        sc.deferred_occlusion_begins = deferred_occlusion_begins;
        sc.active_occlusion_queries = active_occlusion_queries;
        sc.cur_viewports = cur_viewports;
        sc.cur_scissors = cur_scissors;
        sc.cur_vbs = cur_vbs;
        sc.clear_staging_cache = clear_staging_cache;
        sc.last_vps = last_vps;
        sc.last_scs = last_scs;
        sc.vk_vps_scratch = vk_vps_scratch;
        sc.vk_scs_scratch = vk_scs_scratch;
        sc.vp_keys_scratch = vp_keys_scratch;
        sc.sc_keys_scratch = sc_keys_scratch;
        sc.desc_scratch = desc_scratch;
        sc.dset_cache = dset_cache;
        sc.last_bound_vbs = last_bound_vbs;
        sc.pending_rtv_clears = pending_rtv_clears;
        sc.pending_dsv_clears = pending_dsv_clears;
        sc.pending_discards = pending_discards;
        sc.srv_ids_scratch = srv_ids_scratch;
        sc.uav_ids_scratch = uav_ids_scratch;
        sc.srv_only_scratch = srv_only_scratch;
        sc.buf_hazards_scratch = buf_hazards_scratch;
        sc.rt_formats_scratch = rt_formats_scratch;
        sc.rt_infos_scratch = rt_infos_scratch;
        sc.stride_scratch = stride_scratch;
        sc.hoisted_barrier_cmds = hoisted_barrier_cmds;
        sc.barrier_batch_scratch = barrier_batch_scratch;
        sc.barrier_sub_batch_scratch = barrier_sub_batch_scratch;
        sc.pre_pass_hoist_scratch = pre_pass_hoist_scratch;
        sc.hoist_rt_ids_scratch = hoist_rt_ids_scratch;
        sc.hoist_touched_ids_scratch = hoist_touched_ids_scratch;
        sc.reset_query_scratch = reset_query_scratch;
        Ok((
            draw_calls,
            compute_dispatches,
            vk_barriers,
            pending_query_resolves,
            pending_qfots,
        ))
    }

    /// Flattens and executes a D3D12 command bundle inside a dedicated primary dynamic rendering
    /// pass carrying `VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT`, backed by a real
    /// `VK_COMMAND_BUFFER_LEVEL_SECONDARY` command buffer with
    /// `VkCommandBufferInheritanceRenderingInfo`.
    #[allow(clippy::too_many_arguments)]
    fn execute_bundle_secondary(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        cmd_pool: VkCommandPool,
        batch_pool: &mut super::descriptors::BatchDescPoolState,
        flat_cmds: &[&D3d12ExecCommand],
        cur_rtvs: &[D3d12ExecRenderTarget],
        cur_rtv_format_overrides: &[Option<u32>],
        cur_dsv: Option<D3d12ExecRenderTarget>,
        cur_viewports: &mut Vec<[f32; 6]>,
        cur_scissors: &mut Vec<[i32; 4]>,
        cur_shading_rate: &mut (u32, u32, [u32; 2]),
        cur_depth_bounds: &mut (f32, f32),
        cur_depth_bias: &mut Option<(f32, f32, f32)>,
        cur_line_width: &mut f32,
        cur_stencil_ref: &mut u32,
        cur_blend_factor: &mut [f32; 4],
        cur_topology: &mut u32,
        cur_vbs: &mut BTreeMap<u32, (u64, u64, u32)>,
        cur_ib: &mut Option<(u64, u64, u32)>,
        cur_predication: &mut Option<(u64, u64, u32)>,
        max_active_viewports: usize,
        pending_qfots: &mut Vec<PendingImageQfot>,
        pending_rtv_clears: &mut BTreeMap<ClearSubresourceKey, [f32; 4]>,
        pending_dsv_clears: &mut BTreeMap<ClearSubresourceKey, PendingDsvClear>,
        pending_discards: &mut BTreeSet<ClearSubresourceKey>,
        desc_scratch: &mut DescriptorWriteScratch,
        dset_cache: &mut BatchDsetCache,
        secondary_cmds: &mut Vec<VkCommandBuffer>,
        vk_barriers: &mut usize,
    ) -> Result<usize, AlError> {
        let mut srv_ids: Vec<u64> = Vec::new();
        let mut uav_ids: Vec<u64> = Vec::new();
        let mut buf_hazards: Vec<(u64, bool)> = Vec::new();
        for &(vb_id, _, _) in cur_vbs.values() {
            buf_hazards.push((vb_id, false));
        }
        if let Some((ib_id, _, _)) = *cur_ib {
            buf_hazards.push((ib_id, false));
        }
        if let Some((pred_id, _, _)) = *cur_predication {
            if pred_id != 0 {
                buf_hazards.push((pred_id, false));
            }
        }
        for cmd in flat_cmds {
            match cmd {
                D3d12ExecCommand::SetVertexBuffers { views, .. } => {
                    for &(vb_id, _, _) in views {
                        buf_hazards.push((vb_id, false));
                    }
                }
                D3d12ExecCommand::SetIndexBuffer(Some((ib_id, _, _))) => {
                    buf_hazards.push((*ib_id, false));
                }
                D3d12ExecCommand::SetPredication { buffer_res_id, .. } if *buffer_res_id != 0 => {
                    buf_hazards.push((*buffer_res_id, false));
                }
                D3d12ExecCommand::DrawInstanced { bindings, .. }
                | D3d12ExecCommand::DrawIndexedInstanced { bindings, .. }
                | D3d12ExecCommand::DrawIndirect { bindings, .. }
                | D3d12ExecCommand::DrawIndexedIndirect { bindings, .. }
                | D3d12ExecCommand::ExecuteIndirect { bindings, .. }
                | D3d12ExecCommand::DispatchMesh { bindings, .. }
                | D3d12ExecCommand::DispatchMeshIndirect { bindings, .. } => {
                    for_each_srv_texture_id(bindings, |id| srv_ids.push(id));
                    for_each_storage_image_id(bindings, |id| uav_ids.push(id));
                    for_each_srv_and_uav_buffer_ids(bindings, |id, is_uav| {
                        buf_hazards.push((id, is_uav));
                    });
                    if let D3d12ExecCommand::DrawIndirect {
                        arg_buf_id,
                        count_buf_id,
                        ..
                    }
                    | D3d12ExecCommand::DrawIndexedIndirect {
                        arg_buf_id,
                        count_buf_id,
                        ..
                    }
                    | D3d12ExecCommand::ExecuteIndirect {
                        arg_buf_id,
                        count_buf_id,
                        ..
                    }
                    | D3d12ExecCommand::DispatchMeshIndirect {
                        arg_buf_id,
                        count_buf_id,
                        ..
                    } = cmd
                    {
                        buf_hazards.push((*arg_buf_id, false));
                        if let Some(cid) = count_buf_id {
                            buf_hazards.push((*cid, false));
                        }
                    }
                }
                _ => {}
            }
        }
        let srv_only: Vec<u64> = srv_ids
            .iter()
            .copied()
            .filter(|id| !uav_ids.contains(id))
            .collect();
        let dsv_is_sampled_srv = cur_dsv.is_some_and(|dsv| srv_only.contains(&dsv.resource_id));

        // Flush any pending clears on non-bound textures referenced as SRV/UAV by the bundle.
        let mut dummy_wrote = false;
        if !pending_rtv_clears.is_empty() || !pending_dsv_clears.is_empty() {
            for &id in srv_only.iter().chain(uav_ids.iter()) {
                let is_bound_rtv = cur_rtvs.iter().any(|r| r.resource_id == id);
                let is_bound_dsv = cur_dsv.is_some_and(|d| d.resource_id == id);
                if !is_bound_rtv && (!is_bound_dsv || srv_only.contains(&id)) {
                    self.flush_pending_clears_for_id(
                        vk_cmd,
                        queue_kind,
                        id,
                        pending_qfots,
                        pending_rtv_clears,
                        pending_dsv_clears,
                        vk_barriers,
                        &mut dummy_wrote,
                    );
                }
            }
        }

        // Emit all image/buffer barriers on the PRIMARY command buffer before beginning the
        // secondary-contents dynamic rendering pass.
        let mut batch = TranslatedBarrierBatch::default();
        for &rid in &srv_only {
            let Some(is_depth) = self.images.get(&rid).map(|i| i.is_depth) else {
                continue;
            };
            self.queue_image_transition_into_batch(
                &mut batch,
                pending_qfots,
                rid,
                if is_depth {
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else {
                    super::ffi::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                },
                None,
                None,
                queue_kind,
            );
        }
        for &rid in &uav_ids {
            self.queue_image_transition_into_batch(
                &mut batch,
                pending_qfots,
                rid,
                super::ffi::VK_IMAGE_LAYOUT_GENERAL,
                None,
                None,
                queue_kind,
            );
        }
        for rtv in cur_rtvs {
            self.queue_image_transition_into_batch(
                &mut batch,
                pending_qfots,
                rtv.resource_id,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                Some(VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT),
                Some(
                    VkAccessFlags2::COLOR_ATTACHMENT_READ_BIT
                        | VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT,
                ),
                queue_kind,
            );
        }
        if let Some(dsv) = cur_dsv {
            if !dsv_is_sampled_srv {
                self.queue_image_transition_into_batch(
                    &mut batch,
                    pending_qfots,
                    dsv.resource_id,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    Some(
                        VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT
                            | VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT,
                    ),
                    Some(
                        VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
                            | VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                    ),
                    queue_kind,
                );
            }
        }
        let mut seen_bufs: super::FxHashSet<u64> = super::FxHashSet::default();
        for &(bid, is_uav) in &buf_hazards {
            if seen_bufs.insert(bid) {
                if is_uav {
                    self.queue_buffer_hazard_into_batch(
                        &mut batch,
                        bid,
                        VkPipelineStageFlags2::VERTEX_SHADER_BIT
                            | VkPipelineStageFlags2::FRAGMENT_SHADER_BIT,
                        VkAccessFlags2::SHADER_READ_BIT | VkAccessFlags2::SHADER_WRITE_BIT,
                    );
                } else {
                    self.queue_buffer_hazard_into_batch(
                        &mut batch,
                        bid,
                        VkPipelineStageFlags2::VERTEX_INPUT_BIT
                            | VkPipelineStageFlags2::DRAW_INDIRECT_BIT
                            | VkPipelineStageFlags2::VERTEX_SHADER_BIT
                            | VkPipelineStageFlags2::FRAGMENT_SHADER_BIT,
                        VkAccessFlags2::VERTEX_ATTRIBUTE_READ_BIT
                            | VkAccessFlags2::INDEX_READ_BIT
                            | VkAccessFlags2::INDIRECT_COMMAND_READ_BIT
                            | VkAccessFlags2::SHADER_READ_BIT,
                    );
                }
            }
        }
        self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, vk_barriers);

        // Build primary dynamic rendering attachment infos & matching inheritance formats.
        let mut rt_formats: Vec<u32> = Vec::with_capacity(cur_rtvs.len());
        let mut rt_infos: Vec<VkRenderingAttachmentInfo> = Vec::with_capacity(cur_rtvs.len());
        let mut area_w = u32::MAX;
        let mut area_h = u32::MAX;
        let mut min_att_layers = u32::MAX;
        let mut att_sample_count = 0u32;

        for (rtv_idx, rtv) in cur_rtvs.iter().enumerate() {
            let rtv_id = rtv.resource_id;
            let (base_fmt, is_mutable, w, h, base, bl, lc, sc_cnt) = {
                let img = self.images.get(&rtv_id).ok_or_else(|| {
                    AlError::invalid_input(
                        "rhi::d3d12_vk_exec",
                        format!("unknown RTV image {rtv_id}"),
                    )
                })?;
                let base = rtv.mip_slice.min(img.mip_levels.saturating_sub(1));
                let mw = (img.width >> base).max(1);
                let mh = (img.height >> base).max(1);
                let max_layers = if img.image_type == VK_IMAGE_TYPE_3D {
                    (img.depth >> base).max(1)
                } else {
                    img.array_layers.max(1)
                };
                let bl = rtv.first_array_slice.min(max_layers.saturating_sub(1));
                let avail = max_layers.saturating_sub(bl).max(1);
                let lc = if rtv.array_size == 0 || rtv.array_size == u32::MAX {
                    avail
                } else {
                    rtv.array_size.min(avail).max(1)
                };
                (
                    img.vk_format,
                    img.is_mutable,
                    mw,
                    mh,
                    base,
                    bl,
                    lc,
                    img.sample_count,
                )
            };
            let override_vk_fmt = cur_rtv_format_overrides
                .get(rtv_idx)
                .copied()
                .flatten()
                .filter(|&dxgi| dxgi != 0)
                .map(|dxgi| super::ffi::dxgi_to_vk_image_format(dxgi, false))
                .filter(|&vk| is_mutable && vk != base_fmt && lc == 1);
            let fmt = override_vk_fmt.unwrap_or(base_fmt);
            att_sample_count = att_sample_count.max(sc_cnt);
            let view = if override_vk_fmt.is_some() {
                self.get_or_create_color_view_with_format_for_id(
                    rtv_id,
                    base,
                    1,
                    bl,
                    lc,
                    override_vk_fmt,
                )?
            } else {
                self.get_or_create_layered_view_for_id(rtv_id, base, 1, bl, lc, lc > 1, false)?
            };
            area_w = area_w.min(w);
            area_h = area_h.min(h);
            min_att_layers = min_att_layers.min(lc);
            rt_formats.push(fmt);
            let (load_op, clear_col) =
                if let Some(c) = pending_rtv_clears.remove(&(rtv_id, base, bl, lc)) {
                    pending_discards.remove(&(rtv_id, base, bl, lc));
                    (VK_ATTACHMENT_LOAD_OP_CLEAR, c)
                } else if consume_pending_discard(pending_discards, rtv_id, base, bl, lc) {
                    (VK_ATTACHMENT_LOAD_OP_DONT_CARE, [0.0; 4])
                } else {
                    (VK_ATTACHMENT_LOAD_OP_LOAD, [0.0; 4])
                };
            rt_infos.push(VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: view,
                image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                resolve_mode: 0,
                resolve_image_view: 0,
                resolve_image_layout: 0,
                load_op,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                clear_value: VkClearValue {
                    color: clear_color_value_for_vk_format(fmt, clear_col),
                },
            });
        }
        let mut depth_format = 0u32;
        let mut stencil_format = 0u32;
        let (depth_att, stencil_att) = if let Some(dsv) = cur_dsv {
            let dsv_id = dsv.resource_id;
            let dsv_layout = if dsv_is_sampled_srv {
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
            } else {
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            };
            let (fmt, w, h, base, bl, lc, sc_cnt) = {
                let img = self.images.get(&dsv_id).ok_or_else(|| {
                    AlError::invalid_input(
                        "rhi::d3d12_vk_exec",
                        format!("unknown DSV image {dsv_id}"),
                    )
                })?;
                let base = dsv.mip_slice.min(img.mip_levels.saturating_sub(1));
                let mw = (img.width >> base).max(1);
                let mh = (img.height >> base).max(1);
                let max_layers = if img.image_type == VK_IMAGE_TYPE_3D {
                    (img.depth >> base).max(1)
                } else {
                    img.array_layers.max(1)
                };
                let bl = dsv.first_array_slice.min(max_layers.saturating_sub(1));
                let avail = max_layers.saturating_sub(bl).max(1);
                let lc = if dsv.array_size == 0 || dsv.array_size == u32::MAX {
                    avail
                } else {
                    dsv.array_size.min(avail).max(1)
                };
                (img.vk_format, mw, mh, base, bl, lc, img.sample_count)
            };
            att_sample_count = att_sample_count.max(sc_cnt);
            let depth_view = self.get_or_create_aspect_layered_view_for_id(
                dsv_id,
                base,
                1,
                bl,
                lc,
                lc > 1,
                false,
                Some(VK_IMAGE_ASPECT_DEPTH_BIT),
            )?;
            let pending_dsv = if !dsv_is_sampled_srv {
                pending_dsv_clears.remove(&(dsv_id, base, bl, lc))
            } else {
                None
            };
            let (d_load_op, s_load_op, clear_d, clear_s) =
                if let Some((flags, d_val, s_val)) = pending_dsv {
                    pending_discards.remove(&(dsv_id, base, bl, lc));
                    let cd = (flags & 1) != 0 || flags == 0;
                    let cs = (flags & 2) != 0 || flags == 0;
                    (
                        if cd {
                            VK_ATTACHMENT_LOAD_OP_CLEAR
                        } else {
                            VK_ATTACHMENT_LOAD_OP_LOAD
                        },
                        if cs {
                            VK_ATTACHMENT_LOAD_OP_CLEAR
                        } else {
                            VK_ATTACHMENT_LOAD_OP_LOAD
                        },
                        d_val,
                        u32::from(s_val),
                    )
                } else if !dsv_is_sampled_srv
                    && consume_pending_discard(pending_discards, dsv_id, base, bl, lc)
                {
                    (
                        VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                        VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                        1.0,
                        0,
                    )
                } else {
                    (
                        VK_ATTACHMENT_LOAD_OP_LOAD,
                        VK_ATTACHMENT_LOAD_OP_LOAD,
                        1.0,
                        0,
                    )
                };
            let stencil_att_info = if vk_format_has_stencil(fmt) {
                stencil_format = fmt;
                let st_view = self.get_or_create_aspect_layered_view_for_id(
                    dsv_id,
                    base,
                    1,
                    bl,
                    lc,
                    lc > 1,
                    false,
                    Some(VK_IMAGE_ASPECT_STENCIL_BIT),
                )?;
                Some(VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: st_view,
                    image_layout: dsv_layout,
                    resolve_mode: 0,
                    resolve_image_view: 0,
                    resolve_image_layout: 0,
                    load_op: s_load_op,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: VkClearValue {
                        depth_stencil: [clear_d.to_bits(), clear_s],
                    },
                })
            } else {
                None
            };
            area_w = area_w.min(w);
            area_h = area_h.min(h);
            min_att_layers = min_att_layers.min(lc);
            depth_format = fmt;
            (
                Some(VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: depth_view,
                    image_layout: dsv_layout,
                    resolve_mode: 0,
                    resolve_image_view: 0,
                    resolve_image_layout: 0,
                    load_op: d_load_op,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: VkClearValue {
                        depth_stencil: [clear_d.to_bits(), clear_s],
                    },
                }),
                stencil_att_info,
            )
        } else {
            (None, None)
        };
        if area_w == u32::MAX {
            let (w, h) = attachmentless_render_area(cur_viewports, cur_scissors);
            area_w = w;
            area_h = h;
        }
        let pass_layers = if min_att_layers == u32::MAX {
            1
        } else {
            min_att_layers.max(1)
        };
        let mut bundle_view_mask: Option<u32> = None;
        for &b_cmd in flat_cmds {
            let draw_pso = match b_cmd {
                D3d12ExecCommand::DrawInstanced { pso_id, .. }
                | D3d12ExecCommand::DrawIndexedInstanced { pso_id, .. }
                | D3d12ExecCommand::DrawIndirect { pso_id, .. }
                | D3d12ExecCommand::DrawIndexedIndirect { pso_id, .. }
                | D3d12ExecCommand::DispatchMesh { pso_id, .. }
                | D3d12ExecCommand::DispatchMeshIndirect { pso_id, .. } => Some(*pso_id),
                D3d12ExecCommand::ExecuteIndirect { pso_id, args, .. }
                    if !args
                        .iter()
                        .any(|a| matches!(a, D3d12ExecIndirectArg::Dispatch)) =>
                {
                    Some(*pso_id)
                }
                _ => None,
            };
            if let Some(pid) = draw_pso {
                let vm = self.gfx_pso_ext.get(&pid).map_or(0, |e| e.view_mask);
                if let Some(prev) = bundle_view_mask {
                    if prev != vm {
                        return Err(AlError::invalid_input(
                            "rhi::d3d12_vk_exec",
                            format!(
                                "bundle mixes incompatible multiview masks (0x{prev:x} vs 0x{vm:x})"
                            ),
                        ));
                    }
                } else {
                    bundle_view_mask = Some(vm);
                }
            }
        }
        let bundle_view_mask = bundle_view_mask.unwrap_or(0);
        if bundle_view_mask != 0 && min_att_layers != u32::MAX {
            let required_layers = u32::BITS - bundle_view_mask.leading_zeros();
            if min_att_layers < required_layers {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!(
                        "bundle multiview mask 0x{bundle_view_mask:x} requires {required_layers} array layers, but bound attachment has only {min_att_layers}"
                    ),
                ));
            }
        }
        let samples = att_sample_count.max(1);

        // Allocate and begin a real VK_COMMAND_BUFFER_LEVEL_SECONDARY command buffer with
        // VkCommandBufferInheritanceRenderingInfo matching the primary dynamic rendering pass.
        let sec_cmd = self.vk_dev.alloc_and_begin_secondary_cmd_in_pool(
            cmd_pool,
            &rt_formats,
            depth_format,
            stencil_format,
            samples,
            bundle_view_mask,
            VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        )?;

        let mut sec_last_pipe: VkPipeline = VK_NULL_HANDLE;
        let mut sec_last_vps: Vec<[u32; 6]> = Vec::with_capacity(16);
        let mut sec_last_scs: Vec<[i32; 4]> = Vec::with_capacity(16);
        let mut vk_vps_scratch: Vec<VkViewport> = Vec::with_capacity(16);
        let mut vk_scs_scratch: Vec<VkRect2D> = Vec::with_capacity(16);
        let mut vp_keys_scratch: Vec<[u32; 6]> = Vec::with_capacity(16);
        let mut sc_keys_scratch: Vec<[i32; 4]> = Vec::with_capacity(16);
        let mut sec_last_blend: Option<[u32; 4]> = None;
        let mut sec_last_depth_bias: Option<[u32; 3]> = None;
        let mut sec_last_line_width: Option<u32> = None;
        let mut sec_last_stencil_ref: Option<u32> = None;
        let mut sec_last_fsr: Option<(u32, u32, [u32; 2])> = None;
        let mut sec_last_depth_bounds: Option<(u32, u32)> = None;
        let mut sec_last_dset: (crate::vulkan::VkPipelineLayout, super::ffi::VkDescriptorSet) =
            (VK_NULL_HANDLE, VK_NULL_HANDLE);
        let mut sec_last_dset_key: Option<(
            crate::vulkan::VkPipelineLayout,
            &[D3d12ExecBoundSlot],
        )> = None;
        let mut sec_last_vbs: BTreeMap<u32, (VkBuffer, u64)> = BTreeMap::new();
        let mut sec_last_ib: Option<(VkBuffer, u64, u32)> = None;
        let mut stride_scratch: Vec<(u32, u32)> = Vec::with_capacity(8);
        let mut bundle_draws = 0usize;

        let rec_result: Result<(), AlError> = (|| {
            for &b_cmd in flat_cmds {
                match b_cmd {
                    D3d12ExecCommand::SetViewports(vps) => cur_viewports.clone_from(vps),
                    D3d12ExecCommand::SetScissors(scs) => cur_scissors.clone_from(scs),
                    D3d12ExecCommand::SetShadingRate {
                        width,
                        height,
                        combiners,
                    } => *cur_shading_rate = (*width, *height, *combiners),
                    D3d12ExecCommand::SetDepthBounds { min, max } => {
                        *cur_depth_bounds = (*min, *max);
                    }
                    D3d12ExecCommand::SetDepthBias {
                        constant_factor,
                        clamp,
                        slope_factor,
                    } => *cur_depth_bias = Some((*constant_factor, *clamp, *slope_factor)),
                    D3d12ExecCommand::SetLineWidth(w) => *cur_line_width = *w,
                    D3d12ExecCommand::SetStencilRef(v) => *cur_stencil_ref = *v,
                    D3d12ExecCommand::SetBlendFactor(f) => *cur_blend_factor = *f,
                    D3d12ExecCommand::SetTopology(t) => *cur_topology = *t,
                    D3d12ExecCommand::SetVertexBuffers { start_slot, views } => {
                        for (i, &(res_id, off, stride)) in views.iter().enumerate() {
                            if let Some(slot) = u32::try_from(i)
                                .ok()
                                .and_then(|o| start_slot.checked_add(o))
                            {
                                cur_vbs.insert(slot, (res_id, off, stride));
                            }
                        }
                    }
                    D3d12ExecCommand::SetIndexBuffer(ib) => *cur_ib = *ib,
                    D3d12ExecCommand::SetPredication {
                        buffer_res_id,
                        offset,
                        op,
                    } => {
                        *cur_predication = if *buffer_res_id == 0 {
                            None
                        } else {
                            Some((*buffer_res_id, *offset, *op))
                        };
                    }
                    D3d12ExecCommand::DrawInstanced {
                        pso_id, bindings, ..
                    }
                    | D3d12ExecCommand::DrawIndexedInstanced {
                        pso_id, bindings, ..
                    }
                    | D3d12ExecCommand::DrawIndirect {
                        pso_id, bindings, ..
                    }
                    | D3d12ExecCommand::DrawIndexedIndirect {
                        pso_id, bindings, ..
                    }
                    | D3d12ExecCommand::ExecuteIndirect {
                        pso_id, bindings, ..
                    }
                    | D3d12ExecCommand::DispatchMesh {
                        pso_id, bindings, ..
                    }
                    | D3d12ExecCommand::DispatchMeshIndirect {
                        pso_id, bindings, ..
                    } => {
                        stride_scratch.clear();
                        for (&slot, &(_, _, stride)) in cur_vbs.iter() {
                            stride_scratch.push((slot, stride));
                        }
                        let cur_ib_fmt = match b_cmd {
                            D3d12ExecCommand::DrawIndexedInstanced { .. }
                            | D3d12ExecCommand::DrawIndexedIndirect { .. }
                            | D3d12ExecCommand::ExecuteIndirect { .. } => cur_ib.map(|(_, _, f)| f),
                            _ => None,
                        };
                        let (
                            pipe,
                            pipe_layout,
                            set_layout,
                            binding_defs,
                            uses_push_descriptor,
                            pso_meta,
                        ) = self.get_or_create_graphics_pipeline_sorted(
                            *pso_id,
                            &stride_scratch,
                            *cur_topology,
                            &rt_formats,
                            depth_format,
                            samples,
                            cur_ib_fmt,
                        )?;
                        let with_count_fns = self
                            .fns
                            .cmd_set_viewport_with_count
                            .zip(self.fns.cmd_set_scissor_with_count);
                        fill_multi_viewports_and_scissors(
                            cur_viewports,
                            cur_scissors,
                            area_w,
                            area_h,
                            max_active_viewports,
                            with_count_fns.is_some(),
                            &mut vk_vps_scratch,
                            &mut vk_scs_scratch,
                            &mut vp_keys_scratch,
                            &mut sc_keys_scratch,
                        );
                        unsafe {
                            let d = self.vk_dev.device_fns();
                            if sec_last_pipe != pipe {
                                sec_last_pipe = pipe;
                                (d.cmd_bind_pipeline)(
                                    sec_cmd,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    pipe,
                                );
                            }
                            if sec_last_vps != vp_keys_scratch {
                                sec_last_vps.clear();
                                sec_last_vps.extend_from_slice(&vp_keys_scratch);
                                if let Some((set_vp_wc, _)) = with_count_fns {
                                    (set_vp_wc)(
                                        sec_cmd,
                                        vk_vps_scratch.len() as u32,
                                        vk_vps_scratch.as_ptr(),
                                    );
                                } else {
                                    (d.cmd_set_viewport)(sec_cmd, 0, 1, vk_vps_scratch.as_ptr());
                                }
                            }
                            if sec_last_scs != sc_keys_scratch {
                                sec_last_scs.clear();
                                sec_last_scs.extend_from_slice(&sc_keys_scratch);
                                if let Some((_, set_sc_wc)) = with_count_fns {
                                    (set_sc_wc)(
                                        sec_cmd,
                                        vk_scs_scratch.len() as u32,
                                        vk_scs_scratch.as_ptr(),
                                    );
                                } else {
                                    (d.cmd_set_scissor)(sec_cmd, 0, 1, vk_scs_scratch.as_ptr());
                                }
                            }
                            let lw = sanitize_line_width(
                                *cur_line_width,
                                self.vk_dev.supports_wide_lines(),
                            );
                            let lw_key = lw.to_bits();
                            if sec_last_line_width != Some(lw_key) {
                                sec_last_line_width = Some(lw_key);
                                (self.fns.cmd_set_line_width)(sec_cmd, lw);
                            }
                            let sec_desc_hit = !binding_defs.is_empty()
                                && super::descriptors::descriptors_match_cached(
                                    &sec_last_dset_key,
                                    pipe_layout,
                                    bindings,
                                );
                            let pso_db = pso_meta.depth_bias;
                            let pso_db_clamp = pso_meta.depth_bias_clamp;
                            let pso_slope_db = pso_meta.slope_scaled_depth_bias;
                            let pso_uses_depth_bounds = pso_meta.depth_bounds_test_enable;
                            let need_extra_layout = !sec_desc_hit
                                && !binding_defs.is_empty()
                                && (pso_meta.has_storage_image_kinds
                                    || pso_meta.has_binding_counts);
                            let (gfx_storage_kinds, gfx_binding_counts) = if need_extra_layout {
                                match self.gfx_pso_data.get(pso_id) {
                                    Some(d) => (
                                        if pso_meta.has_storage_image_kinds {
                                            Some(std::sync::Arc::clone(
                                                &d.layout.storage_image_kinds,
                                            ))
                                        } else {
                                            None
                                        },
                                        if pso_meta.has_binding_counts {
                                            Some(std::sync::Arc::clone(&d.layout.binding_counts))
                                        } else {
                                            None
                                        },
                                    ),
                                    None => (None, None),
                                }
                            } else {
                                (None, None)
                            };
                            let raw_bias =
                                cur_depth_bias.unwrap_or((pso_db, pso_db_clamp, pso_slope_db));
                            let (db_const, db_clamp, db_slope) = sanitize_depth_bias(
                                raw_bias.0,
                                raw_bias.1,
                                raw_bias.2,
                                self.vk_dev.supports_depth_bias_clamp(),
                            );
                            let bias_key =
                                [db_const.to_bits(), db_clamp.to_bits(), db_slope.to_bits()];
                            if sec_last_depth_bias != Some(bias_key) {
                                sec_last_depth_bias = Some(bias_key);
                                (self.fns.cmd_set_depth_bias)(
                                    sec_cmd, db_const, db_clamp, db_slope,
                                );
                            }
                            let blend_key = cur_blend_factor.map(f32::to_bits);
                            if sec_last_blend != Some(blend_key) {
                                sec_last_blend = Some(blend_key);
                                (self.fns.cmd_set_blend_constants)(
                                    sec_cmd,
                                    cur_blend_factor.as_ptr(),
                                );
                            }
                            if sec_last_stencil_ref != Some(*cur_stencil_ref) {
                                sec_last_stencil_ref = Some(*cur_stencil_ref);
                                (self.fns.cmd_set_stencil_reference)(
                                    sec_cmd,
                                    VK_STENCIL_FACE_FRONT_AND_BACK,
                                    *cur_stencil_ref,
                                );
                            }
                            if let Some(set_fsr) = self.fns.cmd_set_fragment_shading_rate_khr {
                                if sec_last_fsr != Some(*cur_shading_rate) {
                                    sec_last_fsr = Some(*cur_shading_rate);
                                    let max_size =
                                        self.vk_dev.adapter_info().fragment_shading_rate_max_size;
                                    let (w, h) = super::ffi::d3d12_shading_rate_to_vk_extent(
                                        cur_shading_rate.0,
                                        cur_shading_rate.1,
                                        max_size,
                                    );
                                    let extent = VkExtent2D {
                                        width: w,
                                        height: h,
                                    };
                                    let non_trivial = self
                                        .vk_dev
                                        .supports_fragment_shading_rate_non_trivial_combiners();
                                    let combiners = [
                                        super::ffi::d3d12_shading_rate_combiner_to_vk(
                                            cur_shading_rate.2[0],
                                            self.vk_dev.supports_fragment_shading_rate_primitive(),
                                            non_trivial,
                                        ),
                                        super::ffi::d3d12_shading_rate_combiner_to_vk(
                                            cur_shading_rate.2[1],
                                            self.vk_dev.supports_fragment_shading_rate_attachment(),
                                            non_trivial,
                                        ),
                                    ];
                                    set_fsr(sec_cmd, &extent, combiners.as_ptr());
                                }
                            }
                            if self.vk_dev.supports_depth_bounds() && pso_uses_depth_bounds {
                                if let Some(set_db) = self.fns.cmd_set_depth_bounds {
                                    let lo = if cur_depth_bounds.0.is_finite() {
                                        cur_depth_bounds.0.clamp(0.0, 1.0)
                                    } else {
                                        0.0
                                    };
                                    let hi = if cur_depth_bounds.1.is_finite() {
                                        cur_depth_bounds.1.clamp(lo, 1.0)
                                    } else {
                                        1.0
                                    };
                                    let db_key = (lo.to_bits(), hi.to_bits());
                                    if sec_last_depth_bounds != Some(db_key) {
                                        sec_last_depth_bounds = Some(db_key);
                                        set_db(sec_cmd, lo, hi);
                                    }
                                }
                            } else {
                                sec_last_depth_bounds = None;
                            }
                            if !matches!(
                                b_cmd,
                                D3d12ExecCommand::ExecuteIndirect { args, .. }
                                    if args.as_slice()
                                        != [D3d12ExecIndirectArg::DrawIndexedInstanced]
                            ) {
                                self.bind_or_push_descriptors(
                                    sec_cmd,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    batch_pool,
                                    pipe_layout,
                                    set_layout,
                                    &binding_defs,
                                    gfx_storage_kinds.as_deref(),
                                    gfx_binding_counts.as_deref(),
                                    uses_push_descriptor,
                                    bindings,
                                    desc_scratch,
                                    dset_cache,
                                    &mut sec_last_dset_key,
                                    &mut sec_last_dset,
                                )?;
                            }
                        }
                        if !matches!(
                            b_cmd,
                            D3d12ExecCommand::DispatchMesh { .. }
                                | D3d12ExecCommand::DispatchMeshIndirect { .. }
                        ) {
                            for (&slot, &(vb_id, vb_off, _)) in cur_vbs.iter() {
                                if let Some(buf) = self.buffers.get(&vb_id) {
                                    if sec_last_vbs.get(&slot).copied()
                                        != Some((buf.buffer, vb_off))
                                    {
                                        sec_last_vbs.insert(slot, (buf.buffer, vb_off));
                                        unsafe {
                                            (self.vk_dev.device_fns().cmd_bind_vertex_buffers)(
                                                sec_cmd,
                                                slot,
                                                1,
                                                &buf.buffer,
                                                &vb_off,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        let pred_active = if let (
                            Some((pred_buf_id, pred_off, pred_op)),
                            Some(begin_cr),
                            Some(end_cr),
                        ) = (
                            *cur_predication,
                            self.fns.cmd_begin_conditional_rendering_ext,
                            self.fns.cmd_end_conditional_rendering_ext,
                        ) {
                            if let Some(pred_buf) = self.buffers.get(&pred_buf_id) {
                                if let Some((aligned_off, cr_flags)) =
                                    resolve_conditional_rendering_params(
                                        pred_off,
                                        pred_buf.size_bytes,
                                        pred_op,
                                    )
                                {
                                    let info = VkConditionalRenderingBeginInfoEXT {
                                        s_type:
                                            VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
                                        p_next: ptr::null(),
                                        buffer: pred_buf.buffer,
                                        offset: aligned_off,
                                        flags: cr_flags,
                                    };
                                    unsafe { begin_cr(sec_cmd, &info) };
                                    Some(end_cr)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        match b_cmd {
                            D3d12ExecCommand::DrawInstanced {
                                vertex_count,
                                instance_count,
                                first_vertex,
                                first_instance,
                                ..
                            } => unsafe {
                                (self.vk_dev.device_fns().cmd_draw)(
                                    sec_cmd,
                                    *vertex_count,
                                    (*instance_count).max(1),
                                    *first_vertex,
                                    *first_instance,
                                );
                            },
                            D3d12ExecCommand::DrawIndexedInstanced {
                                index_count,
                                instance_count,
                                first_index,
                                vertex_offset,
                                first_instance,
                                ..
                            } => {
                                if let Some((ib_id, ib_off, ib_fmt)) = *cur_ib {
                                    if let Some(buf) = self.buffers.get(&ib_id) {
                                        let idx_ty = if ib_fmt == 42 {
                                            VK_INDEX_TYPE_UINT32
                                        } else {
                                            VK_INDEX_TYPE_UINT16
                                        };
                                        let ib_key = (buf.buffer, ib_off, idx_ty);
                                        unsafe {
                                            let d = self.vk_dev.device_fns();
                                            if sec_last_ib != Some(ib_key) {
                                                sec_last_ib = Some(ib_key);
                                                (d.cmd_bind_index_buffer)(
                                                    sec_cmd, buf.buffer, ib_off, idx_ty,
                                                );
                                            }
                                            (d.cmd_draw_indexed)(
                                                sec_cmd,
                                                *index_count,
                                                (*instance_count).max(1),
                                                *first_index,
                                                *vertex_offset,
                                                *first_instance,
                                            );
                                        }
                                    }
                                }
                            }
                            D3d12ExecCommand::DrawIndirect {
                                arg_buf_id,
                                arg_offset,
                                count_buf_id,
                                count_offset,
                                max_count,
                                stride,
                                ..
                            } => {
                                self.record_draw_indirect(
                                    sec_cmd,
                                    *arg_buf_id,
                                    *arg_offset,
                                    *count_buf_id,
                                    *count_offset,
                                    *max_count,
                                    *stride,
                                );
                            }
                            D3d12ExecCommand::DrawIndexedIndirect {
                                arg_buf_id,
                                arg_offset,
                                count_buf_id,
                                count_offset,
                                max_count,
                                stride,
                                ..
                            } => {
                                self.record_draw_indexed_indirect(
                                    sec_cmd,
                                    *cur_ib,
                                    &mut sec_last_ib,
                                    *arg_buf_id,
                                    *arg_offset,
                                    *count_buf_id,
                                    *count_offset,
                                    *max_count,
                                    *stride,
                                );
                            }
                            D3d12ExecCommand::ExecuteIndirect {
                                pso_id,
                                bindings,
                                args,
                                arg_buf_id,
                                arg_offset,
                                count_buf_id,
                                count_offset,
                                max_count,
                                stride,
                            } => {
                                if args.as_slice() == [D3d12ExecIndirectArg::DrawIndexedInstanced] {
                                    self.record_draw_indexed_indirect(
                                        sec_cmd,
                                        *cur_ib,
                                        &mut sec_last_ib,
                                        *arg_buf_id,
                                        *arg_offset,
                                        *count_buf_id,
                                        *count_offset,
                                        *max_count,
                                        *stride,
                                    );
                                } else {
                                    sec_last_dset_key = None;
                                    let (ei_storage_kinds, ei_binding_counts) = match self
                                        .gfx_pso_data
                                        .get(pso_id)
                                    {
                                        Some(d) => (
                                            Some(std::sync::Arc::clone(
                                                &d.layout.storage_image_kinds,
                                            )),
                                            Some(std::sync::Arc::clone(&d.layout.binding_counts)),
                                        ),
                                        None => (None, None),
                                    };
                                    let _ = self.record_execute_indirect_multi_arg(
                                        sec_cmd,
                                        batch_pool,
                                        pipe_layout,
                                        set_layout,
                                        &binding_defs,
                                        ei_storage_kinds.as_deref(),
                                        ei_binding_counts.as_deref(),
                                        uses_push_descriptor,
                                        bindings,
                                        args,
                                        *cur_ib,
                                        &mut sec_last_ib,
                                        *arg_buf_id,
                                        *arg_offset,
                                        *count_buf_id,
                                        *count_offset,
                                        *max_count,
                                        *stride,
                                        desc_scratch,
                                        dset_cache,
                                        &mut sec_last_dset,
                                    )?;
                                }
                            }
                            D3d12ExecCommand::DispatchMesh { x, y, z, .. } => {
                                super::mesh::record_draw_mesh_tasks(self, sec_cmd, *x, *y, *z)?;
                            }
                            D3d12ExecCommand::DispatchMeshIndirect {
                                arg_buf_id,
                                arg_offset,
                                count_buf_id,
                                count_offset,
                                draw_count,
                                stride,
                                ..
                            } => {
                                if let Some(cid) = count_buf_id {
                                    super::mesh::record_draw_mesh_tasks_indirect_count(
                                        self,
                                        sec_cmd,
                                        *arg_buf_id,
                                        *arg_offset,
                                        *cid,
                                        *count_offset,
                                        *draw_count,
                                        *stride,
                                    )?;
                                } else {
                                    super::mesh::record_draw_mesh_tasks_indirect(
                                        self,
                                        sec_cmd,
                                        *arg_buf_id,
                                        *arg_offset,
                                        *draw_count,
                                        *stride,
                                    )?;
                                }
                            }
                            _ => unreachable!(),
                        }
                        if let Some(end_cr) = pred_active {
                            unsafe { end_cr(sec_cmd) };
                        }
                        bundle_draws += 1;
                    }
                    _ => {}
                }
            }
            Ok(())
        })();

        if let Err(e) = rec_result {
            self.vk_dev.free_cmd_in_pool(cmd_pool, sec_cmd);
            return Err(e);
        }

        let end_res = unsafe { (self.vk_dev.device_fns().end_command_buffer)(sec_cmd) };
        if end_res != VK_SUCCESS {
            self.vk_dev.free_cmd_in_pool(cmd_pool, sec_cmd);
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkEndCommandBuffer(secondary) failed: {end_res}"),
            ));
        }

        let ri = VkRenderingInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
            p_next: ptr::null(),
            flags: VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
            render_area: VkRect2D {
                offset: [0, 0],
                extent: [area_w, area_h],
            },
            layer_count: if bundle_view_mask != 0 {
                1
            } else {
                pass_layers
            },
            view_mask: bundle_view_mask,
            color_attachment_count: rt_infos.len() as u32,
            p_color_attachments: if rt_infos.is_empty() {
                ptr::null()
            } else {
                rt_infos.as_ptr()
            },
            p_depth_attachment: depth_att.as_ref().map_or(ptr::null(), |d| {
                (d as *const VkRenderingAttachmentInfo).cast::<c_void>()
            }),
            p_stencil_attachment: stencil_att.as_ref().map_or(ptr::null(), |s| {
                (s as *const VkRenderingAttachmentInfo).cast::<c_void>()
            }),
        };
        unsafe {
            let d = self.vk_dev.device_fns();
            (d.cmd_begin_rendering)(vk_cmd, &ri);
            (d.cmd_execute_commands)(vk_cmd, 1, &sec_cmd);
            (d.cmd_end_rendering)(vk_cmd);
        }
        secondary_cmds.push(sec_cmd);

        for rtv in cur_rtvs {
            if let Some(img) = self.images.get_mut(&rtv.resource_id) {
                img.pending_write_stage2 |= VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT.0;
                img.pending_write_access2 |= VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT.0;
            }
        }
        if let Some(dsv) = cur_dsv {
            if !dsv_is_sampled_srv {
                if let Some(img) = self.images.get_mut(&dsv.resource_id) {
                    img.pending_write_stage2 |= (VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT
                        | VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT)
                        .0;
                    img.pending_write_access2 |=
                        VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT.0;
                }
            }
        }
        let bundle_read_stage = (VkPipelineStageFlags2::VERTEX_INPUT_BIT
            | VkPipelineStageFlags2::INDEX_INPUT_BIT
            | VkPipelineStageFlags2::DRAW_INDIRECT_BIT
            | VkPipelineStageFlags2::VERTEX_SHADER_BIT
            | VkPipelineStageFlags2::FRAGMENT_SHADER_BIT)
            .0;
        let bundle_write_stage = (VkPipelineStageFlags2::VERTEX_SHADER_BIT
            | VkPipelineStageFlags2::FRAGMENT_SHADER_BIT)
            .0;
        for &(bid, is_uav) in &buf_hazards {
            if let Some(buf) = self.buffers.get_mut(&bid) {
                if is_uav {
                    buf.pending_write_stage2 |= bundle_write_stage;
                    buf.pending_write_access2 |= VkAccessFlags2::SHADER_WRITE_BIT.0;
                    buf.pending_read_stage2 = 0;
                    buf.visible_read_stage2 = 0;
                    buf.visible_read_access2 = 0;
                } else {
                    buf.pending_read_stage2 |= bundle_read_stage;
                }
            }
        }
        if let Some(prof) = self.profiler.as_mut() {
            prof.counters.render_passes += 1;
            prof.counters.draws += bundle_draws as u64;
        }
        Ok(bundle_draws)
    }

    pub(super) fn begin_conditional_rendering_if_active(
        &self,
        vk_cmd: VkCommandBuffer,
        cur_predication: Option<(u64, u64, u32)>,
    ) -> Option<super::ffi::FnCmdEndConditionalRenderingEXT> {
        let (Some((pred_buf_id, pred_off, pred_op)), Some(begin_cr), Some(end_cr)) = (
            cur_predication,
            self.fns.cmd_begin_conditional_rendering_ext,
            self.fns.cmd_end_conditional_rendering_ext,
        ) else {
            return None;
        };
        let pred_buf = self.buffers.get(&pred_buf_id)?;
        let (aligned_off, cr_flags) =
            resolve_conditional_rendering_params(pred_off, pred_buf.size_bytes, pred_op)?;
        let info = VkConditionalRenderingBeginInfoEXT {
            s_type: VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
            p_next: ptr::null(),
            buffer: pred_buf.buffer,
            offset: aligned_off,
            flags: cr_flags,
        };
        unsafe { begin_cr(vk_cmd, &info) };
        Some(end_cr)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_compute_pso_and_descriptors<'cmd>(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: &mut super::descriptors::BatchDescPoolState,
        pso_id: u64,
        bindings: &'cmd [D3d12ExecBoundSlot],
        arg_buf_id: Option<u64>,
        pred_buf_id: Option<u64>,
        pending_qfots: &mut Vec<PendingImageQfot>,
        last_cmp_pipe: &mut VkPipeline,
        last_cmp_dset: &mut (crate::vulkan::VkPipelineLayout, super::ffi::VkDescriptorSet),
        last_cmp_dset_key: &mut Option<(
            crate::vulkan::VkPipelineLayout,
            &'cmd [D3d12ExecBoundSlot],
        )>,
        desc_scratch: &mut DescriptorWriteScratch,
        dset_cache: &mut BatchDsetCache,
        srv_ids_scratch: &mut Vec<u64>,
        uav_ids_scratch: &mut Vec<u64>,
        buf_hazards_scratch: &mut Vec<(u64, bool)>,
        vk_barriers: &mut usize,
    ) -> Result<(), AlError> {
        let mut batch = TranslatedBarrierBatch::default();
        uav_ids_scratch.clear();
        for_each_storage_image_id(bindings, |id| uav_ids_scratch.push(id));
        for &rid in uav_ids_scratch.iter() {
            self.queue_image_transition_into_batch(
                &mut batch,
                pending_qfots,
                rid,
                super::ffi::VK_IMAGE_LAYOUT_GENERAL,
                Some(VkPipelineStageFlags2::COMPUTE_SHADER_BIT),
                Some(VkAccessFlags2::SHADER_READ_BIT | VkAccessFlags2::SHADER_WRITE_BIT),
                queue_kind,
            );
        }
        srv_ids_scratch.clear();
        for_each_srv_texture_id(bindings, |id| {
            if !uav_ids_scratch.contains(&id) {
                srv_ids_scratch.push(id);
            }
        });
        for &rid in srv_ids_scratch.iter() {
            let Some(is_depth) = self.images.get(&rid).map(|i| i.is_depth) else {
                continue;
            };
            let target_layout = if is_depth {
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
            } else {
                super::ffi::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            };
            self.queue_image_transition_into_batch(
                &mut batch,
                pending_qfots,
                rid,
                target_layout,
                Some(VkPipelineStageFlags2::COMPUTE_SHADER_BIT),
                Some(VkAccessFlags2::SHADER_READ_BIT),
                queue_kind,
            );
        }
        buf_hazards_scratch.clear();
        for_each_srv_and_uav_buffer_ids(bindings, |id, is_uav| {
            buf_hazards_scratch.push((id, is_uav));
        });
        for &(id, is_uav) in buf_hazards_scratch.iter() {
            let dst_access = if is_uav {
                VkAccessFlags2::SHADER_READ_BIT | VkAccessFlags2::SHADER_WRITE_BIT
            } else {
                VkAccessFlags2::SHADER_READ_BIT | VkAccessFlags2::UNIFORM_READ_BIT
            };
            self.queue_buffer_hazard_into_batch(
                &mut batch,
                id,
                VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
                dst_access,
            );
        }
        if let Some(aid) = arg_buf_id {
            self.queue_buffer_hazard_into_batch(
                &mut batch,
                aid,
                VkPipelineStageFlags2::DRAW_INDIRECT_BIT,
                VkAccessFlags2::INDIRECT_COMMAND_READ_BIT,
            );
            self.mark_buffer_read_stage2(aid, VkPipelineStageFlags2::DRAW_INDIRECT_BIT.0);
        }
        if self.vk_dev.supports_conditional_rendering() {
            if let Some(pid) = pred_buf_id {
                self.queue_buffer_hazard_into_batch(
                    &mut batch,
                    pid,
                    VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT,
                    VkAccessFlags2::CONDITIONAL_RENDERING_READ_BIT_EXT,
                );
                self.mark_buffer_read_stage2(
                    pid,
                    VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT.0,
                );
            }
        }
        if !batch.is_empty() {
            self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, vk_barriers);
            *last_cmp_dset_key = None;
        }
        let (
            pipe,
            pipe_layout,
            set_layout,
            binding_defs,
            storage_image_kinds,
            binding_counts,
            uses_push_descriptor,
        ) = {
            let cp = self.cmp_pipelines.get(&pso_id).ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown compute PSO {pso_id}"),
                )
            })?;
            let desc_hit = !cp.layout.binding_defs.is_empty()
                && super::descriptors::descriptors_match_cached(
                    last_cmp_dset_key,
                    cp.layout.pipe_layout,
                    bindings,
                );
            let kinds = if !desc_hit
                && !cp.layout.binding_defs.is_empty()
                && !cp.layout.storage_image_kinds.is_empty()
            {
                Some(std::sync::Arc::clone(&cp.layout.storage_image_kinds))
            } else {
                None
            };
            let counts = if !desc_hit
                && !cp.layout.binding_defs.is_empty()
                && !cp.layout.binding_counts.is_empty()
            {
                Some(std::sync::Arc::clone(&cp.layout.binding_counts))
            } else {
                None
            };
            (
                cp.pipeline,
                cp.layout.pipe_layout,
                cp.layout.set_layout,
                cp.layout.binding_defs.clone(),
                kinds,
                counts,
                cp.layout.uses_push_descriptor,
            )
        };
        unsafe {
            if *last_cmp_pipe != pipe {
                *last_cmp_pipe = pipe;
                (self.vk_dev.device_fns().cmd_bind_pipeline)(
                    vk_cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe,
                );
            }
        }
        self.bind_or_push_descriptors(
            vk_cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            batch_pool,
            pipe_layout,
            set_layout,
            &binding_defs,
            storage_image_kinds.as_deref(),
            binding_counts.as_deref(),
            uses_push_descriptor,
            bindings,
            desc_scratch,
            dset_cache,
            last_cmp_dset_key,
            last_cmp_dset,
        )?;
        Ok(())
    }

    pub(super) fn mark_shader_uav_writes(
        &mut self,
        bindings: &[D3d12ExecBoundSlot],
        stage_mask: u64,
    ) {
        let images = &mut self.images;
        for_each_storage_image_id(bindings, |id| {
            if let Some(img) = images.get_mut(&id) {
                img.pending_write_stage2 |= stage_mask;
                img.pending_write_access2 |= VkAccessFlags2::SHADER_WRITE_BIT.0;
            }
        });
        let buffers = &mut self.buffers;
        for_each_srv_and_uav_buffer_ids(bindings, |id, is_uav| {
            if let Some(buf) = buffers.get_mut(&id) {
                if is_uav {
                    buf.pending_write_stage2 |= stage_mask;
                    buf.pending_write_access2 |= VkAccessFlags2::SHADER_WRITE_BIT.0;
                    buf.pending_read_stage2 = 0;
                    buf.visible_read_stage2 = 0;
                    buf.visible_read_access2 = 0;
                } else {
                    buf.pending_read_stage2 |= stage_mask;
                }
            }
        });
    }

    pub(super) fn mark_compute_uav_writes(&mut self, bindings: &[D3d12ExecBoundSlot]) {
        self.mark_shader_uav_writes(bindings, VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0);
    }

    #[allow(clippy::too_many_arguments)]
    fn record_copy_image_region(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        pending_qfots: &mut Vec<PendingImageQfot>,
        vk_barriers: &mut usize,
        dst_id: u64,
        dst_mip: u32,
        dst_array_slice: u32,
        dst_offset: [u32; 3],
        src_id: u64,
        src_mip: u32,
        src_array_slice: u32,
        src_offset: [u32; 3],
        extent: Option<[u32; 3]>,
        wrote_gpu_work: &mut bool,
    ) {
        if !self.images.contains_key(&dst_id) || !self.images.contains_key(&src_id) {
            return;
        }
        let same_image = dst_id == src_id;
        let src_meta = {
            let s = self.images.get(&src_id).unwrap();
            (
                s.image,
                s.width,
                s.height,
                s.depth,
                s.array_layers,
                s.mip_levels,
                s.is_depth,
                s.image_type,
                s.vk_format,
            )
        };
        let dst_meta = {
            let d = self.images.get(&dst_id).unwrap();
            (
                d.image,
                d.width,
                d.height,
                d.depth,
                d.array_layers,
                d.mip_levels,
                d.is_depth,
                d.image_type,
                d.vk_format,
            )
        };
        let sm = src_mip.min(src_meta.5.saturating_sub(1));
        let dm = dst_mip.min(dst_meta.5.saturating_sub(1));
        let src_is_3d = src_meta.7 == VK_IMAGE_TYPE_3D;
        let dst_is_3d = dst_meta.7 == VK_IMAGE_TYPE_3D;
        let src_base_layer = if src_is_3d {
            0
        } else {
            src_array_slice.min(src_meta.4.saturating_sub(1))
        };
        let dst_base_layer = if dst_is_3d {
            0
        } else {
            dst_array_slice.min(dst_meta.4.saturating_sub(1))
        };
        let max_sw = (src_meta.1 >> sm).max(1).saturating_sub(src_offset[0]);
        let max_sh = (src_meta.2 >> sm).max(1).saturating_sub(src_offset[1]);
        let src_z = if src_is_3d { src_offset[2] } else { 0 };
        let max_sd = if src_is_3d {
            (src_meta.3 >> sm).max(1).saturating_sub(src_z)
        } else {
            1
        };
        let max_dw = (dst_meta.1 >> dm).max(1).saturating_sub(dst_offset[0]);
        let max_dh = (dst_meta.2 >> dm).max(1).saturating_sub(dst_offset[1]);
        let dst_z = if dst_is_3d { dst_offset[2] } else { 0 };
        let max_dd = if dst_is_3d {
            (dst_meta.3 >> dm).max(1).saturating_sub(dst_z)
        } else {
            1
        };
        let src_bc = super::ffi::vk_format_is_bc(src_meta.8);
        let dst_bc = super::ffi::vk_format_is_bc(dst_meta.8);
        let (max_dw_in_src, max_dh_in_src) = match (src_bc, dst_bc) {
            (false, true) => (max_dw.div_ceil(4), max_dh.div_ceil(4)),
            (true, false) => (max_dw.saturating_mul(4), max_dh.saturating_mul(4)),
            _ => (max_dw, max_dh),
        };
        let (rw, rh, rd) = if let Some(ext) = extent {
            (
                ext[0].min(max_sw).min(max_dw_in_src),
                ext[1].min(max_sh).min(max_dh_in_src),
                ext[2].max(1).min(max_sd).min(max_dd),
            )
        } else {
            (
                max_sw.min(max_dw_in_src),
                max_sh.min(max_dh_in_src),
                max_sd.min(max_dd),
            )
        };
        if rw == 0 || rh == 0 || rd == 0 {
            return;
        }
        if same_image && sm == dm && src_base_layer == dst_base_layer {
            let x_overlap = src_offset[0] < dst_offset[0].saturating_add(rw)
                && dst_offset[0] < src_offset[0].saturating_add(rw);
            let y_overlap = src_offset[1] < dst_offset[1].saturating_add(rh)
                && dst_offset[1] < src_offset[1].saturating_add(rh);
            let z_overlap = src_z < dst_z.saturating_add(rd) && dst_z < src_z.saturating_add(rd);
            if x_overlap && y_overlap && z_overlap {
                return;
            }
        }
        let mut batch = TranslatedBarrierBatch::default();
        let (src_layout, dst_layout) = if same_image {
            self.queue_image_transition_into_batch(
                &mut batch,
                pending_qfots,
                src_id,
                super::ffi::VK_IMAGE_LAYOUT_GENERAL,
                Some(VkPipelineStageFlags2::TRANSFER_BIT),
                Some(VkAccessFlags2::TRANSFER_READ_BIT | VkAccessFlags2::TRANSFER_WRITE_BIT),
                queue_kind,
            );
            (
                super::ffi::VK_IMAGE_LAYOUT_GENERAL,
                super::ffi::VK_IMAGE_LAYOUT_GENERAL,
            )
        } else {
            self.queue_image_transition_into_batch(
                &mut batch,
                pending_qfots,
                src_id,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                Some(VkPipelineStageFlags2::TRANSFER_BIT),
                Some(VkAccessFlags2::TRANSFER_READ_BIT),
                queue_kind,
            );
            self.queue_image_transition_into_batch(
                &mut batch,
                pending_qfots,
                dst_id,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                Some(VkPipelineStageFlags2::TRANSFER_BIT),
                Some(VkAccessFlags2::TRANSFER_WRITE_BIT),
                queue_kind,
            );
            (
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            )
        };
        self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, vk_barriers);
        let ic = VkImageCopy {
            src_subresource: VkImageSubresourceLayers {
                aspect_mask: image_barrier_aspect_mask(src_meta.6, src_meta.8),
                mip_level: sm,
                base_array_layer: src_base_layer,
                layer_count: 1,
            },
            src_offset: [src_offset[0] as i32, src_offset[1] as i32, src_z as i32],
            dst_subresource: VkImageSubresourceLayers {
                aspect_mask: image_barrier_aspect_mask(dst_meta.6, dst_meta.8),
                mip_level: dm,
                base_array_layer: dst_base_layer,
                layer_count: 1,
            },
            dst_offset: [dst_offset[0] as i32, dst_offset[1] as i32, dst_z as i32],
            extent: [rw, rh, rd],
        };
        unsafe {
            (self.fns.cmd_copy_image)(
                vk_cmd, src_meta.0, src_layout, dst_meta.0, dst_layout, 1, &ic,
            );
        }
        if let Some(d) = self.images.get_mut(&dst_id) {
            d.pending_write_stage2 |= VkPipelineStageFlags2::TRANSFER_BIT.0;
            d.pending_write_access2 |= VkAccessFlags2::TRANSFER_WRITE_BIT.0;
        }
        *wrote_gpu_work = true;
    }

    #[allow(clippy::too_many_arguments)]
    fn record_fill_buffer(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        vk_barriers: &mut usize,
        dst_id: u64,
        dst_offset: u64,
        num_bytes: u64,
        pattern: &[u8],
        wrote_gpu_work: &mut bool,
    ) -> Result<(), AlError> {
        let Some((dst_buf, dst_size)) = self.buffers.get(&dst_id).map(|b| (b.buffer, b.size_bytes))
        else {
            return Ok(());
        };
        let fill_len = num_bytes.min(dst_size.saturating_sub(dst_offset));
        if fill_len == 0 {
            return Ok(());
        }
        let mut batch = TranslatedBarrierBatch::default();
        self.queue_buffer_hazard_into_batch(
            &mut batch,
            dst_id,
            VkPipelineStageFlags2::TRANSFER_BIT,
            VkAccessFlags2::TRANSFER_WRITE_BIT,
        );
        self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, vk_barriers);
        let pat_word = fill_buffer_uniform_word(pattern);
        if let Some(word) = pat_word {
            if queue_kind != D3d12ExecQueueKind::Copy && dst_offset % 4 == 0 && fill_len % 4 == 0 {
                unsafe {
                    (self.fns.cmd_fill_buffer)(vk_cmd, dst_buf, dst_offset, fill_len, word);
                }
                if let Some(b) = self.buffers.get_mut(&dst_id) {
                    b.pending_write_stage2 |= VkPipelineStageFlags2::TRANSFER_BIT.0;
                    b.pending_write_access2 |= VkAccessFlags2::TRANSFER_WRITE_BIT.0;
                    b.pending_read_stage2 = 0;
                    b.visible_read_stage2 = 0;
                    b.visible_read_access2 = 0;
                }
                *wrote_gpu_work = true;
                return Ok(());
            }
        }
        let staging = self.alloc_staging_fill_buffer(fill_len, pattern)?;
        let region = [0u64, dst_offset, fill_len];
        unsafe {
            (self.vk_dev.device_fns().cmd_copy_buffer)(vk_cmd, staging, dst_buf, 1, &region);
        }
        if let Some(b) = self.buffers.get_mut(&dst_id) {
            b.pending_write_stage2 |= VkPipelineStageFlags2::TRANSFER_BIT.0;
            b.pending_write_access2 |= VkAccessFlags2::TRANSFER_WRITE_BIT.0;
            b.pending_read_stage2 = 0;
            b.visible_read_stage2 = 0;
            b.visible_read_access2 = 0;
        }
        *wrote_gpu_work = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_clear_texture_region(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        pending_qfots: &mut Vec<PendingImageQfot>,
        vk_barriers: &mut usize,
        clear_staging_cache: &mut BTreeMap<(u64, [u32; 4], u32), VkBuffer>,
        dst_id: u64,
        mip_slice: u32,
        array_slice: u32,
        color_bits: [u32; 4],
        dst_box: Option<[u32; 6]>,
        wrote_gpu_work: &mut bool,
    ) -> Result<(), AlError> {
        let Some((
            img_handle,
            dxgi_fmt,
            vk_fmt,
            iw,
            ih,
            idepth,
            ilayers,
            imips,
            is_depth,
            img_type,
        )) = self.images.get(&dst_id).map(|i| {
            (
                i.image,
                i.dxgi_format,
                i.vk_format,
                i.width,
                i.height,
                i.depth,
                i.array_layers,
                i.mip_levels,
                i.is_depth,
                i.image_type,
            )
        })
        else {
            return Ok(());
        };
        let base = mip_slice.min(imips.saturating_sub(1));
        let mw = (iw >> base).max(1);
        let mh = (ih >> base).max(1);
        let is_3d = img_type == VK_IMAGE_TYPE_3D;
        let md = if is_3d { (idepth >> base).max(1) } else { 1 };
        let base_layer = if is_3d {
            0
        } else {
            array_slice.min(ilayers.saturating_sub(1))
        };
        let (x, y, z, cw, ch, cd) = if let Some(b) = dst_box {
            let ox = b[0].min(mw);
            let oy = b[1].min(mh);
            let oz = if is_3d { b[2].min(md) } else { 0 };
            let ed = if is_3d { b[5].min(md - oz) } else { 1 };
            (ox, oy, oz, b[3].min(mw - ox), b[4].min(mh - oy), ed)
        } else {
            (0, 0, 0, mw, mh, md)
        };
        if cw == 0 || ch == 0 || cd == 0 {
            return Ok(());
        }
        let mut batch = TranslatedBarrierBatch::default();
        self.queue_image_transition_into_batch(
            &mut batch,
            pending_qfots,
            dst_id,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            Some(
                VkPipelineStageFlags2::TRANSFER_BIT
                    | VkPipelineStageFlags2::COPY_BIT
                    | VkPipelineStageFlags2::CLEAR_BIT,
            ),
            Some(VkAccessFlags2::TRANSFER_WRITE_BIT),
            queue_kind,
        );
        self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, vk_barriers);
        if x == 0 && y == 0 && cw == mw && ch == mh && (!is_3d || (z == 0 && cd == md)) && !is_depth
        {
            let cv = VkClearColorValue { uint32: color_bits };
            let range = VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: base,
                level_count: 1,
                base_array_layer: base_layer,
                layer_count: 1,
            };
            unsafe {
                (self.vk_dev.device_fns().cmd_clear_color_image)(
                    vk_cmd,
                    img_handle,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    &cv,
                    1,
                    &range,
                );
            }
        } else if is_depth {
            let cd = VkClearDepthStencilValue {
                depth: f32::from_bits(color_bits[0]),
                stencil: color_bits[1],
            };
            let range = VkImageSubresourceRange {
                aspect_mask: image_barrier_aspect_mask(true, vk_fmt),
                base_mip_level: base,
                level_count: 1,
                base_array_layer: base_layer,
                layer_count: 1,
            };
            unsafe {
                (self.fns.cmd_clear_depth_stencil_image)(
                    vk_cmd,
                    img_handle,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    &cd,
                    1,
                    &range,
                );
            }
        } else {
            let texel = encode_dxgi_clear_texel(dxgi_fmt, color_bits);
            let px_count = u64::from(cw) * u64::from(ch) * u64::from(cd);
            let total_bytes = px_count * (texel.len() as u64);
            let key = (px_count, color_bits, dxgi_fmt);
            let staging = if let Some(&existing) = clear_staging_cache.get(&key) {
                existing
            } else {
                let buf = self.alloc_staging_fill_buffer(total_bytes, &texel)?;
                clear_staging_cache.insert(key, buf);
                buf
            };
            let bic = crate::vulkan::VkBufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: base,
                    base_array_layer: base_layer,
                    layer_count: 1,
                },
                image_offset: [x as i32, y as i32, z as i32],
                image_extent: [cw, ch, cd],
            };
            unsafe {
                (self.vk_dev.device_fns().cmd_copy_buffer_to_image)(
                    vk_cmd,
                    staging,
                    img_handle,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1,
                    &bic,
                );
            }
            // Guard against NVIDIA driver ordering hazard (observed on RTX 4060 Ti 621.24)
            // where vkCmdClearColorImage + sub-box vkCmdCopyBufferToImage in TRANSFER_DST_OPTIMAL
            // can lose the sub-box copy when another image's UNDEFINED -> TRANSFER_DST barrier
            // and copy follow before the target leaves TRANSFER_DST_OPTIMAL.
            if let Some(cmd_pb2) = self.vk_dev.device_fns().cmd_pipeline_barrier2 {
                let ib = crate::enhanced_barriers::VkImageMemoryBarrier2 {
                    s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    p_next: std::ptr::null(),
                    src_stage_mask: VkPipelineStageFlags2::TRANSFER_BIT
                        | VkPipelineStageFlags2::COPY_BIT
                        | VkPipelineStageFlags2::CLEAR_BIT,
                    src_access_mask: VkAccessFlags2::TRANSFER_WRITE_BIT,
                    dst_stage_mask: VkPipelineStageFlags2::ALL_COMMANDS_BIT,
                    dst_access_mask: VkAccessFlags2::MEMORY_READ_BIT
                        | VkAccessFlags2::MEMORY_WRITE_BIT,
                    old_layout: crate::enhanced_barriers::VkImageLayout(
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    ),
                    new_layout: crate::enhanced_barriers::VkImageLayout(
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    ),
                    src_queue_family_index: crate::enhanced_barriers::VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: crate::enhanced_barriers::VK_QUEUE_FAMILY_IGNORED,
                    image: img_handle,
                    subresource_range: crate::enhanced_barriers::VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: imips.max(1),
                        base_array_layer: 0,
                        layer_count: if is_3d { 1 } else { ilayers.max(1) },
                    },
                };
                let dep = crate::enhanced_barriers::VkDependencyInfo {
                    s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    p_next: std::ptr::null(),
                    dependency_flags: 0,
                    memory_barrier_count: 0,
                    p_memory_barriers: std::ptr::null(),
                    buffer_memory_barrier_count: 0,
                    p_buffer_memory_barriers: std::ptr::null(),
                    image_memory_barrier_count: 1,
                    p_image_memory_barriers: &ib,
                };
                unsafe { cmd_pb2(vk_cmd, &dep) };
                if let Some(d) = self.images.get_mut(&dst_id) {
                    d.set_whole_layout(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                    d.pending_write_stage2 = 0;
                    d.pending_write_access2 = 0;
                }
                *vk_barriers += 1;
                *wrote_gpu_work = true;
                return Ok(());
            }
        }
        if let Some(d) = self.images.get_mut(&dst_id) {
            d.pending_write_stage2 |= VkPipelineStageFlags2::TRANSFER_BIT.0;
            d.pending_write_access2 |= VkAccessFlags2::TRANSFER_WRITE_BIT.0;
        }
        *wrote_gpu_work = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_discard_resource(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        resource_id: u64,
        mip_slice: u32,
        mip_count: u32,
        first_array_slice: u32,
        array_count: u32,
        pending_rtv_clears: &mut BTreeMap<ClearSubresourceKey, [f32; 4]>,
        pending_dsv_clears: &mut BTreeMap<ClearSubresourceKey, PendingDsvClear>,
        pending_discards: &mut BTreeSet<ClearSubresourceKey>,
        vk_barriers: &mut usize,
    ) {
        let Some((vk_image, is_depth, vk_format, mip_levels, array_layers, cur_layout)) =
            self.images.get(&resource_id).map(|i| {
                (
                    i.image,
                    i.is_depth,
                    i.vk_format,
                    i.mip_levels.max(1),
                    i.array_layers.max(1),
                    i.current_layout,
                )
            })
        else {
            return;
        };
        let base_mip = mip_slice.min(mip_levels.saturating_sub(1));
        let avail_mips = mip_levels.saturating_sub(base_mip).max(1);
        let level_count = if mip_count == 0 || mip_count == u32::MAX {
            avail_mips
        } else {
            mip_count.min(avail_mips).max(1)
        };
        let base_layer = first_array_slice.min(array_layers.saturating_sub(1));
        let avail_layers = array_layers.saturating_sub(base_layer).max(1);
        let layer_count = if array_count == 0 || array_count == u32::MAX {
            avail_layers
        } else {
            array_count.min(avail_layers).max(1)
        };
        let mip_end = base_mip.saturating_add(level_count);
        let layer_end = base_layer.saturating_add(layer_count);

        // Drop pending clears ONLY for subresources overlapping the discarded range.
        // Live adjacent array slices and mip levels remain completely untouched.
        pending_rtv_clears.retain(|&(rid, m, bl, lc), _| {
            rid != resource_id
                || m < base_mip
                || m >= mip_end
                || bl.saturating_add(lc) <= base_layer
                || layer_end <= bl
        });
        pending_dsv_clears.retain(|&(rid, m, bl, lc), _| {
            rid != resource_id
                || m < base_mip
                || m >= mip_end
                || bl.saturating_add(lc) <= base_layer
                || layer_end <= bl
        });
        for m in base_mip..mip_end {
            pending_discards.insert((resource_id, m, base_layer, layer_count));
        }

        // Emit a per-subresource UNDEFINED -> cur_layout barrier so drivers can skip
        // decompressing stale tiles on the discarded range while leaving live adjacent
        // subresources intact. When the discard covers only part of the image, keep
        // `img.pending_write_stage2/access2` intact for live sibling subresources.
        if cur_layout != VK_IMAGE_LAYOUT_UNDEFINED {
            let aspect = image_barrier_aspect_mask(is_depth, vk_format);
            let (_, caps) = self.enhanced_barrier_queue_and_caps(queue_kind);
            let (dst_stage, dst_access) =
                layout_stage_access2_for_queue(cur_layout, queue_kind, caps);
            let mut batch = TranslatedBarrierBatch::default();
            batch.image_barriers.push(VkImageMemoryBarrier2 {
                s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VkPipelineStageFlags2::ALL_COMMANDS_BIT,
                src_access_mask: VkAccessFlags2::NONE,
                dst_stage_mask: dst_stage,
                dst_access_mask: dst_access,
                old_layout: VkImageLayout::UNDEFINED,
                new_layout: VkImageLayout(cur_layout),
                src_queue_family_index: crate::enhanced_barriers::VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: crate::enhanced_barriers::VK_QUEUE_FAMILY_IGNORED,
                image: vk_image,
                subresource_range: Sync2SubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: base_mip,
                    level_count,
                    base_array_layer: base_layer,
                    layer_count,
                },
            });
            self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, vk_barriers);
            let covers_full = base_mip == 0
                && level_count == mip_levels
                && base_layer == 0
                && layer_count == array_layers;
            if covers_full {
                if let Some(img) = self.images.get_mut(&resource_id) {
                    img.pending_write_stage2 = 0;
                    img.pending_write_access2 = 0;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_resolve_subresource_with_mode(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        pending_qfots: &mut Vec<PendingImageQfot>,
        vk_barriers: &mut usize,
        dst_id: u64,
        dst_mip: u32,
        dst_array_slice: u32,
        dst_offset: [u32; 2],
        src_id: u64,
        src_mip: u32,
        src_array_slice: u32,
        src_offset: [u32; 2],
        extent: [u32; 2],
        mode: D3d12ExecResolveMode,
        wrote_gpu_work: &mut bool,
    ) {
        if dst_id == src_id
            || !self.images.contains_key(&dst_id)
            || !self.images.contains_key(&src_id)
        {
            return;
        }
        let src_sc = self.images.get(&src_id).map_or(1, |s| s.sample_count);
        let dst_sc = self.images.get(&dst_id).map_or(1, |d| d.sample_count);
        let src_is_depth = self.images.get(&src_id).is_some_and(|s| s.is_depth);
        let dst_is_depth = self.images.get(&dst_id).is_some_and(|d| d.is_depth);
        if src_is_depth || dst_is_depth {
            if src_is_depth != dst_is_depth {
                return;
            }
            if src_sc == dst_sc {
                let ext = if extent[0] > 0 && extent[1] > 0 {
                    Some([extent[0], extent[1], 1])
                } else {
                    None
                };
                self.record_copy_image_region(
                    vk_cmd,
                    queue_kind,
                    pending_qfots,
                    vk_barriers,
                    dst_id,
                    dst_mip,
                    dst_array_slice,
                    [dst_offset[0], dst_offset[1], 0],
                    src_id,
                    src_mip,
                    src_array_slice,
                    [src_offset[0], src_offset[1], 0],
                    ext,
                    wrote_gpu_work,
                );
                return;
            }
            if src_sc <= 1
                || dst_sc != 1
                || queue_kind != D3d12ExecQueueKind::Direct
                || !matches!(src_sc, 2 | 4 | 8 | 16 | 32 | 64)
            {
                return;
            }
            // MSAA depth/stencil resolve uses dynamic rendering (VK_KHR_depth_stencil_resolve,
            // promoted to Vulkan 1.2 core) because vkCmdResolveImage only supports color formats.
            let src_meta = {
                let s = self.images.get(&src_id).unwrap();
                (s.width, s.height, s.array_layers, s.mip_levels, s.vk_format)
            };
            let dst_meta = {
                let d = self.images.get(&dst_id).unwrap();
                (d.width, d.height, d.array_layers, d.mip_levels, d.vk_format)
            };
            if src_meta.4 != dst_meta.4 {
                return;
            }
            let vk_format = src_meta.4;
            let resolve_mode =
                d3d12_resolve_mode_to_vk(mode, self.vk_dev.supported_depth_resolve_modes());
            if resolve_mode == VK_RESOLVE_MODE_NONE {
                return;
            }
            let sm = src_mip.min(src_meta.3.saturating_sub(1));
            let dm = dst_mip.min(dst_meta.3.saturating_sub(1));
            let src_layer = src_array_slice.min(src_meta.2.saturating_sub(1));
            let dst_layer = dst_array_slice.min(dst_meta.2.saturating_sub(1));
            let max_sw = (src_meta.0 >> sm).max(1).saturating_sub(src_offset[0]);
            let max_sh = (src_meta.1 >> sm).max(1).saturating_sub(src_offset[1]);
            let max_dw = (dst_meta.0 >> dm).max(1).saturating_sub(dst_offset[0]);
            let max_dh = (dst_meta.1 >> dm).max(1).saturating_sub(dst_offset[1]);
            let cw = if extent[0] > 0 {
                extent[0].min(max_sw).min(max_dw)
            } else {
                max_sw.min(max_dw)
            };
            let ch = if extent[1] > 0 {
                extent[1].min(max_sh).min(max_dh)
            } else {
                max_sh.min(max_dh)
            };
            if cw == 0 || ch == 0 || src_offset != dst_offset {
                return;
            }
            let Ok(src_depth_view) = self.get_or_create_aspect_layered_view_for_id(
                src_id,
                sm,
                1,
                src_layer,
                1,
                false,
                false,
                Some(VK_IMAGE_ASPECT_DEPTH_BIT),
            ) else {
                return;
            };
            let Ok(dst_depth_view) = self.get_or_create_aspect_layered_view_for_id(
                dst_id,
                dm,
                1,
                dst_layer,
                1,
                false,
                false,
                Some(VK_IMAGE_ASPECT_DEPTH_BIT),
            ) else {
                return;
            };
            let stencil_att = if vk_format_has_stencil(vk_format)
                && !self
                    .vk_dev
                    .supports_depth_stencil_independent_resolve_none()
            {
                let st_mode =
                    d3d12_resolve_mode_to_vk(mode, self.vk_dev.supported_stencil_resolve_modes());
                if st_mode == VK_RESOLVE_MODE_NONE {
                    None
                } else {
                    let src_st = self
                        .get_or_create_aspect_layered_view_for_id(
                            src_id,
                            sm,
                            1,
                            src_layer,
                            1,
                            false,
                            false,
                            Some(VK_IMAGE_ASPECT_STENCIL_BIT),
                        )
                        .ok();
                    let dst_st = self
                        .get_or_create_aspect_layered_view_for_id(
                            dst_id,
                            dm,
                            1,
                            dst_layer,
                            1,
                            false,
                            false,
                            Some(VK_IMAGE_ASPECT_STENCIL_BIT),
                        )
                        .ok();
                    match (src_st, dst_st) {
                        (Some(sv), Some(dv)) => Some(VkRenderingAttachmentInfo {
                            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                            p_next: ptr::null(),
                            image_view: sv,
                            image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            resolve_mode: st_mode,
                            resolve_image_view: dv,
                            resolve_image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                            store_op: VK_ATTACHMENT_STORE_OP_STORE,
                            clear_value: VkClearValue {
                                depth_stencil: [1.0f32.to_bits(), 0],
                            },
                        }),
                        _ => None,
                    }
                }
            } else {
                None
            };
            let mut batch = TranslatedBarrierBatch::default();
            self.queue_image_transition_into_batch(
                &mut batch,
                pending_qfots,
                src_id,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                Some(
                    VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT
                        | VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT,
                ),
                Some(VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ_BIT),
                queue_kind,
            );
            self.queue_image_transition_into_batch(
                &mut batch,
                pending_qfots,
                dst_id,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                Some(
                    VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT
                        | VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT,
                ),
                Some(
                    VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
                        | VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                ),
                queue_kind,
            );
            self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, vk_barriers);
            let depth_att = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: src_depth_view,
                image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                resolve_mode,
                resolve_image_view: dst_depth_view,
                resolve_image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                clear_value: VkClearValue {
                    depth_stencil: [1.0f32.to_bits(), 0],
                },
            };
            let ri = VkRenderingInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                render_area: VkRect2D {
                    offset: [dst_offset[0] as i32, dst_offset[1] as i32],
                    extent: [cw, ch],
                },
                layer_count: 1,
                view_mask: 0,
                color_attachment_count: 0,
                p_color_attachments: ptr::null(),
                p_depth_attachment: (&raw const depth_att).cast::<c_void>(),
                p_stencil_attachment: stencil_att.as_ref().map_or(ptr::null(), |s| {
                    (s as *const VkRenderingAttachmentInfo).cast::<c_void>()
                }),
            };
            unsafe {
                let d = self.vk_dev.device_fns();
                (d.cmd_begin_rendering)(vk_cmd, &ri);
                (d.cmd_end_rendering)(vk_cmd);
            }
            if let Some(d) = self.images.get_mut(&dst_id) {
                d.pending_write_stage2 |= (VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT
                    | VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT)
                    .0;
                d.pending_write_access2 |= VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT.0;
            }
            *wrote_gpu_work = true;
            return;
        }
        if src_sc <= 1 || dst_sc > 1 {
            if src_sc == dst_sc {
                let ext = if extent[0] > 0 && extent[1] > 0 {
                    Some([extent[0], extent[1], 1])
                } else {
                    None
                };
                self.record_copy_image_region(
                    vk_cmd,
                    queue_kind,
                    pending_qfots,
                    vk_barriers,
                    dst_id,
                    dst_mip,
                    dst_array_slice,
                    [dst_offset[0], dst_offset[1], 0],
                    src_id,
                    src_mip,
                    src_array_slice,
                    [src_offset[0], src_offset[1], 0],
                    ext,
                    wrote_gpu_work,
                );
            }
            return;
        }
        if queue_kind != D3d12ExecQueueKind::Direct {
            return;
        }
        if !matches!(src_sc, 2 | 4 | 8 | 16 | 32 | 64) {
            return;
        }

        let src_meta = {
            let s = self.images.get(&src_id).unwrap();
            (
                s.image,
                s.width,
                s.height,
                s.array_layers,
                s.mip_levels,
                s.is_depth,
                s.vk_format,
                s.is_mutable,
            )
        };
        let dst_meta = {
            let d = self.images.get(&dst_id).unwrap();
            (
                d.image,
                d.width,
                d.height,
                d.array_layers,
                d.mip_levels,
                d.is_depth,
                d.vk_format,
                d.is_mutable,
                d.is_rtv,
            )
        };
        let sm = src_mip.min(src_meta.4.saturating_sub(1));
        let dm = dst_mip.min(dst_meta.4.saturating_sub(1));
        let src_layer = src_array_slice.min(src_meta.3.saturating_sub(1));
        let dst_layer = dst_array_slice.min(dst_meta.3.saturating_sub(1));
        let max_sw = (src_meta.1 >> sm).max(1).saturating_sub(src_offset[0]);
        let max_sh = (src_meta.2 >> sm).max(1).saturating_sub(src_offset[1]);
        let max_dw = (dst_meta.1 >> dm).max(1).saturating_sub(dst_offset[0]);
        let max_dh = (dst_meta.2 >> dm).max(1).saturating_sub(dst_offset[1]);
        let cw = if extent[0] > 0 {
            extent[0].min(max_sw).min(max_dw)
        } else {
            max_sw.min(max_dw)
        };
        let ch = if extent[1] > 0 {
            extent[1].min(max_sh).min(max_dh)
        } else {
            max_sh.min(max_dh)
        };
        if cw == 0 || ch == 0 {
            return;
        }
        // vkCmdResolveImage requires identical VkFormat on src and dst. When a typeless/mutable
        // MSAA source (e.g. B8G8R8A8_TYPELESS) resolves directly into an sRGB swapchain
        // backbuffer (or an sRGB MSAA source resolves into a mutable UNORM backbuffer), resolve
        // through matching dynamic-rendering views in the common format.
        if src_meta.6 != dst_meta.6 {
            let is_srgb_pair = matches!(
                (src_meta.6, dst_meta.6),
                (37, 43) | (43, 37) | (44, 50) | (50, 44)
            );
            if !is_srgb_pair
                || !dst_meta.8
                || src_offset != dst_offset
                || (!src_meta.7 && !dst_meta.7)
            {
                return;
            }
            let resolve_fmt = if src_meta.7 && dst_meta.7 {
                if matches!(dst_meta.6, 43 | 50) {
                    dst_meta.6
                } else {
                    src_meta.6
                }
            } else if src_meta.7 {
                dst_meta.6
            } else {
                src_meta.6
            };
            let Ok(src_view) = self.get_or_create_color_view_with_format_for_id(
                src_id,
                sm,
                1,
                src_layer,
                1,
                (resolve_fmt != src_meta.6).then_some(resolve_fmt),
            ) else {
                return;
            };
            let Ok(dst_view) = self.get_or_create_color_view_with_format_for_id(
                dst_id,
                dm,
                1,
                dst_layer,
                1,
                (resolve_fmt != dst_meta.6).then_some(resolve_fmt),
            ) else {
                return;
            };
            let mut batch = TranslatedBarrierBatch::default();
            self.queue_image_transition_into_batch(
                &mut batch,
                pending_qfots,
                src_id,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                Some(VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT),
                Some(VkAccessFlags2::COLOR_ATTACHMENT_READ_BIT),
                queue_kind,
            );
            self.queue_image_transition_into_batch(
                &mut batch,
                pending_qfots,
                dst_id,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                Some(VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT),
                Some(
                    VkAccessFlags2::COLOR_ATTACHMENT_READ_BIT
                        | VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT,
                ),
                queue_kind,
            );
            self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, vk_barriers);
            let color_att = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: src_view,
                image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                resolve_mode: VK_RESOLVE_MODE_AVERAGE_BIT,
                resolve_image_view: dst_view,
                resolve_image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                clear_value: VkClearValue {
                    color: VkClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                },
            };
            let ri = VkRenderingInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                render_area: VkRect2D {
                    offset: [dst_offset[0] as i32, dst_offset[1] as i32],
                    extent: [cw, ch],
                },
                layer_count: 1,
                view_mask: 0,
                color_attachment_count: 1,
                p_color_attachments: &color_att,
                p_depth_attachment: ptr::null(),
                p_stencil_attachment: ptr::null(),
            };
            unsafe {
                let d = self.vk_dev.device_fns();
                (d.cmd_begin_rendering)(vk_cmd, &ri);
                (d.cmd_end_rendering)(vk_cmd);
            }
            if let Some(d) = self.images.get_mut(&dst_id) {
                d.pending_write_stage2 |= VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT.0;
                d.pending_write_access2 |= VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT.0;
            }
            *wrote_gpu_work = true;
            return;
        }

        // Flush pending color-attachment writes (including RADV DCC) into RESOLVE read/write.
        let mut batch = TranslatedBarrierBatch::default();
        self.queue_image_transition_into_batch(
            &mut batch,
            pending_qfots,
            src_id,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            Some(VkPipelineStageFlags2::RESOLVE_BIT),
            Some(VkAccessFlags2::TRANSFER_READ_BIT),
            queue_kind,
        );
        self.queue_image_transition_into_batch(
            &mut batch,
            pending_qfots,
            dst_id,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            Some(VkPipelineStageFlags2::RESOLVE_BIT),
            Some(VkAccessFlags2::TRANSFER_WRITE_BIT),
            queue_kind,
        );
        self.flush_barrier_batch(vk_cmd, queue_kind, &mut batch, vk_barriers);

        let region = VkImageResolve {
            src_subresource: VkImageSubresourceLayers {
                aspect_mask: if src_meta.5 {
                    VK_IMAGE_ASPECT_DEPTH_BIT
                } else {
                    VK_IMAGE_ASPECT_COLOR_BIT
                },
                mip_level: sm,
                base_array_layer: src_layer,
                layer_count: 1,
            },
            src_offset: [src_offset[0] as i32, src_offset[1] as i32, 0],
            dst_subresource: VkImageSubresourceLayers {
                aspect_mask: if dst_meta.5 {
                    VK_IMAGE_ASPECT_DEPTH_BIT
                } else {
                    VK_IMAGE_ASPECT_COLOR_BIT
                },
                mip_level: dm,
                base_array_layer: dst_layer,
                layer_count: 1,
            },
            dst_offset: [dst_offset[0] as i32, dst_offset[1] as i32, 0],
            extent: [cw, ch, 1],
        };
        unsafe {
            (self.fns.cmd_resolve_image)(
                vk_cmd,
                src_meta.0,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                dst_meta.0,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &region,
            );
        }
        if let Some(d) = self.images.get_mut(&dst_id) {
            d.pending_write_stage2 |= VkPipelineStageFlags2::RESOLVE_BIT.0;
            d.pending_write_access2 |= VkAccessFlags2::TRANSFER_WRITE_BIT.0;
        }
        *wrote_gpu_work = true;
    }

    fn resolve_aliasing_targets(&self, before_id: u64, after_id: u64) -> Vec<u64> {
        if after_id != 0 {
            return vec![after_id];
        }
        if before_id != 0 {
            let before_range = self
                .images
                .get(&before_id)
                .map(|img| (img.memory, img.memory_offset, img.memory_size))
                .or_else(|| {
                    self.buffers
                        .get(&before_id)
                        .map(|buf| (buf.memory, buf.memory_offset, buf.memory_size))
                });
            let Some((mem, off, size)) = before_range else {
                return Vec::new();
            };
            if mem == 0 || size == 0 {
                return Vec::new();
            }
            let mut out = Vec::new();
            for (&id, img) in &self.images {
                if id != before_id
                    && !img.owns_memory
                    && img.memory == mem
                    && ranges_overlap(off, size, img.memory_offset, img.memory_size)
                {
                    out.push(id);
                }
            }
            for (&id, buf) in &self.buffers {
                if id != before_id
                    && !buf.owns_memory
                    && buf.memory == mem
                    && ranges_overlap(off, size, buf.memory_offset, buf.memory_size)
                {
                    out.push(id);
                }
            }
            return out;
        }
        // Full wildcard (before=0, after=0): invalidate every non-owning placed resource
        // whose memory range overlaps at least one other placed resource on the same heap.
        let mut entries: Vec<(u64, crate::vulkan::VkDeviceMemory, u64, u64)> = Vec::new();
        for (&id, img) in &self.images {
            if !img.owns_memory && img.memory != 0 && img.memory_size > 0 {
                entries.push((id, img.memory, img.memory_offset, img.memory_size));
            }
        }
        for (&id, buf) in &self.buffers {
            if !buf.owns_memory && buf.memory != 0 && buf.memory_size > 0 {
                entries.push((id, buf.memory, buf.memory_offset, buf.memory_size));
            }
        }
        let mut out = Vec::new();
        for (i, &(id_a, mem_a, off_a, size_a)) in entries.iter().enumerate() {
            let overlaps_other =
                entries
                    .iter()
                    .enumerate()
                    .any(|(j, &(_, mem_b, off_b, size_b))| {
                        i != j && mem_a == mem_b && ranges_overlap(off_a, size_a, off_b, size_b)
                    });
            if overlaps_other {
                out.push(id_a);
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_pre_pass_hoist_into(
        &self,
        commands: &[D3d12ExecCommand],
        cmd_idx: usize,
        cur_rtvs: &[D3d12ExecRenderTarget],
        cur_dsv: Option<D3d12ExecRenderTarget>,
        cur_vbs: &BTreeMap<u32, (u64, u64, u32)>,
        cur_ib: Option<(u64, u64, u32)>,
        cur_predication: Option<(u64, u64, u32)>,
        first_srvs: &[u64],
        first_uavs: &[u64],
        first_buf_hazards: &[(u64, bool)],
        pending_rtv_clears: &BTreeMap<ClearSubresourceKey, [f32; 4]>,
        pending_dsv_clears: &BTreeMap<ClearSubresourceKey, PendingDsvClear>,
        out: &mut PrePassHoist,
        rt_ids: &mut super::FxHashSet<u64>,
        touched_ids: &mut super::FxHashSet<u64>,
    ) {
        out.clear();
        if cmd_idx + 1 >= commands.len()
            || !first_uavs.is_empty()
            || first_buf_hazards.iter().any(|&(_, is_uav)| is_uav)
        {
            return;
        }

        rt_ids.clear();
        for r in cur_rtvs {
            rt_ids.insert(r.resource_id);
        }
        if let Some(d) = cur_dsv {
            rt_ids.insert(d.resource_id);
        }

        touched_ids.clear();
        for &id in first_srvs {
            touched_ids.insert(id);
        }
        for &(id, _) in first_buf_hazards {
            touched_ids.insert(id);
        }
        for &(vb_id, _, _) in cur_vbs.values() {
            touched_ids.insert(vb_id);
        }
        if let Some((ib_id, _, _)) = cur_ib {
            touched_ids.insert(ib_id);
        }
        if let Some((pred_id, _, _)) = cur_predication {
            touched_ids.insert(pred_id);
        }
        if let D3d12ExecCommand::DrawIndirect {
            arg_buf_id,
            count_buf_id,
            ..
        }
        | D3d12ExecCommand::DrawIndexedIndirect {
            arg_buf_id,
            count_buf_id,
            ..
        }
        | D3d12ExecCommand::ExecuteIndirect {
            arg_buf_id,
            count_buf_id,
            ..
        }
        | D3d12ExecCommand::DispatchMeshIndirect {
            arg_buf_id,
            count_buf_id,
            ..
        } = &commands[cmd_idx]
        {
            touched_ids.insert(*arg_buf_id);
            if let Some(cid) = count_buf_id {
                touched_ids.insert(*cid);
            }
        }

        let has_pending_clear = |id: u64| -> bool {
            (!pending_rtv_clears.is_empty() && pending_rtv_clears.keys().any(|k| k.0 == id))
                || (!pending_dsv_clears.is_empty() && pending_dsv_clears.keys().any(|k| k.0 == id))
        };

        for (j, cmd) in commands.iter().enumerate().skip(cmd_idx + 1) {
            match cmd {
                D3d12ExecCommand::SetViewports(_) | D3d12ExecCommand::SetScissors(_) => {
                    if cur_rtvs.is_empty() && cur_dsv.is_none() {
                        break;
                    }
                }
                D3d12ExecCommand::SetShadingRate { .. }
                | D3d12ExecCommand::SetDepthBounds { .. }
                | D3d12ExecCommand::SetDepthBias { .. }
                | D3d12ExecCommand::SetLineWidth(_)
                | D3d12ExecCommand::SetStencilRef(_)
                | D3d12ExecCommand::SetBlendFactor(_)
                | D3d12ExecCommand::SetTopology(_) => {}
                D3d12ExecCommand::SetShadingRateImage(_) => break,
                D3d12ExecCommand::SetRenderTargets { rtvs, dsv } => {
                    if rtvs.as_slice() != cur_rtvs || *dsv != cur_dsv {
                        break;
                    }
                }
                D3d12ExecCommand::SetVertexBuffers { views, .. } => {
                    for &(res_id, _, _) in views {
                        if rt_ids.contains(&res_id) {
                            return;
                        }
                        if touched_ids.insert(res_id)
                            && self
                                .buffers
                                .get(&res_id)
                                .is_some_and(|b| b.pending_write_stage2 != 0)
                        {
                            out.vbs.push(res_id);
                        }
                    }
                }
                D3d12ExecCommand::SetIndexBuffer(ib) => {
                    if let Some((ib_id, _, _)) = ib {
                        if rt_ids.contains(ib_id) {
                            break;
                        }
                        if touched_ids.insert(*ib_id)
                            && self
                                .buffers
                                .get(ib_id)
                                .is_some_and(|b| b.pending_write_stage2 != 0)
                        {
                            out.ibs.push(*ib_id);
                        }
                    }
                }
                D3d12ExecCommand::SetPredication { buffer_res_id, .. } => {
                    if *buffer_res_id != 0 {
                        if rt_ids.contains(buffer_res_id) {
                            break;
                        }
                        if touched_ids.insert(*buffer_res_id)
                            && self
                                .buffers
                                .get(buffer_res_id)
                                .is_some_and(|b| b.pending_write_stage2 != 0)
                        {
                            out.preds.push(*buffer_res_id);
                        }
                    }
                }
                D3d12ExecCommand::EnhancedBarriers(b_list) => {
                    let mut conflict = false;
                    for b in b_list {
                        match b {
                            super::types::D3d12ExecEnhancedBarrier::Global(_) => {
                                conflict = true;
                                break;
                            }
                            super::types::D3d12ExecEnhancedBarrier::Buffer(bb) => {
                                if rt_ids.contains(&bb.resource_id)
                                    || touched_ids.contains(&bb.resource_id)
                                {
                                    conflict = true;
                                    break;
                                }
                            }
                            super::types::D3d12ExecEnhancedBarrier::Texture(tb) => {
                                if rt_ids.contains(&tb.resource_id)
                                    || touched_ids.contains(&tb.resource_id)
                                    || has_pending_clear(tb.resource_id)
                                {
                                    conflict = true;
                                    break;
                                }
                            }
                        }
                    }
                    if conflict {
                        break;
                    }
                    out.eb_cmds.push(j);
                    for b in b_list {
                        match b {
                            super::types::D3d12ExecEnhancedBarrier::Buffer(bb) => {
                                touched_ids.insert(bb.resource_id);
                            }
                            super::types::D3d12ExecEnhancedBarrier::Texture(tb) => {
                                touched_ids.insert(tb.resource_id);
                            }
                            super::types::D3d12ExecEnhancedBarrier::Global(_) => {}
                        }
                    }
                }
                D3d12ExecCommand::ResourceBarrier { resource_id, .. } => {
                    if rt_ids.contains(resource_id)
                        || touched_ids.contains(resource_id)
                        || has_pending_clear(*resource_id)
                    {
                        break;
                    }
                    out.legacy_cmds.push(j);
                    touched_ids.insert(*resource_id);
                }
                D3d12ExecCommand::ExecuteIndirect { args, .. }
                    if args
                        .iter()
                        .any(|a| matches!(a, D3d12ExecIndirectArg::Dispatch)) =>
                {
                    break;
                }
                D3d12ExecCommand::DrawInstanced { bindings, .. }
                | D3d12ExecCommand::DrawIndexedInstanced { bindings, .. }
                | D3d12ExecCommand::DrawIndirect { bindings, .. }
                | D3d12ExecCommand::DrawIndexedIndirect { bindings, .. }
                | D3d12ExecCommand::ExecuteIndirect { bindings, .. }
                | D3d12ExecCommand::DispatchMesh { bindings, .. }
                | D3d12ExecCommand::DispatchMeshIndirect { bindings, .. } => {
                    let mut has_uav = false;
                    for_each_storage_image_id(bindings, |_| has_uav = true);
                    for_each_srv_and_uav_buffer_ids(bindings, |_, is_uav| {
                        if is_uav {
                            has_uav = true;
                        }
                    });
                    if has_uav {
                        break;
                    }
                    let mut srv_conflict = false;
                    for_each_srv_texture_id(bindings, |id| {
                        if rt_ids.contains(&id) || has_pending_clear(id) {
                            srv_conflict = true;
                        }
                    });
                    if srv_conflict {
                        break;
                    }
                    if let D3d12ExecCommand::DrawIndirect {
                        arg_buf_id,
                        count_buf_id,
                        ..
                    }
                    | D3d12ExecCommand::DrawIndexedIndirect {
                        arg_buf_id,
                        count_buf_id,
                        ..
                    }
                    | D3d12ExecCommand::ExecuteIndirect {
                        arg_buf_id,
                        count_buf_id,
                        ..
                    }
                    | D3d12ExecCommand::DispatchMeshIndirect {
                        arg_buf_id,
                        count_buf_id,
                        ..
                    } = cmd
                    {
                        if rt_ids.contains(arg_buf_id)
                            || count_buf_id.is_some_and(|cid| rt_ids.contains(&cid))
                        {
                            break;
                        }
                        if touched_ids.insert(*arg_buf_id)
                            && self
                                .buffers
                                .get(arg_buf_id)
                                .is_some_and(|b| b.pending_write_stage2 != 0)
                        {
                            out.ind_bufs.push(*arg_buf_id);
                        }
                        if let Some(cid) = count_buf_id {
                            if touched_ids.insert(*cid)
                                && self
                                    .buffers
                                    .get(cid)
                                    .is_some_and(|b| b.pending_write_stage2 != 0)
                            {
                                out.ind_bufs.push(*cid);
                            }
                        }
                    }
                    for_each_srv_texture_id(bindings, |id| {
                        if touched_ids.insert(id) {
                            out.srvs.push(id);
                        }
                    });
                    for_each_srv_and_uav_buffer_ids(bindings, |id, _| {
                        if !rt_ids.contains(&id)
                            && touched_ids.insert(id)
                            && self
                                .buffers
                                .get(&id)
                                .is_some_and(|b| b.pending_write_stage2 != 0)
                        {
                            out.ro_bufs.push(id);
                        }
                    });
                }
                _ => break,
            }
        }
    }
}

#[derive(Default)]
struct PrePassHoist {
    eb_cmds: Vec<usize>,
    legacy_cmds: Vec<usize>,
    srvs: Vec<u64>,
    ro_bufs: Vec<u64>,
    vbs: Vec<u64>,
    ibs: Vec<u64>,
    preds: Vec<u64>,
    ind_bufs: Vec<u64>,
}

impl PrePassHoist {
    fn clear(&mut self) {
        self.eb_cmds.clear();
        self.legacy_cmds.clear();
        self.srvs.clear();
        self.ro_bufs.clear();
        self.vbs.clear();
        self.ibs.clear();
        self.preds.clear();
        self.ind_bufs.clear();
    }

    fn bufs_empty(&self) -> bool {
        self.ro_bufs.is_empty()
            && self.vbs.is_empty()
            && self.ibs.is_empty()
            && self.preds.is_empty()
            && self.ind_bufs.is_empty()
    }
}

/// Computes `render_area` for attachmentless dynamic rendering (UAV-only raster passes such as
/// cluster light assignment), falling back to scissor rects when no viewport is bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BufferCopyPlan {
    NoOp,
    Direct,
    OverlapBounce,
}

#[must_use]
pub(super) fn classify_buffer_copy(
    same_vk_buffer: bool,
    src_offset: u64,
    dst_offset: u64,
    copy_sz: u64,
) -> BufferCopyPlan {
    if copy_sz == 0 || (same_vk_buffer && src_offset == dst_offset) {
        return BufferCopyPlan::NoOp;
    }
    if same_vk_buffer {
        let src_end = src_offset.saturating_add(copy_sz);
        let dst_end = dst_offset.saturating_add(copy_sz);
        if src_offset < dst_end && dst_offset < src_end {
            return BufferCopyPlan::OverlapBounce;
        }
    }
    BufferCopyPlan::Direct
}

#[must_use]
fn normalize_finite_zero(v: f32) -> f32 {
    if !v.is_finite() || v == 0.0 {
        0.0
    } else {
        v
    }
}

#[must_use]
pub(super) fn sanitize_depth_bias(
    constant_factor: f32,
    clamp: f32,
    slope_factor: f32,
    clamp_supported: bool,
) -> (f32, f32, f32) {
    let c = normalize_finite_zero(constant_factor);
    let cl = if clamp_supported {
        normalize_finite_zero(clamp)
    } else {
        0.0
    };
    let s = normalize_finite_zero(slope_factor);
    (c, cl, s)
}

#[must_use]
pub(super) fn sanitize_line_width(width: f32, wide_lines_supported: bool) -> f32 {
    if !wide_lines_supported || !width.is_finite() || width <= 0.0 {
        1.0
    } else {
        width
    }
}

pub(super) fn attachmentless_render_area(
    viewports: &[[f32; 6]],
    scissors: &[[i32; 4]],
) -> (u32, u32) {
    let mut w = 0u32;
    let mut h = 0u32;
    for vp in viewports {
        let right = (vp[0].max(0.0) + vp[2].max(0.0)).ceil();
        let bottom = (vp[1].max(0.0) + vp[3].max(0.0)).ceil();
        if right.is_finite() && right > 0.0 {
            w = w.max((right as u32).min(16384));
        }
        if bottom.is_finite() && bottom > 0.0 {
            h = h.max((bottom as u32).min(16384));
        }
    }
    if w == 0 || h == 0 {
        for sc in scissors {
            if sc[2] > 0 {
                w = w.max((sc[2] as u32).min(16384));
            }
            if sc[3] > 0 {
                h = h.max((sc[3] as u32).min(16384));
            }
        }
    }
    (w.max(1), h.max(1))
}

/// Converts D3D12 dynamic viewport and scissor arrays into Vulkan equivalents, enforcing
/// `viewportCount == scissorCount` for `VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT` /
/// `SCISSOR_WITH_COUNT` (up to `max_viewports`, clamped to `1..=16`).
#[allow(clippy::too_many_arguments)]
pub(super) fn fill_multi_viewports_and_scissors(
    cur_viewports: &[[f32; 6]],
    cur_scissors: &[[i32; 4]],
    area_w: u32,
    area_h: u32,
    max_viewports: usize,
    use_with_count: bool,
    out_vps: &mut Vec<VkViewport>,
    out_scs: &mut Vec<VkRect2D>,
    out_vp_keys: &mut Vec<[u32; 6]>,
    out_sc_keys: &mut Vec<[i32; 4]>,
) {
    out_vps.clear();
    out_scs.clear();
    out_vp_keys.clear();
    out_sc_keys.clear();

    let cap = if use_with_count {
        max_viewports.clamp(1, 16)
    } else {
        1
    };

    if cur_viewports.is_empty() {
        out_vps.push(VkViewport {
            x: 0.0,
            // Negative viewport height aligns Vulkan screen Y (+Y down) with D3D12 clip-space (+Y up).
            y: (area_h as f32).max(1.0),
            width: (area_w as f32).max(1.0),
            height: -(area_h as f32).max(1.0),
            min_depth: 0.0,
            max_depth: 1.0,
        });
    } else {
        for &vp in cur_viewports.iter().take(cap) {
            let h = vp[3].max(1.0);
            out_vps.push(VkViewport {
                x: vp[0],
                y: vp[1] + h,
                width: vp[2].max(1.0),
                height: -h,
                min_depth: vp[4],
                max_depth: vp[5],
            });
        }
    }

    let max_x = area_w as i32;
    let max_y = area_h as i32;
    if cur_scissors.is_empty() {
        out_scs.push(VkRect2D {
            offset: [0, 0],
            extent: [area_w, area_h],
        });
    } else {
        for &sc in cur_scissors.iter().take(cap) {
            let sx = sc[0].clamp(0, max_x);
            let sy = sc[1].clamp(0, max_y);
            let sw = sc[2].saturating_sub(sx).clamp(0, max_x - sx) as u32;
            let sh = sc[3].saturating_sub(sy).clamp(0, max_y - sy) as u32;
            out_scs.push(VkRect2D {
                offset: [sx, sy],
                extent: [sw, sh],
            });
        }
    }

    if use_with_count {
        let target_count = out_vps.len().max(out_scs.len()).clamp(1, cap);
        if let Some(&last_vp) = out_vps.last() {
            while out_vps.len() < target_count {
                out_vps.push(last_vp);
            }
        }
        if let Some(&last_sc) = out_scs.last() {
            while out_scs.len() < target_count {
                out_scs.push(last_sc);
            }
        }
    }

    for vk_vp in out_vps.iter() {
        out_vp_keys.push([
            vk_vp.x.to_bits(),
            vk_vp.y.to_bits(),
            vk_vp.width.to_bits(),
            vk_vp.height.to_bits(),
            vk_vp.min_depth.to_bits(),
            vk_vp.max_depth.to_bits(),
        ]);
    }
    for vk_sc in out_scs.iter() {
        out_sc_keys.push([
            vk_sc.offset[0],
            vk_sc.offset[1],
            vk_sc.extent[0] as i32,
            vk_sc.extent[1] as i32,
        ]);
    }
}

#[inline]
const fn ranges_overlap(off_a: u64, size_a: u64, off_b: u64, size_b: u64) -> bool {
    if size_a == 0 || size_b == 0 {
        return false;
    }
    let end_a = off_a.saturating_add(size_a);
    let end_b = off_b.saturating_add(size_b);
    off_a < end_b && off_b < end_a
}

/// Chooses a spec-valid power-of-two `shadingRateAttachmentTexelSize` within the device's
/// `[min_tx, max_tx]` limits and `max_aspect` ratio so `ceil(renderArea / texelSize) <= sri_dims`.
fn resolve_shading_rate_texel_size(
    render_w: u32,
    render_h: u32,
    sri_w: u32,
    sri_h: u32,
    min_tx: [u32; 2],
    max_tx: [u32; 2],
    max_aspect: u32,
) -> Option<[u32; 2]> {
    let min_x = min_tx[0].max(1).next_power_of_two();
    let min_y = min_tx[1].max(1).next_power_of_two();
    let max_x = max_tx[0].max(min_x);
    let max_y = max_tx[1].max(min_y);
    let aspect_lim = max_aspect.max(1);
    let mut tx = min_x;
    while tx <= max_x {
        if render_w.div_ceil(tx) <= sri_w {
            let mut ty = min_y;
            while ty <= max_y {
                if render_h.div_ceil(ty) <= sri_h {
                    let ratio_ok = tx.max(ty) / tx.min(ty) <= aspect_lim;
                    if ratio_ok {
                        return Some([tx, ty]);
                    }
                }
                match ty.checked_mul(2) {
                    Some(next) if next > ty => ty = next,
                    _ => break,
                }
            }
        }
        match tx.checked_mul(2) {
            Some(next) if next > tx => tx = next,
            _ => break,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_multi_viewports_and_scissors_preserves_and_matches_counts() {
        let mut vps = Vec::new();
        let mut scs = Vec::new();
        let mut vp_keys = Vec::new();
        let mut sc_keys = Vec::new();
        fill_multi_viewports_and_scissors(
            &[
                [0.0, 0.0, 8.0, 8.0, 0.0, 1.0],
                [8.0, 0.0, 8.0, 8.0, 0.0, 1.0],
            ],
            &[[0, 0, 8, 4]],
            16,
            8,
            16,
            true,
            &mut vps,
            &mut scs,
            &mut vp_keys,
            &mut sc_keys,
        );
        assert_eq!(vps.len(), 2);
        assert_eq!(scs.len(), 2);
        assert_eq!(vps[1].x, 8.0);
        assert_eq!(vps[1].height, -8.0);
        assert_eq!(scs[0].extent, [8, 4]);
        assert_eq!(scs[1].extent, [8, 4]);

        // Fallback mode clamps to 1.
        fill_multi_viewports_and_scissors(
            &[
                [0.0, 0.0, 8.0, 8.0, 0.0, 1.0],
                [8.0, 0.0, 8.0, 8.0, 0.0, 1.0],
            ],
            &[[0, 0, 8, 4], [8, 4, 16, 8]],
            16,
            8,
            16,
            false,
            &mut vps,
            &mut scs,
            &mut vp_keys,
            &mut sc_keys,
        );
        assert_eq!(vps.len(), 1);
        assert_eq!(scs.len(), 1);

        // Caps at 16 viewports even when device reports more.
        let twenty: Vec<[f32; 6]> = (0..20)
            .map(|i| [i as f32, 0.0, 4.0, 4.0, 0.0, 1.0])
            .collect();
        fill_multi_viewports_and_scissors(
            &twenty,
            &[],
            64,
            16,
            32,
            true,
            &mut vps,
            &mut scs,
            &mut vp_keys,
            &mut sc_keys,
        );
        assert_eq!(vps.len(), 16);
        assert_eq!(scs.len(), 16);
    }

    #[test]
    fn attachmentless_render_area_uses_viewport_and_scissor_bounds() {
        assert_eq!(
            attachmentless_render_area(&[[0.0, 0.0, 320.0, 180.0, 0.0, 1.0]], &[]),
            (320, 180)
        );
        assert_eq!(
            attachmentless_render_area(&[], &[[0, 0, 640, 360]]),
            (640, 360)
        );
        assert_eq!(attachmentless_render_area(&[], &[]), (1, 1));
    }

    #[test]
    fn entry305_copy_buffer_plan_and_dynamic_state_sanitization() {
        // Zero-size and identical self-copy are no-ops.
        assert_eq!(classify_buffer_copy(false, 0, 0, 0), BufferCopyPlan::NoOp);
        assert_eq!(classify_buffer_copy(true, 16, 16, 64), BufferCopyPlan::NoOp);
        // Different buffers or disjoint same-buffer ranges copy directly.
        assert_eq!(
            classify_buffer_copy(false, 16, 16, 64),
            BufferCopyPlan::Direct
        );
        assert_eq!(
            classify_buffer_copy(true, 0, 64, 64),
            BufferCopyPlan::Direct
        );
        assert_eq!(
            classify_buffer_copy(true, 64, 0, 64),
            BufferCopyPlan::Direct
        );
        // Overlapping same-buffer ranges require bounce copy.
        assert_eq!(
            classify_buffer_copy(true, 0, 32, 64),
            BufferCopyPlan::OverlapBounce
        );
        assert_eq!(
            classify_buffer_copy(true, 32, 0, 64),
            BufferCopyPlan::OverlapBounce
        );
        assert_eq!(
            classify_buffer_copy(true, 10, 11, 2),
            BufferCopyPlan::OverlapBounce
        );
        // Overflow-safe upper bound checks.
        assert_eq!(
            classify_buffer_copy(true, u64::MAX - 8, u64::MAX - 4, 32),
            BufferCopyPlan::OverlapBounce
        );

        // Depth bias sanitization handles non-finite values, -0.0 normalization, and clamp gating.
        assert_eq!(
            sanitize_depth_bias(f32::NAN, f32::INFINITY, f32::NEG_INFINITY, true),
            (0.0, 0.0, 0.0)
        );
        assert_eq!(
            sanitize_depth_bias(-2.0, 0.25, -1.5, true),
            (-2.0, 0.25, -1.5)
        );
        assert_eq!(
            sanitize_depth_bias(-2.0, 0.25, -1.5, false),
            (-2.0, 0.0, -1.5)
        );
        assert_eq!(sanitize_depth_bias(-0.0, -0.0, -0.0, true).0.to_bits(), 0);

        // Line width sanitization enforces 1.0 when wideLines is unavailable or input is invalid.
        assert_eq!(sanitize_line_width(f32::NAN, true), 1.0);
        assert_eq!(sanitize_line_width(0.0, true), 1.0);
        assert_eq!(sanitize_line_width(-3.0, true), 1.0);
        assert_eq!(sanitize_line_width(2.5, false), 1.0);
        assert_eq!(sanitize_line_width(2.5, true), 2.5);
    }
}
