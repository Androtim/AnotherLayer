//! Queue resolution, timeline fence tracking, command buffer recording & submission,
//! and batch retirement for [`super::D3d12VkExecutor`].

use super::barriers::{
    image_barrier_aspect_mask, srv_image_layout_for_res, transition_image_layout_for_queue,
};
use super::descriptors::{for_each_srv_texture_id, for_each_storage_image_id};
use super::ffi::{
    encode_dxgi_clear_texel, vk_format_has_stencil, VkClearAttachment, VkClearDepthStencilValue,
    VkClearRect, VkConditionalRenderingBeginInfoEXT, VkDescriptorPool, VkImageCopy, VkImageResolve,
    VK_ATTACHMENT_LOAD_OP_LOAD, VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT,
    VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    VK_INDEX_TYPE_UINT16, VK_INDEX_TYPE_UINT32, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
};
use super::memory::GpuBufferRes;
use super::timestamps::{
    PendingQueryResolve, D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_TIMESTAMP,
};
use super::types::{
    D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecQueueKind, D3d12ExecRenderTarget,
};
use super::D3d12VkExecutor;
use crate::vulkan::{
    FnWaitSemaphores, VkBuffer, VkClearColorValue, VkClearValue, VkCommandBuffer, VkCommandPool,
    VkExtent2D, VkFlags, VkImageSubresourceLayers, VkImageSubresourceRange, VkQueue, VkRect2D,
    VkRenderingAttachmentInfo, VkRenderingInfo, VkSemaphore, VkSemaphoreWaitInfo, VkViewport,
    VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TYPE_3D, VK_NULL_HANDLE, VK_PIPELINE_BIND_POINT_GRAPHICS,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SHARING_MODE_CONCURRENT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STENCIL_FACE_FRONT_AND_BACK, VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
    VK_STRUCTURE_TYPE_RENDERING_INFO_VAL, VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, VK_SUCCESS,
};
use al_core::{AlError, ErrorKind};
use std::collections::BTreeMap;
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

pub(super) struct PendingTimelineSubmit {
    pub queue_slot: usize,
    pub pool: VkCommandPool,
    pub cmd: VkCommandBuffer,
    pub desc_pool: VkDescriptorPool,
    pub inline_ubos: Vec<GpuBufferRes>,
    pub completion_val: u64,
}

/// A Vulkan submission held briefly when multiple D3D12 queues share a single `VkQueue`
/// (e.g., Mesa `llvmpipe`) and a wait fence has not yet been submitted on another D3D12 queue,
/// preventing FIFO deadlock on the shared `VkQueue`.
pub(super) struct DeferredQueueOp {
    pub queue: D3d12ExecQueueKind,
    pub pool: VkCommandPool,
    pub cmd: VkCommandBuffer,
    pub desc_pool: VkDescriptorPool,
    pub inline_ubos: Vec<GpuBufferRes>,
    pub wait_fences: Vec<(u64, u64)>,
    pub signal_fences: Vec<(u64, u64)>,
}

pub(super) fn queue_kind_slot(kind: D3d12ExecQueueKind) -> usize {
    match kind {
        D3d12ExecQueueKind::Direct => 0,
        D3d12ExecQueueKind::Compute => 1,
        D3d12ExecQueueKind::Copy => 2,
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
            D3d12ExecQueueKind::Compute => (
                self.vk_dev.async_compute_queue(),
                self.vk_dev.compute_command_pool(),
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    | VK_PIPELINE_STAGE_TRANSFER_BIT
                    | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
            ),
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

    pub(super) fn retire_completed_submissions(&mut self) {
        if self.pending_submits.is_empty() {
            return;
        }
        let completed = [
            self.vk_dev
                .timeline_semaphore_value(self.exec_tracker_sems[0])
                .unwrap_or(0),
            self.vk_dev
                .timeline_semaphore_value(self.exec_tracker_sems[1])
                .unwrap_or(0),
            self.vk_dev
                .timeline_semaphore_value(self.exec_tracker_sems[2])
                .unwrap_or(0),
        ];
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut remaining = Vec::with_capacity(self.pending_submits.len());
        for sub in self.pending_submits.drain(..) {
            if sub.completion_val <= completed[sub.queue_slot] {
                self.vk_dev.free_cmd_in_pool(sub.pool, sub.cmd);
                if sub.desc_pool != VK_NULL_HANDLE {
                    unsafe {
                        (self.fns.destroy_descriptor_pool)(dev, sub.desc_pool, ptr::null());
                    }
                }
                for b in sub.inline_ubos {
                    unsafe {
                        (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                        if b.owns_memory {
                            (dfns.free_memory)(dev, b.memory, ptr::null());
                        }
                    }
                }
            } else {
                remaining.push(sub);
            }
        }
        self.pending_submits = remaining;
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
        if !self.pending_submits.is_empty() {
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

    pub(super) fn vk_queue_is_shared(&self, queue: D3d12ExecQueueKind) -> bool {
        let target = self.resolve_queue(queue).0;
        [
            D3d12ExecQueueKind::Direct,
            D3d12ExecQueueKind::Compute,
            D3d12ExecQueueKind::Copy,
        ]
        .into_iter()
        .any(|other| other != queue && self.resolve_queue(other).0 == target)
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

    fn submit_ready_op(&mut self, op: DeferredQueueOp) -> Result<(), AlError> {
        let queue_slot = queue_kind_slot(op.queue);
        let (vk_queue, pool, wait_stage) = self.resolve_queue(op.queue);
        let mut wait_pairs = Vec::with_capacity(op.wait_fences.len());
        for &(fid, val) in &op.wait_fences {
            let &(sem, _) = self.fences.get(&fid).ok_or_else(|| {
                AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown wait fence {fid}"))
            })?;
            wait_pairs.push((sem, val, wait_stage));
        }

        let tracker_val = self.exec_tracker_seqs[queue_slot] + 1;
        let cleanup_op = |this: &Self, op: DeferredQueueOp| {
            let dfns = this.vk_dev.device_fns();
            let dev = this.vk_dev.vk_device();
            this.vk_dev.free_cmd_in_pool(op.pool, op.cmd);
            if op.desc_pool != VK_NULL_HANDLE {
                unsafe {
                    (this.fns.destroy_descriptor_pool)(dev, op.desc_pool, ptr::null());
                }
            }
            for b in op.inline_ubos {
                unsafe {
                    (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                    if b.owns_memory {
                        (dfns.free_memory)(dev, b.memory, ptr::null());
                    }
                }
            }
        };

        let mut signal_pairs = vec![(self.exec_tracker_sems[queue_slot], tracker_val)];
        let mut signaled_user_fences: Vec<(u64, u64)> = Vec::new();
        for &(fid, val) in &op.signal_fences {
            let Some(&(sem, last_submitted)) = self.fences.get(&fid) else {
                cleanup_op(self, op);
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown signal fence {fid}"),
                ));
            };
            let cur = self
                .vk_dev
                .timeline_semaphore_value(sem)
                .unwrap_or(0)
                .max(last_submitted);
            if val > cur {
                signal_pairs.push((sem, val));
                signaled_user_fences.push((fid, val));
            }
        }

        if let Err(e) =
            self.vk_dev
                .submit_queue_timeline(vk_queue, op.cmd, &wait_pairs, &signal_pairs)
        {
            cleanup_op(self, op);
            return Err(e);
        }
        self.exec_tracker_seqs[queue_slot] = tracker_val;
        for (fid, val) in signaled_user_fences {
            if let Some(entry) = self.fences.get_mut(&fid) {
                entry.1 = entry.1.max(val);
            }
        }
        self.pending_submits.push(PendingTimelineSubmit {
            queue_slot,
            pool,
            cmd: op.cmd,
            desc_pool: op.desc_pool,
            inline_ubos: op.inline_ubos,
            completion_val: tracker_val,
        });
        Ok(())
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
                    self.submit_ready_op(op)?;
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

    fn submit_or_defer_op(&mut self, op: DeferredQueueOp) -> Result<(), AlError> {
        let queue_has_deferred = self
            .deferred_shared_submits
            .iter()
            .any(|d| d.queue == op.queue);
        let must_defer = self.vk_queue_is_shared(op.queue)
            && (queue_has_deferred || !self.deferred_wait_fences_ready(&op.wait_fences));
        if must_defer {
            self.deferred_shared_submits.push(op);
            return Ok(());
        }
        self.submit_ready_op(op)?;
        self.flush_ready_deferred_submits()?;
        Ok(())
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

        let cmd = self.vk_dev.alloc_and_begin_cmd_in_pool(pool)?;
        let res = unsafe { (self.vk_dev.device_fns().end_command_buffer)(cmd) };
        if res != VK_SUCCESS {
            self.vk_dev.free_cmd_in_pool(pool, cmd);
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkEndCommandBuffer(queue_signal) failed: {res}"),
            ));
        }
        self.submit_or_defer_op(DeferredQueueOp {
            queue,
            pool,
            cmd,
            desc_pool: VK_NULL_HANDLE,
            inline_ubos: Vec::new(),
            wait_fences: wait_fences.to_vec(),
            signal_fences: vec![(signal_fence_id, signal_value)],
        })
    }

    pub(super) fn record_and_submit(
        &mut self,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: &mut VkDescriptorPool,
        commands: &[D3d12ExecCommand],
        wait_fences: &[(u64, u64)],
        signal_fences: &[(u64, u64)],
    ) -> Result<(usize, usize, usize, Vec<PendingQueryResolve>), AlError> {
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

        let vk_cmd = self.vk_dev.alloc_and_begin_cmd_in_pool(pool)?;
        let (draw_calls, compute_dispatches, vk_barriers, pending_queries) =
            match self.record_commands(vk_cmd, queue_kind, *batch_pool, commands) {
                Ok(v) => v,
                Err(e) => {
                    self.vk_dev.free_cmd_in_pool(pool, vk_cmd);
                    return Err(e);
                }
            };
        let end_res = unsafe { (self.vk_dev.device_fns().end_command_buffer)(vk_cmd) };
        if end_res != VK_SUCCESS {
            self.vk_dev.free_cmd_in_pool(pool, vk_cmd);
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkEndCommandBuffer failed: {end_res}"),
            ));
        }

        let inline_ubos = std::mem::take(&mut self.inline_ubo_bufs);
        // Transfer descriptor pool ownership to DeferredQueueOp before submission so a
        // subsequent flush_ready_deferred_submits error cannot double-free an in-flight pool.
        let owned_pool = std::mem::replace(batch_pool, VK_NULL_HANDLE);
        self.submit_or_defer_op(DeferredQueueOp {
            queue: queue_kind,
            pool,
            cmd: vk_cmd,
            desc_pool: owned_pool,
            inline_ubos,
            wait_fences: wait_fences.to_vec(),
            signal_fences: signal_fences.to_vec(),
        })?;
        Ok((draw_calls, compute_dispatches, vk_barriers, pending_queries))
    }

    pub(super) fn record_commands(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: VkDescriptorPool,
        commands: &[D3d12ExecCommand],
    ) -> Result<(usize, usize, usize, Vec<PendingQueryResolve>), AlError> {
        let mut vk_barriers = 0usize;
        let mut draw_calls = 0usize;
        let mut compute_dispatches = 0usize;

        let ts_valid_bits = self.queue_timestamp_valid_bits(queue_kind);
        let mut pre_reset_unused =
            self.reset_batch_queries_before_pass(vk_cmd, commands, ts_valid_bits)?;
        let mut pending_query_resolves = Vec::new();
        let mut wrote_gpu_work = false;

        let mut cur_rtvs: Vec<D3d12ExecRenderTarget> = Vec::new();
        let mut cur_dsv: Option<D3d12ExecRenderTarget> = None;
        let mut in_render_pass = false;
        let mut deferred_occlusion_begins: Vec<(u64, u32, u32)> = Vec::new();
        let mut active_occlusion_queries: Vec<(u64, u32, u32)> = Vec::new();
        let mut cur_predication: Option<(u64, u64, u32)> = None;
        let mut cur_viewports: Vec<[f32; 6]> = Vec::new();
        let mut cur_scissors: Vec<[i32; 4]> = Vec::new();
        let mut cur_shading_rate: (u32, u32, [u32; 2]) = (1, 1, [0, 0]);
        let mut cur_depth_bounds: (f32, f32) = (0.0, 1.0);
        let mut cur_stencil_ref: u32 = 0;
        let mut cur_blend_factor: [f32; 4] = [1.0; 4];
        let mut cur_topology: u32 = 4; // TRIANGLELIST
        let mut cur_vbs: BTreeMap<u32, (u64, u64, u32)> = BTreeMap::new();
        let mut cur_ib: Option<(u64, u64, u32)> = None;
        let mut clear_staging_cache: BTreeMap<(u64, [u32; 4], u32), VkBuffer> = BTreeMap::new();
        let (eb_queue, eb_caps) = self.enhanced_barrier_queue_and_caps(queue_kind);
        let mut enhanced_translator =
            crate::enhanced_barriers::EnhancedBarrierTranslator::new(eb_queue, eb_caps);

        for command in commands {
            match command {
                D3d12ExecCommand::EnhancedBarriers(barriers) => {
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.execute_enhanced_barriers(
                        &mut enhanced_translator,
                        vk_cmd,
                        queue_kind,
                        barriers,
                        &mut vk_barriers,
                    );
                }
                D3d12ExecCommand::ResourceBarrier {
                    resource_id,
                    before,
                    after,
                } => {
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.execute_legacy_resource_barrier(
                        vk_cmd,
                        queue_kind,
                        *resource_id,
                        *before,
                        *after,
                        &mut vk_barriers,
                    );
                }
                D3d12ExecCommand::SetRenderTargets { rtvs, dsv } => {
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    cur_rtvs = rtvs.clone();
                    cur_dsv = *dsv;
                }
                D3d12ExecCommand::SetViewports(vps) => {
                    if in_render_pass && cur_rtvs.is_empty() && cur_dsv.is_none() {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    cur_viewports = vps.clone();
                }
                D3d12ExecCommand::SetScissors(scs) => {
                    if in_render_pass && cur_rtvs.is_empty() && cur_dsv.is_none() {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    cur_scissors = scs.clone();
                }
                D3d12ExecCommand::SetShadingRate {
                    width,
                    height,
                    combiners,
                } => {
                    cur_shading_rate = (*width, *height, *combiners);
                }
                D3d12ExecCommand::SetDepthBounds { min, max } => {
                    cur_depth_bounds = (*min, *max);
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
                        cur_vbs.insert(*start_slot + i as u32, (res_id, off, stride));
                    }
                }
                D3d12ExecCommand::SetIndexBuffer(ib) => {
                    cur_ib = *ib;
                }
                D3d12ExecCommand::AliasingBarrier { after_id, .. } => {
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    if *after_id != 0 {
                        if let Some(after_img) = self.images.get_mut(after_id) {
                            after_img.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                        }
                    }
                }
                D3d12ExecCommand::BeginQuery {
                    query_heap_id,
                    query_type,
                    index,
                } => {
                    self.record_begin_query(
                        vk_cmd,
                        &mut in_render_pass,
                        &mut pre_reset_unused,
                        &mut deferred_occlusion_begins,
                        &mut active_occlusion_queries,
                        *query_heap_id,
                        *query_type,
                        *index,
                    );
                }
                D3d12ExecCommand::EndQuery {
                    query_heap_id,
                    query_type,
                    index,
                } => {
                    self.record_end_query(
                        vk_cmd,
                        &mut in_render_pass,
                        wrote_gpu_work,
                        &mut pre_reset_unused,
                        &mut deferred_occlusion_begins,
                        &mut active_occlusion_queries,
                        *query_heap_id,
                        *query_type,
                        *index,
                        ts_valid_bits,
                    );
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
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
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
                        wrote_gpu_work = true;
                    } else if *query_type == D3D12_QUERY_TYPE_TIMESTAMP {
                        if self.can_resolve_queries_on_gpu(
                            *query_heap_id,
                            *start_index,
                            *num_queries,
                            *dst_res_id,
                            true,
                            ts_valid_bits,
                        ) {
                            self.end_render_pass_with_queries(
                                vk_cmd,
                                &mut in_render_pass,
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
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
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
                        (img.image, base, mw, mh, is_3d, max_layers, bl, lc)
                    });
                    if let Some((img_handle, base, mw, mh, is_3d, max_layers, bl, lc)) = clear_dims
                    {
                        if rects.is_empty() && (!is_3d || (bl == 0 && lc >= max_layers)) {
                            let img = self.images.get_mut(resource_id).unwrap();
                            transition_image_layout_for_queue(
                                &self.vk_dev,
                                vk_cmd,
                                img,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                queue_kind,
                                &mut vk_barriers,
                            );
                            let (range_bl, range_lc) = if is_3d { (0, 1) } else { (bl, lc) };
                            let range = VkImageSubresourceRange {
                                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                                base_mip_level: base,
                                level_count: 1,
                                base_array_layer: range_bl,
                                layer_count: range_lc,
                            };
                            let cv = VkClearColorValue { float32: *color };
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
                        } else {
                            {
                                let img = self.images.get_mut(resource_id).unwrap();
                                transition_image_layout_for_queue(
                                    &self.vk_dev,
                                    vk_cmd,
                                    img,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                    queue_kind,
                                    &mut vk_barriers,
                                );
                            }
                            let view = self.get_or_create_layered_view_for_id(
                                *resource_id,
                                base,
                                1,
                                bl,
                                lc,
                                lc > 1,
                                false,
                            )?;
                            let mut clear_rects = Vec::with_capacity(rects.len().max(1));
                            if rects.is_empty() {
                                clear_rects.push(VkClearRect {
                                    rect: VkRect2D {
                                        offset: [0, 0],
                                        extent: [mw, mh],
                                    },
                                    base_array_layer: 0,
                                    layer_count: lc,
                                });
                            } else {
                                for r in rects {
                                    let x0 = r[0].clamp(0, mw as i32);
                                    let y0 = r[1].clamp(0, mh as i32);
                                    let x1 = r[2].clamp(x0, mw as i32);
                                    let y1 = r[3].clamp(y0, mh as i32);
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
                            }
                            if !clear_rects.is_empty() {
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
                                        color: VkClearColorValue { float32: *color },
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
                                        color: VkClearColorValue { float32: *color },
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
                            }
                        }
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    wrote_gpu_work = true;
                }
                D3d12ExecCommand::ClearDsv {
                    resource_id,
                    mip_slice,
                    first_array_slice,
                    array_size,
                    clear_flags,
                    depth,
                    stencil,
                } => {
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    if let Some(img) = self.images.get_mut(resource_id) {
                        let base = (*mip_slice).min(img.mip_levels.saturating_sub(1));
                        let (bl, lc) = if img.image_type == VK_IMAGE_TYPE_3D {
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
                        let img_handle = img.image;
                        let clear_depth = (*clear_flags & 1) != 0 || *clear_flags == 0;
                        let clear_stencil = vk_format_has_stencil(img.vk_format)
                            && ((*clear_flags & 2) != 0 || *clear_flags == 0);
                        let mut aspect_mask = if clear_depth {
                            VK_IMAGE_ASPECT_DEPTH_BIT
                        } else {
                            0
                        };
                        if clear_stencil {
                            aspect_mask |= VK_IMAGE_ASPECT_STENCIL_BIT;
                        }
                        if aspect_mask != 0 {
                            transition_image_layout_for_queue(
                                &self.vk_dev,
                                vk_cmd,
                                img,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                queue_kind,
                                &mut vk_barriers,
                            );
                            let range = VkImageSubresourceRange {
                                aspect_mask,
                                base_mip_level: base,
                                level_count: 1,
                                base_array_layer: bl,
                                layer_count: lc,
                            };
                            let cd = VkClearDepthStencilValue {
                                depth: *depth,
                                stencil: u32::from(*stencil),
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
                        }
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    wrote_gpu_work = true;
                }
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id,
                    dst_offset,
                    src_id,
                    src_offset,
                    num_bytes,
                } => {
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    if let (Some(dst), Some(src)) =
                        (self.buffers.get(dst_id), self.buffers.get(src_id))
                    {
                        let avail_src = src.size_bytes.saturating_sub(*src_offset);
                        let avail_dst = dst.size_bytes.saturating_sub(*dst_offset);
                        let copy_sz = (*num_bytes).min(avail_src).min(avail_dst);
                        if copy_sz > 0 {
                            let region = [*src_offset, *dst_offset, copy_sz];
                            unsafe {
                                (self.vk_dev.device_fns().cmd_copy_buffer)(
                                    vk_cmd, src.buffer, dst.buffer, 1, &region,
                                );
                            }
                            self.emit_global_rw_barrier_for_queue(
                                vk_cmd,
                                queue_kind,
                                &mut vk_barriers,
                            );
                            wrote_gpu_work = true;
                        }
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
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    let src_buf = self
                        .buffers
                        .get(src_buf_id)
                        .map(|b| (b.buffer, b.size_bytes));
                    let dst_meta = self.images.get(dst_tex_id).map(|i| {
                        (
                            i.image,
                            i.dxgi_format,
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
                        Some((di, dxgi, iw, ih, idepth, ilayers, imips, is_d, img_type)),
                    ) = (src_buf, dst_meta)
                    {
                        let img_ref = self.images.get_mut(dst_tex_id).unwrap();
                        transition_image_layout_for_queue(
                            &self.vk_dev,
                            vk_cmd,
                            img_ref,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            queue_kind,
                            &mut vk_barriers,
                        );
                        let mip = (*dst_mip).min(imips.saturating_sub(1));
                        let mw = (iw >> mip).max(1);
                        let mh = (ih >> mip).max(1);
                        let is_3d = img_type == VK_IMAGE_TYPE_3D;
                        let md = if is_3d { (idepth >> mip).max(1) } else { 1 };
                        let cw = (*width).max(1).min(mw.saturating_sub(*dst_x));
                        let ch = (*height).max(1).min(mh.saturating_sub(*dst_y));
                        let dz = if is_3d {
                            (*dst_z).min(md.saturating_sub(1))
                        } else {
                            0
                        };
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
                        let (row_len_texels, buf_img_h, min_copy_bytes) = if let Some(block_bytes) =
                            super::ffi::bc_block_bytes(dxgi)
                        {
                            let blocks_x = cw.div_ceil(4);
                            let blocks_y = ch.div_ceil(4);
                            let row_blocks = if *row_pitch >= blocks_x * block_bytes
                                && (*row_pitch % block_bytes) == 0
                            {
                                *row_pitch / block_bytes
                            } else {
                                blocks_x
                            };
                            let row_stride_bytes = u64::from(row_blocks) * u64::from(block_bytes);
                            let slice_bytes = u64::from(blocks_y).saturating_mul(row_stride_bytes);
                            let single_min_b = if blocks_y == 0 {
                                0
                            } else {
                                u64::from(blocks_y - 1)
                                    .saturating_mul(row_stride_bytes)
                                    .saturating_add(u64::from(blocks_x) * u64::from(block_bytes))
                            };
                            let min_b = u64::from(cd.saturating_sub(1))
                                .saturating_mul(slice_bytes)
                                .saturating_add(single_min_b);
                            (row_blocks * 4, blocks_y * 4, min_b)
                        } else {
                            let bpp = super::ffi::dxgi_format_byte_size(dxgi).max(1);
                            let row_len = if *row_pitch >= cw * bpp && (*row_pitch % bpp) == 0 {
                                *row_pitch / bpp
                            } else {
                                cw
                            };
                            let row_stride_bytes = u64::from(row_len) * u64::from(bpp);
                            let slice_bytes = u64::from(ch).saturating_mul(row_stride_bytes);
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
                            self.emit_global_rw_barrier_for_queue(
                                vk_cmd,
                                queue_kind,
                                &mut vk_barriers,
                            );
                            wrote_gpu_work = true;
                        }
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
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    let dst_buf = self
                        .buffers
                        .get(dst_buf_id)
                        .map(|b| (b.buffer, b.size_bytes));
                    let src_meta = self.images.get(src_tex_id).map(|i| {
                        (
                            i.image,
                            i.dxgi_format,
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
                        Some((si, dxgi, iw, ih, idepth, ilayers, imips, is_d, img_type)),
                    ) = (dst_buf, src_meta)
                    {
                        let img_ref = self.images.get_mut(src_tex_id).unwrap();
                        transition_image_layout_for_queue(
                            &self.vk_dev,
                            vk_cmd,
                            img_ref,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            queue_kind,
                            &mut vk_barriers,
                        );
                        let mip = (*src_mip).min(imips.saturating_sub(1));
                        let mw = (iw >> mip).max(1);
                        let mh = (ih >> mip).max(1);
                        let cw = (*width).max(1).min(mw);
                        let ch = (*height).max(1).min(mh);
                        let is_3d = img_type == VK_IMAGE_TYPE_3D;
                        let (base_layer, src_z) = if is_3d {
                            let md = (idepth >> mip).max(1);
                            (0, (*src_array_slice).min(md.saturating_sub(1)) as i32)
                        } else {
                            ((*src_array_slice).min(ilayers.saturating_sub(1)), 0)
                        };
                        let (row_len_texels, buf_img_h) =
                            if let Some(block_bytes) = super::ffi::bc_block_bytes(dxgi) {
                                let blocks_x = cw.div_ceil(4);
                                let blocks_y = ch.div_ceil(4);
                                let row_blocks = if *row_pitch >= blocks_x * block_bytes
                                    && (*row_pitch % block_bytes) == 0
                                {
                                    *row_pitch / block_bytes
                                } else {
                                    blocks_x
                                };
                                (row_blocks * 4, blocks_y * 4)
                            } else {
                                let bpp = super::ffi::dxgi_format_byte_size(dxgi).max(1);
                                let row_len = if *row_pitch >= cw * bpp && (*row_pitch % bpp) == 0 {
                                    *row_pitch / bpp
                                } else {
                                    cw
                                };
                                (row_len, ch)
                            };
                        if *dst_offset < d_sz {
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
                            self.emit_global_rw_barrier_for_queue(
                                vk_cmd,
                                queue_kind,
                                &mut vk_barriers,
                            );
                            wrote_gpu_work = true;
                        }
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
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.record_copy_image_region(
                        vk_cmd,
                        queue_kind,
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
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.record_copy_image_region(
                        vk_cmd,
                        queue_kind,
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
                }
                D3d12ExecCommand::FillBuffer {
                    dst_id,
                    dst_offset,
                    num_bytes,
                    pattern,
                } => {
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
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
                }
                D3d12ExecCommand::ClearTextureRegion {
                    dst_id,
                    mip_slice,
                    array_slice,
                    color_bits,
                    dst_box,
                } => {
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.record_clear_texture_region(
                        vk_cmd,
                        queue_kind,
                        &mut vk_barriers,
                        &mut clear_staging_cache,
                        *dst_id,
                        *mip_slice,
                        *array_slice,
                        *color_bits,
                        *dst_box,
                        &mut wrote_gpu_work,
                    )?;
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
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.record_resolve_subresource(
                        vk_cmd,
                        queue_kind,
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
                        &mut wrote_gpu_work,
                    );
                }
                D3d12ExecCommand::Dispatch {
                    pso_id,
                    bindings,
                    x,
                    y,
                    z,
                } => {
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.bind_compute_pso_and_descriptors(
                        vk_cmd,
                        queue_kind,
                        batch_pool,
                        *pso_id,
                        bindings,
                        &mut vk_barriers,
                    )?;
                    unsafe {
                        (self.fns.cmd_dispatch)(vk_cmd, (*x).max(1), (*y).max(1), (*z).max(1));
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    compute_dispatches += 1;
                    wrote_gpu_work = true;
                }
                D3d12ExecCommand::DispatchIndirect {
                    pso_id,
                    bindings,
                    arg_buf_id,
                    arg_offset,
                } => {
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.bind_compute_pso_and_descriptors(
                        vk_cmd,
                        queue_kind,
                        batch_pool,
                        *pso_id,
                        bindings,
                        &mut vk_barriers,
                    )?;
                    self.record_dispatch_indirect(vk_cmd, *arg_buf_id, *arg_offset);
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    compute_dispatches += 1;
                    wrote_gpu_work = true;
                }
                D3d12ExecCommand::BuildRaytracingAs {
                    dst_res_id,
                    dst_offset,
                    scratch_res_id,
                    scratch_offset,
                    inputs,
                } => {
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    self.record_build_raytracing_as(
                        vk_cmd,
                        (*dst_res_id, *dst_offset),
                        (*scratch_res_id, *scratch_offset),
                        inputs,
                        &mut vk_barriers,
                    )?;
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
                    if in_render_pass {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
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
                | D3d12ExecCommand::DispatchMesh {
                    pso_id, bindings, ..
                } => {
                    // Check if any top-level or bindless DescriptorArray TextureSrv / StorageImage
                    // needs layout transition or RW barrier -> must end active render pass before barriers.
                    let mut srv_ids = Vec::new();
                    for_each_srv_texture_id(bindings, |id| srv_ids.push(id));
                    let mut uav_img_ids = Vec::new();
                    for_each_storage_image_id(bindings, |id| uav_img_ids.push(id));
                    let srv_only_ids: Vec<u64> = srv_ids
                        .iter()
                        .copied()
                        .filter(|id| !uav_img_ids.contains(id))
                        .collect();
                    let need_srv_transition = srv_only_ids.iter().any(|id| {
                        self.images
                            .get(id)
                            .is_some_and(|i| i.current_layout != srv_image_layout_for_res(i))
                    });
                    let dsv_is_sampled_srv =
                        cur_dsv.is_some_and(|dsv| srv_only_ids.contains(&dsv.resource_id));
                    let need_dsv_transition = cur_dsv.is_some_and(|dsv| {
                        let dsv_target_layout = if dsv_is_sampled_srv {
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                        } else {
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                        };
                        self.images
                            .get(&dsv.resource_id)
                            .is_some_and(|i| i.current_layout != dsv_target_layout)
                    });
                    let need_uav_transition = !uav_img_ids.is_empty();
                    if (need_srv_transition || need_uav_transition || need_dsv_transition)
                        && in_render_pass
                    {
                        self.end_render_pass_with_queries(
                            vk_cmd,
                            &mut in_render_pass,
                            &mut active_occlusion_queries,
                        );
                    }
                    if !in_render_pass {
                        self.transition_srv_textures_to_shader_read(
                            vk_cmd,
                            queue_kind,
                            &srv_only_ids,
                            &mut vk_barriers,
                        );
                        if !uav_img_ids.is_empty() {
                            for rid in &uav_img_ids {
                                if let Some(img) = self.images.get_mut(rid) {
                                    transition_image_layout_for_queue(
                                        &self.vk_dev,
                                        vk_cmd,
                                        img,
                                        super::ffi::VK_IMAGE_LAYOUT_GENERAL,
                                        queue_kind,
                                        &mut vk_barriers,
                                    );
                                }
                            }
                            self.emit_global_rw_barrier_for_queue(
                                vk_cmd,
                                queue_kind,
                                &mut vk_barriers,
                            );
                        }
                    }

                    let mut rt_formats = Vec::new();
                    let mut rt_infos = Vec::new();
                    let mut area_w = u32::MAX;
                    let mut area_h = u32::MAX;
                    let mut min_att_layers = u32::MAX;
                    let mut att_sample_count = 0u32;
                    for rtv in &cur_rtvs {
                        let rtv_id = rtv.resource_id;
                        let (fmt, w, h, base, bl, lc, sc_cnt) = {
                            let img = self.images.get_mut(&rtv_id).ok_or_else(|| {
                                AlError::invalid_input(
                                    "rhi::d3d12_vk_exec",
                                    format!("unknown RTV image {rtv_id}"),
                                )
                            })?;
                            if !in_render_pass {
                                transition_image_layout_for_queue(
                                    &self.vk_dev,
                                    vk_cmd,
                                    img,
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                    queue_kind,
                                    &mut vk_barriers,
                                );
                            }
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
                            (img.vk_format, mw, mh, base, bl, lc, img.sample_count)
                        };
                        att_sample_count = att_sample_count.max(sc_cnt);
                        let view = self.get_or_create_layered_view_for_id(
                            rtv_id,
                            base,
                            1,
                            bl,
                            lc,
                            lc > 1,
                            false,
                        )?;
                        area_w = area_w.min(w);
                        area_h = area_h.min(h);
                        min_att_layers = min_att_layers.min(lc);
                        rt_formats.push(fmt);
                        rt_infos.push(VkRenderingAttachmentInfo {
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
                                color: VkClearColorValue { float32: [0.0; 4] },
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
                            let img = self.images.get_mut(&dsv_id).ok_or_else(|| {
                                AlError::invalid_input(
                                    "rhi::d3d12_vk_exec",
                                    format!("unknown DSV image {dsv_id}"),
                                )
                            })?;
                            if !in_render_pass {
                                transition_image_layout_for_queue(
                                    &self.vk_dev,
                                    vk_cmd,
                                    img,
                                    dsv_layout,
                                    queue_kind,
                                    &mut vk_barriers,
                                );
                            }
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
                                load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                                clear_value: VkClearValue {
                                    depth_stencil: [1.0f32.to_bits(), 0],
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
                                load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                                clear_value: VkClearValue {
                                    depth_stencil: [1.0f32.to_bits(), 0],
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

                    if !in_render_pass {
                        let ri = VkRenderingInfo {
                            s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                            p_next: ptr::null(),
                            flags: 0,
                            render_area: VkRect2D {
                                offset: [0, 0],
                                extent: [area_w, area_h],
                            },
                            layer_count: pass_layers,
                            view_mask: 0,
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
                        unsafe { (self.vk_dev.device_fns().cmd_begin_rendering)(vk_cmd, &ri) };
                        in_render_pass = true;
                        self.flush_deferred_occlusion_queries_in_pass(
                            vk_cmd,
                            &mut pre_reset_unused,
                            &mut deferred_occlusion_begins,
                            &mut active_occlusion_queries,
                        );
                    }

                    let mut vb_strides = BTreeMap::new();
                    for (&slot, &(_, _, stride)) in &cur_vbs {
                        vb_strides.insert(slot, stride);
                    }
                    let (pipe, pipe_layout, set_layout, binding_defs) = self
                        .get_or_create_graphics_pipeline(
                            *pso_id,
                            &vb_strides,
                            cur_topology,
                            &rt_formats,
                            depth_format,
                            att_sample_count.max(1),
                        )?;
                    let dset = self.allocate_and_write_descriptor_set(
                        batch_pool,
                        set_layout,
                        &binding_defs,
                        bindings,
                    )?;

                    let vp = cur_viewports.first().copied().unwrap_or([
                        0.0,
                        0.0,
                        area_w as f32,
                        area_h as f32,
                        0.0,
                        1.0,
                    ]);
                    // Negative viewport height aligns Vulkan screen Y (+Y down) with D3D12 clip-space (+Y up).
                    let vk_vp = VkViewport {
                        x: vp[0],
                        y: vp[1] + vp[3].max(1.0),
                        width: vp[2].max(1.0),
                        height: -vp[3].max(1.0),
                        min_depth: vp[4],
                        max_depth: vp[5],
                    };
                    let sc = cur_scissors.first().copied().unwrap_or([
                        0,
                        0,
                        area_w as i32,
                        area_h as i32,
                    ]);
                    let sx = sc[0].clamp(0, area_w as i32);
                    let sy = sc[1].clamp(0, area_h as i32);
                    let sw = (sc[2].saturating_sub(sx)).clamp(0, (area_w as i32) - sx) as u32;
                    let sh = (sc[3].saturating_sub(sy)).clamp(0, (area_h as i32) - sy) as u32;
                    let vk_sc = VkRect2D {
                        offset: [sx, sy],
                        extent: [sw, sh],
                    };

                    unsafe {
                        let d = self.vk_dev.device_fns();
                        (d.cmd_bind_pipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                        (d.cmd_set_viewport)(vk_cmd, 0, 1, &vk_vp);
                        (d.cmd_set_scissor)(vk_cmd, 0, 1, &vk_sc);
                        (self.fns.cmd_set_blend_constants)(vk_cmd, cur_blend_factor.as_ptr());
                        (self.fns.cmd_set_stencil_reference)(
                            vk_cmd,
                            VK_STENCIL_FACE_FRONT_AND_BACK,
                            cur_stencil_ref,
                        );
                        if let Some(set_fsr) = self.fns.cmd_set_fragment_shading_rate_khr {
                            let allow_add =
                                self.vk_dev.supports_additional_fragment_shading_rates();
                            let extent = match (cur_shading_rate.0, cur_shading_rate.1, allow_add) {
                                (1, 1, _) => VkExtent2D {
                                    width: 1,
                                    height: 1,
                                },
                                (1, 2, _) => VkExtent2D {
                                    width: 1,
                                    height: 2,
                                },
                                (2, 1, _) => VkExtent2D {
                                    width: 2,
                                    height: 1,
                                },
                                (2, 2, _) => VkExtent2D {
                                    width: 2,
                                    height: 2,
                                },
                                (2, 4, true) => VkExtent2D {
                                    width: 2,
                                    height: 4,
                                },
                                (4, 2, true) => VkExtent2D {
                                    width: 4,
                                    height: 2,
                                },
                                (4, 4, true) => VkExtent2D {
                                    width: 4,
                                    height: 4,
                                },
                                (4, _, false) | (_, 4, false) => VkExtent2D {
                                    width: 2,
                                    height: 2,
                                },
                                _ => VkExtent2D {
                                    width: 1,
                                    height: 1,
                                },
                            };
                            let combiners = [
                                if self.vk_dev.supports_fragment_shading_rate_primitive() {
                                    cur_shading_rate.2[0].min(3)
                                } else {
                                    0
                                },
                                if self.vk_dev.supports_fragment_shading_rate_attachment() {
                                    cur_shading_rate.2[1].min(3)
                                } else {
                                    0
                                },
                            ];
                            set_fsr(vk_cmd, &extent, combiners.as_ptr());
                        }
                        if self.vk_dev.supports_depth_bounds() {
                            if let Some(set_db) = self.fns.cmd_set_depth_bounds {
                                let lo = cur_depth_bounds.0.clamp(0.0, 1.0);
                                let hi = cur_depth_bounds.1.clamp(lo, 1.0);
                                set_db(vk_cmd, lo, hi);
                            }
                        }
                        if dset != VK_NULL_HANDLE {
                            (self.fns.cmd_bind_descriptor_sets)(
                                vk_cmd,
                                VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipe_layout,
                                0,
                                1,
                                &dset,
                                0,
                                ptr::null(),
                            );
                        }
                    }

                    if !matches!(command, D3d12ExecCommand::DispatchMesh { .. }) {
                        for (&slot, &(vb_id, vb_off, _)) in &cur_vbs {
                            if let Some(buf) = self.buffers.get(&vb_id) {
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
                            let info = VkConditionalRenderingBeginInfoEXT {
                                s_type: VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
                                p_next: ptr::null(),
                                buffer: pred_buf.buffer,
                                offset: pred_off,
                                flags: if pred_op != 0 {
                                    VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT
                                } else {
                                    0
                                },
                            };
                            unsafe { begin_cr(vk_cmd, &info) };
                            Some(end_cr)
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
                                        (d.cmd_bind_index_buffer)(
                                            vk_cmd, buf.buffer, ib_off, idx_ty,
                                        );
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
                                *arg_buf_id,
                                *arg_offset,
                                *count_buf_id,
                                *count_offset,
                                *max_count,
                                *stride,
                            );
                        }
                        D3d12ExecCommand::DispatchMesh { x, y, z, .. } => {
                            super::mesh::record_draw_mesh_tasks(self, vk_cmd, *x, *y, *z)?;
                        }
                        _ => unreachable!(),
                    }
                    if let Some(end_cr) = pred_active {
                        unsafe { end_cr(vk_cmd) };
                    }
                    draw_calls += 1;
                    wrote_gpu_work = true;
                }
            }
        }

        self.end_render_pass_with_queries(
            vk_cmd,
            &mut in_render_pass,
            &mut active_occlusion_queries,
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
                &mut vk_barriers,
            );
        }
        Ok((
            draw_calls,
            compute_dispatches,
            vk_barriers,
            pending_query_resolves,
        ))
    }

    pub(super) fn bind_compute_pso_and_descriptors(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: VkDescriptorPool,
        pso_id: u64,
        bindings: &[D3d12ExecBoundSlot],
        vk_barriers: &mut usize,
    ) -> Result<(), AlError> {
        let mut uav_ids = Vec::new();
        for_each_storage_image_id(bindings, |id| uav_ids.push(id));
        for rid in &uav_ids {
            if let Some(img) = self.images.get_mut(rid) {
                transition_image_layout_for_queue(
                    &self.vk_dev,
                    vk_cmd,
                    img,
                    super::ffi::VK_IMAGE_LAYOUT_GENERAL,
                    queue_kind,
                    vk_barriers,
                );
            }
        }
        let mut srv_ids = Vec::new();
        for_each_srv_texture_id(bindings, |id| {
            if !uav_ids.contains(&id) {
                srv_ids.push(id);
            }
        });
        self.transition_srv_textures_to_shader_read(vk_cmd, queue_kind, &srv_ids, vk_barriers);
        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
        let (pipe, pipe_layout, set_layout, binding_defs) = {
            let cp = self.cmp_pipelines.get(&pso_id).ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown compute PSO {pso_id}"),
                )
            })?;
            (
                cp.pipeline,
                cp.layout.pipe_layout,
                cp.layout.set_layout,
                cp.layout.binding_defs.clone(),
            )
        };
        let dset = self.allocate_and_write_descriptor_set(
            batch_pool,
            set_layout,
            &binding_defs,
            bindings,
        )?;
        unsafe {
            (self.vk_dev.device_fns().cmd_bind_pipeline)(
                vk_cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe,
            );
            if dset != VK_NULL_HANDLE {
                (self.fns.cmd_bind_descriptor_sets)(
                    vk_cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe_layout,
                    0,
                    1,
                    &dset,
                    0,
                    ptr::null(),
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_copy_image_region(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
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
        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
        if dst_id == src_id
            || !self.images.contains_key(&dst_id)
            || !self.images.contains_key(&src_id)
        {
            return;
        }
        let src_meta = {
            let s = self.images.get_mut(&src_id).unwrap();
            transition_image_layout_for_queue(
                &self.vk_dev,
                vk_cmd,
                s,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                queue_kind,
                vk_barriers,
            );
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
            let d = self.images.get_mut(&dst_id).unwrap();
            transition_image_layout_for_queue(
                &self.vk_dev,
                vk_cmd,
                d,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                queue_kind,
                vk_barriers,
            );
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
        let src_z = if src_is_3d {
            src_offset[2].min((src_meta.3 >> sm).max(1).saturating_sub(1))
        } else {
            0
        };
        let max_sd = if src_is_3d {
            (src_meta.3 >> sm).max(1).saturating_sub(src_z)
        } else {
            1
        };
        let max_dw = (dst_meta.1 >> dm).max(1).saturating_sub(dst_offset[0]);
        let max_dh = (dst_meta.2 >> dm).max(1).saturating_sub(dst_offset[1]);
        let dst_z = if dst_is_3d {
            dst_offset[2].min((dst_meta.3 >> dm).max(1).saturating_sub(1))
        } else {
            0
        };
        let max_dd = if dst_is_3d {
            (dst_meta.3 >> dm).max(1).saturating_sub(dst_z)
        } else {
            1
        };
        let (rw, rh, rd) = if let Some(ext) = extent {
            (
                ext[0].min(max_sw).min(max_dw),
                ext[1].min(max_sh).min(max_dh),
                ext[2].max(1).min(max_sd).min(max_dd),
            )
        } else {
            (max_sw.min(max_dw), max_sh.min(max_dh), max_sd.min(max_dd))
        };
        if rw == 0 || rh == 0 || rd == 0 {
            return;
        }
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
                vk_cmd,
                src_meta.0,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                dst_meta.0,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &ic,
            );
        }
        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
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
        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
        let Some((dst_buf, dst_size)) = self.buffers.get(&dst_id).map(|b| (b.buffer, b.size_bytes))
        else {
            return Ok(());
        };
        let fill_len = num_bytes.min(dst_size.saturating_sub(dst_offset));
        if fill_len == 0 {
            return Ok(());
        }
        let pat_word = match pattern.len() {
            0 => Some(0u32),
            1 => Some(u32::from_le_bytes([pattern[0]; 4])),
            2 => Some(u32::from_le_bytes([
                pattern[0], pattern[1], pattern[0], pattern[1],
            ])),
            4 => Some(u32::from_le_bytes([
                pattern[0], pattern[1], pattern[2], pattern[3],
            ])),
            16 => {
                let d0 = u32::from_le_bytes([pattern[0], pattern[1], pattern[2], pattern[3]]);
                let d1 = u32::from_le_bytes([pattern[4], pattern[5], pattern[6], pattern[7]]);
                let d2 = u32::from_le_bytes([pattern[8], pattern[9], pattern[10], pattern[11]]);
                let d3 = u32::from_le_bytes([pattern[12], pattern[13], pattern[14], pattern[15]]);
                if d0 == d1 && d1 == d2 && d2 == d3 {
                    Some(d0)
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(word) = pat_word {
            if queue_kind != D3d12ExecQueueKind::Copy && dst_offset % 4 == 0 && fill_len % 4 == 0 {
                unsafe {
                    (self.fns.cmd_fill_buffer)(vk_cmd, dst_buf, dst_offset, fill_len, word);
                }
                self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
                *wrote_gpu_work = true;
                return Ok(());
            }
        }
        let staging = self.alloc_staging_fill_buffer(fill_len, pattern)?;
        let region = [0u64, dst_offset, fill_len];
        unsafe {
            (self.vk_dev.device_fns().cmd_copy_buffer)(vk_cmd, staging, dst_buf, 1, &region);
        }
        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
        *wrote_gpu_work = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_clear_texture_region(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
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
        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
        {
            let img_ref = self.images.get_mut(&dst_id).unwrap();
            transition_image_layout_for_queue(
                &self.vk_dev,
                vk_cmd,
                img_ref,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                queue_kind,
                vk_barriers,
            );
        }
        if x == 0 && y == 0 && cw == mw && ch == mh && (!is_3d || (z == 0 && cd == md)) && !is_depth
        {
            let floats = [
                f32::from_bits(color_bits[0]),
                f32::from_bits(color_bits[1]),
                f32::from_bits(color_bits[2]),
                f32::from_bits(color_bits[3]),
            ];
            let cv = VkClearColorValue { float32: floats };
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
                buffer_row_length: cw,
                buffer_image_height: ch,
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
        }
        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
        *wrote_gpu_work = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_resolve_subresource(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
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
        wrote_gpu_work: &mut bool,
    ) {
        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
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
            if src_sc == dst_sc && src_is_depth == dst_is_depth {
                let ext = if extent[0] > 0 && extent[1] > 0 {
                    Some([extent[0], extent[1], 1])
                } else {
                    None
                };
                self.record_copy_image_region(
                    vk_cmd,
                    queue_kind,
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
        if src_sc <= 1 || dst_sc > 1 {
            let ext = if extent[0] > 0 && extent[1] > 0 {
                Some([extent[0], extent[1], 1])
            } else {
                None
            };
            self.record_copy_image_region(
                vk_cmd,
                queue_kind,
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
        let src_meta = {
            let s = self.images.get_mut(&src_id).unwrap();
            transition_image_layout_for_queue(
                &self.vk_dev,
                vk_cmd,
                s,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                queue_kind,
                vk_barriers,
            );
            (
                s.image,
                s.width,
                s.height,
                s.array_layers,
                s.mip_levels,
                s.is_depth,
            )
        };
        let dst_meta = {
            let d = self.images.get_mut(&dst_id).unwrap();
            transition_image_layout_for_queue(
                &self.vk_dev,
                vk_cmd,
                d,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                queue_kind,
                vk_barriers,
            );
            (
                d.image,
                d.width,
                d.height,
                d.array_layers,
                d.mip_levels,
                d.is_depth,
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
        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
        *wrote_gpu_work = true;
    }
}

/// Computes `render_area` for attachmentless dynamic rendering (UAV-only raster passes such as
/// cluster light assignment), falling back to scissor rects when no viewport is bound.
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
