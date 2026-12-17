//! Queue resolution, timeline fence tracking, command buffer recording & submission,
//! and batch retirement for [`super::D3d12VkExecutor`].

use super::barriers::transition_image_layout_for_queue;
use super::descriptors::for_each_srv_texture_id;
use super::ffi::{
    VkClearDepthStencilValue, VkDescriptorPool, VkImageCopy, VK_ATTACHMENT_LOAD_OP_LOAD,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_INDEX_TYPE_UINT16, VK_INDEX_TYPE_UINT32,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
};
use super::memory::GpuBufferRes;
use super::timestamps::PendingQueryResolve;
use super::types::{D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecQueueKind};
use super::D3d12VkExecutor;
use crate::vulkan::{
    VkClearColorValue, VkClearValue, VkCommandBuffer, VkCommandPool, VkFlags,
    VkImageSubresourceLayers, VkImageSubresourceRange, VkQueue, VkRect2D,
    VkRenderingAttachmentInfo, VkRenderingInfo, VkViewport, VK_ATTACHMENT_STORE_OP_STORE,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_NULL_HANDLE,
    VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_SHARING_MODE_CONCURRENT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL, VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
    VK_SUCCESS,
};
use al_core::{AlError, ErrorKind};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;

pub(super) struct PendingTimelineSubmit {
    pub queue_slot: usize,
    pub pool: VkCommandPool,
    pub cmd: VkCommandBuffer,
    pub desc_pool: VkDescriptorPool,
    pub inline_ubos: Vec<GpuBufferRes>,
    pub completion_val: u64,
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
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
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

    pub fn queue_signal(
        &mut self,
        queue: D3d12ExecQueueKind,
        wait_fences: &[(u64, u64)],
        signal_fence_id: u64,
        signal_value: u64,
    ) -> Result<(), AlError> {
        self.retire_completed_submissions();
        let queue_slot = queue_kind_slot(queue);
        let (vk_queue, pool, wait_stage) = self.resolve_queue(queue);
        let &(sig_sem, sig_last_submitted) =
            self.fences.get(&signal_fence_id).ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown signal fence {signal_fence_id}"),
                )
            })?;
        let mut wait_pairs = Vec::with_capacity(wait_fences.len());
        for &(fid, val) in wait_fences {
            let &(sem, _) = self.fences.get(&fid).ok_or_else(|| {
                AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown wait fence {fid}"))
            })?;
            wait_pairs.push((sem, val, wait_stage));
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

        let tracker_val = self.exec_tracker_seqs[queue_slot] + 1;
        let mut signal_pairs = vec![(self.exec_tracker_sems[queue_slot], tracker_val)];
        let cur_fence = self
            .vk_dev
            .timeline_semaphore_value(sig_sem)
            .unwrap_or(0)
            .max(sig_last_submitted);
        let will_signal_user_fence = signal_value > cur_fence;
        if will_signal_user_fence {
            signal_pairs.push((sig_sem, signal_value));
        }

        if let Err(e) = self
            .vk_dev
            .submit_queue_timeline(vk_queue, cmd, &wait_pairs, &signal_pairs)
        {
            self.vk_dev.free_cmd_in_pool(pool, cmd);
            return Err(e);
        }
        self.exec_tracker_seqs[queue_slot] = tracker_val;
        if will_signal_user_fence {
            if let Some(entry) = self.fences.get_mut(&signal_fence_id) {
                entry.1 = signal_value;
            }
        }
        self.pending_submits.push(PendingTimelineSubmit {
            queue_slot,
            pool,
            cmd,
            desc_pool: VK_NULL_HANDLE,
            inline_ubos: Vec::new(),
            completion_val: tracker_val,
        });
        Ok(())
    }

    pub(super) fn record_and_submit(
        &mut self,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: VkDescriptorPool,
        commands: &[D3d12ExecCommand],
        wait_fences: &[(u64, u64)],
        signal_fences: &[(u64, u64)],
    ) -> Result<(usize, usize, usize, Vec<PendingQueryResolve>), AlError> {
        let queue_slot = queue_kind_slot(queue_kind);
        let (vk_queue, pool, wait_stage) = self.resolve_queue(queue_kind);
        let mut wait_pairs = Vec::with_capacity(wait_fences.len());
        for &(fid, val) in wait_fences {
            let &(sem, _) = self.fences.get(&fid).ok_or_else(|| {
                AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown wait fence {fid}"))
            })?;
            wait_pairs.push((sem, val, wait_stage));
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
            match self.record_commands(vk_cmd, queue_kind, batch_pool, commands) {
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

        let tracker_val = self.exec_tracker_seqs[queue_slot] + 1;
        let mut signal_pairs = vec![(self.exec_tracker_sems[queue_slot], tracker_val)];
        let mut signaled_user_fences: Vec<(u64, u64)> = Vec::new();
        for &(fid, val) in signal_fences {
            let &(sem, last_submitted) = self.fences.get(&fid).ok_or_else(|| {
                self.vk_dev.free_cmd_in_pool(pool, vk_cmd);
                AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown signal fence {fid}"))
            })?;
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
                .submit_queue_timeline(vk_queue, vk_cmd, &wait_pairs, &signal_pairs)
        {
            self.vk_dev.free_cmd_in_pool(pool, vk_cmd);
            return Err(e);
        }
        self.exec_tracker_seqs[queue_slot] = tracker_val;
        for (fid, val) in signaled_user_fences {
            if let Some(entry) = self.fences.get_mut(&fid) {
                entry.1 = entry.1.max(val);
            }
        }
        let inline_ubos = std::mem::take(&mut self.inline_ubo_bufs);
        self.pending_submits.push(PendingTimelineSubmit {
            queue_slot,
            pool,
            cmd: vk_cmd,
            desc_pool: batch_pool,
            inline_ubos,
            completion_val: tracker_val,
        });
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

        let mut cur_rtvs: Vec<(u64, u32)> = Vec::new();
        let mut cur_dsv: Option<(u64, u32)> = None;
        let mut in_render_pass = false;
        let mut cur_viewports: Vec<[f32; 6]> = Vec::new();
        let mut cur_scissors: Vec<[i32; 4]> = Vec::new();
        let mut cur_topology: u32 = 4; // TRIANGLELIST
        let mut cur_vbs: BTreeMap<u32, (u64, u64, u32)> = BTreeMap::new();
        let mut cur_ib: Option<(u64, u64, u32)> = None;

        for command in commands {
            match command {
                D3d12ExecCommand::SetRenderTargets { rtvs, dsv } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    cur_rtvs = rtvs.clone();
                    cur_dsv = *dsv;
                }
                D3d12ExecCommand::SetViewports(vps) => {
                    cur_viewports = vps.clone();
                }
                D3d12ExecCommand::SetScissors(scs) => {
                    cur_scissors = scs.clone();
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
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    if *after_id != 0 {
                        if let Some(after_img) = self.images.get_mut(after_id) {
                            after_img.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                        }
                    }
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
                D3d12ExecCommand::ClearRtv {
                    resource_id,
                    mip_slice,
                    color,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    if let Some(img) = self.images.get_mut(resource_id) {
                        let base = (*mip_slice).min(img.mip_levels.saturating_sub(1));
                        let img_handle = img.image;
                        transition_image_layout_for_queue(
                            &self.vk_dev,
                            vk_cmd,
                            img,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            queue_kind,
                            &mut vk_barriers,
                        );
                        let range = VkImageSubresourceRange {
                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                            base_mip_level: base,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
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
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    wrote_gpu_work = true;
                }
                D3d12ExecCommand::ClearDsv {
                    resource_id,
                    mip_slice,
                    depth,
                    stencil,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    if let Some(img) = self.images.get_mut(resource_id) {
                        let base = (*mip_slice).min(img.mip_levels.saturating_sub(1));
                        let img_handle = img.image;
                        transition_image_layout_for_queue(
                            &self.vk_dev,
                            vk_cmd,
                            img,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            queue_kind,
                            &mut vk_barriers,
                        );
                        let range = VkImageSubresourceRange {
                            aspect_mask: VK_IMAGE_ASPECT_DEPTH_BIT,
                            base_mip_level: base,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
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
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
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
                    dst_x,
                    dst_y,
                    src_buf_id,
                    src_offset,
                    row_pitch,
                    width,
                    height,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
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
                            i.mip_levels,
                            i.is_depth,
                        )
                    });
                    if let (Some((sb, s_sz)), Some((di, dxgi, iw, ih, imips, is_d))) =
                        (src_buf, dst_meta)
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
                        let cw = (*width).max(1).min(mw.saturating_sub(*dst_x));
                        let ch = (*height).max(1).min(mh.saturating_sub(*dst_y));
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
                            let min_b = if blocks_y == 0 {
                                0
                            } else {
                                u64::from(blocks_y - 1)
                                    .saturating_mul(row_stride_bytes)
                                    .saturating_add(u64::from(blocks_x) * u64::from(block_bytes))
                            };
                            (row_blocks * 4, blocks_y * 4, min_b)
                        } else {
                            let bpp = super::ffi::dxgi_format_byte_size(dxgi).max(4);
                            let row_len = if *row_pitch >= cw * bpp && (*row_pitch % bpp) == 0 {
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
                                    base_array_layer: 0,
                                    layer_count: 1,
                                },
                                image_offset: [*dst_x as i32, *dst_y as i32, 0],
                                image_extent: [cw, ch, 1],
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
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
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
                            i.mip_levels,
                            i.is_depth,
                        )
                    });
                    if let (Some((db, d_sz)), Some((si, dxgi, iw, ih, imips, is_d))) =
                        (dst_buf, src_meta)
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
                                let bpp = super::ffi::dxgi_format_byte_size(dxgi).max(4);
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
                                    base_array_layer: 0,
                                    layer_count: 1,
                                },
                                image_offset: [0, 0, 0],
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
                    src_mip,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    if dst_id != src_id
                        && self.images.contains_key(dst_id)
                        && self.images.contains_key(src_id)
                    {
                        let src_meta = {
                            let s = self.images.get_mut(src_id).unwrap();
                            transition_image_layout_for_queue(
                                &self.vk_dev,
                                vk_cmd,
                                s,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                queue_kind,
                                &mut vk_barriers,
                            );
                            (s.image, s.width, s.height, s.mip_levels, s.is_depth)
                        };
                        let dst_meta = {
                            let d = self.images.get_mut(dst_id).unwrap();
                            transition_image_layout_for_queue(
                                &self.vk_dev,
                                vk_cmd,
                                d,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                queue_kind,
                                &mut vk_barriers,
                            );
                            (d.image, d.width, d.height, d.mip_levels, d.is_depth)
                        };
                        let sm = (*src_mip).min(src_meta.3.saturating_sub(1));
                        let dm = (*dst_mip).min(dst_meta.3.saturating_sub(1));
                        let cw = (src_meta.1 >> sm).max(1).min((dst_meta.1 >> dm).max(1));
                        let ch = (src_meta.2 >> sm).max(1).min((dst_meta.2 >> dm).max(1));
                        let ic = VkImageCopy {
                            src_subresource: VkImageSubresourceLayers {
                                aspect_mask: if src_meta.4 {
                                    VK_IMAGE_ASPECT_DEPTH_BIT
                                } else {
                                    VK_IMAGE_ASPECT_COLOR_BIT
                                },
                                mip_level: sm,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                            src_offset: [0, 0, 0],
                            dst_subresource: VkImageSubresourceLayers {
                                aspect_mask: if dst_meta.4 {
                                    VK_IMAGE_ASPECT_DEPTH_BIT
                                } else {
                                    VK_IMAGE_ASPECT_COLOR_BIT
                                },
                                mip_level: dm,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                            dst_offset: [0, 0, 0],
                            extent: [cw, ch, 1],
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
                        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                        wrote_gpu_work = true;
                    }
                }
                D3d12ExecCommand::Dispatch {
                    pso_id,
                    bindings,
                    x,
                    y,
                    z,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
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
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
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
                } => {
                    // Check if any top-level or bindless DescriptorArray TextureSrv needs layout transition -> must end active render pass before barriers.
                    let mut srv_ids = Vec::new();
                    for_each_srv_texture_id(bindings, |id| srv_ids.push(id));
                    let need_srv_transition = srv_ids.iter().any(|id| {
                        self.images.get(id).is_some_and(|i| {
                            i.current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                        })
                    });
                    if need_srv_transition && in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    if !in_render_pass {
                        self.transition_srv_textures_to_shader_read(
                            vk_cmd,
                            queue_kind,
                            &srv_ids,
                            &mut vk_barriers,
                        );
                    }

                    let mut rt_formats = Vec::new();
                    let mut rt_infos = Vec::new();
                    let mut area_w = u32::MAX;
                    let mut area_h = u32::MAX;
                    for &(rtv_id, mip) in &cur_rtvs {
                        let (fmt, w, h) = {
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
                            let mw =
                                (img.width >> mip.min(img.mip_levels.saturating_sub(1))).max(1);
                            let mh =
                                (img.height >> mip.min(img.mip_levels.saturating_sub(1))).max(1);
                            (img.vk_format, mw, mh)
                        };
                        let view = self.get_or_create_view_for_id(rtv_id, mip, 1)?;
                        area_w = area_w.min(w);
                        area_h = area_h.min(h);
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
                    let depth_att = if let Some((dsv_id, mip)) = cur_dsv {
                        let (fmt, w, h) = {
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
                                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                    queue_kind,
                                    &mut vk_barriers,
                                );
                            }
                            let mw =
                                (img.width >> mip.min(img.mip_levels.saturating_sub(1))).max(1);
                            let mh =
                                (img.height >> mip.min(img.mip_levels.saturating_sub(1))).max(1);
                            (img.vk_format, mw, mh)
                        };
                        let view = self.get_or_create_view_for_id(dsv_id, mip, 1)?;
                        area_w = area_w.min(w);
                        area_h = area_h.min(h);
                        depth_format = fmt;
                        Some(VkRenderingAttachmentInfo {
                            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                            p_next: ptr::null(),
                            image_view: view,
                            image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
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
                    if area_w == u32::MAX {
                        area_w = 1;
                        area_h = 1;
                    }

                    if !in_render_pass {
                        let ri = VkRenderingInfo {
                            s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                            p_next: ptr::null(),
                            flags: 0,
                            render_area: VkRect2D {
                                offset: [0, 0],
                                extent: [area_w, area_h],
                            },
                            layer_count: 1,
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
                            p_stencil_attachment: ptr::null(),
                        };
                        unsafe { (self.vk_dev.device_fns().cmd_begin_rendering)(vk_cmd, &ri) };
                        in_render_pass = true;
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
                        _ => unreachable!(),
                    }
                    draw_calls += 1;
                    wrote_gpu_work = true;
                }
            }
        }

        if in_render_pass {
            unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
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
        let mut srv_ids = Vec::new();
        for_each_srv_texture_id(bindings, |id| srv_ids.push(id));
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
}
