//! Vulkan image layout transitions and queue-scoped global read/write memory barriers.

use super::ffi::{
    VkMemoryBarrierRaw, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
    VK_ACCESS_UNIFORM_READ_BIT, VK_IMAGE_ASPECT_STENCIL_BIT,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_STRUCTURE_TYPE_MEMORY_BARRIER,
};
use super::memory::GpuImageRes;
use super::types::{D3d12ExecEnhancedBarrier, D3d12ExecQueueKind};
use super::D3d12VkExecutor;
use crate::vulkan::{
    VkCommandBuffer, VkFlags, VkImageMemoryBarrier, VkImageSubresourceRange,
    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, VK_QUEUE_FAMILY_IGNORED,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
};
use std::ffi::c_void;
use std::ptr;

pub(super) fn layout_stage_access(layout: u32) -> (VkFlags, VkFlags) {
    layout_stage_access_for_queue(layout, D3d12ExecQueueKind::Direct)
}

pub(super) fn layout_stage_access_for_queue(
    layout: u32,
    queue_kind: D3d12ExecQueueKind,
) -> (VkFlags, VkFlags) {
    match (queue_kind, layout) {
        (D3d12ExecQueueKind::Copy, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT)
        }
        (D3d12ExecQueueKind::Copy, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT)
        }
        (D3d12ExecQueueKind::Copy, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, 0)
        }
        (D3d12ExecQueueKind::Copy, _) => (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0),
        (D3d12ExecQueueKind::Compute, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT)
        }
        (D3d12ExecQueueKind::Compute, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT)
        }
        (
            D3d12ExecQueueKind::Compute,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            | VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        ) => (
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT,
        ),
        (D3d12ExecQueueKind::Compute, super::ffi::VK_IMAGE_LAYOUT_GENERAL) => (
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | super::ffi::VK_ACCESS_SHADER_WRITE_BIT,
        ),
        (D3d12ExecQueueKind::Compute, _) => (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0),
        (D3d12ExecQueueKind::Direct, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT)
        }
        (D3d12ExecQueueKind::Direct, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT)
        }
        (D3d12ExecQueueKind::Direct, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) => (
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        ),
        (D3d12ExecQueueKind::Direct, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) => (
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        ),
        (D3d12ExecQueueKind::Direct, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) => (
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT
                | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
        ),
        (D3d12ExecQueueKind::Direct, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) => (
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT
                | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT,
        ),
        (D3d12ExecQueueKind::Direct, super::ffi::VK_IMAGE_LAYOUT_GENERAL) => (
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_SHADER_READ_BIT | super::ffi::VK_ACCESS_SHADER_WRITE_BIT,
        ),
        (D3d12ExecQueueKind::Direct, _) => (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0),
    }
}

#[inline]
#[must_use]
pub(super) const fn image_barrier_aspect_mask(is_depth: bool, vk_format: u32) -> u32 {
    if is_depth {
        if super::ffi::vk_format_has_stencil(vk_format) {
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
        } else {
            VK_IMAGE_ASPECT_DEPTH_BIT
        }
    } else {
        VK_IMAGE_ASPECT_COLOR_BIT
    }
}

#[inline]
#[must_use]
pub(super) const fn srv_image_layout_for_res(img: &GpuImageRes) -> u32 {
    if img.current_layout == super::ffi::VK_IMAGE_LAYOUT_GENERAL {
        super::ffi::VK_IMAGE_LAYOUT_GENERAL
    } else if img.is_depth {
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
    } else {
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    }
}

pub(super) fn transition_image_layout_for_queue(
    vk_dev: &crate::vulkan::VulkanDevice,
    cmd: VkCommandBuffer,
    img: &mut GpuImageRes,
    new_layout: u32,
    queue_kind: D3d12ExecQueueKind,
    vk_barriers: &mut usize,
) {
    if img.current_layout == new_layout && new_layout != VK_IMAGE_LAYOUT_UNDEFINED {
        return;
    }
    let (src_stage, src_access) = layout_stage_access_for_queue(img.current_layout, queue_kind);
    let (dst_stage, dst_access) = layout_stage_access_for_queue(new_layout, queue_kind);
    let barrier = VkImageMemoryBarrier {
        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        p_next: ptr::null(),
        src_access_mask: src_access,
        dst_access_mask: dst_access,
        old_layout: img.current_layout,
        new_layout,
        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        image: img.image,
        subresource_range: VkImageSubresourceRange {
            aspect_mask: image_barrier_aspect_mask(img.is_depth, img.vk_format),
            base_mip_level: 0,
            level_count: img.mip_levels,
            base_array_layer: 0,
            layer_count: img.array_layers.max(1),
        },
    };
    unsafe {
        (vk_dev.device_fns().cmd_pipeline_barrier)(
            cmd,
            src_stage,
            dst_stage,
            0,
            0,
            ptr::null(),
            0,
            ptr::null(),
            1,
            &barrier,
        );
    }
    img.current_layout = new_layout;
    *vk_barriers += 1;
}

impl D3d12VkExecutor {
    pub(super) fn transition_image_layout(
        &self,
        cmd: VkCommandBuffer,
        img: &mut GpuImageRes,
        new_layout: u32,
        vk_barriers: &mut usize,
    ) {
        if img.current_layout == new_layout && new_layout != VK_IMAGE_LAYOUT_UNDEFINED {
            return;
        }
        let (src_stage, src_access) = layout_stage_access(img.current_layout);
        let (dst_stage, dst_access) = layout_stage_access(new_layout);
        let barrier = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: src_access,
            dst_access_mask: dst_access,
            old_layout: img.current_layout,
            new_layout,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image: img.image,
            subresource_range: VkImageSubresourceRange {
                aspect_mask: image_barrier_aspect_mask(img.is_depth, img.vk_format),
                base_mip_level: 0,
                level_count: img.mip_levels,
                base_array_layer: 0,
                layer_count: img.array_layers.max(1),
            },
        };
        unsafe {
            (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                cmd,
                src_stage,
                dst_stage,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &barrier,
            );
        }
        img.current_layout = new_layout;
        *vk_barriers += 1;
    }

    pub(super) fn emit_global_rw_barrier_for_queue(
        &self,
        cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        vk_barriers: &mut usize,
    ) {
        let (stage, src_access, dst_access) = match queue_kind {
            D3d12ExecQueueKind::Copy => (
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            ),
            D3d12ExecQueueKind::Compute => (
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    | VK_PIPELINE_STAGE_TRANSFER_BIT
                    | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                VK_ACCESS_MEMORY_WRITE_BIT
                    | VK_ACCESS_SHADER_WRITE_BIT
                    | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_MEMORY_READ_BIT
                    | VK_ACCESS_MEMORY_WRITE_BIT
                    | VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_UNIFORM_READ_BIT
                    | VK_ACCESS_TRANSFER_READ_BIT
                    | VK_ACCESS_TRANSFER_WRITE_BIT
                    | VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
            ),
            D3d12ExecQueueKind::Direct => (
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_ACCESS_MEMORY_WRITE_BIT
                    | VK_ACCESS_SHADER_WRITE_BIT
                    | VK_ACCESS_TRANSFER_WRITE_BIT
                    | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                    | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_MEMORY_READ_BIT
                    | VK_ACCESS_MEMORY_WRITE_BIT
                    | VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_UNIFORM_READ_BIT
                    | VK_ACCESS_TRANSFER_READ_BIT
                    | VK_ACCESS_TRANSFER_WRITE_BIT,
            ),
        };
        let mb = VkMemoryBarrierRaw {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access,
            dst_access,
        };
        unsafe {
            (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                cmd,
                stage,
                stage,
                0,
                1,
                (&mb as *const VkMemoryBarrierRaw).cast::<c_void>(),
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        *vk_barriers += 1;
    }

    pub(super) fn transition_srv_textures_to_shader_read(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        resource_ids: &[u64],
        vk_barriers: &mut usize,
    ) {
        for &resource_id in resource_ids {
            if let Some(img) = self.images.get_mut(&resource_id) {
                let target_layout = if img.is_depth {
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else {
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                };
                transition_image_layout_for_queue(
                    &self.vk_dev,
                    vk_cmd,
                    img,
                    target_layout,
                    queue_kind,
                    vk_barriers,
                );
            }
        }
    }

    pub(super) fn enhanced_barrier_queue_and_caps(
        &self,
        queue_kind: D3d12ExecQueueKind,
    ) -> (
        crate::enhanced_barriers::BarrierQueueKind,
        crate::enhanced_barriers::Sync2DeviceCaps,
    ) {
        use crate::enhanced_barriers::{BarrierQueueKind, Sync2DeviceCaps};
        let bq = match queue_kind {
            D3d12ExecQueueKind::Direct => BarrierQueueKind::Direct,
            D3d12ExecQueueKind::Compute => BarrierQueueKind::Compute,
            D3d12ExecQueueKind::Copy => BarrierQueueKind::Copy,
        };
        let adapter = self.vk_dev.adapter_info();
        let caps = Sync2DeviceCaps {
            ray_tracing: adapter.ray_tracing_supported,
            transform_feedback: false,
            fragment_shading_rate: adapter.fragment_shading_rate_primitive
                || adapter.fragment_shading_rate_attachment,
            conditional_rendering: adapter.conditional_rendering,
            video_decode: false,
            video_encode: false,
        };
        (bq, caps)
    }

    pub(super) fn flush_translated_barrier_batch(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch: &mut crate::enhanced_barriers::TranslatedBarrierBatch,
        vk_to_id: &std::collections::BTreeMap<u64, u64>,
        vk_barriers: &mut usize,
    ) {
        use crate::enhanced_barriers::{VkAccessFlags2, VkImageLayout};

        for ib in &mut batch.image_barriers {
            if let Some(&res_id) = vk_to_id.get(&ib.image) {
                if let Some(img) = self.images.get(&res_id) {
                    if ib.old_layout != VkImageLayout::UNDEFINED
                        && ib.old_layout.0 != img.current_layout
                    {
                        ib.old_layout = VkImageLayout(img.current_layout);
                        if ib.old_layout == VkImageLayout::UNDEFINED {
                            ib.src_access_mask = VkAccessFlags2::NONE;
                        }
                    }
                }
            }
        }
        batch.coalesce();
        if batch.is_empty() {
            return;
        }
        let emitted = batch.total_barriers();
        if let Some(cmd_pb2) = self.vk_dev.device_fns().cmd_pipeline_barrier2 {
            let dep_info = batch.as_vk_dependency_info();
            unsafe { cmd_pb2(vk_cmd, &dep_info) };
        } else {
            self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
            return;
        }
        for ib in &batch.image_barriers {
            if let Some(&res_id) = vk_to_id.get(&ib.image) {
                if let Some(img) = self.images.get_mut(&res_id) {
                    img.current_layout = ib.new_layout.0;
                }
            }
        }
        *vk_barriers += emitted;
    }

    pub(super) fn execute_enhanced_barriers(
        &mut self,
        translator: &mut crate::enhanced_barriers::EnhancedBarrierTranslator,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        barriers: &[D3d12ExecEnhancedBarrier],
        vk_barriers: &mut usize,
    ) {
        use crate::enhanced_barriers::{
            BufferBarrierResourceInfo, D3d12BarrierAccess, D3d12BarrierLayout,
            D3d12BarrierSubresourceRange, D3d12BarrierSync, D3d12GlobalBarrier,
            D3d12TextureBarrierFlags, EnhancedBarrierDesc, TextureBarrierResourceInfo,
            VkImageLayout,
        };

        let mut descs = Vec::with_capacity(barriers.len());
        let mut vk_to_id = std::collections::BTreeMap::new();
        for &b in barriers {
            match b {
                D3d12ExecEnhancedBarrier::Global(g) => {
                    descs.push(EnhancedBarrierDesc::Global(D3d12GlobalBarrier {
                        sync_before: D3d12BarrierSync(g.sync_before),
                        sync_after: D3d12BarrierSync(g.sync_after),
                        access_before: D3d12BarrierAccess(g.access_before),
                        access_after: D3d12BarrierAccess(g.access_after),
                    }));
                }
                D3d12ExecEnhancedBarrier::Buffer(bb) => {
                    let Some(buf) = self.buffers.get(&bb.resource_id) else {
                        continue;
                    };
                    descs.push(EnhancedBarrierDesc::Buffer {
                        sync_before: D3d12BarrierSync(bb.sync_before),
                        sync_after: D3d12BarrierSync(bb.sync_after),
                        access_before: D3d12BarrierAccess(bb.access_before),
                        access_after: D3d12BarrierAccess(bb.access_after),
                        resource: BufferBarrierResourceInfo {
                            vk_buffer: buf.buffer,
                        },
                        offset: bb.offset,
                        size: bb.size,
                    });
                }
                D3d12ExecEnhancedBarrier::Texture(tb) => {
                    let Some(img) = self.images.get(&tb.resource_id) else {
                        continue;
                    };
                    vk_to_id.insert(img.image, tb.resource_id);
                    let subresources = D3d12BarrierSubresourceRange {
                        index_or_first_mip_level: tb.subresources[0],
                        num_mip_levels: tb.subresources[1],
                        first_array_slice: tb.subresources[2],
                        num_array_slices: tb.subresources[3],
                        first_plane: tb.subresources[4],
                        num_planes: tb.subresources[5],
                    };
                    descs.push(EnhancedBarrierDesc::Texture {
                        sync_before: D3d12BarrierSync(tb.sync_before),
                        sync_after: D3d12BarrierSync(tb.sync_after),
                        access_before: D3d12BarrierAccess(tb.access_before),
                        access_after: D3d12BarrierAccess(tb.access_after),
                        layout_before: D3d12BarrierLayout(tb.layout_before),
                        layout_after: D3d12BarrierLayout(tb.layout_after),
                        resource: TextureBarrierResourceInfo {
                            vk_image: img.image,
                            mip_levels: img.mip_levels,
                            array_layers: img.array_layers.max(1),
                            aspect_mask: image_barrier_aspect_mask(img.is_depth, img.vk_format),
                            is_swapchain: false,
                            tracked_layout: Some(VkImageLayout(img.current_layout)),
                        },
                        subresources,
                        flags: D3d12TextureBarrierFlags(tb.flags),
                    });
                }
            }
        }
        let mut batch = translator.translate_descs(&descs);
        self.flush_translated_barrier_batch(vk_cmd, queue_kind, &mut batch, &vk_to_id, vk_barriers);
    }

    pub(super) fn execute_legacy_resource_barrier(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        resource_id: u64,
        _before: u32,
        after: u32,
        vk_barriers: &mut usize,
    ) {
        if let Some(img) = self.images.get_mut(&resource_id) {
            let new_layout = if (after & 0x0000_0400) != 0 {
                // D3D12_RESOURCE_STATE_COPY_DEST
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
            } else if (after & 0x0000_0800) != 0 {
                // D3D12_RESOURCE_STATE_COPY_SOURCE
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
            } else if (after & 0x0000_0008) != 0 {
                // D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                super::ffi::VK_IMAGE_LAYOUT_GENERAL
            } else if (after & 0x0000_0010) != 0 {
                // D3D12_RESOURCE_STATE_DEPTH_WRITE
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            } else if (after & 0x0000_0020) != 0 || ((after & 0x0000_00C0) != 0 && img.is_depth) {
                // D3D12_RESOURCE_STATE_DEPTH_READ or SRV of a depth image
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
            } else if (after & 0x0000_00C0) != 0 {
                // PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            } else if (after & 0x0000_0004) != 0 {
                // D3D12_RESOURCE_STATE_RENDER_TARGET
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
            } else if after == 0 {
                // D3D12_RESOURCE_STATE_COMMON: skip if image is uninitialized, otherwise emit execution barrier / keep GENERAL
                if img.current_layout == VK_IMAGE_LAYOUT_UNDEFINED {
                    return;
                }
                super::ffi::VK_IMAGE_LAYOUT_GENERAL
            } else {
                return;
            };
            transition_image_layout_for_queue(
                &self.vk_dev,
                vk_cmd,
                img,
                new_layout,
                queue_kind,
                vk_barriers,
            );
        } else if self.buffers.contains_key(&resource_id) {
            self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
        }
    }
}
