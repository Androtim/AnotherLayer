//! Vulkan image layout transitions and queue-scoped global read/write memory barriers.

use super::ffi::{
    VkMemoryBarrierRaw, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
    VK_ACCESS_UNIFORM_READ_BIT, VK_IMAGE_ASPECT_STENCIL_BIT,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER,
};
use super::memory::GpuImageRes;
use super::types::D3d12ExecQueueKind;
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
        (D3d12ExecQueueKind::Copy, _) => (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0),
        (D3d12ExecQueueKind::Compute, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT)
        }
        (D3d12ExecQueueKind::Compute, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT)
        }
        (D3d12ExecQueueKind::Compute, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) => (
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
            aspect_mask: if img.is_depth {
                if super::ffi::vk_format_has_stencil(img.vk_format) {
                    VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
                } else {
                    VK_IMAGE_ASPECT_DEPTH_BIT
                }
            } else {
                VK_IMAGE_ASPECT_COLOR_BIT
            },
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
                aspect_mask: if img.is_depth {
                    VK_IMAGE_ASPECT_DEPTH_BIT
                } else {
                    VK_IMAGE_ASPECT_COLOR_BIT
                },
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
                transition_image_layout_for_queue(
                    &self.vk_dev,
                    vk_cmd,
                    img,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    queue_kind,
                    vk_barriers,
                );
            }
        }
    }
}
