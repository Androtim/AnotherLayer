//! Vulkan image layout transitions, narrow D3D12-to-Sync2 barrier batching,
//! and queue-family ownership transfers (QFOT).

use super::ffi::{
    VkMemoryBarrierRaw, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
    VK_ACCESS_UNIFORM_READ_BIT, VK_IMAGE_ASPECT_STENCIL_BIT,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER,
};
use super::memory::GpuImageRes;
use super::types::{D3d12ExecCommand, D3d12ExecEnhancedBarrier, D3d12ExecQueueKind};
use super::D3d12VkExecutor;
use crate::enhanced_barriers::{
    Sync2DeviceCaps, TranslatedBarrierBatch, VkAccessFlags2, VkBufferMemoryBarrier2, VkImageLayout,
    VkImageMemoryBarrier2, VkImageSubresourceRange as Sync2SubresourceRange, VkPipelineStageFlags2,
};
use crate::vulkan::{
    VkCommandBuffer, VkFlags, VkImage, VkImageMemoryBarrier, VkImageSubresourceRange,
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

#[derive(Debug, Clone, Copy)]
pub(super) struct PendingImageQfot {
    pub prev_qf: u32,
    pub image: VkImage,
    pub old_layout: u32,
    pub new_layout: u32,
    pub aspect_mask: u32,
    pub base_mip_level: u32,
    pub mip_levels: u32,
    pub base_array_layer: u32,
    pub array_layers: u32,
}

#[inline]
#[must_use]
pub(super) const fn d3d12_legacy_state_has_write(state: u32) -> bool {
    // RENDER_TARGET | UNORDERED_ACCESS | DEPTH_WRITE | STREAM_OUT | COPY_DEST | RESOLVE_DEST | RT_AS
    const WRITE_BITS: u32 = 0x0000_0004
        | 0x0000_0008
        | 0x0000_0010
        | 0x0000_0100
        | 0x0000_0400
        | 0x0000_1000
        | 0x0040_0000;
    (state & WRITE_BITS) != 0
}

#[inline]
#[must_use]
pub(super) const fn d3d12_legacy_state_to_vk_layout(state: u32, is_depth: bool) -> Option<u32> {
    if state == 0 {
        // D3D12_RESOURCE_STATE_COMMON / PRESENT: keep the image's current optimal layout
        // rather than forcing a decompressing transition into VK_IMAGE_LAYOUT_GENERAL.
        return None;
    }
    if (state & 0x0000_0400) != 0 || (state & 0x0000_1000) != 0 {
        // COPY_DEST | RESOLVE_DEST
        Some(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
    } else if (state & 0x0000_0800) != 0 || (state & 0x0000_2000) != 0 {
        // COPY_SOURCE | RESOLVE_SOURCE
        Some(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    } else if (state & 0x0000_0008) != 0 {
        // UNORDERED_ACCESS
        Some(super::ffi::VK_IMAGE_LAYOUT_GENERAL)
    } else if (state & 0x0000_0010) != 0 {
        // DEPTH_WRITE
        Some(VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
    } else if (state & 0x0000_0020) != 0 || ((state & 0x0000_00C0) != 0 && is_depth) {
        // DEPTH_READ or SRV of a depth image
        Some(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
    } else if (state & 0x0000_00C0) != 0 {
        // PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE
        Some(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
    } else if (state & 0x0000_0004) != 0 {
        // RENDER_TARGET
        Some(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
    } else if (state & 0x0100_0000) != 0 {
        // SHADING_RATE_SOURCE
        Some(crate::vulkan::VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR)
    } else {
        None
    }
}

#[must_use]
pub(super) fn d3d12_legacy_state_stage_access2(
    state: u32,
    queue_kind: D3d12ExecQueueKind,
    is_buffer: bool,
    is_depth: bool,
    caps: Sync2DeviceCaps,
) -> (VkPipelineStageFlags2, VkAccessFlags2) {
    if state == 0 {
        return (VkPipelineStageFlags2::TOP_OF_PIPE_BIT, VkAccessFlags2::NONE);
    }
    let mut stage = VkPipelineStageFlags2::NONE;
    let mut access = VkAccessFlags2::NONE;

    if (state & 0x0000_0001) != 0 {
        // VERTEX_AND_CONSTANT_BUFFER
        if is_buffer {
            stage |= VkPipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT_BIT;
            access |= VkAccessFlags2::VERTEX_ATTRIBUTE_READ_BIT;
        }
        match queue_kind {
            D3d12ExecQueueKind::Direct => {
                stage |= VkPipelineStageFlags2::VERTEX_SHADER_BIT
                    | VkPipelineStageFlags2::FRAGMENT_SHADER_BIT
                    | VkPipelineStageFlags2::COMPUTE_SHADER_BIT;
                if caps.ray_tracing {
                    stage |= VkPipelineStageFlags2::RAY_TRACING_SHADER_BIT_KHR;
                }
            }
            D3d12ExecQueueKind::Compute => {
                stage |= VkPipelineStageFlags2::COMPUTE_SHADER_BIT;
            }
            D3d12ExecQueueKind::Copy => {}
        }
        access |= VkAccessFlags2::UNIFORM_READ_BIT;
    }
    if (state & 0x0000_0002) != 0 {
        // INDEX_BUFFER
        stage |= VkPipelineStageFlags2::INDEX_INPUT_BIT;
        access |= VkAccessFlags2::INDEX_READ_BIT;
    }
    if (state & 0x0000_0004) != 0 {
        // RENDER_TARGET
        stage |= VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT;
        access |=
            VkAccessFlags2::COLOR_ATTACHMENT_READ_BIT | VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT;
    }
    if (state & 0x0000_0008) != 0 {
        // UNORDERED_ACCESS
        match queue_kind {
            D3d12ExecQueueKind::Direct => {
                stage |= VkPipelineStageFlags2::VERTEX_SHADER_BIT
                    | VkPipelineStageFlags2::FRAGMENT_SHADER_BIT
                    | VkPipelineStageFlags2::COMPUTE_SHADER_BIT;
                if caps.ray_tracing {
                    stage |= VkPipelineStageFlags2::RAY_TRACING_SHADER_BIT_KHR;
                }
            }
            D3d12ExecQueueKind::Compute => {
                stage |= VkPipelineStageFlags2::COMPUTE_SHADER_BIT;
            }
            D3d12ExecQueueKind::Copy => {}
        }
        access |= VkAccessFlags2::SHADER_READ_BIT | VkAccessFlags2::SHADER_WRITE_BIT;
    }
    if (state & 0x0000_0010) != 0 {
        // DEPTH_WRITE
        stage |= VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT
            | VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT;
        access |= VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ_BIT
            | VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    }
    if (state & 0x0000_0020) != 0 {
        // DEPTH_READ
        stage |= VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT
            | VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT;
        access |= VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    }
    if (state & 0x0000_0040) != 0 {
        // NON_PIXEL_SHADER_RESOURCE
        match queue_kind {
            D3d12ExecQueueKind::Direct => {
                stage |= VkPipelineStageFlags2::VERTEX_SHADER_BIT
                    | VkPipelineStageFlags2::COMPUTE_SHADER_BIT;
                if caps.ray_tracing {
                    stage |= VkPipelineStageFlags2::RAY_TRACING_SHADER_BIT_KHR;
                }
            }
            D3d12ExecQueueKind::Compute => {
                stage |= VkPipelineStageFlags2::COMPUTE_SHADER_BIT;
            }
            D3d12ExecQueueKind::Copy => {}
        }
        access |= VkAccessFlags2::SHADER_READ_BIT;
    }
    if (state & 0x0000_0080) != 0 {
        // PIXEL_SHADER_RESOURCE
        let _ = is_depth;
        if queue_kind == D3d12ExecQueueKind::Direct {
            stage |= VkPipelineStageFlags2::FRAGMENT_SHADER_BIT;
        } else if queue_kind == D3d12ExecQueueKind::Compute {
            stage |= VkPipelineStageFlags2::COMPUTE_SHADER_BIT;
        }
        access |= VkAccessFlags2::SHADER_READ_BIT;
    }
    if (state & 0x0000_0100) != 0 {
        // STREAM_OUT
        stage |= VkPipelineStageFlags2::ALL_GRAPHICS_BIT;
        access |= VkAccessFlags2::MEMORY_WRITE_BIT;
    }
    if (state & 0x0000_0200) != 0 {
        // INDIRECT_ARGUMENT / PREDICATION
        stage |= VkPipelineStageFlags2::DRAW_INDIRECT_BIT;
        access |= VkAccessFlags2::INDIRECT_COMMAND_READ_BIT;
        if caps.conditional_rendering {
            stage |= VkPipelineStageFlags2::CONDITIONAL_RENDERING_BIT_EXT;
            access |= VkAccessFlags2::CONDITIONAL_RENDERING_READ_BIT_EXT;
        }
    }
    if (state & 0x0000_0400) != 0 || (state & 0x0000_1000) != 0 {
        // COPY_DEST | RESOLVE_DEST
        stage |= VkPipelineStageFlags2::TRANSFER_BIT;
        access |= VkAccessFlags2::TRANSFER_WRITE_BIT;
    }
    if (state & 0x0000_0800) != 0 || (state & 0x0000_2000) != 0 {
        // COPY_SOURCE | RESOLVE_SOURCE
        stage |= VkPipelineStageFlags2::TRANSFER_BIT;
        access |= VkAccessFlags2::TRANSFER_READ_BIT;
    }
    if (state & 0x0040_0000) != 0 && caps.ray_tracing {
        // RAYTRACING_ACCELERATION_STRUCTURE
        stage |= VkPipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_BIT_KHR
            | VkPipelineStageFlags2::RAY_TRACING_SHADER_BIT_KHR
            | VkPipelineStageFlags2::COMPUTE_SHADER_BIT;
        access |= VkAccessFlags2::ACCELERATION_STRUCTURE_READ_BIT_KHR
            | VkAccessFlags2::ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    }
    if (state & 0x0100_0000) != 0 && caps.fragment_shading_rate {
        stage |= VkPipelineStageFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
        access |= VkAccessFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR;
    }
    if stage.is_empty() {
        stage = VkPipelineStageFlags2::TOP_OF_PIPE_BIT;
    }
    (stage, access)
}

#[must_use]
pub(super) fn layout_stage_access2_for_queue(
    layout: u32,
    queue_kind: D3d12ExecQueueKind,
    caps: Sync2DeviceCaps,
) -> (VkPipelineStageFlags2, VkAccessFlags2) {
    let (legacy_stage, legacy_access) = layout_stage_access_for_queue(layout, queue_kind);
    let mut stage = VkPipelineStageFlags2(u64::from(legacy_stage));
    if queue_kind == D3d12ExecQueueKind::Direct
        && layout == super::ffi::VK_IMAGE_LAYOUT_GENERAL
        && caps.ray_tracing
    {
        stage |= VkPipelineStageFlags2::RAY_TRACING_SHADER_BIT_KHR;
    } else if queue_kind == D3d12ExecQueueKind::Direct
        && layout == crate::vulkan::VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR
        && caps.fragment_shading_rate
    {
        return (
            VkPipelineStageFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR,
            VkAccessFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR,
        );
    }
    (stage, VkAccessFlags2(u64::from(legacy_access)))
}

#[must_use]
pub(super) fn sync2_stage_to_vk1(stage2: VkPipelineStageFlags2) -> VkFlags {
    let mut out = (stage2.0 & 0xFFFF_FFFF) as u32;
    if stage2.intersects(
        VkPipelineStageFlags2::COPY_BIT
            | VkPipelineStageFlags2::RESOLVE_BIT
            | VkPipelineStageFlags2::BLIT_BIT
            | VkPipelineStageFlags2::CLEAR_BIT,
    ) {
        out |= VK_PIPELINE_STAGE_TRANSFER_BIT;
    }
    if stage2.intersects(
        VkPipelineStageFlags2::INDEX_INPUT_BIT | VkPipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT_BIT,
    ) {
        out |= 0x0000_0004; // VK_PIPELINE_STAGE_VERTEX_INPUT_BIT
    }
    if stage2.intersects(VkPipelineStageFlags2::PRE_RASTERIZATION_SHADERS_BIT) {
        out |= VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
    }
    if out == 0 {
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
    } else {
        out
    }
}

#[must_use]
pub(super) fn sync2_access_to_vk1(access2: VkAccessFlags2) -> VkFlags {
    let mut out = (access2.0 & 0xFFFF_FFFF) as u32;
    if access2.intersects(
        VkAccessFlags2::SHADER_SAMPLED_READ_BIT | VkAccessFlags2::SHADER_STORAGE_READ_BIT,
    ) {
        out |= VK_ACCESS_SHADER_READ_BIT;
    }
    if access2.intersects(VkAccessFlags2::SHADER_STORAGE_WRITE_BIT) {
        out |= super::ffi::VK_ACCESS_SHADER_WRITE_BIT;
    }
    out
}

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
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT
                | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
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
pub(super) fn srv_image_layout_for_res(img: &GpuImageRes) -> u32 {
    if img.is_uniform_layout(super::ffi::VK_IMAGE_LAYOUT_GENERAL) {
        super::ffi::VK_IMAGE_LAYOUT_GENERAL
    } else if img.is_depth {
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
    } else {
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    }
}

#[inline]
#[must_use]
pub(super) fn srv_image_layout_for_subrange(
    img: &GpuImageRes,
    base_mip_level: u32,
    mip_levels: u32,
    base_array_layer: u32,
    layer_count: u32,
) -> u32 {
    if img.uniform_layout_in_range(base_mip_level, mip_levels, base_array_layer, layer_count)
        == Some(super::ffi::VK_IMAGE_LAYOUT_GENERAL)
    {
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
    if img.is_uniform_layout(new_layout) && new_layout != VK_IMAGE_LAYOUT_UNDEFINED {
        return;
    }
    let aspect = image_barrier_aspect_mask(img.is_depth, img.vk_format);
    let (dst_stage, dst_access) = layout_stage_access_for_queue(new_layout, queue_kind);
    let mut src_stage = 0u32;
    let mut barriers = Vec::new();
    img.for_each_layout_run(
        0,
        img.mip_levels.max(1),
        0,
        img.array_layers.max(1),
        |bm, mc, bl, lc, old_layout| {
            if old_layout == new_layout && new_layout != VK_IMAGE_LAYOUT_UNDEFINED {
                return;
            }
            let (rs, ra) = layout_stage_access_for_queue(old_layout, queue_kind);
            src_stage |= rs;
            barriers.push(VkImageMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: ra,
                dst_access_mask: dst_access,
                old_layout,
                new_layout,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image: img.image,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: bm,
                    level_count: mc,
                    base_array_layer: bl,
                    layer_count: lc,
                },
            });
        },
    );
    if !barriers.is_empty() {
        if src_stage == 0 {
            src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        }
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
                barriers.len() as u32,
                barriers.as_ptr(),
            );
        }
        *vk_barriers += barriers.len();
    }
    img.set_whole_layout(new_layout);
    img.pending_write_stage2 = 0;
    img.pending_write_access2 = 0;
}

#[inline]
fn barrier_covers_full_image(
    range: &Sync2SubresourceRange,
    mip_levels: u32,
    array_layers: u32,
) -> bool {
    let full_mips = range.base_mip_level == 0
        && (range.level_count == u32::MAX || range.level_count >= mip_levels.max(1));
    let full_layers = range.base_array_layer == 0
        && (range.layer_count == u32::MAX || range.layer_count >= array_layers.max(1));
    full_mips && full_layers
}

/// Reconciles a translated enhanced image barrier against the executor's tracked
/// layout and pending-write masks, preserving prior stage/access visibility when
/// advancing from an earlier auto-transitioned layout.
fn fixup_enhanced_image_barrier(
    ib: &mut crate::enhanced_barriers::VkImageMemoryBarrier2,
    current_layout: u32,
    pending_write_stage2: u64,
    pending_write_access2: u64,
    queue_kind: D3d12ExecQueueKind,
    caps: crate::enhanced_barriers::Sync2DeviceCaps,
) {
    if ib.old_layout != VkImageLayout::UNDEFINED && ib.old_layout.0 != current_layout {
        ib.old_layout = VkImageLayout(current_layout);
        if ib.old_layout == VkImageLayout::UNDEFINED {
            ib.src_access_mask = VkAccessFlags2::NONE;
        } else {
            let (cur_stage, cur_access) =
                layout_stage_access2_for_queue(current_layout, queue_kind, caps);
            ib.src_stage_mask |= cur_stage;
            ib.src_access_mask |= cur_access;
        }
    }
    if ib.old_layout != VkImageLayout::UNDEFINED && pending_write_stage2 != 0 {
        ib.src_stage_mask |= VkPipelineStageFlags2(pending_write_stage2);
        ib.src_access_mask |= VkAccessFlags2(pending_write_access2);
    }
}

/// Reconciles enhanced image barriers against per-subresource tracked layouts in order,
/// splitting barriers whose subresource range currently spans multiple layouts so every
/// emitted `VkImageMemoryBarrier2` carries the exact `old_layout` for its mip/layer run.
#[allow(clippy::too_many_arguments)]
fn expand_and_update_enhanced_image_barriers(
    images: &mut super::FxHashMap<u64, GpuImageRes>,
    incoming: &[VkImageMemoryBarrier2],
    vk_to_id: &std::collections::BTreeMap<u64, u64>,
    cur_qf: u32,
    queue_kind: D3d12ExecQueueKind,
    caps: Sync2DeviceCaps,
    pending_qfots: &mut Vec<PendingImageQfot>,
) -> Vec<VkImageMemoryBarrier2> {
    let mut out = Vec::with_capacity(incoming.len());
    for &orig in incoming {
        let Some(&res_id) = vk_to_id.get(&orig.image) else {
            out.push(orig);
            continue;
        };
        let Some(img) = images.get_mut(&res_id) else {
            out.push(orig);
            continue;
        };
        let full_aspect = image_barrier_aspect_mask(img.is_depth, img.vk_format);
        let covers_full_aspect = (orig.subresource_range.aspect_mask & full_aspect) == full_aspect;
        let is_full_image = covers_full_aspect
            && barrier_covers_full_image(&orig.subresource_range, img.mip_levels, img.array_layers);
        let qfot_from = img
            .owner_queue_family
            .filter(|&pq| img.is_exclusive && pq != cur_qf);
        let pending_stage = img.pending_write_stage2;
        let pending_access = img.pending_write_access2;
        let img_handle = img.image;

        let mut saw_run = false;
        img.for_each_layout_run(
            orig.subresource_range.base_mip_level,
            orig.subresource_range.level_count,
            orig.subresource_range.base_array_layer,
            orig.subresource_range.layer_count,
            |bm, mc, bl, lc, tracked_layout| {
                saw_run = true;
                let mut ib = orig;
                ib.subresource_range.base_mip_level = bm;
                ib.subresource_range.level_count = mc;
                ib.subresource_range.base_array_layer = bl;
                ib.subresource_range.layer_count = lc;
                fixup_enhanced_image_barrier(
                    &mut ib,
                    tracked_layout,
                    pending_stage,
                    pending_access,
                    queue_kind,
                    caps,
                );
                if let Some(prev_qf) = qfot_from {
                    if ib.old_layout != VkImageLayout::UNDEFINED {
                        pending_qfots.push(PendingImageQfot {
                            prev_qf,
                            image: img_handle,
                            old_layout: ib.old_layout.0,
                            new_layout: ib.new_layout.0,
                            aspect_mask: ib.subresource_range.aspect_mask,
                            base_mip_level: ib.subresource_range.base_mip_level,
                            mip_levels: ib.subresource_range.level_count,
                            base_array_layer: ib.subresource_range.base_array_layer,
                            array_layers: ib.subresource_range.layer_count,
                        });
                        ib.src_queue_family_index = prev_qf;
                        ib.dst_queue_family_index = cur_qf;
                        ib.src_stage_mask = VkPipelineStageFlags2::NONE;
                        ib.src_access_mask = VkAccessFlags2::NONE;
                    }
                }
                out.push(ib);
            },
        );
        if !saw_run {
            out.push(orig);
        }
        if covers_full_aspect {
            img.set_subresource_range_layout(
                orig.subresource_range.base_mip_level,
                orig.subresource_range.level_count,
                orig.subresource_range.base_array_layer,
                orig.subresource_range.layer_count,
                orig.new_layout.0,
            );
        }
        img.owner_queue_family = Some(cur_qf);
        if is_full_image {
            img.pending_write_stage2 = 0;
            img.pending_write_access2 = 0;
        }
    }
    out
}

#[inline]
#[must_use]
pub(super) const fn direct_global_rw_stage_mask() -> VkFlags {
    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT
        | crate::vulkan::VK_PIPELINE_STAGE_VERTEX_INPUT_BIT
        | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT
        | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
        | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
        | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
        | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
        | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
        | VK_PIPELINE_STAGE_TRANSFER_BIT
}

/// Returns `true` if `cmd` is an explicit barrier command eligible for run coalescing.
#[inline]
#[must_use]
pub(super) const fn is_barrier_command(cmd: &D3d12ExecCommand) -> bool {
    matches!(
        cmd,
        D3d12ExecCommand::EnhancedBarriers(_) | D3d12ExecCommand::ResourceBarrier { .. }
    )
}

/// Returns the exclusive end index of the consecutive barrier run starting at `start`.
///
/// Stops immediately at any non-barrier command (`Draw*`, `Dispatch*`, `Copy*`, `Clear*`,
/// state binds, bundles, etc.) so barriers are never reordered across GPU work.
#[inline]
#[must_use]
pub(super) fn barrier_run_end(commands: &[D3d12ExecCommand], start: usize) -> usize {
    let mut end = start;
    while commands.get(end).is_some_and(is_barrier_command) {
        end += 1;
    }
    end
}

#[inline]
#[must_use]
const fn ranges_overlap(a_base: u32, a_count: u32, b_base: u32, b_count: u32) -> bool {
    if a_count == 0 || b_count == 0 {
        return false;
    }
    let a_end = if a_count == u32::MAX {
        u64::MAX
    } else {
        (a_base as u64).saturating_add(a_count as u64)
    };
    let b_end = if b_count == u32::MAX {
        u64::MAX
    } else {
        (b_base as u64).saturating_add(b_count as u64)
    };
    (a_base as u64) < b_end && (b_base as u64) < a_end
}

/// Returns `true` if two image subresource ranges share at least one aspect, mip, and layer.
#[inline]
#[must_use]
pub(super) const fn image_subresource_ranges_overlap(
    a: &Sync2SubresourceRange,
    b: &Sync2SubresourceRange,
) -> bool {
    (a.aspect_mask & b.aspect_mask) != 0
        && ranges_overlap(
            a.base_mip_level,
            a.level_count,
            b.base_mip_level,
            b.level_count,
        )
        && ranges_overlap(
            a.base_array_layer,
            a.layer_count,
            b.base_array_layer,
            b.layer_count,
        )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ImageAppendOutcome {
    Appended,
    Merged,
    ChainFolded,
    ConflictMustFlush,
}

/// Attempts to append `incoming` into `batch.image_barriers` while preserving Vulkan ordering.
///
/// - Disjoint image/subresource barriers are appended directly into the same `vkCmdPipelineBarrier2`.
/// - Identical `(image, subresource_range, old_layout, new_layout, queue families)` merge masks.
/// - Sequential layout chains `A -> B` followed by `B -> C` on the exact same subresource range
///   and queue family (with no QFOT and non-`UNDEFINED` incoming layout) fold into `A -> C`.
/// - Any other overlapping subresource conflict returns `ConflictMustFlush` so the caller flushes
///   `batch` before recording `incoming`.
pub(super) fn append_image_barrier_coalescing(
    batch: &mut TranslatedBarrierBatch,
    incoming: VkImageMemoryBarrier2,
) -> ImageAppendOutcome {
    let incoming_is_qfot = incoming.src_queue_family_index != incoming.dst_queue_family_index;
    for prev in batch.image_barriers.iter_mut().rev() {
        if prev.image != incoming.image {
            continue;
        }
        if !image_subresource_ranges_overlap(&prev.subresource_range, &incoming.subresource_range) {
            continue;
        }
        let prev_is_qfot = prev.src_queue_family_index != prev.dst_queue_family_index;
        let same_qfs = prev.src_queue_family_index == incoming.src_queue_family_index
            && prev.dst_queue_family_index == incoming.dst_queue_family_index;
        let same_range = prev.subresource_range == incoming.subresource_range;

        if same_range
            && same_qfs
            && prev.old_layout == incoming.old_layout
            && prev.new_layout == incoming.new_layout
        {
            prev.src_stage_mask |= incoming.src_stage_mask;
            prev.src_access_mask |= incoming.src_access_mask;
            prev.dst_stage_mask |= incoming.dst_stage_mask;
            prev.dst_access_mask |= incoming.dst_access_mask;
            return ImageAppendOutcome::Merged;
        }
        if same_range
            && same_qfs
            && !prev_is_qfot
            && !incoming_is_qfot
            && incoming.old_layout != VkImageLayout::UNDEFINED
            && prev.new_layout == incoming.old_layout
        {
            prev.new_layout = incoming.new_layout;
            prev.src_stage_mask |= incoming.src_stage_mask;
            prev.src_access_mask |= incoming.src_access_mask;
            prev.dst_stage_mask |= incoming.dst_stage_mask;
            prev.dst_access_mask |= incoming.dst_access_mask;
            return ImageAppendOutcome::ChainFolded;
        }
        return ImageAppendOutcome::ConflictMustFlush;
    }
    batch.image_barriers.push(incoming);
    ImageAppendOutcome::Appended
}

impl D3d12VkExecutor {
    pub(super) fn resolve_queue_family(&self, kind: D3d12ExecQueueKind) -> u32 {
        match kind {
            D3d12ExecQueueKind::Direct => self.vk_dev.graphics_queue_family(),
            D3d12ExecQueueKind::Compute => self.vk_dev.async_compute_queue_family(),
            D3d12ExecQueueKind::Copy => {
                if !self.vk_dev.async_transfer_queue().is_null() {
                    self.vk_dev.transfer_queue_family()
                } else {
                    self.vk_dev.graphics_queue_family()
                }
            }
        }
    }

    pub(super) fn queue_kind_for_family(&self, qf: u32) -> D3d12ExecQueueKind {
        if qf == self.vk_dev.graphics_queue_family() {
            D3d12ExecQueueKind::Direct
        } else if qf == self.vk_dev.async_compute_queue_family() {
            D3d12ExecQueueKind::Compute
        } else {
            D3d12ExecQueueKind::Copy
        }
    }

    pub(super) fn transition_image_layout(
        &self,
        cmd: VkCommandBuffer,
        img: &mut GpuImageRes,
        new_layout: u32,
        vk_barriers: &mut usize,
    ) {
        transition_image_layout_for_queue(
            &self.vk_dev,
            cmd,
            img,
            new_layout,
            D3d12ExecQueueKind::Direct,
            vk_barriers,
        );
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
                direct_global_rw_stage_mask(),
                VK_ACCESS_MEMORY_WRITE_BIT
                    | VK_ACCESS_SHADER_WRITE_BIT
                    | VK_ACCESS_TRANSFER_WRITE_BIT
                    | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                    | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_MEMORY_READ_BIT
                    | VK_ACCESS_MEMORY_WRITE_BIT
                    | VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_UNIFORM_READ_BIT
                    | VK_ACCESS_INDIRECT_COMMAND_READ_BIT
                    | VK_ACCESS_TRANSFER_READ_BIT
                    | VK_ACCESS_TRANSFER_WRITE_BIT
                    | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT
                    | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                    | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                    | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                    | crate::vulkan::VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT
                    | crate::vulkan::VK_ACCESS_INDEX_READ_BIT,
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
            // VUID-VkPipelineBarrier2-srcStageMask-03930 / dstStageMask-03930:
            // FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR requires attachmentFragmentShadingRate.
            fragment_shading_rate: adapter.fragment_shading_rate_attachment,
            conditional_rendering: adapter.conditional_rendering,
            video_decode: false,
            video_encode: false,
        };
        (bq, caps)
    }

    pub(super) fn flush_barrier_batch(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch: &mut TranslatedBarrierBatch,
        vk_barriers: &mut usize,
    ) {
        batch.coalesce();
        if batch.is_empty() {
            batch.clear();
            return;
        }
        let emitted = batch.total_barriers();
        self.barrier_telemetry.pipeline_barrier_calls += 1;
        self.barrier_telemetry.barriers_emitted += emitted as u64;
        if let Some(prof) = self.profiler.as_mut() {
            prof.counters.vk_barrier_cmds += 1;
            prof.counters.vk_barriers_emitted += emitted as u64;
        }
        if let Some(cmd_pb2) = self.vk_dev.device_fns().cmd_pipeline_barrier2 {
            let dep_info = batch.as_vk_dependency_info();
            unsafe { cmd_pb2(vk_cmd, &dep_info) };
            *vk_barriers += emitted;
            batch.clear();
            return;
        }
        // Fallback when VK_KHR_synchronization2 is unavailable.
        for ib in &batch.image_barriers {
            let s_stage = sync2_stage_to_vk1(ib.src_stage_mask);
            let d_stage = sync2_stage_to_vk1(ib.dst_stage_mask);
            let s_access = sync2_access_to_vk1(ib.src_access_mask);
            let d_access = sync2_access_to_vk1(ib.dst_access_mask);
            let barrier = VkImageMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: s_access,
                dst_access_mask: d_access,
                old_layout: ib.old_layout.0,
                new_layout: ib.new_layout.0,
                src_queue_family_index: ib.src_queue_family_index,
                dst_queue_family_index: ib.dst_queue_family_index,
                image: ib.image,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: ib.subresource_range.aspect_mask,
                    base_mip_level: ib.subresource_range.base_mip_level,
                    level_count: ib.subresource_range.level_count,
                    base_array_layer: ib.subresource_range.base_array_layer,
                    layer_count: ib.subresource_range.layer_count,
                },
            };
            unsafe {
                (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                    vk_cmd,
                    s_stage,
                    d_stage,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    1,
                    &barrier,
                );
            }
            *vk_barriers += 1;
        }
        if !batch.memory_barriers.is_empty() || !batch.buffer_barriers.is_empty() {
            self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
        }
        batch.clear();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn queue_image_transition_into_batch(
        &mut self,
        batch: &mut TranslatedBarrierBatch,
        pending_qfots: &mut Vec<PendingImageQfot>,
        resource_id: u64,
        new_layout: u32,
        dst_stage_override: Option<VkPipelineStageFlags2>,
        dst_access_override: Option<VkAccessFlags2>,
        queue_kind: D3d12ExecQueueKind,
    ) {
        let cur_qf = self.resolve_queue_family(queue_kind);
        let (_, caps) = self.enhanced_barrier_queue_and_caps(queue_kind);
        let Some(img) = self.images.get_mut(&resource_id) else {
            return;
        };
        let aspect = image_barrier_aspect_mask(img.is_depth, img.vk_format);
        let layers = img.array_layers.max(1);
        let mips = img.mip_levels.max(1);
        let (def_dst_stage, def_dst_access) =
            layout_stage_access2_for_queue(new_layout, queue_kind, caps);
        let dst_stage = dst_stage_override.unwrap_or(def_dst_stage);
        let dst_access = dst_access_override.unwrap_or(def_dst_access);
        let qfot_from = img
            .owner_queue_family
            .filter(|&pq| img.is_exclusive && pq != cur_qf);
        let img_handle = img.image;
        let pws2 = img.pending_write_stage2;
        let pwa2 = img.pending_write_access2;

        img.for_each_layout_run(0, mips, 0, layers, |bm, mc, bl, lc, old_layout| {
            let need_qfot = qfot_from.is_some() && old_layout != VK_IMAGE_LAYOUT_UNDEFINED;
            if need_qfot {
                let prev_qf = qfot_from.unwrap();
                pending_qfots.push(PendingImageQfot {
                    prev_qf,
                    image: img_handle,
                    old_layout,
                    new_layout,
                    aspect_mask: aspect,
                    base_mip_level: bm,
                    mip_levels: mc,
                    base_array_layer: bl,
                    array_layers: lc,
                });
                batch.image_barriers.push(VkImageMemoryBarrier2 {
                    s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    p_next: ptr::null(),
                    src_stage_mask: VkPipelineStageFlags2::NONE,
                    src_access_mask: VkAccessFlags2::NONE,
                    dst_stage_mask: dst_stage,
                    dst_access_mask: dst_access,
                    old_layout: VkImageLayout(old_layout),
                    new_layout: VkImageLayout(new_layout),
                    src_queue_family_index: prev_qf,
                    dst_queue_family_index: cur_qf,
                    image: img_handle,
                    subresource_range: Sync2SubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: bm,
                        level_count: mc,
                        base_array_layer: bl,
                        layer_count: lc,
                    },
                });
                return;
            }
            if old_layout == new_layout && new_layout != VK_IMAGE_LAYOUT_UNDEFINED {
                if pws2 != 0 {
                    batch.image_barriers.push(VkImageMemoryBarrier2 {
                        s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                        p_next: ptr::null(),
                        src_stage_mask: VkPipelineStageFlags2(pws2),
                        src_access_mask: VkAccessFlags2(pwa2),
                        dst_stage_mask: dst_stage,
                        dst_access_mask: dst_access,
                        old_layout: VkImageLayout(new_layout),
                        new_layout: VkImageLayout(new_layout),
                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        image: img_handle,
                        subresource_range: Sync2SubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: bm,
                            level_count: mc,
                            base_array_layer: bl,
                            layer_count: lc,
                        },
                    });
                }
                return;
            }
            let (mut src_stage, mut src_access) =
                layout_stage_access2_for_queue(old_layout, queue_kind, caps);
            if old_layout != VK_IMAGE_LAYOUT_UNDEFINED && pws2 != 0 {
                src_stage |= VkPipelineStageFlags2(pws2);
                src_access |= VkAccessFlags2(pwa2);
            }
            batch.image_barriers.push(VkImageMemoryBarrier2 {
                s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: src_stage,
                src_access_mask: src_access,
                dst_stage_mask: dst_stage,
                dst_access_mask: dst_access,
                old_layout: VkImageLayout(old_layout),
                new_layout: VkImageLayout(new_layout),
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image: img_handle,
                subresource_range: Sync2SubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: bm,
                    level_count: mc,
                    base_array_layer: bl,
                    layer_count: lc,
                },
            });
        });
        img.owner_queue_family = Some(cur_qf);
        img.set_whole_layout(new_layout);
        img.pending_write_stage2 = 0;
        img.pending_write_access2 = 0;
    }

    pub(super) fn mark_buffer_read_stage2(&mut self, resource_id: u64, read_stage2: u64) {
        if read_stage2 == 0 {
            return;
        }
        if let Some(buf) = self.buffers.get_mut(&resource_id) {
            buf.pending_read_stage2 |= read_stage2;
        }
    }

    pub(super) fn queue_buffer_hazard_into_batch(
        &mut self,
        batch: &mut TranslatedBarrierBatch,
        resource_id: u64,
        dst_stage: VkPipelineStageFlags2,
        dst_access: VkAccessFlags2,
    ) {
        let Some(buf) = self.buffers.get_mut(&resource_id) else {
            return;
        };
        let dst_is_write = dst_access.has_write();
        if !dst_is_write {
            if buf.pending_write_stage2 == 0 {
                return;
            }
            let uncovered_stage = dst_stage.0 & !buf.visible_read_stage2;
            let uncovered_access = dst_access.0 & !buf.visible_read_access2;
            if uncovered_stage == 0 && uncovered_access == 0 {
                return;
            }
            batch.buffer_barriers.push(VkBufferMemoryBarrier2 {
                s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VkPipelineStageFlags2(buf.pending_write_stage2),
                src_access_mask: VkAccessFlags2(buf.pending_write_access2),
                dst_stage_mask: dst_stage,
                dst_access_mask: dst_access,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: buf.buffer,
                offset: 0,
                size: crate::enhanced_barriers::VK_WHOLE_SIZE,
            });
            buf.visible_read_stage2 |= dst_stage.0;
            buf.visible_read_access2 |= dst_access.0;
            return;
        }
        let src_stage_bits = buf.pending_write_stage2 | buf.pending_read_stage2;
        if src_stage_bits == 0 {
            return;
        }
        batch.buffer_barriers.push(VkBufferMemoryBarrier2 {
            s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VkPipelineStageFlags2(src_stage_bits),
            src_access_mask: VkAccessFlags2(buf.pending_write_access2),
            dst_stage_mask: dst_stage,
            dst_access_mask: dst_access,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            buffer: buf.buffer,
            offset: 0,
            size: crate::enhanced_barriers::VK_WHOLE_SIZE,
        });
        buf.pending_write_stage2 = 0;
        buf.pending_write_access2 = 0;
        buf.pending_read_stage2 = 0;
        buf.visible_read_stage2 = 0;
        buf.visible_read_access2 = 0;
    }

    pub(super) fn queue_legacy_barrier_into_batch(
        &mut self,
        batch: &mut TranslatedBarrierBatch,
        pending_qfots: &mut Vec<PendingImageQfot>,
        queue_kind: D3d12ExecQueueKind,
        resource_id: u64,
        before: u32,
        after: u32,
    ) {
        let cur_qf = self.resolve_queue_family(queue_kind);
        let (_, caps) = self.enhanced_barrier_queue_and_caps(queue_kind);

        // D3D12 wildcard UAV barrier (pResource == NULL, encoded as resource_id == 0).
        if resource_id == 0 && (before & 0x0000_0008) != 0 && (after & 0x0000_0008) != 0 {
            let (src_stage, mut src_access) =
                d3d12_legacy_state_stage_access2(before, queue_kind, false, false, caps);
            let (dst_stage, dst_access) =
                d3d12_legacy_state_stage_access2(after, queue_kind, false, false, caps);
            // Force SHADER_WRITE_BIT in src_access so coalesce() never drops a wildcard UAV barrier.
            src_access |= VkAccessFlags2::SHADER_WRITE_BIT;
            batch
                .memory_barriers
                .push(crate::enhanced_barriers::VkMemoryBarrier2 {
                    s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    p_next: ptr::null(),
                    src_stage_mask: src_stage,
                    src_access_mask: src_access,
                    dst_stage_mask: dst_stage,
                    dst_access_mask: dst_access,
                });
            return;
        }

        if let Some(img) = self.images.get_mut(&resource_id) {
            if after == 0 {
                // D3D12_RESOURCE_STATE_COMMON / PRESENT: preserve current optimal image layout.
                // Only emit an in-place UAV barrier for subresources currently in GENERAL.
                if (before & 0x0000_0008) != 0 {
                    let (src_stage, src_access) = d3d12_legacy_state_stage_access2(
                        before,
                        queue_kind,
                        false,
                        img.is_depth,
                        caps,
                    );
                    let (dst_stage, dst_access) = layout_stage_access2_for_queue(
                        super::ffi::VK_IMAGE_LAYOUT_GENERAL,
                        queue_kind,
                        caps,
                    );
                    let aspect = image_barrier_aspect_mask(img.is_depth, img.vk_format);
                    let img_handle = img.image;
                    let mut emitted = false;
                    img.for_each_layout_run(
                        0,
                        img.mip_levels.max(1),
                        0,
                        img.array_layers.max(1),
                        |bm, mc, bl, lc, old_layout| {
                            if old_layout != super::ffi::VK_IMAGE_LAYOUT_GENERAL {
                                return;
                            }
                            batch.image_barriers.push(VkImageMemoryBarrier2 {
                                s_type:
                                    crate::enhanced_barriers::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                p_next: ptr::null(),
                                src_stage_mask: src_stage,
                                src_access_mask: src_access,
                                dst_stage_mask: dst_stage,
                                dst_access_mask: dst_access,
                                old_layout: VkImageLayout(super::ffi::VK_IMAGE_LAYOUT_GENERAL),
                                new_layout: VkImageLayout(super::ffi::VK_IMAGE_LAYOUT_GENERAL),
                                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                image: img_handle,
                                subresource_range: Sync2SubresourceRange {
                                    aspect_mask: aspect,
                                    base_mip_level: bm,
                                    level_count: mc,
                                    base_array_layer: bl,
                                    layer_count: lc,
                                },
                            });
                            emitted = true;
                        },
                    );
                    if emitted && !img.is_split() {
                        img.pending_write_stage2 = 0;
                        img.pending_write_access2 = 0;
                    }
                }
                return;
            }
            let Some(new_layout) = d3d12_legacy_state_to_vk_layout(after, img.is_depth) else {
                return;
            };
            if new_layout
                == crate::vulkan::VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR
                && !caps.fragment_shading_rate
            {
                return;
            }
            let is_uav_barrier = (before & 0x0000_0008) != 0 && (after & 0x0000_0008) != 0;
            let need_qfot = img.is_exclusive
                && !img.is_uniform_layout(VK_IMAGE_LAYOUT_UNDEFINED)
                && img.owner_queue_family.is_some_and(|pq| pq != cur_qf);
            let (dst_stage, dst_access) =
                d3d12_legacy_state_stage_access2(after, queue_kind, false, img.is_depth, caps);
            if is_uav_barrier && img.is_uniform_layout(new_layout) && !need_qfot {
                let (mut src_stage, mut src_access) =
                    d3d12_legacy_state_stage_access2(before, queue_kind, false, img.is_depth, caps);
                if img.pending_write_stage2 != 0 {
                    src_stage |= VkPipelineStageFlags2(img.pending_write_stage2);
                    src_access |= VkAccessFlags2(img.pending_write_access2);
                }
                // Force SHADER_WRITE_BIT in src_access so coalesce() never drops a UAV-to-UAV barrier.
                src_access |= VkAccessFlags2::SHADER_WRITE_BIT;
                batch.image_barriers.push(VkImageMemoryBarrier2 {
                    s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    p_next: ptr::null(),
                    src_stage_mask: src_stage,
                    src_access_mask: src_access,
                    dst_stage_mask: dst_stage,
                    dst_access_mask: dst_access,
                    old_layout: VkImageLayout(img.current_layout),
                    new_layout: VkImageLayout(new_layout),
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    image: img.image,
                    subresource_range: Sync2SubresourceRange {
                        aspect_mask: image_barrier_aspect_mask(img.is_depth, img.vk_format),
                        base_mip_level: 0,
                        level_count: img.mip_levels,
                        base_array_layer: 0,
                        layer_count: img.array_layers.max(1),
                    },
                });
                img.owner_queue_family = Some(cur_qf);
                img.pending_write_stage2 = 0;
                img.pending_write_access2 = 0;
                return;
            }
            if img.is_uniform_layout(new_layout)
                && !d3d12_legacy_state_has_write(before)
                && !d3d12_legacy_state_has_write(after)
                && img.pending_write_stage2 == 0
                && !(img.is_exclusive && img.owner_queue_family.is_some_and(|pq| pq != cur_qf))
            {
                return;
            }
            self.queue_image_transition_into_batch(
                batch,
                pending_qfots,
                resource_id,
                new_layout,
                Some(dst_stage),
                Some(dst_access),
                queue_kind,
            );
        } else if let Some(buf) = self.buffers.get_mut(&resource_id) {
            let is_uav = (before & 0x0000_0008) != 0 && (after & 0x0000_0008) != 0;
            let after_has_write = d3d12_legacy_state_has_write(after);
            let war_pending = after_has_write && buf.pending_read_stage2 != 0;
            let (dst_stage, dst_access) =
                d3d12_legacy_state_stage_access2(after, queue_kind, true, false, caps);
            let read_visibility_needed = !after_has_write
                && buf.pending_write_stage2 != 0
                && ((dst_stage.0 & !buf.visible_read_stage2) != 0
                    || (dst_access.0 & !buf.visible_read_access2) != 0);
            if before == after
                && !is_uav
                && !read_visibility_needed
                && !war_pending
                && (!after_has_write || buf.pending_write_stage2 == 0)
            {
                return;
            }
            if !d3d12_legacy_state_has_write(before) && !after_has_write && !read_visibility_needed
            {
                return;
            }
            let (mut src_stage, mut src_access) =
                d3d12_legacy_state_stage_access2(before, queue_kind, true, false, caps);
            if buf.pending_write_stage2 != 0 {
                src_stage |= VkPipelineStageFlags2(buf.pending_write_stage2);
                src_access |= VkAccessFlags2(buf.pending_write_access2);
            }
            if war_pending {
                src_stage |= VkPipelineStageFlags2(buf.pending_read_stage2);
            }
            if is_uav {
                src_access |= VkAccessFlags2::SHADER_WRITE_BIT;
            }
            batch.buffer_barriers.push(VkBufferMemoryBarrier2 {
                s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: src_stage,
                src_access_mask: src_access,
                dst_stage_mask: dst_stage,
                dst_access_mask: dst_access,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: buf.buffer,
                offset: 0,
                size: crate::enhanced_barriers::VK_WHOLE_SIZE,
            });
            if after_has_write {
                buf.pending_write_stage2 = 0;
                buf.pending_write_access2 = 0;
                buf.pending_read_stage2 = 0;
                buf.visible_read_stage2 = 0;
                buf.visible_read_access2 = 0;
            } else {
                buf.visible_read_stage2 |= dst_stage.0;
                buf.visible_read_access2 |= dst_access.0;
            }
        }
    }

    pub(super) fn flush_translated_barrier_batch(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch: &mut crate::enhanced_barriers::TranslatedBarrierBatch,
        vk_to_id: &std::collections::BTreeMap<u64, u64>,
        pending_qfots: &mut Vec<PendingImageQfot>,
        vk_barriers: &mut usize,
    ) {
        let cur_qf = self.resolve_queue_family(queue_kind);
        let (_, caps) = self.enhanced_barrier_queue_and_caps(queue_kind);
        let expanded = expand_and_update_enhanced_image_barriers(
            &mut self.images,
            &batch.image_barriers,
            vk_to_id,
            cur_qf,
            queue_kind,
            caps,
            pending_qfots,
        );
        batch.image_barriers = expanded;
        batch.coalesce();
        if batch.is_empty() {
            return;
        }
        let emitted = batch.total_barriers();
        self.barrier_telemetry.pipeline_barrier_calls += 1;
        self.barrier_telemetry.barriers_emitted += emitted as u64;
        if let Some(prof) = self.profiler.as_mut() {
            prof.counters.vk_barrier_cmds += 1;
            prof.counters.vk_barriers_emitted += emitted as u64;
        }
        if let Some(cmd_pb2) = self.vk_dev.device_fns().cmd_pipeline_barrier2 {
            let dep_info = batch.as_vk_dependency_info();
            unsafe { cmd_pb2(vk_cmd, &dep_info) };
        } else {
            self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
            return;
        }
        *vk_barriers += emitted;
    }

    pub(super) fn prepare_enhanced_barriers(
        &mut self,
        translator: &mut crate::enhanced_barriers::EnhancedBarrierTranslator,
        queue_kind: D3d12ExecQueueKind,
        barriers: &[D3d12ExecEnhancedBarrier],
        pending_qfots: &mut Vec<PendingImageQfot>,
    ) -> (
        crate::enhanced_barriers::TranslatedBarrierBatch,
        std::collections::BTreeMap<u64, u64>,
    ) {
        use crate::enhanced_barriers::{
            BufferBarrierResourceInfo, D3d12BarrierAccess, D3d12BarrierLayout,
            D3d12BarrierSubresourceRange, D3d12BarrierSync, D3d12GlobalBarrier,
            D3d12TextureBarrierFlags, EnhancedBarrierDesc, TextureBarrierResourceInfo,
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
                    let Some(buf) = self.buffers.get_mut(&bb.resource_id) else {
                        continue;
                    };
                    buf.pending_write_stage2 = 0;
                    buf.pending_write_access2 = 0;
                    buf.pending_read_stage2 = 0;
                    buf.visible_read_stage2 = 0;
                    buf.visible_read_access2 = 0;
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
                    let tracked_layout = if tb.subresources[0] == u32::MAX {
                        img.uniform_layout_in_range(
                            0,
                            img.mip_levels.max(1),
                            0,
                            img.array_layers.max(1),
                        )
                        .map(VkImageLayout)
                    } else {
                        img.uniform_layout_in_range(
                            tb.subresources[0],
                            tb.subresources[1],
                            tb.subresources[2],
                            tb.subresources[3],
                        )
                        .map(VkImageLayout)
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
                            tracked_layout,
                        },
                        subresources,
                        flags: D3d12TextureBarrierFlags(tb.flags),
                    });
                }
            }
        }
        let mut batch = translator.translate_descs(&descs);
        let cur_qf = self.resolve_queue_family(queue_kind);
        let (_, caps) = self.enhanced_barrier_queue_and_caps(queue_kind);
        batch.image_barriers = expand_and_update_enhanced_image_barriers(
            &mut self.images,
            &batch.image_barriers,
            &vk_to_id,
            cur_qf,
            queue_kind,
            caps,
            pending_qfots,
        );
        batch.coalesce();
        (batch, vk_to_id)
    }

    #[allow(dead_code)]
    pub(super) fn emit_translated_barrier_batch(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch: &crate::enhanced_barriers::TranslatedBarrierBatch,
        vk_to_id: &std::collections::BTreeMap<u64, u64>,
        vk_barriers: &mut usize,
    ) {
        if batch.is_empty() {
            return;
        }
        let emitted = batch.total_barriers();
        self.barrier_telemetry.pipeline_barrier_calls += 1;
        self.barrier_telemetry.barriers_emitted += emitted as u64;
        if let Some(prof) = self.profiler.as_mut() {
            prof.counters.vk_barrier_cmds += 1;
            prof.counters.vk_barriers_emitted += emitted as u64;
        }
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
                    let full_aspect = image_barrier_aspect_mask(img.is_depth, img.vk_format);
                    if (ib.subresource_range.aspect_mask & full_aspect) == full_aspect {
                        img.set_subresource_range_layout(
                            ib.subresource_range.base_mip_level,
                            ib.subresource_range.level_count,
                            ib.subresource_range.base_array_layer,
                            ib.subresource_range.layer_count,
                            ib.new_layout.0,
                        );
                    }
                }
            }
        }
        *vk_barriers += emitted;
    }
}

#[cfg(test)]
mod tests {
    use super::super::ffi::{
        VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
    };
    use super::*;
    use crate::enhanced_barriers::{Sync2DeviceCaps, VkAccessFlags2, VkPipelineStageFlags2};
    use crate::vulkan::{
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
    };

    #[test]
    fn legacy_state_stage_access2_narrows_without_all_commands() {
        let caps = Sync2DeviceCaps {
            ray_tracing: true,
            transform_feedback: false,
            fragment_shading_rate: true,
            conditional_rendering: true,
            video_decode: false,
            video_encode: false,
        };
        let states = [
            0x0000_0001u32, // VERTEX_AND_CONSTANT_BUFFER
            0x0000_0002,    // INDEX_BUFFER
            0x0000_0004,    // RENDER_TARGET
            0x0000_0008,    // UNORDERED_ACCESS
            0x0000_0010,    // DEPTH_WRITE
            0x0000_0020,    // DEPTH_READ
            0x0000_0040,    // NON_PIXEL_SHADER_RESOURCE
            0x0000_0080,    // PIXEL_SHADER_RESOURCE
            0x0000_0200,    // INDIRECT_ARGUMENT
            0x0000_0400,    // COPY_DEST
            0x0000_0800,    // COPY_SOURCE
        ];
        for state in states {
            let (stage, access) = d3d12_legacy_state_stage_access2(
                state,
                D3d12ExecQueueKind::Direct,
                false,
                false,
                caps,
            );
            assert!(
                !stage.contains(VkPipelineStageFlags2::ALL_COMMANDS_BIT),
                "state {state:#x} must not emit ALL_COMMANDS"
            );
            assert!(
                !stage.contains(VkPipelineStageFlags2::ALL_GRAPHICS_BIT),
                "state {state:#x} must not emit ALL_GRAPHICS"
            );
            assert!(
                !access.contains(VkAccessFlags2::MEMORY_READ_BIT)
                    && !access.contains(VkAccessFlags2::MEMORY_WRITE_BIT),
                "state {state:#x} must not emit global MEMORY_READ|WRITE"
            );
        }

        let (rt_stage, rt_access) =
            d3d12_legacy_state_stage_access2(0x4, D3d12ExecQueueKind::Direct, false, false, caps);
        assert_eq!(rt_stage, VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT);
        assert_eq!(
            rt_access,
            VkAccessFlags2::COLOR_ATTACHMENT_READ_BIT | VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT
        );

        let (copy_stage, copy_access) =
            d3d12_legacy_state_stage_access2(0x400, D3d12ExecQueueKind::Direct, true, false, caps);
        assert_eq!(copy_stage, VkPipelineStageFlags2::TRANSFER_BIT);
        assert_eq!(copy_access, VkAccessFlags2::TRANSFER_WRITE_BIT);

        let (cmp_uav_stage, cmp_uav_access) =
            d3d12_legacy_state_stage_access2(0x8, D3d12ExecQueueKind::Compute, false, false, caps);
        assert_eq!(cmp_uav_stage, VkPipelineStageFlags2::COMPUTE_SHADER_BIT);
        assert_eq!(
            cmp_uav_access,
            VkAccessFlags2::SHADER_READ_BIT | VkAccessFlags2::SHADER_WRITE_BIT
        );
    }

    #[test]
    fn legacy_state_to_vk_layout_keeps_common_optimal_and_maps_all_states() {
        // COMMON / PRESENT must preserve existing optimal layout (returns None instead of GENERAL).
        assert_eq!(d3d12_legacy_state_to_vk_layout(0, false), None);
        assert_eq!(d3d12_legacy_state_to_vk_layout(0, true), None);

        assert_eq!(
            d3d12_legacy_state_to_vk_layout(0x8, false),
            Some(super::super::ffi::VK_IMAGE_LAYOUT_GENERAL)
        );
        assert_eq!(
            d3d12_legacy_state_to_vk_layout(0x4, false),
            Some(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
        );
        assert_eq!(
            d3d12_legacy_state_to_vk_layout(0x10, true),
            Some(VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
        );
        assert_eq!(
            d3d12_legacy_state_to_vk_layout(0x80, true),
            Some(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        );
        assert_eq!(
            d3d12_legacy_state_to_vk_layout(0x80, false),
            Some(super::super::ffi::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
        );
        assert_eq!(
            d3d12_legacy_state_to_vk_layout(0x400, false),
            Some(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
        );
        assert_eq!(
            d3d12_legacy_state_to_vk_layout(0x800, false),
            Some(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
        );
    }

    #[test]
    fn sync2_vk1_fallback_masks_preserve_transfer_vertex_and_shader_bits() {
        let st_xfer = sync2_stage_to_vk1(VkPipelineStageFlags2::COPY_BIT);
        assert_ne!(st_xfer & VK_PIPELINE_STAGE_TRANSFER_BIT, 0);
        const VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT_VAL: u32 = 0x0000_8000;
        assert_eq!(
            st_xfer & (VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT_VAL),
            0
        );

        let st_vi = sync2_stage_to_vk1(
            VkPipelineStageFlags2::INDEX_INPUT_BIT
                | VkPipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT_BIT,
        );
        assert_ne!(st_vi & VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0);

        let ac_ro = sync2_access_to_vk1(
            VkAccessFlags2::SHADER_SAMPLED_READ_BIT | VkAccessFlags2::SHADER_STORAGE_READ_BIT,
        );
        assert_ne!(ac_ro & VK_ACCESS_SHADER_READ_BIT, 0);
        let ac_rw = sync2_access_to_vk1(VkAccessFlags2::SHADER_STORAGE_WRITE_BIT);
        assert_ne!(ac_rw & super::super::ffi::VK_ACCESS_SHADER_WRITE_BIT, 0);
    }

    #[test]
    fn fixup_enhanced_image_barrier_preserves_prior_layout_and_pending_writes() {
        use super::super::ffi::{
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        use super::fixup_enhanced_image_barrier;
        use crate::enhanced_barriers::{
            Sync2DeviceCaps, VkImageMemoryBarrier2, VkImageSubresourceRange,
        };
        use crate::vulkan::VK_IMAGE_LAYOUT_UNDEFINED;

        let caps = Sync2DeviceCaps {
            ray_tracing: true,
            transform_feedback: false,
            fragment_shading_rate: true,
            conditional_rendering: true,
            video_decode: false,
            video_encode: false,
        };
        let mut ib = VkImageMemoryBarrier2 {
            s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VkPipelineStageFlags2::NONE,
            src_access_mask: VkAccessFlags2::NONE,
            dst_stage_mask: VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
            dst_access_mask: VkAccessFlags2::SHADER_STORAGE_READ_BIT,
            old_layout: VkImageLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
            new_layout: VkImageLayout(VK_IMAGE_LAYOUT_GENERAL),
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image: 0,
            subresource_range: VkImageSubresourceRange {
                aspect_mask: 1,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        fixup_enhanced_image_barrier(
            &mut ib,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VkPipelineStageFlags2::COPY_BIT.0,
            VkAccessFlags2::TRANSFER_WRITE_BIT.0,
            D3d12ExecQueueKind::Direct,
            caps,
        );
        assert_eq!(ib.old_layout.0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        assert!(ib.src_stage_mask.contains(VkPipelineStageFlags2::COPY_BIT));
        assert!(ib
            .src_access_mask
            .contains(VkAccessFlags2::TRANSFER_WRITE_BIT));

        // Transitioning from tracked UNDEFINED resets src_access_mask even if caller provided one.
        ib.old_layout = VkImageLayout(VK_IMAGE_LAYOUT_GENERAL);
        ib.src_access_mask = VkAccessFlags2::SHADER_STORAGE_WRITE_BIT;
        fixup_enhanced_image_barrier(
            &mut ib,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VkPipelineStageFlags2::COMPUTE_SHADER_BIT.0,
            VkAccessFlags2::SHADER_STORAGE_WRITE_BIT.0,
            D3d12ExecQueueKind::Direct,
            caps,
        );
        assert_eq!(ib.old_layout.0, VK_IMAGE_LAYOUT_UNDEFINED);
        assert_eq!(ib.src_access_mask, VkAccessFlags2::NONE);
    }

    #[test]
    fn depth_psr_state_does_not_stall_depth_test_stages() {
        let caps = Sync2DeviceCaps {
            ray_tracing: true,
            transform_feedback: false,
            fragment_shading_rate: false,
            conditional_rendering: true,
            video_decode: false,
            video_encode: false,
        };
        let (psr_stage, psr_access) = d3d12_legacy_state_stage_access2(
            0x0000_0080, // PIXEL_SHADER_RESOURCE
            D3d12ExecQueueKind::Direct,
            false,
            true,
            caps,
        );
        assert_eq!(psr_stage, VkPipelineStageFlags2::FRAGMENT_SHADER_BIT);
        assert_eq!(psr_access, VkAccessFlags2::SHADER_READ_BIT);

        let (dr_stage, dr_access) = d3d12_legacy_state_stage_access2(
            0x0000_0020, // DEPTH_READ
            D3d12ExecQueueKind::Direct,
            false,
            true,
            caps,
        );
        assert!(dr_stage.contains(VkPipelineStageFlags2::EARLY_FRAGMENT_TESTS_BIT));
        assert!(dr_stage.contains(VkPipelineStageFlags2::LATE_FRAGMENT_TESTS_BIT));
        assert_eq!(dr_access, VkAccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ_BIT);
    }

    #[test]
    fn direct_global_rw_stage_mask_excludes_all_commands_and_all_graphics() {
        const VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT_VAL: u32 = 0x0000_8000;
        let mask = direct_global_rw_stage_mask();
        assert_eq!(
            mask & (VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT_VAL),
            0
        );
        assert_ne!(mask & VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0);
        assert_ne!(mask & VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0);
        assert_ne!(mask & VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0);
        assert_ne!(mask & VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0);
        assert_ne!(mask & VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, 0);
        assert_ne!(mask & VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, 0);
        assert_ne!(mask & VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0);
        assert_ne!(mask & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0);
        assert_ne!(mask & VK_PIPELINE_STAGE_TRANSFER_BIT, 0);
    }

    #[test]
    fn split_enhanced_barrier_rt_to_copy_source_emits_exact_sync2_fields() {
        use crate::enhanced_barriers::{
            BarrierQueueKind, D3d12BarrierSubresourceRange, EnhancedBarrierDesc,
            EnhancedBarrierTranslator, TextureBarrierResourceInfo,
            D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_NO_ACCESS,
            D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_SPLIT,
            D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };

        let caps = Sync2DeviceCaps::core_1_3();
        let mut translator = EnhancedBarrierTranslator::new(BarrierQueueKind::Direct, caps);
        let tex = TextureBarrierResourceInfo {
            vk_image: 0x6202,
            mip_levels: 1,
            array_layers: 1,
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            is_swapchain: false,
            tracked_layout: Some(VkImageLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)),
        };
        let subres = D3d12BarrierSubresourceRange::range(0, 1, 0, 1, 0, 1);

        let begin = translator.translate_descs(&[EnhancedBarrierDesc::Texture {
            sync_before: D3D12_BARRIER_SYNC_RENDER_TARGET,
            sync_after: D3D12_BARRIER_SYNC_SPLIT,
            access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET,
            access_after: D3D12_BARRIER_ACCESS_NO_ACCESS,
            layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            layout_after: D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            resource: tex,
            subresources: subres,
            flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        }]);
        assert!(begin.is_empty());

        let mut end = translator.translate_descs(&[EnhancedBarrierDesc::Texture {
            sync_before: D3D12_BARRIER_SYNC_SPLIT,
            sync_after: D3D12_BARRIER_SYNC_COPY,
            access_before: D3D12_BARRIER_ACCESS_NO_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE,
            layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            layout_after: D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            resource: tex,
            subresources: subres,
            flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        }]);
        assert_eq!(end.image_barriers.len(), 1);
        fixup_enhanced_image_barrier(
            &mut end.image_barriers[0],
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT.0,
            VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT.0,
            D3d12ExecQueueKind::Direct,
            caps,
        );
        end.coalesce();
        assert_eq!(end.image_barriers.len(), 1);
        let ib = end.image_barriers[0];
        assert_eq!(ib.old_layout.0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!(ib.new_layout.0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        assert_eq!(
            ib.src_stage_mask,
            VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT
        );
        assert!(ib
            .src_access_mask
            .contains(VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT));
        assert_eq!(ib.dst_stage_mask, VkPipelineStageFlags2::COPY_BIT);
        assert_eq!(ib.dst_access_mask, VkAccessFlags2::TRANSFER_READ_BIT);

        // Even if a guest passes an overly narrow src_stage on a barrier after an RT draw,
        // pending_write_stage2/access2 guarantees CB/DCC flush before TRANSFER_READ.
        let mut narrow_ib = VkImageMemoryBarrier2 {
            s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VkPipelineStageFlags2::INDEX_INPUT_BIT,
            src_access_mask: VkAccessFlags2::NONE,
            dst_stage_mask: VkPipelineStageFlags2::COPY_BIT,
            dst_access_mask: VkAccessFlags2::TRANSFER_READ_BIT,
            old_layout: VkImageLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
            new_layout: VkImageLayout(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image: 0x6202,
            subresource_range: Sync2SubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        fixup_enhanced_image_barrier(
            &mut narrow_ib,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT.0,
            VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT.0,
            D3d12ExecQueueKind::Direct,
            caps,
        );
        assert!(narrow_ib
            .src_stage_mask
            .contains(VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT));
        assert!(narrow_ib
            .src_access_mask
            .contains(VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT));
    }

    #[allow(clippy::too_many_arguments)]
    fn make_img_barrier(
        image: VkImage,
        old_layout: u32,
        new_layout: u32,
        base_mip: u32,
        mip_count: u32,
        src_stage: VkPipelineStageFlags2,
        src_access: VkAccessFlags2,
        dst_stage: VkPipelineStageFlags2,
        dst_access: VkAccessFlags2,
    ) -> VkImageMemoryBarrier2 {
        VkImageMemoryBarrier2 {
            s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: src_stage,
            src_access_mask: src_access,
            dst_stage_mask: dst_stage,
            dst_access_mask: dst_access,
            old_layout: VkImageLayout(old_layout),
            new_layout: VkImageLayout(new_layout),
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image,
            subresource_range: Sync2SubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: base_mip,
                level_count: mip_count,
                base_array_layer: 0,
                layer_count: 1,
            },
        }
    }

    #[test]
    fn entry329_barrier_run_end_batches_mixed_and_stops_at_work() {
        let eb = || D3d12ExecCommand::EnhancedBarriers(Vec::new());
        let rb = |id: u64| D3d12ExecCommand::ResourceBarrier {
            resource_id: id,
            before: 0x8,
            after: 0x8,
        };
        let copy = D3d12ExecCommand::CopyBufferRegion {
            dst_id: 1,
            dst_offset: 0,
            src_id: 2,
            src_offset: 0,
            num_bytes: 64,
        };
        let clear = D3d12ExecCommand::ClearRtv {
            resource_id: 10,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            color: [0.0; 4],
            rects: Vec::new(),
        };
        let dispatch = D3d12ExecCommand::Dispatch {
            pso_id: 1,
            bindings: Vec::new(),
            x: 1,
            y: 1,
            z: 1,
        };
        let draw = D3d12ExecCommand::DrawInstanced {
            pso_id: 1,
            bindings: Vec::new(),
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        };

        let cmds = vec![
            eb(),
            rb(1),
            eb(),
            rb(2),
            eb(),
            copy,
            rb(3),
            eb(),
            dispatch,
            eb(),
            rb(4),
            draw,
            rb(5),
            clear,
            eb(),
        ];

        // Segment 0: 5 consecutive mixed barrier commands -> 1 run [0..5)
        assert_eq!(barrier_run_end(&cmds, 0), 5);
        // Must stop strictly at Copy (index 5)
        assert_eq!(barrier_run_end(&cmds, 5), 5);
        // Segment 1: 2 consecutive barriers -> 1 run [6..8)
        assert_eq!(barrier_run_end(&cmds, 6), 8);
        // Must stop strictly at Dispatch (index 8)
        assert_eq!(barrier_run_end(&cmds, 8), 8);
        // Segment 2: 2 consecutive barriers -> 1 run [9..11)
        assert_eq!(barrier_run_end(&cmds, 9), 11);
        // Must stop strictly at Draw (index 11)
        assert_eq!(barrier_run_end(&cmds, 11), 11);
        // Segment 3: 1 barrier -> [12..13), stops at Clear (13)
        assert_eq!(barrier_run_end(&cmds, 12), 13);
        assert_eq!(barrier_run_end(&cmds, 13), 13);
        // Segment 4: trailing barrier -> [14..15)
        assert_eq!(barrier_run_end(&cmds, 14), 15);
    }

    #[test]
    fn entry329_image_barrier_coalescing_folds_chains_and_splits_conflicts() {
        let mut batch = TranslatedBarrierBatch::default();

        // 1. Disjoint images batch cleanly into one vkCmdPipelineBarrier2.
        let b1 = make_img_barrier(
            0x101,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            0,
            1,
            VkPipelineStageFlags2::COPY_BIT,
            VkAccessFlags2::TRANSFER_WRITE_BIT,
            VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
            VkAccessFlags2::SHADER_READ_BIT,
        );
        let b2 = make_img_barrier(
            0x202,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            0,
            1,
            VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT,
            VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT,
            VkPipelineStageFlags2::COPY_BIT,
            VkAccessFlags2::TRANSFER_READ_BIT,
        );
        assert_eq!(
            append_image_barrier_coalescing(&mut batch, b1),
            ImageAppendOutcome::Appended
        );
        assert_eq!(
            append_image_barrier_coalescing(&mut batch, b2),
            ImageAppendOutcome::Appended
        );
        assert_eq!(batch.image_barriers.len(), 2);

        // 2. Sequential chain on same image/range (TRANSFER_DST -> SRV -> COLOR_ATTACHMENT)
        // folds cleanly into TRANSFER_DST -> COLOR_ATTACHMENT with unioned src/dst masks.
        let b3 = make_img_barrier(
            0x101,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            0,
            1,
            VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
            VkAccessFlags2::SHADER_READ_BIT,
            VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT,
            VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT,
        );
        assert_eq!(
            append_image_barrier_coalescing(&mut batch, b3),
            ImageAppendOutcome::ChainFolded
        );
        assert_eq!(batch.image_barriers.len(), 2);
        let folded = batch.image_barriers[0];
        assert_eq!(folded.old_layout.0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        assert_eq!(
            folded.new_layout.0,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        );
        assert!(folded
            .src_access_mask
            .contains(VkAccessFlags2::TRANSFER_WRITE_BIT));
        assert!(folded
            .dst_access_mask
            .contains(VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT));

        // 3. Disjoint mip subresource on the same image appends cleanly in the same call.
        let b_mip1 = make_img_barrier(
            0x101,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            1,
            1,
            VkPipelineStageFlags2::COPY_BIT,
            VkAccessFlags2::TRANSFER_WRITE_BIT,
            VkPipelineStageFlags2::FRAGMENT_SHADER_BIT,
            VkAccessFlags2::SHADER_READ_BIT,
        );
        assert_eq!(
            append_image_barrier_coalescing(&mut batch, b_mip1),
            ImageAppendOutcome::Appended
        );
        assert_eq!(batch.image_barriers.len(), 3);

        // 4. Overlapping different-extent mip range forces ConflictMustFlush to preserve Vulkan validity.
        let b_overlap = make_img_barrier(
            0x101,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            0,
            2,
            VkPipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT_BIT,
            VkAccessFlags2::COLOR_ATTACHMENT_WRITE_BIT,
            VkPipelineStageFlags2::FRAGMENT_SHADER_BIT,
            VkAccessFlags2::SHADER_READ_BIT,
        );
        assert_eq!(
            append_image_barrier_coalescing(&mut batch, b_overlap),
            ImageAppendOutcome::ConflictMustFlush
        );

        // 5. Same-range QFOT conflict also forces ConflictMustFlush.
        let mut b_qfot = b2;
        b_qfot.old_layout = VkImageLayout(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        b_qfot.new_layout = VkImageLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        b_qfot.src_queue_family_index = 0;
        b_qfot.dst_queue_family_index = 1;
        assert_eq!(
            append_image_barrier_coalescing(&mut batch, b_qfot),
            ImageAppendOutcome::ConflictMustFlush
        );
    }

    #[test]
    fn entry329_uav_chain_fold_never_drops_write_hazard() {
        let mut batch = TranslatedBarrierBatch::default();
        // UAV barrier in GENERAL (SHADER_WRITE -> SHADER_READ|WRITE), then GENERAL -> GENERAL again.
        let uav1 = make_img_barrier(
            0x303,
            super::super::ffi::VK_IMAGE_LAYOUT_GENERAL,
            super::super::ffi::VK_IMAGE_LAYOUT_GENERAL,
            0,
            1,
            VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
            VkAccessFlags2::SHADER_WRITE_BIT,
            VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
            VkAccessFlags2::SHADER_READ_BIT | VkAccessFlags2::SHADER_WRITE_BIT,
        );
        let uav2 = make_img_barrier(
            0x303,
            super::super::ffi::VK_IMAGE_LAYOUT_GENERAL,
            super::super::ffi::VK_IMAGE_LAYOUT_GENERAL,
            0,
            1,
            VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
            VkAccessFlags2::SHADER_READ_BIT,
            VkPipelineStageFlags2::FRAGMENT_SHADER_BIT,
            VkAccessFlags2::SHADER_READ_BIT,
        );
        assert_eq!(
            append_image_barrier_coalescing(&mut batch, uav1),
            ImageAppendOutcome::Appended
        );
        assert_eq!(
            append_image_barrier_coalescing(&mut batch, uav2),
            ImageAppendOutcome::Merged
        );
        batch.coalesce();
        assert_eq!(batch.image_barriers.len(), 1);
        assert!(batch.image_barriers[0]
            .src_access_mask
            .contains(VkAccessFlags2::SHADER_WRITE_BIT));
        assert!(batch.image_barriers[0]
            .dst_stage_mask
            .contains(VkPipelineStageFlags2::FRAGMENT_SHADER_BIT));
    }

    fn make_test_image(
        image: VkImage,
        mip_levels: u32,
        array_layers: u32,
        layout: u32,
    ) -> GpuImageRes {
        GpuImageRes {
            image,
            memory: 0,
            memory_offset: 0,
            memory_size: 0,
            owns_memory: false,
            image_type: crate::vulkan::VK_IMAGE_TYPE_2D,
            vk_format: 37,
            dxgi_format: 28,
            width: 16,
            height: 16,
            depth: 1,
            array_layers,
            mip_levels,
            sample_count: 1,
            is_depth: false,
            is_rtv: true,
            has_storage_usage: true,
            has_fsr_attachment_usage: false,
            is_sparse: false,
            is_mutable: false,
            is_exclusive: false,
            owner_queue_family: Some(0),
            pending_write_stage2: 0,
            pending_write_access2: 0,
            current_layout: layout,
            subresource_layouts: Vec::new(),
            views: super::super::FxHashMap::default(),
        }
    }

    #[test]
    fn entry412_subresource_layout_split_coalesce_and_runs() {
        use super::super::ffi::{
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let mut img = make_test_image(0x4120, 4, 2, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        // Uniform fast path: no per-subresource allocation.
        assert!(!img.is_split());
        assert!(img.is_uniform_layout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));
        assert_eq!(
            img.collect_layout_runs(0, u32::MAX, 0, u32::MAX),
            vec![(0, 4, 0, 2, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)]
        );

        // No-op partial transition does not split.
        img.set_subresource_range_layout(1, 1, 0, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        assert!(!img.is_split());

        // Diverging mip 0 slice 0 -> GENERAL splits into 8 entries while leaving other mips/slices intact.
        img.set_subresource_range_layout(0, 1, 0, 1, VK_IMAGE_LAYOUT_GENERAL);
        assert!(img.is_split());
        assert_eq!(img.subresource_layouts.len(), 8);
        assert_eq!(img.subresource_layout(0, 0), VK_IMAGE_LAYOUT_GENERAL);
        assert_eq!(
            img.subresource_layout(1, 0),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        assert_eq!(
            img.subresource_layout(0, 1),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        assert_eq!(
            srv_image_layout_for_subrange(&img, 0, 1, 0, 1),
            VK_IMAGE_LAYOUT_GENERAL
        );
        assert_eq!(
            srv_image_layout_for_subrange(&img, 1, 1, 0, 1),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        // Whole range is mixed; single-mip range is uniform.
        assert_eq!(img.uniform_layout_in_range(0, 4, 0, 2), None);
        assert_eq!(
            img.uniform_layout_in_range(0, 1, 0, 1),
            Some(VK_IMAGE_LAYOUT_GENERAL)
        );
        assert_eq!(
            img.uniform_layout_in_range(0, 4, 1, 1),
            Some(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
        );

        // Transition mip 0 slice 0 -> SRV while mip 1 slice 0 -> GENERAL, slice 1 -> COLOR_ATTACHMENT.
        img.set_subresource_range_layout(0, 1, 0, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        img.set_subresource_range_layout(1, 1, 0, 1, VK_IMAGE_LAYOUT_GENERAL);
        img.set_subresource_range_layout(0, 4, 1, 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        let runs = img.collect_layout_runs(0, 4, 0, 2);
        assert_eq!(
            runs,
            vec![
                (0, 1, 0, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                (1, 1, 0, 1, VK_IMAGE_LAYOUT_GENERAL),
                (2, 2, 0, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                (0, 4, 1, 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL),
            ]
        );

        // Converging all remaining subresources to SRV coalesces back to the uniform fast path.
        img.set_subresource_range_layout(1, 3, 0, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        assert!(img.is_split());
        img.set_subresource_range_layout(0, 4, 1, 1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        assert!(!img.is_split());
        assert!(img.is_uniform_layout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
        assert_eq!(
            img.collect_layout_runs(0, 4, 0, 2),
            vec![(0, 4, 0, 2, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)]
        );
    }

    #[test]
    fn entry412_expand_enhanced_barriers_splits_tracks_and_preserves_pending_writes() {
        use super::super::ffi::{
            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let caps = Sync2DeviceCaps::core_1_3();
        let mut images = super::super::FxHashMap::default();
        let mut img = make_test_image(0x4121, 4, 2, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        img.pending_write_stage2 = VkPipelineStageFlags2::COPY_BIT.0;
        img.pending_write_access2 = VkAccessFlags2::TRANSFER_WRITE_BIT.0;
        images.insert(1u64, img);
        let mut vk_to_id = std::collections::BTreeMap::new();
        vk_to_id.insert(0x4121u64, 1u64);
        let mut qfots = Vec::new();

        let make_sub_barrier = |bm, mc, bl, lc, old_l, new_l| VkImageMemoryBarrier2 {
            s_type: crate::enhanced_barriers::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
            src_access_mask: VkAccessFlags2::SHADER_WRITE_BIT,
            dst_stage_mask: VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
            dst_access_mask: VkAccessFlags2::SHADER_READ_BIT,
            old_layout: VkImageLayout(old_l),
            new_layout: VkImageLayout(new_l),
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image: 0x4121,
            subresource_range: Sync2SubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: bm,
                level_count: mc,
                base_array_layer: bl,
                layer_count: lc,
            },
        };

        // 1. Two partial barriers on slice 0 (mip 0 -> UAV -> SRV chain) and slice 1 (mip 0 -> UAV).
        let incoming = vec![
            make_sub_barrier(
                0,
                1,
                0,
                1,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL,
            ),
            make_sub_barrier(
                0,
                1,
                0,
                1,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, // intentionally stale caller old_layout
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            ),
            make_sub_barrier(
                0,
                1,
                1,
                1,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL,
            ),
        ];
        let expanded = expand_and_update_enhanced_image_barriers(
            &mut images,
            &incoming,
            &vk_to_id,
            0,
            D3d12ExecQueueKind::Direct,
            caps,
            &mut qfots,
        );
        assert_eq!(expanded.len(), 3);
        // Second barrier must see updated GENERAL from the first barrier, not stale TRANSFER_DST.
        assert_eq!(expanded[1].old_layout.0, VK_IMAGE_LAYOUT_GENERAL);
        assert_eq!(
            expanded[1].new_layout.0,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        // Partial barriers must propagate pending COPY_BIT/TRANSFER_WRITE without clearing it early.
        assert!(expanded[0]
            .src_access_mask
            .contains(VkAccessFlags2::TRANSFER_WRITE_BIT));
        assert!(expanded[2]
            .src_access_mask
            .contains(VkAccessFlags2::TRANSFER_WRITE_BIT));
        let tracked = images.get(&1).unwrap();
        assert!(tracked.is_split());
        assert_ne!(tracked.pending_write_stage2, 0);
        assert_eq!(
            tracked.subresource_layout(0, 0),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(tracked.subresource_layout(0, 1), VK_IMAGE_LAYOUT_GENERAL);
        assert_eq!(
            tracked.subresource_layout(1, 0),
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );

        // 2. Subsequent whole-image barrier splits into accurate per-run old_layouts and coalesces back.
        let whole = vec![make_sub_barrier(
            0,
            u32::MAX,
            0,
            u32::MAX,
            VK_IMAGE_LAYOUT_GENERAL, // intentionally inaccurate whole-image caller hint
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        )];
        let whole_exp = expand_and_update_enhanced_image_barriers(
            &mut images,
            &whole,
            &vk_to_id,
            0,
            D3d12ExecQueueKind::Direct,
            caps,
            &mut qfots,
        );
        assert_eq!(whole_exp.len(), 4);
        assert_eq!(
            whole_exp[0].old_layout.0,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(whole_exp[0].subresource_range.base_mip_level, 0);
        assert_eq!(whole_exp[0].subresource_range.base_array_layer, 0);
        assert_eq!(
            whole_exp[1].old_layout.0,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        assert_eq!(whole_exp[1].subresource_range.base_mip_level, 1);
        assert_eq!(whole_exp[1].subresource_range.level_count, 3);
        assert_eq!(whole_exp[2].old_layout.0, VK_IMAGE_LAYOUT_GENERAL);
        assert_eq!(whole_exp[2].subresource_range.base_mip_level, 0);
        assert_eq!(whole_exp[2].subresource_range.base_array_layer, 1);
        assert_eq!(
            whole_exp[3].old_layout.0,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        assert_eq!(whole_exp[3].subresource_range.base_mip_level, 1);
        assert_eq!(whole_exp[3].subresource_range.base_array_layer, 1);

        let tracked_after = images.get(&1).unwrap();
        assert!(!tracked_after.is_split());
        assert!(tracked_after.is_uniform_layout(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL));
        assert_eq!(tracked_after.pending_write_stage2, 0);
        assert_eq!(tracked_after.pending_write_access2, 0);
    }
}
