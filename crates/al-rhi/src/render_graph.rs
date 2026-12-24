//! Declarative Multi-Pass Render Graph, Synchronization2 Barrier Planner &
//! Live 3-Pass Shadow-Mapped Indirect-Draw Execution (`M5` Stage 6).
//!
//! Plans typed transient GPU resources (`Buffer`, `DepthImage`, `ColorImage`),
//! validates pass dependencies via topological sort (rejecting cycles),
//! coalesces redundant transitions, emits exact Vulkan 1.3/1.4 Synchronization2
//! (`VkDependencyInfo` + `VkBufferMemoryBarrier2` / `VkImageMemoryBarrier2`)
//! barriers, and executes a live 3-pass Compute -> Shadow Map -> Lit 3D Indirect
//! pipeline on Vulkan hardware.

use crate::allocator::GpuResourceAllocator;
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::vulkan::{
    device_proc, VkBuffer, VkBufferImageCopy, VkClearColorValue, VkClearValue, VkCommandBuffer,
    VkDevice, VkDeviceSize, VkFlags, VkGraphicsPipelineCreateInfo, VkImage,
    VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo,
    VkPipeline, VkPipelineColorBlendAttachmentState, VkPipelineColorBlendStateCreateInfo,
    VkPipelineDepthStencilStateCreateInfo, VkPipelineDynamicStateCreateInfo,
    VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VkPipelineMultisampleStateCreateInfo, VkPipelineRasterizationStateCreateInfo,
    VkPipelineRenderingCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPipelineVertexInputStateCreateInfo, VkPipelineViewportStateCreateInfo, VkRect2D,
    VkRenderingAttachmentInfo, VkRenderingInfo, VkResult, VkShaderModule, VkShaderModuleCreateInfo,
    VkStencilOpState, VkVertexInputAttributeDescription, VkVertexInputBindingDescription,
    VkViewport, VulkanDevice, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL, VK_COMPARE_OP_LESS,
    VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT, VK_FALSE,
    VK_FORMAT_D32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_IMAGE_VIEW_TYPE_2D, VK_INDEX_TYPE_UINT16, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_PIPELINE_BIND_POINT_GRAPHICS,
    VK_POLYGON_MODE_FILL, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_QUEUE_FAMILY_IGNORED,
    VK_SAMPLE_COUNT_1_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT,
    VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL, VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL, VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL, VK_SUCCESS, VK_TRUE,
    VK_VERTEX_INPUT_RATE_VERTEX, VK_WHOLE_SIZE,
};
use crate::vulkan_3d::{Vertex3d, M4_3D_HEIGHT, M4_3D_READBACK_CHUNK_ROWS, M4_3D_WIDTH};
use crate::vulkan_streaming::VulkanStreamingEngine;
use al_core::{
    AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use al_shader::CompiledRdna2Shader;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

/// Shadow map width/height in pixels for Pass 1 (`512x512 VK_FORMAT_D32_SFLOAT`).
pub const M5_SHADOW_MAP_SIZE: u32 = 512;

pub(crate) type VkDescriptorSetLayout = u64;
pub(crate) type VkDescriptorPool = u64;
pub(crate) type VkDescriptorSet = u64;
pub(crate) type VkSampler = u64;

pub(crate) const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub(crate) const VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO: u32 = 31;
pub(crate) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub(crate) const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub(crate) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub(crate) const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;

// Vulkan 1.3/1.4 Synchronization2 structure types
pub(crate) const VK_STRUCTURE_TYPE_DEPENDENCY_INFO: u32 = 1_000_314_003;
pub(crate) const VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2: u32 = 1_000_314_001;
pub(crate) const VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2: u32 = 1_000_314_002;

pub(crate) const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
pub(crate) const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
pub(crate) const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: u32 = 6;
pub(crate) const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;

pub(crate) const VK_FILTER_NEAREST: u32 = 0;
pub(crate) const VK_SAMPLER_MIPMAP_MODE_NEAREST: u32 = 0;
pub(crate) const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: u32 = 2;

const VK_IMAGE_LAYOUT_GENERAL: u32 = 1;
pub(crate) const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
pub(crate) const VK_IMAGE_USAGE_SAMPLED_BIT: VkFlags = 0x0000_0004;
pub(crate) const VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT: VkFlags = 0x0000_0100;

pub(crate) const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub(crate) const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;

// VkPipelineStageFlags2 bits
pub const VK_PIPELINE_STAGE_2_NONE: u64 = 0;
pub const VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT: u64 = 0x0000_0001;
pub const VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT: u64 = 0x0000_0002;
pub const VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT: u64 = 0x0000_0080;
pub const VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT: u64 = 0x0000_0100;
pub const VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT: u64 = 0x0000_0200;
pub const VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT: u64 = 0x0000_0400;
pub const VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT: u64 = 0x0000_0800;
pub const VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT: u64 = 0x0000_1000;
pub const VK_PIPELINE_STAGE_2_COPY_BIT: u64 = 0x0000_0001_0000_0000;

// VkAccessFlags2 bits
pub const VK_ACCESS_2_NONE: u64 = 0;
pub const VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT: u64 = 0x0000_0001;
pub const VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT: u64 = 0x0000_0080;
pub const VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT: u64 = 0x0000_0100;
pub const VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT: u64 = 0x0000_0200;
pub const VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT: u64 = 0x0000_0400;
pub const VK_ACCESS_2_TRANSFER_READ_BIT: u64 = 0x0000_0800;
pub const VK_ACCESS_2_TRANSFER_WRITE_BIT: u64 = 0x0000_1000;
pub const VK_ACCESS_2_SHADER_SAMPLED_READ_BIT: u64 = 0x0000_0001_0000_0000;
pub const VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT: u64 = 0x0000_0004_0000_0000;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: u32,
    pub descriptor_count: u32,
    pub stage_flags: VkFlags,
    pub p_immutable_samplers: *const u64,
}

#[repr(C)]
pub(crate) struct VkDescriptorSetLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub binding_count: u32,
    pub p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkDescriptorPoolSize {
    pub ty: u32,
    pub descriptor_count: u32,
}

#[repr(C)]
pub(crate) struct VkDescriptorPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub max_sets: u32,
    pub pool_size_count: u32,
    pub p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub(crate) struct VkDescriptorSetAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub descriptor_pool: VkDescriptorPool,
    pub descriptor_set_count: u32,
    pub p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
pub(crate) struct VkDescriptorImageInfo {
    pub sampler: VkSampler,
    pub image_view: VkImageView,
    pub image_layout: u32,
}

#[repr(C)]
pub(crate) struct VkDescriptorBufferInfo {
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub range: VkDeviceSize,
}

#[repr(C)]
pub(crate) struct VkWriteDescriptorSet {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub dst_set: VkDescriptorSet,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
    pub descriptor_type: u32,
    pub p_image_info: *const VkDescriptorImageInfo,
    pub p_buffer_info: *const VkDescriptorBufferInfo,
    pub p_texel_buffer_view: *const u64,
}

#[repr(C)]
pub(crate) struct VkSamplerCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub mag_filter: u32,
    pub min_filter: u32,
    pub mipmap_mode: u32,
    pub address_mode_u: u32,
    pub address_mode_v: u32,
    pub address_mode_w: u32,
    pub mip_lod_bias: f32,
    pub anisotropy_enable: u32,
    pub max_anisotropy: f32,
    pub compare_enable: u32,
    pub compare_op: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border_color: u32,
    pub unnormalized_coordinates: u32,
}

#[repr(C)]
pub(crate) struct VkComputePipelineCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: VkPipelineLayout,
    pub base_pipeline_handle: VkPipeline,
    pub base_pipeline_index: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct VkBufferMemoryBarrier2 {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_stage_mask: u64,
    pub src_access_mask: u64,
    pub dst_stage_mask: u64,
    pub dst_access_mask: u64,
    pub src_queue_family_index: u32,
    pub dst_queue_family_index: u32,
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkImageMemoryBarrier2 {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_stage_mask: u64,
    pub src_access_mask: u64,
    pub dst_stage_mask: u64,
    pub dst_access_mask: u64,
    pub old_layout: u32,
    pub new_layout: u32,
    pub src_queue_family_index: u32,
    pub dst_queue_family_index: u32,
    pub image: VkImage,
    pub subresource_range: VkImageSubresourceRange,
}

#[repr(C)]
pub(crate) struct VkDependencyInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub dependency_flags: VkFlags,
    pub memory_barrier_count: u32,
    pub p_memory_barriers: *const c_void,
    pub buffer_memory_barrier_count: u32,
    pub p_buffer_memory_barriers: *const VkBufferMemoryBarrier2,
    pub image_memory_barrier_count: u32,
    pub p_image_memory_barriers: *const VkImageMemoryBarrier2,
}

/// GPU indirect draw argument matching `VkDrawIndexedIndirectCommand` (20 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrawIndexedIndirectArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

const _: () = assert!(size_of::<DrawIndexedIndirectArgs>() == 20);

type FnCreateSampler = unsafe extern "system" fn(
    VkDevice,
    *const VkSamplerCreateInfo,
    *const c_void,
    *mut VkSampler,
) -> VkResult;
type FnDestroySampler = unsafe extern "system" fn(VkDevice, VkSampler, *const c_void);
type FnCreateDescriptorSetLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
type FnDestroyDescriptorSetLayout =
    unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
type FnCreateDescriptorPool = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
type FnDestroyDescriptorPool = unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void);
type FnResetDescriptorPool =
    unsafe extern "system" fn(VkDevice, VkDescriptorPool, VkFlags) -> VkResult;
type FnAllocateDescriptorSets = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> VkResult;
type FnUpdateDescriptorSets =
    unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type FnCmdBindDescriptorSets = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
type FnCreateComputePipelines = unsafe extern "system" fn(
    VkDevice,
    u64,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
type FnCmdDispatch = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);
type FnCmdDrawIndirect =
    unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32);
type FnCmdDrawIndexedIndirect =
    unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32);
pub(crate) type FnCmdPipelineBarrier2 =
    unsafe extern "system" fn(VkCommandBuffer, *const VkDependencyInfo);

pub(crate) struct GraphVkFns {
    pub create_sampler: FnCreateSampler,
    pub destroy_sampler: FnDestroySampler,
    pub create_descriptor_set_layout: FnCreateDescriptorSetLayout,
    pub destroy_descriptor_set_layout: FnDestroyDescriptorSetLayout,
    pub create_descriptor_pool: FnCreateDescriptorPool,
    pub destroy_descriptor_pool: FnDestroyDescriptorPool,
    pub reset_descriptor_pool: FnResetDescriptorPool,
    pub allocate_descriptor_sets: FnAllocateDescriptorSets,
    pub update_descriptor_sets: FnUpdateDescriptorSets,
    pub cmd_bind_descriptor_sets: FnCmdBindDescriptorSets,
    pub create_compute_pipelines: FnCreateComputePipelines,
    pub cmd_dispatch: FnCmdDispatch,
    pub cmd_draw_indirect: FnCmdDrawIndirect,
    pub cmd_draw_indexed_indirect: FnCmdDrawIndexedIndirect,
    pub cmd_pipeline_barrier2: FnCmdPipelineBarrier2,
}

impl GraphVkFns {
    pub(crate) unsafe fn load(vk_dev: &VulkanDevice) -> Result<Self, AlError> {
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;
        let dev = vk_dev.vk_device();
        Ok(Self {
            create_sampler: device_proc(gdpa, dev, b"vkCreateSampler\0")?,
            destroy_sampler: device_proc(gdpa, dev, b"vkDestroySampler\0")?,
            create_descriptor_set_layout: device_proc(gdpa, dev, b"vkCreateDescriptorSetLayout\0")?,
            destroy_descriptor_set_layout: device_proc(
                gdpa,
                dev,
                b"vkDestroyDescriptorSetLayout\0",
            )?,
            create_descriptor_pool: device_proc(gdpa, dev, b"vkCreateDescriptorPool\0")?,
            destroy_descriptor_pool: device_proc(gdpa, dev, b"vkDestroyDescriptorPool\0")?,
            reset_descriptor_pool: device_proc(gdpa, dev, b"vkResetDescriptorPool\0")?,
            allocate_descriptor_sets: device_proc(gdpa, dev, b"vkAllocateDescriptorSets\0")?,
            update_descriptor_sets: device_proc(gdpa, dev, b"vkUpdateDescriptorSets\0")?,
            cmd_bind_descriptor_sets: device_proc(gdpa, dev, b"vkCmdBindDescriptorSets\0")?,
            create_compute_pipelines: device_proc(gdpa, dev, b"vkCreateComputePipelines\0")?,
            cmd_dispatch: device_proc(gdpa, dev, b"vkCmdDispatch\0")?,
            cmd_draw_indirect: device_proc(gdpa, dev, b"vkCmdDrawIndirect\0")?,
            cmd_draw_indexed_indirect: device_proc(gdpa, dev, b"vkCmdDrawIndexedIndirect\0")?,
            cmd_pipeline_barrier2: device_proc(gdpa, dev, b"vkCmdPipelineBarrier2\0")?,
        })
    }
}

/// Typed transient resource handle registered inside a [`RenderGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphResourceId(pub u32);

/// Typed render pass node handle registered inside a [`RenderGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GraphPassId(pub u32);

/// Typed transient GPU resource kind managed by [`RenderGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphResourceKind {
    Buffer { size_bytes: u64 },
    DepthImage { width: u32, height: u32 },
    ColorImage { width: u32, height: u32 },
}

impl GraphResourceKind {
    #[must_use]
    pub const fn is_buffer(self) -> bool {
        matches!(self, Self::Buffer { .. })
    }

    #[must_use]
    pub const fn is_depth_image(self) -> bool {
        matches!(self, Self::DepthImage { .. })
    }
}

/// Execution domain of a [`RenderGraph`] pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassKind {
    Compute,
    Graphics,
    Transfer,
}

/// Fine-grained access state of a transient GPU resource across [`RenderGraph`] passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GraphAccessState {
    Undefined,
    ComputeWrite,
    IndirectRead,
    DepthAttachmentWrite,
    FragmentShaderRead,
    ColorAttachmentWrite,
    TransferSrc,
}

impl GraphAccessState {
    #[must_use]
    pub const fn is_write(self) -> bool {
        matches!(
            self,
            Self::ComputeWrite | Self::DepthAttachmentWrite | Self::ColorAttachmentWrite
        )
    }

    #[must_use]
    pub const fn is_compatible_with(self, kind: GraphResourceKind) -> bool {
        matches!(
            (self, kind),
            (Self::Undefined, _)
                | (
                    Self::ComputeWrite | Self::IndirectRead,
                    GraphResourceKind::Buffer { .. },
                )
                | (
                    Self::DepthAttachmentWrite,
                    GraphResourceKind::DepthImage { .. }
                )
                | (
                    Self::ColorAttachmentWrite,
                    GraphResourceKind::ColorImage { .. }
                )
                | (
                    Self::FragmentShaderRead | Self::TransferSrc,
                    GraphResourceKind::DepthImage { .. }
                        | GraphResourceKind::ColorImage { .. }
                        | GraphResourceKind::Buffer { .. },
                )
        )
    }

    /// Converts this access state to Vulkan 1.3/1.4 Synchronization2
    /// `(VkImageLayout, VkPipelineStageFlags2, VkAccessFlags2)`.
    #[must_use]
    pub const fn to_vk_sync2(self) -> (u32, u64, u64) {
        match self {
            Self::Undefined => (
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                VK_ACCESS_2_NONE,
            ),
            Self::ComputeWrite => (
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            ),
            Self::IndirectRead => (
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            ),
            Self::DepthAttachmentWrite => (
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                    | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            ),
            Self::FragmentShaderRead => (
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            ),
            Self::ColorAttachmentWrite => (
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            ),
            Self::TransferSrc => (
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            ),
        }
    }
}

/// Resource access declaration inside a render graph pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassResourceAccess {
    pub resource: GraphResourceId,
    pub access: GraphAccessState,
}

/// Declared transient resource inside a [`RenderGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphResourceDesc {
    pub id: GraphResourceId,
    pub name: String,
    pub kind: GraphResourceKind,
    pub initial_state: GraphAccessState,
}

/// Declared pass inside a [`RenderGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderPassNode {
    pub id: GraphPassId,
    pub name: String,
    pub kind: PassKind,
    pub reads: Vec<PassResourceAccess>,
    pub writes: Vec<PassResourceAccess>,
    pub explicit_deps: Vec<GraphPassId>,
}

/// Concrete pipeline barrier emitted between passes in a [`CompiledRenderGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphBarrierOp {
    pub resource: GraphResourceId,
    pub kind: GraphResourceKind,
    pub before: GraphAccessState,
    pub after: GraphAccessState,
    pub old_layout: u32,
    pub new_layout: u32,
    pub src_stage_mask_2: u64,
    pub src_access_mask_2: u64,
    pub dst_stage_mask_2: u64,
    pub dst_access_mask_2: u64,
}

/// Topologically scheduled pass paired with its pre-pass dependency barriers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledPass {
    pub pass_id: GraphPassId,
    pub name: String,
    pub kind: PassKind,
    pub pre_barriers: Vec<GraphBarrierOp>,
}

/// Validated, topologically sorted, barrier-coalesced render graph schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledRenderGraph {
    pub passes: Vec<ScheduledPass>,
    pub post_barriers: Vec<GraphBarrierOp>,
    pub execution_order: Vec<GraphPassId>,
    pub dependency_edges: Vec<(GraphPassId, GraphPassId)>,
    pub raw_barrier_count: usize,
    pub emitted_barrier_count: usize,
    pub coalesced_barrier_count: usize,
}

/// Declarative multi-pass GPU render graph planner.
#[derive(Debug, Clone, Default)]
pub struct RenderGraph {
    resources: Vec<GraphResourceDesc>,
    passes: Vec<RenderPassNode>,
    exports: Vec<(GraphResourceId, GraphAccessState)>,
}

impl RenderGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_buffer(&mut self, name: impl Into<String>, size_bytes: u64) -> GraphResourceId {
        let id = GraphResourceId(self.resources.len() as u32);
        self.resources.push(GraphResourceDesc {
            id,
            name: name.into(),
            kind: GraphResourceKind::Buffer { size_bytes },
            initial_state: GraphAccessState::Undefined,
        });
        id
    }

    pub fn add_depth_image(
        &mut self,
        name: impl Into<String>,
        width: u32,
        height: u32,
    ) -> GraphResourceId {
        let id = GraphResourceId(self.resources.len() as u32);
        self.resources.push(GraphResourceDesc {
            id,
            name: name.into(),
            kind: GraphResourceKind::DepthImage { width, height },
            initial_state: GraphAccessState::Undefined,
        });
        id
    }

    pub fn add_color_image(
        &mut self,
        name: impl Into<String>,
        width: u32,
        height: u32,
    ) -> GraphResourceId {
        let id = GraphResourceId(self.resources.len() as u32);
        self.resources.push(GraphResourceDesc {
            id,
            name: name.into(),
            kind: GraphResourceKind::ColorImage { width, height },
            initial_state: GraphAccessState::Undefined,
        });
        id
    }

    pub fn add_pass(
        &mut self,
        name: impl Into<String>,
        kind: PassKind,
        reads: Vec<PassResourceAccess>,
        writes: Vec<PassResourceAccess>,
        explicit_deps: Vec<GraphPassId>,
    ) -> GraphPassId {
        let id = GraphPassId(self.passes.len() as u32);
        self.passes.push(RenderPassNode {
            id,
            name: name.into(),
            kind,
            reads,
            writes,
            explicit_deps,
        });
        id
    }

    /// Declares a post-graph resource state required after all passes finish (e.g. `TransferSrc`).
    pub fn mark_export(&mut self, resource: GraphResourceId, final_state: GraphAccessState) {
        self.exports.push((resource, final_state));
    }

    #[must_use]
    pub fn resources(&self) -> &[GraphResourceDesc] {
        &self.resources
    }

    #[must_use]
    pub fn passes(&self) -> &[RenderPassNode] {
        &self.passes
    }

    /// Validates resource declarations and compatibility, infers RAW/WAW/WAR dependencies,
    /// performs deterministic topological sort (rejecting cycles), and emits coalesced
    /// Synchronization2 barriers.
    pub fn compile(&self) -> Result<CompiledRenderGraph, AlError> {
        let pass_count = self.passes.len();
        let mut raw_barrier_count = 0usize;
        let mut coalesced_barrier_count = 0usize;

        // 1. Validate resource references, access compatibility, and coalesce per-pass duplicates.
        let mut pass_accesses: Vec<Vec<(GraphResourceId, GraphAccessState, bool)>> =
            Vec::with_capacity(pass_count);
        for pass in &self.passes {
            for dep in &pass.explicit_deps {
                if usize::try_from(dep.0).map_or(true, |i| i >= pass_count) {
                    return Err(AlError::invalid_input(
                        "rhi::render_graph",
                        format!(
                            "pass `{}` references unknown dependency pass {}",
                            pass.name, dep.0
                        ),
                    ));
                }
                if *dep == pass.id {
                    return Err(AlError::invalid_input(
                        "rhi::render_graph",
                        format!("pass `{}` has a self-dependency cycle", pass.name),
                    ));
                }
            }

            let mut merged: BTreeMap<GraphResourceId, (GraphAccessState, bool)> = BTreeMap::new();
            let mut order: Vec<GraphResourceId> = Vec::new();
            for item in pass
                .reads
                .iter()
                .map(|r| (r, false))
                .chain(pass.writes.iter().map(|w| (w, true)))
            {
                let (acc, is_write) = item;
                let res_desc = self.resources.get(acc.resource.0 as usize).ok_or_else(|| {
                    AlError::invalid_input(
                        "rhi::render_graph",
                        format!(
                            "pass `{}` references unknown resource {}",
                            pass.name, acc.resource.0
                        ),
                    )
                })?;
                if !acc.access.is_compatible_with(res_desc.kind) {
                    return Err(AlError::invalid_input(
                        "rhi::render_graph",
                        format!(
                            "pass `{}` incompatible access {:?} on resource `{}` ({:?})",
                            pass.name, acc.access, res_desc.name, res_desc.kind
                        ),
                    ));
                }
                if is_write && !acc.access.is_write() {
                    return Err(AlError::invalid_input(
                        "rhi::render_graph",
                        format!(
                            "pass `{}` listed non-write state {:?} in writes for `{}`",
                            pass.name, acc.access, res_desc.name
                        ),
                    ));
                }
                if !is_write && acc.access.is_write() {
                    return Err(AlError::invalid_input(
                        "rhi::render_graph",
                        format!(
                            "pass `{}` listed write state {:?} in reads for `{}`",
                            pass.name, acc.access, res_desc.name
                        ),
                    ));
                }
                raw_barrier_count += 1;
                if let Some(prev) = merged.get_mut(&acc.resource) {
                    // Coalesce duplicate resource access within the same pass; writes dominate reads.
                    if is_write || !prev.1 {
                        *prev = (acc.access, prev.1 || is_write);
                    }
                    coalesced_barrier_count += 1;
                } else {
                    order.push(acc.resource);
                    merged.insert(acc.resource, (acc.access, is_write));
                }
            }

            let mut list = Vec::with_capacity(order.len());
            for rid in order {
                if let Some((st, is_w)) = merged.remove(&rid) {
                    list.push((rid, st, is_w));
                }
            }
            pass_accesses.push(list);
        }

        // Validate exports too.
        for &(rid, state) in &self.exports {
            let res_desc = self.resources.get(rid.0 as usize).ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::render_graph",
                    format!("export references unknown resource {}", rid.0),
                )
            })?;
            if !state.is_compatible_with(res_desc.kind) {
                return Err(AlError::invalid_input(
                    "rhi::render_graph",
                    format!(
                        "export incompatible state {:?} for resource `{}`",
                        state, res_desc.name
                    ),
                ));
            }
            raw_barrier_count += 1;
        }

        // 2. Build dependency edges (explicit + automatic RAW/WAW/WAR dataflow hazards).
        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); pass_count];
        let mut add_edge = |u: usize, v: usize| {
            if u != v {
                adj[u].insert(v);
            }
        };

        for (p_idx, pass) in self.passes.iter().enumerate() {
            for dep in &pass.explicit_deps {
                add_edge(dep.0 as usize, p_idx);
            }
        }

        for r_idx in 0..self.resources.len() {
            let rid = GraphResourceId(r_idx as u32);
            let writers: Vec<usize> = (0..pass_count)
                .filter(|&p| {
                    pass_accesses[p]
                        .iter()
                        .any(|&(r, _, is_w)| r == rid && is_w)
                })
                .collect();
            let readers: Vec<usize> = (0..pass_count)
                .filter(|&p| {
                    pass_accesses[p]
                        .iter()
                        .any(|&(r, _, is_w)| r == rid && !is_w)
                })
                .collect();

            if writers.len() == 1 {
                let w = writers[0];
                for &rd in &readers {
                    // Only infer W -> rd unless the caller explicitly ordered rd -> W.
                    let explicit_rd_before_w = self.passes[w]
                        .explicit_deps
                        .iter()
                        .any(|d| d.0 as usize == rd);
                    if !explicit_rd_before_w {
                        add_edge(w, rd);
                    }
                }
            } else if writers.len() > 1 {
                // Multiple writers: chain writers in declaration order and attach readers
                // to the nearest prior writer (or first writer if declared earlier).
                for pair in writers.windows(2) {
                    add_edge(pair[0], pair[1]);
                }
                for &rd in &readers {
                    if let Some(&prev_w) = writers.iter().rfind(|&&w| w < rd) {
                        add_edge(prev_w, rd);
                        if let Some(&next_w) = writers.iter().find(|&&w| w > rd) {
                            add_edge(rd, next_w);
                        }
                    } else {
                        add_edge(writers[0], rd);
                    }
                }
            }
        }

        // 3. Kahn's topological sort with deterministic BTreeSet tie-breaking.
        let mut indegree = vec![0usize; pass_count];
        for neighbors in &adj {
            for &v in neighbors {
                indegree[v] += 1;
            }
        }
        let mut ready: BTreeSet<usize> = (0..pass_count).filter(|&i| indegree[i] == 0).collect();
        let mut topo_indices = Vec::with_capacity(pass_count);
        while let Some(u) = ready.pop_first() {
            topo_indices.push(u);
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    ready.insert(v);
                }
            }
        }
        if topo_indices.len() != pass_count {
            let cyclic: Vec<&str> = self
                .passes
                .iter()
                .enumerate()
                .filter(|(i, _)| indegree[*i] > 0)
                .map(|(_, p)| p.name.as_str())
                .collect();
            return Err(AlError::invalid_input(
                "rhi::render_graph",
                format!(
                    "cycle detected in render graph across passes: {}",
                    cyclic.join(", ")
                ),
            ));
        }

        let mut dependency_edges = Vec::new();
        for (u, neighbors) in adj.iter().enumerate() {
            for &v in neighbors {
                dependency_edges.push((GraphPassId(u as u32), GraphPassId(v as u32)));
            }
        }

        // 4. Walk topological schedule and emit coalesced Synchronization2 barriers.
        let mut res_states: Vec<GraphAccessState> =
            self.resources.iter().map(|r| r.initial_state).collect();
        let mut scheduled_passes = Vec::with_capacity(pass_count);
        let mut emitted_barrier_count = 0usize;

        for &p_idx in &topo_indices {
            let pass = &self.passes[p_idx];
            let mut pre_barriers = Vec::new();
            for &(rid, target_state, is_write) in &pass_accesses[p_idx] {
                let cur_state = res_states[rid.0 as usize];
                if cur_state == target_state && !is_write {
                    coalesced_barrier_count += 1;
                    continue;
                }
                let (old_layout, src_stage_mask_2, src_access_mask_2) = cur_state.to_vk_sync2();
                let (new_layout, dst_stage_mask_2, dst_access_mask_2) = target_state.to_vk_sync2();
                pre_barriers.push(GraphBarrierOp {
                    resource: rid,
                    kind: self.resources[rid.0 as usize].kind,
                    before: cur_state,
                    after: target_state,
                    old_layout,
                    new_layout,
                    src_stage_mask_2,
                    src_access_mask_2,
                    dst_stage_mask_2,
                    dst_access_mask_2,
                });
                emitted_barrier_count += 1;
                res_states[rid.0 as usize] = target_state;
            }
            scheduled_passes.push(ScheduledPass {
                pass_id: pass.id,
                name: pass.name.clone(),
                kind: pass.kind,
                pre_barriers,
            });
        }

        let mut post_barriers = Vec::new();
        for &(rid, final_state) in &self.exports {
            let cur_state = res_states[rid.0 as usize];
            if cur_state == final_state && !final_state.is_write() {
                coalesced_barrier_count += 1;
                continue;
            }
            let (old_layout, src_stage_mask_2, src_access_mask_2) = cur_state.to_vk_sync2();
            let (new_layout, dst_stage_mask_2, dst_access_mask_2) = final_state.to_vk_sync2();
            post_barriers.push(GraphBarrierOp {
                resource: rid,
                kind: self.resources[rid.0 as usize].kind,
                before: cur_state,
                after: final_state,
                old_layout,
                new_layout,
                src_stage_mask_2,
                src_access_mask_2,
                dst_stage_mask_2,
                dst_access_mask_2,
            });
            emitted_barrier_count += 1;
            res_states[rid.0 as usize] = final_state;
        }

        let execution_order = topo_indices
            .iter()
            .map(|&i| GraphPassId(i as u32))
            .collect();

        Ok(CompiledRenderGraph {
            passes: scheduled_passes,
            post_barriers,
            execution_order,
            dependency_edges,
            raw_barrier_count,
            emitted_barrier_count,
            coalesced_barrier_count,
        })
    }
}

/// Live hardware verification metrics produced by [`execute_m5_render_graph`].
#[derive(Debug, Clone, PartialEq)]
pub struct M5RenderGraphRunResult {
    pub width: u32,
    pub height: u32,
    pub shadow_map_size: u32,
    pub pass_count: usize,
    pub pass_order: Vec<String>,
    pub raw_barriers: usize,
    pub emitted_barriers: usize,
    pub coalesced_barriers: usize,
    pub indirect_draw_count: u32,
    pub indirect_args_verified: [DrawIndexedIndirectArgs; 2],
    pub framebuffer_rgba8: Vec<u8>,
    pub ssim: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub depth_occlusion_inversions: usize,
    pub covered_pixels: usize,
    pub shadowed_pixel_count: usize,
    pub lit_ground_pixel_count: usize,
    pub shadowed_mean_luma: f64,
    pub lit_ground_mean_luma: f64,
    pub shadow_contrast_ratio: f64,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub ref_fnv1a_64_hex: String,
    pub ref_sha256_hex: String,
    pub readback_chunks: u32,
    pub readback_chunk_bytes: u64,
    pub gpu_exec_time_us: u64,
    pub total_wall_time_us: u64,
}

#[derive(Clone, Copy)]
struct Mat4([f32; 16]);

impl Mat4 {
    fn mul_vec4(self, v: [f32; 4]) -> [f32; 4] {
        let m = &self.0;
        [
            m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
            m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
            m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
            m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
        ]
    }
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn build_camera_view_proj(aspect: f32) -> Mat4 {
    let eye = [0.0f32, 1.50, -0.35];
    let target = [0.0f32, -0.20, 2.75];
    let up = [0.0f32, 1.0, 0.0];
    let f = normalize3(sub3(target, eye)); // forward (+Z in view)
    let r = normalize3(cross3(up, f)); // right (+X in view)
    let u = cross3(f, r); // camera up (+Y in view)

    let fov_y = 52.0f32.to_radians();
    let fy = 1.0 / (fov_y * 0.5).tan();
    let fx = fy / aspect;
    let near = 0.5f32;
    let far = 20.0f32;
    let z_scale = far / (far - near);
    let z_bias = -(far * near) / (far - near);

    // Map world p -> view (vx, vy, vz), then Vulkan clip:
    // x_clip = vx * fx, y_clip = -vy * fy, z_clip = vz * z_scale + z_bias, w_clip = vz
    let tx = -dot3(r, eye);
    let ty = -dot3(u, eye);
    let tz = -dot3(f, eye);

    Mat4([
        r[0] * fx,
        -u[0] * fy,
        f[0] * z_scale,
        f[0],
        r[1] * fx,
        -u[1] * fy,
        f[1] * z_scale,
        f[1],
        r[2] * fx,
        -u[2] * fy,
        f[2] * z_scale,
        f[2],
        tx * fx,
        -ty * fy,
        tz * z_scale + z_bias,
        tz,
    ])
}

/// Maps world coordinates into directional orthographic light clip space:
/// `x_ndc in [-1, 1]`, `y_ndc in [-1, 1]` (Vulkan Y-down), `z_ndc in [0, 1]`.
fn project_light_ortho(world_pos: [f32; 3]) -> [f32; 4] {
    let light_pos = [-1.45f32, 2.70, 1.25];
    let light_target = [0.05f32, -0.45, 2.70];
    let up = [0.0f32, 1.0, 0.0];
    let f = normalize3(sub3(light_target, light_pos));
    let r = normalize3(cross3(up, f));
    let u = cross3(f, r);

    let rel = sub3(world_pos, light_pos);
    let lx = dot3(rel, r);
    let ly = dot3(rel, u);
    let lz = dot3(rel, f);

    let half_extent = 1.95f32;
    let z_near = 0.5f32;
    let z_far = 7.5f32;
    [
        lx / half_extent,
        -ly / half_extent,
        (lz - z_near) / (z_far - z_near),
        1.0,
    ]
}

/// Builds the 3D scene for `M5` Pass 1 (shadow occluder) and Pass 2 (tiled ground plane +
/// elevated floating 3D octahedron occluder):
/// Returns `(shadow_verts, shadow_indices, main_verts, main_indices, ground_index_count, occluder_index_count)`.
#[allow(clippy::type_complexity)]
pub fn build_m5_render_graph_scene_mesh(
    width: u32,
    height: u32,
) -> (Vec<Vertex3d>, Vec<u16>, Vec<Vertex3d>, Vec<u16>, u32, u32) {
    build_m6_animated_scene_mesh(width, height, 0.0, 0.0, 0.0)
}

/// Builds an interactively animated 3D shadow-mapped scene for `M6` boot presentation,
/// rotating and orbiting the floating 3D octahedron occluder around its resting pose
/// by `(yaw_rad, orbit_x, orbit_z)` so both geometry and cast ground shadow animate smoothly.
#[allow(clippy::type_complexity)]
pub fn build_m6_animated_scene_mesh(
    width: u32,
    height: u32,
    yaw_rad: f32,
    orbit_x: f32,
    orbit_z: f32,
) -> (Vec<Vertex3d>, Vec<u16>, Vec<Vertex3d>, Vec<u16>, u32, u32) {
    let aspect = (width.max(1) as f32) / (height.max(1) as f32);
    let cam_vp = build_camera_view_proj(aspect);

    let make_main_vert = |world_pos: [f32; 3], rgb: [f32; 3], shadow_bias: f32| -> Vertex3d {
        let cam_clip = cam_vp.mul_vec4([world_pos[0], world_pos[1], world_pos[2], 1.0]);
        let l_clip = project_light_ortho(world_pos);
        let su = l_clip[0] * 0.5 + 0.5;
        let sv = l_clip[1] * 0.5 + 0.5;
        let sz = l_clip[2] - shadow_bias;
        Vertex3d {
            clip_pos: cam_clip,
            uv: [su, sv],
            color: [rgb[0], rgb[1], rgb[2], sz],
        }
    };

    let make_shadow_vert = |world_pos: [f32; 3]| -> Vertex3d {
        Vertex3d {
            clip_pos: project_light_ortho(world_pos),
            uv: [0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
        }
    };

    let mut main_verts = Vec::new();
    let mut main_indices = Vec::new();

    // 1. Subdivided 6x6 warm sandstone ground plane at y = -0.60, x in [-1.65, 1.65], z in [1.30, 4.30]
    let grid = 6usize;
    let x_min = -1.65f32;
    let x_max = 1.65f32;
    let z_min = 1.30f32;
    let z_max = 4.30f32;
    let y_ground = -0.60f32;
    for gz in 0..grid {
        for gx in 0..grid {
            let x0 = x_min + (x_max - x_min) * (gx as f32 / grid as f32);
            let x1 = x_min + (x_max - x_min) * ((gx + 1) as f32 / grid as f32);
            let z0 = z_min + (z_max - z_min) * (gz as f32 / grid as f32);
            let z1 = z_min + (z_max - z_min) * ((gz + 1) as f32 / grid as f32);
            let checker = ((gx ^ gz) & 1) == 0;
            let rgb = if checker {
                [0.92, 0.89, 0.81]
            } else {
                [0.79, 0.76, 0.70]
            };
            let base = main_verts.len() as u16;
            // CCW when viewed from camera above (+Y)
            main_verts.push(make_main_vert([x0, y_ground, z1], rgb, 0.004));
            main_verts.push(make_main_vert([x0, y_ground, z0], rgb, 0.004));
            main_verts.push(make_main_vert([x1, y_ground, z0], rgb, 0.004));
            main_verts.push(make_main_vert([x1, y_ground, z1], rgb, 0.004));
            main_indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    let ground_index_count = main_indices.len() as u32;

    // 2. Floating 3D octahedron occluder hovering above the ground plane
    let c = [-0.28f32 + orbit_x, 0.36, 2.35 + orbit_z];
    let rx = 0.46f32;
    let ry = 0.44f32;
    let rz = 0.46f32;
    let (sin_y, cos_y) = yaw_rad.sin_cos();
    let rot_y = |dx: f32, dy: f32, dz: f32| -> [f32; 3] {
        [
            c[0] + dx * cos_y + dz * sin_y,
            c[1] + dy,
            c[2] - dx * sin_y + dz * cos_y,
        ]
    };
    let top = rot_y(0.0, ry, 0.0);
    let bot = rot_y(0.0, -ry, 0.0);
    let front = rot_y(0.0, 0.0, -rz);
    let right = rot_y(rx, 0.0, 0.0);
    let back = rot_y(0.0, 0.0, rz);
    let left = rot_y(-rx, 0.0, 0.0);

    // Outward CCW faces when viewed from outside
    let oct_faces: [([f32; 3], [f32; 3], [f32; 3], [f32; 3]); 8] = [
        (top, left, front, [0.40, 0.94, 0.80]),
        (top, front, right, [0.54, 0.98, 0.88]),
        (top, right, back, [0.32, 0.82, 0.76]),
        (top, back, left, [0.24, 0.70, 0.68]),
        (bot, front, left, [0.16, 0.50, 0.56]),
        (bot, right, front, [0.20, 0.60, 0.64]),
        (bot, back, right, [0.12, 0.38, 0.46]),
        (bot, left, back, [0.10, 0.32, 0.40]),
    ];

    let mut shadow_verts = Vec::new();
    let mut shadow_indices = Vec::new();
    for (p0, p1, p2, rgb) in oct_faces {
        let mb = main_verts.len() as u16;
        // Larger bias on the occluder itself avoids self-shadowing acne on top facets.
        main_verts.push(make_main_vert(p0, rgb, 0.015));
        main_verts.push(make_main_vert(p1, rgb, 0.015));
        main_verts.push(make_main_vert(p2, rgb, 0.015));
        main_indices.extend_from_slice(&[mb, mb + 1, mb + 2]);

        let sb = shadow_verts.len() as u16;
        shadow_verts.push(make_shadow_vert(p0));
        shadow_verts.push(make_shadow_vert(p1));
        shadow_verts.push(make_shadow_vert(p2));
        shadow_indices.extend_from_slice(&[sb, sb + 1, sb + 2]);
    }
    let occluder_index_count = (main_indices.len() as u32) - ground_index_count;

    (
        shadow_verts,
        shadow_indices,
        main_verts,
        main_indices,
        ground_index_count,
        occluder_index_count,
    )
}

#[inline]
fn float_to_unorm8(v: f32) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    ((f64::from(clamped) * 255.0) + 0.5).floor() as u8
}

/// Pure-Rust 2-pass shadow-mapped CPU reference renderer matching Pass 1 (`512x512` depth)
/// and Pass 2 (`1280x720` lit 3D + shadow sampling).
/// Returns `(rgba8, z_buffer, covered_pixels, in_shadow_ground_mask, lit_ground_mask)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn reference_m5_render_graph_scene_rgba8(
    width: u32,
    height: u32,
    shadow_size: u32,
    shadow_verts: &[Vertex3d],
    shadow_indices: &[u16],
    main_verts: &[Vertex3d],
    main_indices: &[u16],
    ground_index_count: u32,
) -> (Vec<u8>, Vec<f32>, usize, Vec<bool>, Vec<bool>) {
    // Pass 1 CPU: rasterize occluder depth into shadow_size x shadow_size D32_SFLOAT buffer.
    let shadow_pixels = (shadow_size as usize) * (shadow_size as usize);
    let mut shadow_zbuf = vec![1.0f32; shadow_pixels];
    let swf = shadow_size as f32;
    let shf = shadow_size as f32;

    for tri in shadow_indices.chunks_exact(3) {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            shadow_verts.get(usize::from(tri[0])),
            shadow_verts.get(usize::from(tri[1])),
            shadow_verts.get(usize::from(tri[2])),
        ) else {
            continue;
        };
        let inv_w0 = 1.0 / v0.clip_pos[3];
        let inv_w1 = 1.0 / v1.clip_pos[3];
        let inv_w2 = 1.0 / v2.clip_pos[3];
        let sx0 = (v0.clip_pos[0] * inv_w0 * 0.5 + 0.5) * swf;
        let sy0 = (v0.clip_pos[1] * inv_w0 * 0.5 + 0.5) * shf;
        let z0 = v0.clip_pos[2] * inv_w0;
        let sx1 = (v1.clip_pos[0] * inv_w1 * 0.5 + 0.5) * swf;
        let sy1 = (v1.clip_pos[1] * inv_w1 * 0.5 + 0.5) * shf;
        let z1 = v1.clip_pos[2] * inv_w1;
        let sx2 = (v2.clip_pos[0] * inv_w2 * 0.5 + 0.5) * swf;
        let sy2 = (v2.clip_pos[1] * inv_w2 * 0.5 + 0.5) * shf;
        let z2 = v2.clip_pos[2] * inv_w2;

        const SUB: i64 = 256;
        let qx0 = (f64::from(sx0) * (SUB as f64)).round() as i64;
        let qy0 = (f64::from(sy0) * (SUB as f64)).round() as i64;
        let qx1 = (f64::from(sx1) * (SUB as f64)).round() as i64;
        let qy1 = (f64::from(sy1) * (SUB as f64)).round() as i64;
        let qx2 = (f64::from(sx2) * (SUB as f64)).round() as i64;
        let qy2 = (f64::from(sy2) * (SUB as f64)).round() as i64;

        let area_i = (qx1 - qx0) * (qy2 - qy0) - (qy1 - qy0) * (qx2 - qx0);
        if area_i >= 0 {
            continue;
        }
        let area_f = area_i as f64;
        let is_tl =
            |ax: i64, ay: i64, bx: i64, by: i64| -> bool { (ay == by && bx < ax) || (by > ay) };
        let bias0: i64 = if is_tl(qx1, qy1, qx2, qy2) { 0 } else { -1 };
        let bias1: i64 = if is_tl(qx2, qy2, qx0, qy0) { 0 } else { -1 };
        let bias2: i64 = if is_tl(qx0, qy0, qx1, qy1) { 0 } else { -1 };

        let min_x = ((qx0.min(qx1).min(qx2) >> 8).max(0) as u32).min(shadow_size);
        let min_y = ((qy0.min(qy1).min(qy2) >> 8).max(0) as u32).min(shadow_size);
        let max_x = (((qx0.max(qx1).max(qx2) + SUB - 1) >> 8).max(0) as u32).min(shadow_size);
        let max_y = (((qy0.max(qy1).max(qy2) + SUB - 1) >> 8).max(0) as u32).min(shadow_size);

        for py in min_y..max_y {
            let cy = i64::from(py) * SUB + SUB / 2;
            for px in min_x..max_x {
                let cx = i64::from(px) * SUB + SUB / 2;
                let e0 = -((qx2 - qx1) * (cy - qy1) - (qy2 - qy1) * (cx - qx1));
                let e1 = -((qx0 - qx2) * (cy - qy2) - (qy0 - qy2) * (cx - qx2));
                let e2 = -((qx1 - qx0) * (cy - qy0) - (qy1 - qy0) * (cx - qx0));
                if e0 + bias0 >= 0 && e1 + bias1 >= 0 && e2 + bias2 >= 0 {
                    let b0 = (-(e0 as f64) / area_f) as f32;
                    let b1 = (-(e1 as f64) / area_f) as f32;
                    let b2 = (-(e2 as f64) / area_f) as f32;
                    let depth = b0 * z0 + b1 * z1 + b2 * z2;
                    let pidx = (py as usize) * (shadow_size as usize) + (px as usize);
                    if depth >= 0.0 && depth < shadow_zbuf[pidx] {
                        shadow_zbuf[pidx] = depth;
                    }
                }
            }
        }
    }

    // Pass 2 CPU: rasterize ground + occluder into 1280x720 color + depth, sampling shadow_zbuf.
    let pixel_count = (width as usize) * (height as usize);
    let clear = [
        float_to_unorm8(0.10),
        float_to_unorm8(0.14),
        float_to_unorm8(0.22),
        255u8,
    ];
    let mut fb = Vec::with_capacity(pixel_count * 4);
    for _ in 0..pixel_count {
        fb.extend_from_slice(&clear);
    }
    let mut zbuf = vec![1.0f32; pixel_count];
    let mut covered = vec![false; pixel_count];
    let mut is_ground = vec![false; pixel_count];
    let mut in_shadow = vec![false; pixel_count];

    let wf = width as f32;
    let hf = height as f32;
    let ground_tris = (ground_index_count as usize) / 3;

    for (tri_idx, tri) in main_indices.chunks_exact(3).enumerate() {
        let tri_is_ground = tri_idx < ground_tris;
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            main_verts.get(usize::from(tri[0])),
            main_verts.get(usize::from(tri[1])),
            main_verts.get(usize::from(tri[2])),
        ) else {
            continue;
        };

        let inv_w0 = 1.0 / v0.clip_pos[3];
        let inv_w1 = 1.0 / v1.clip_pos[3];
        let inv_w2 = 1.0 / v2.clip_pos[3];

        let sx0 = (v0.clip_pos[0] * inv_w0 * 0.5 + 0.5) * wf;
        let sy0 = (v0.clip_pos[1] * inv_w0 * 0.5 + 0.5) * hf;
        let z0 = v0.clip_pos[2] * inv_w0;

        let sx1 = (v1.clip_pos[0] * inv_w1 * 0.5 + 0.5) * wf;
        let sy1 = (v1.clip_pos[1] * inv_w1 * 0.5 + 0.5) * hf;
        let z1 = v1.clip_pos[2] * inv_w1;

        let sx2 = (v2.clip_pos[0] * inv_w2 * 0.5 + 0.5) * wf;
        let sy2 = (v2.clip_pos[1] * inv_w2 * 0.5 + 0.5) * hf;
        let z2 = v2.clip_pos[2] * inv_w2;

        const SUB: i64 = 256;
        let qx0 = (f64::from(sx0) * (SUB as f64)).round() as i64;
        let qy0 = (f64::from(sy0) * (SUB as f64)).round() as i64;
        let qx1 = (f64::from(sx1) * (SUB as f64)).round() as i64;
        let qy1 = (f64::from(sy1) * (SUB as f64)).round() as i64;
        let qx2 = (f64::from(sx2) * (SUB as f64)).round() as i64;
        let qy2 = (f64::from(sy2) * (SUB as f64)).round() as i64;

        let area_i = (qx1 - qx0) * (qy2 - qy0) - (qy1 - qy0) * (qx2 - qx0);
        if area_i >= 0 {
            continue;
        }
        let area_f = area_i as f64;
        let is_tl =
            |ax: i64, ay: i64, bx: i64, by: i64| -> bool { (ay == by && bx < ax) || (by > ay) };
        let bias0: i64 = if is_tl(qx1, qy1, qx2, qy2) { 0 } else { -1 };
        let bias1: i64 = if is_tl(qx2, qy2, qx0, qy0) { 0 } else { -1 };
        let bias2: i64 = if is_tl(qx0, qy0, qx1, qy1) { 0 } else { -1 };

        let min_x = ((qx0.min(qx1).min(qx2) >> 8).max(0) as u32).min(width);
        let min_y = ((qy0.min(qy1).qy2_min(qy2) >> 8).max(0) as u32).min(height);
        let max_x = (((qx0.max(qx1).max(qx2) + SUB - 1) >> 8).max(0) as u32).min(width);
        let max_y = (((qy0.max(qy1).max(qy2) + SUB - 1) >> 8).max(0) as u32).min(height);

        for py in min_y..max_y {
            let cy = i64::from(py) * SUB + SUB / 2;
            for px in min_x..max_x {
                let cx = i64::from(px) * SUB + SUB / 2;
                let e0 = -((qx2 - qx1) * (cy - qy1) - (qy2 - qy1) * (cx - qx1));
                let e1 = -((qx0 - qx2) * (cy - qy2) - (qy0 - qy2) * (cx - qx2));
                let e2 = -((qx1 - qx0) * (cy - qy0) - (qy1 - qy0) * (cx - qx0));
                if e0 + bias0 >= 0 && e1 + bias1 >= 0 && e2 + bias2 >= 0 {
                    let b0 = (-(e0 as f64) / area_f) as f32;
                    let b1 = (-(e1 as f64) / area_f) as f32;
                    let b2 = (-(e2 as f64) / area_f) as f32;
                    let depth = b0 * z0 + b1 * z1 + b2 * z2;
                    let pidx = (py as usize) * (width as usize) + (px as usize);
                    if depth >= 0.0 && depth < zbuf[pidx] {
                        zbuf[pidx] = depth;
                        covered[pidx] = true;
                        is_ground[pidx] = tri_is_ground;

                        let w0 = b0 * inv_w0;
                        let w1 = b1 * inv_w1;
                        let w2 = b2 * inv_w2;
                        let inv_w = w0 + w1 + w2;

                        let su = (v0.uv[0] * w0 + v1.uv[0] * w1 + v2.uv[0] * w2) / inv_w;
                        let sv = (v0.uv[1] * w0 + v1.uv[1] * w1 + v2.uv[1] * w2) / inv_w;
                        let receiver_z =
                            (v0.color[3] * w0 + v1.color[3] * w1 + v2.color[3] * w2) / inv_w;

                        let tx = ((su * (shadow_size as f32)).floor() as i32)
                            .clamp(0, (shadow_size as i32) - 1)
                            as usize;
                        let ty = ((sv * (shadow_size as f32)).floor() as i32)
                            .clamp(0, (shadow_size as i32) - 1)
                            as usize;
                        let shadow_depth = shadow_zbuf[ty * (shadow_size as usize) + tx];
                        let occluded = shadow_depth < receiver_z;
                        in_shadow[pidx] = occluded;
                        let factor = if occluded { 0.22f32 } else { 1.0f32 };

                        let dst = pidx * 4;
                        for ch in 0..3 {
                            let c_val =
                                (v0.color[ch] * w0 + v1.color[ch] * w1 + v2.color[ch] * w2) / inv_w;
                            fb[dst + ch] = float_to_unorm8(c_val * factor);
                        }
                        fb[dst + 3] = 255;
                    }
                }
            }
        }
    }

    let covered_pixels = covered.iter().filter(|&&c| c).count();
    let in_shadow_ground: Vec<bool> = (0..pixel_count)
        .map(|i| is_ground[i] && in_shadow[i])
        .collect();
    let lit_ground: Vec<bool> = (0..pixel_count)
        .map(|i| is_ground[i] && !in_shadow[i])
        .collect();
    (fb, zbuf, covered_pixels, in_shadow_ground, lit_ground)
}

trait MinHelper {
    fn qy2_min(self, other: Self) -> Self;
}
impl MinHelper for i64 {
    #[inline]
    fn qy2_min(self, other: Self) -> Self {
        self.min(other)
    }
}

pub(crate) fn check_m5_depth_inversions(
    gpu_fb: &[u8],
    ref_fb: &[u8],
    width: u32,
    height: u32,
) -> usize {
    let mut inversions = 0usize;
    let w = width as usize;
    let h = height as usize;
    for y in 2..(h.saturating_sub(2)) {
        for x in 2..(w.saturating_sub(2)) {
            let idx = (y * w + x) * 4;
            // Detect only interior mismatches where GPU and reference disagree strongly
            // on foreground occluder vs ground vs sky (>100 channel diff across 3x3 core).
            let r_diff = gpu_fb[idx].abs_diff(ref_fb[idx]);
            let g_diff = gpu_fb[idx + 1].abs_diff(ref_fb[idx + 1]);
            let b_diff = gpu_fb[idx + 2].abs_diff(ref_fb[idx + 2]);
            if r_diff.max(g_diff).max(b_diff) > 100 {
                let mut all_match = true;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let nidx =
                            (((y as isize + dy) as usize) * w + ((x as isize + dx) as usize)) * 4;
                        let nmax = gpu_fb[nidx]
                            .abs_diff(ref_fb[nidx])
                            .max(gpu_fb[nidx + 1].abs_diff(ref_fb[nidx + 1]))
                            .max(gpu_fb[nidx + 2].abs_diff(ref_fb[nidx + 2]));
                        if nmax <= 80 {
                            all_match = false;
                            break;
                        }
                    }
                    if !all_match {
                        break;
                    }
                }
                if all_match {
                    inversions += 1;
                }
            }
        }
    }
    inversions
}

pub(crate) struct GraphLiveTargets {
    pub indirect_buf: VkBuffer,
    pub shadow_img: VkImage,
    pub color_img: VkImage,
    pub main_depth_img: VkImage,
    pub indirect_rid: GraphResourceId,
    pub shadow_rid: GraphResourceId,
    pub color_rid: GraphResourceId,
    pub main_depth_rid: GraphResourceId,
}

pub(crate) fn emit_compiled_graph_barriers(
    vk_fns: &GraphVkFns,
    cmd: VkCommandBuffer,
    barriers: &[GraphBarrierOp],
    targets: &GraphLiveTargets,
) {
    if barriers.is_empty() {
        return;
    }
    let mut buf_barriers: Vec<VkBufferMemoryBarrier2> = Vec::new();
    let mut img_barriers: Vec<VkImageMemoryBarrier2> = Vec::new();

    for b in barriers {
        if b.kind.is_buffer() {
            let vk_buf = if b.resource == targets.indirect_rid {
                targets.indirect_buf
            } else {
                VK_NULL_HANDLE
            };
            if vk_buf != VK_NULL_HANDLE {
                buf_barriers.push(VkBufferMemoryBarrier2 {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                    p_next: ptr::null(),
                    src_stage_mask: b.src_stage_mask_2,
                    src_access_mask: b.src_access_mask_2,
                    dst_stage_mask: b.dst_stage_mask_2,
                    dst_access_mask: b.dst_access_mask_2,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: vk_buf,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                });
            }
        } else {
            let vk_img = if b.resource == targets.shadow_rid {
                targets.shadow_img
            } else if b.resource == targets.color_rid {
                targets.color_img
            } else if b.resource == targets.main_depth_rid {
                targets.main_depth_img
            } else {
                VK_NULL_HANDLE
            };
            if vk_img != VK_NULL_HANDLE {
                img_barriers.push(VkImageMemoryBarrier2 {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    p_next: ptr::null(),
                    src_stage_mask: b.src_stage_mask_2,
                    src_access_mask: b.src_access_mask_2,
                    dst_stage_mask: b.dst_stage_mask_2,
                    dst_access_mask: b.dst_access_mask_2,
                    old_layout: b.old_layout,
                    new_layout: b.new_layout,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    image: vk_img,
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: if b.kind.is_depth_image() {
                            VK_IMAGE_ASPECT_DEPTH_BIT
                        } else {
                            VK_IMAGE_ASPECT_COLOR_BIT
                        },
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                });
            }
        }
    }

    if !buf_barriers.is_empty() || !img_barriers.is_empty() {
        let dep = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 0,
            p_memory_barriers: ptr::null(),
            buffer_memory_barrier_count: buf_barriers.len() as u32,
            p_buffer_memory_barriers: buf_barriers.as_ptr(),
            image_memory_barrier_count: img_barriers.len() as u32,
            p_image_memory_barriers: img_barriers.as_ptr(),
        };
        unsafe { (vk_fns.cmd_pipeline_barrier2)(cmd, &dep) };
    }
}

/// Compiled RDNA2-to-SPIR-V 1.5 shader set bound across the 3-pass `M5` render graph.
pub struct M5RenderGraphShaders<'a> {
    pub compute_indirect: &'a CompiledRdna2Shader,
    pub shadow_vert: &'a CompiledRdna2Shader,
    pub main_vert: &'a CompiledRdna2Shader,
    pub main_frag: &'a CompiledRdna2Shader,
}

/// Executes the live 3-pass `M5` Render Graph on physical Vulkan 1.4 hardware:
/// - **Pass 0 (`Compute`)**: RDNA2 compute shader generates 2 `VkDrawIndexedIndirectCommand` entries
/// - **Pass 1 (`Graphics` Depth-Only)**: `512x512 D32_SFLOAT` directional shadow map pass
/// - **Pass 2 (`Graphics` Lit 3D via `vkCmdDrawIndexedIndirect`)**: `1280x720 RGBA8 + D32_SFLOAT`
///   sampling Pass 1's real shadow map and casting a live shadow onto the ground plane
pub fn execute_m5_render_graph(
    vk_dev: &VulkanDevice,
    _streaming: &mut VulkanStreamingEngine,
    alloc: &mut GpuResourceAllocator,
    shaders: &M5RenderGraphShaders<'_>,
    recorder: Option<&FlightRecorder>,
) -> Result<M5RenderGraphRunResult, AlError> {
    let wall_start = Instant::now();
    let width = M4_3D_WIDTH;
    let height = M4_3D_HEIGHT;
    let shadow_size = M5_SHADOW_MAP_SIZE;

    // 1. Build declarative RenderGraph & compile topological schedule + Sync2 barriers.
    let mut graph = RenderGraph::new();
    let r_indirect = graph.add_buffer("indirect_draw_args", 256);
    let r_shadow_depth = graph.add_depth_image("shadow_map_d32", shadow_size, shadow_size);
    let r_color = graph.add_color_image("main_color_rgba8", width, height);
    let r_main_depth = graph.add_depth_image("main_depth_d32", width, height);

    let p0 = graph.add_pass(
        "pass0_compute_indirect_args",
        PassKind::Compute,
        Vec::new(),
        vec![PassResourceAccess {
            resource: r_indirect,
            access: GraphAccessState::ComputeWrite,
        }],
        Vec::new(),
    );
    let p1 = graph.add_pass(
        "pass1_shadow_map_depth",
        PassKind::Graphics,
        Vec::new(),
        vec![PassResourceAccess {
            resource: r_shadow_depth,
            access: GraphAccessState::DepthAttachmentWrite,
        }],
        vec![p0],
    );
    let _p2 = graph.add_pass(
        "pass2_main_lit_indirect",
        PassKind::Graphics,
        vec![
            PassResourceAccess {
                resource: r_indirect,
                access: GraphAccessState::IndirectRead,
            },
            PassResourceAccess {
                resource: r_shadow_depth,
                access: GraphAccessState::FragmentShaderRead,
            },
            // Intentional duplicate read to verify per-pass coalescing on shadow_depth!
            PassResourceAccess {
                resource: r_shadow_depth,
                access: GraphAccessState::FragmentShaderRead,
            },
        ],
        vec![
            PassResourceAccess {
                resource: r_color,
                access: GraphAccessState::ColorAttachmentWrite,
            },
            PassResourceAccess {
                resource: r_main_depth,
                access: GraphAccessState::DepthAttachmentWrite,
            },
        ],
        vec![p1],
    );
    graph.mark_export(r_color, GraphAccessState::TransferSrc);
    let compiled_graph = graph.compile()?;

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert(
            "passes".to_owned(),
            TelemetryValue::U64(compiled_graph.passes.len() as u64),
        );
        fields.insert(
            "raw_barriers".to_owned(),
            TelemetryValue::U64(compiled_graph.raw_barrier_count as u64),
        );
        fields.insert(
            "emitted_barriers".to_owned(),
            TelemetryValue::U64(compiled_graph.emitted_barrier_count as u64),
        );
        fields.insert(
            "coalesced_barriers".to_owned(),
            TelemetryValue::U64(compiled_graph.coalesced_barrier_count as u64),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "rhi.render_graph_compiled",
            None,
            format!(
                "RenderGraph compiled {} passes ({}->{}, coalesced={})",
                compiled_graph.passes.len(),
                compiled_graph.raw_barrier_count,
                compiled_graph.emitted_barrier_count,
                compiled_graph.coalesced_barrier_count
            ),
            fields,
        );
    }

    // 2. Build 3D scene geometry + compute input parameters (`desired_u32 - 1`).
    let (shadow_verts, shadow_indices, main_verts, main_indices, ground_idx_count, occ_idx_count) =
        build_m5_render_graph_scene_mesh(width, height);

    let expected_indirect = [
        DrawIndexedIndirectArgs {
            index_count: ground_idx_count,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        DrawIndexedIndirectArgs {
            index_count: occ_idx_count,
            instance_count: 1,
            first_index: ground_idx_count,
            vertex_offset: 0,
            first_instance: 0,
        },
    ];

    let mut cmp_in_words = vec![0u32.wrapping_sub(1); 64];
    for (draw_i, args) in expected_indirect.iter().enumerate() {
        let base = draw_i * 5;
        cmp_in_words[base] = args.index_count.wrapping_sub(1);
        cmp_in_words[base + 1] = args.instance_count.wrapping_sub(1);
        cmp_in_words[base + 2] = args.first_index.wrapping_sub(1);
        cmp_in_words[base + 3] = (args.vertex_offset as u32).wrapping_sub(1);
        cmp_in_words[base + 4] = args.first_instance.wrapping_sub(1);
    }

    let vk_fns = unsafe { GraphVkFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let shadow_vb_bytes = std::mem::size_of_val(shadow_verts.as_slice()) as u64;
    let shadow_ib_bytes = std::mem::size_of_val(shadow_indices.as_slice()) as u64;
    let main_vb_bytes = std::mem::size_of_val(main_verts.as_slice()) as u64;
    let main_ib_bytes = std::mem::size_of_val(main_indices.as_slice()) as u64;
    let cmp_bytes = 256u64;
    let chunk_bytes = u64::from(width) * u64::from(M4_3D_READBACK_CHUNK_ROWS) * 4;

    // 3. Allocate GPU images & buffers.
    let fb_bytes = u64::from(width) * u64::from(height) * 4;
    let gpu_placed = alloc.alloc_placed(
        TelemetryMemoryClass::DeviceLocal,
        fb_bytes,
        64 * 1024,
        recorder,
    )?;
    let rb_handle = alloc.alloc_readback_buffer(chunk_bytes, recorder)?;

    let (shadow_img, shadow_img_mem) = vk_dev.create_image_2d_with_format(
        shadow_size,
        shadow_size,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
    )?;
    let (color_img, color_img_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let (main_depth_img, main_depth_img_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    )?;

    let (shadow_vb_up, shadow_vb_up_mem) = vk_dev.create_buffer_with_memory(
        shadow_vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (shadow_vb_gpu, shadow_vb_gpu_mem) = vk_dev.create_buffer_with_memory(
        shadow_vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (shadow_ib_up, shadow_ib_up_mem) = vk_dev.create_buffer_with_memory(
        shadow_ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (shadow_ib_gpu, shadow_ib_gpu_mem) = vk_dev.create_buffer_with_memory(
        shadow_ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let (main_vb_up, main_vb_up_mem) = vk_dev.create_buffer_with_memory(
        main_vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (main_vb_gpu, main_vb_gpu_mem) = vk_dev.create_buffer_with_memory(
        main_vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (main_ib_up, main_ib_up_mem) = vk_dev.create_buffer_with_memory(
        main_ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (main_ib_gpu, main_ib_gpu_mem) = vk_dev.create_buffer_with_memory(
        main_ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let (cmp_in_up, cmp_in_up_mem) = vk_dev.create_buffer_with_memory(
        cmp_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (cmp_in_gpu, cmp_in_gpu_mem) = vk_dev.create_buffer_with_memory(
        cmp_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (indirect_gpu, indirect_gpu_mem) = vk_dev.create_buffer_with_memory(
        cmp_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (ind_rb_buf, ind_rb_mem) = vk_dev.create_buffer_with_memory(
        cmp_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (rb_buf, rb_mem) = vk_dev.create_buffer_with_memory(
        chunk_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    let mut shadow_view: VkImageView = VK_NULL_HANDLE;
    let mut color_view: VkImageView = VK_NULL_HANDLE;
    let mut main_depth_view: VkImageView = VK_NULL_HANDLE;
    let mut shadow_sampler: VkSampler = VK_NULL_HANDLE;
    let mut cmp_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut shadow_vs_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut main_vs_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut main_fs_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut cmp_dsl: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut cmp_pl: VkPipelineLayout = VK_NULL_HANDLE;
    let mut shadow_pl: VkPipelineLayout = VK_NULL_HANDLE;
    let mut main_dsl: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut main_pl: VkPipelineLayout = VK_NULL_HANDLE;
    let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
    let mut cmp_pipeline: VkPipeline = VK_NULL_HANDLE;
    let mut shadow_pipeline: VkPipeline = VK_NULL_HANDLE;
    let mut main_pipeline: VkPipeline = VK_NULL_HANDLE;
    let mut gpu_exec_time_us = 0u64;

    let write_mem = |mem: u64, src: &[u8], label: &str| -> Result<(), AlError> {
        unsafe {
            let mut p: *mut c_void = ptr::null_mut();
            if (dfns.map_memory)(dev, mem, 0, src.len() as u64, 0, &mut p) != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::render_graph",
                    format!("vkMapMemory failed for {label}"),
                ));
            }
            ptr::copy_nonoverlapping(src.as_ptr(), p.cast(), src.len());
            (dfns.unmap_memory)(dev, mem);
        }
        Ok(())
    };

    let exec_res = (|| -> Result<(Vec<u8>, u32, [DrawIndexedIndirectArgs; 2]), AlError> {
        let shadow_vb_raw = unsafe {
            std::slice::from_raw_parts(shadow_verts.as_ptr().cast::<u8>(), shadow_vb_bytes as usize)
        };
        let shadow_ib_raw = unsafe {
            std::slice::from_raw_parts(
                shadow_indices.as_ptr().cast::<u8>(),
                shadow_ib_bytes as usize,
            )
        };
        let main_vb_raw = unsafe {
            std::slice::from_raw_parts(main_verts.as_ptr().cast::<u8>(), main_vb_bytes as usize)
        };
        let main_ib_raw = unsafe {
            std::slice::from_raw_parts(main_indices.as_ptr().cast::<u8>(), main_ib_bytes as usize)
        };
        let cmp_in_raw = unsafe {
            std::slice::from_raw_parts(cmp_in_words.as_ptr().cast::<u8>(), cmp_bytes as usize)
        };

        write_mem(shadow_vb_up_mem, shadow_vb_raw, "shadow_vb")?;
        write_mem(shadow_ib_up_mem, shadow_ib_raw, "shadow_ib")?;
        write_mem(main_vb_up_mem, main_vb_raw, "main_vb")?;
        write_mem(main_ib_up_mem, main_ib_raw, "main_ib")?;
        write_mem(cmp_in_up_mem, cmp_in_raw, "cmp_in")?;

        let make_view =
            |image: VkImage, format: u32, aspect: u32| -> Result<VkImageView, AlError> {
                let info = VkImageViewCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    image,
                    view_type: VK_IMAGE_VIEW_TYPE_2D,
                    format,
                    components: [0; 4],
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                let mut view = VK_NULL_HANDLE;
                if unsafe { (dfns.create_image_view)(dev, &info, ptr::null(), &mut view) }
                    != VK_SUCCESS
                {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::render_graph",
                        "vkCreateImageView failed",
                    ));
                }
                Ok(view)
            };
        shadow_view = make_view(shadow_img, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT)?;
        color_view = make_view(
            color_img,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        main_depth_view = make_view(
            main_depth_img,
            VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_ASPECT_DEPTH_BIT,
        )?;

        let samp_info = VkSamplerCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            mag_filter: VK_FILTER_NEAREST,
            min_filter: VK_FILTER_NEAREST,
            mipmap_mode: VK_SAMPLER_MIPMAP_MODE_NEAREST,
            address_mode_u: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            address_mode_v: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            address_mode_w: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            mip_lod_bias: 0.0,
            anisotropy_enable: VK_FALSE,
            max_anisotropy: 1.0,
            compare_enable: VK_FALSE,
            compare_op: VK_COMPARE_OP_LESS,
            min_lod: 0.0,
            max_lod: 0.0,
            border_color: 0,
            unnormalized_coordinates: VK_FALSE,
        };
        if unsafe { (vk_fns.create_sampler)(dev, &samp_info, ptr::null(), &mut shadow_sampler) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::render_graph",
                "vkCreateSampler failed",
            ));
        }

        let make_mod = |words: &[u32]| -> Result<VkShaderModule, AlError> {
            let info = VkShaderModuleCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                code_size: words.len() * 4,
                p_code: words.as_ptr(),
            };
            let mut m = VK_NULL_HANDLE;
            if unsafe { (dfns.create_shader_module)(dev, &info, ptr::null(), &mut m) } != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::render_graph",
                    "vkCreateShaderModule failed",
                ));
            }
            Ok(m)
        };
        cmp_mod = make_mod(&shaders.compute_indirect.spirv.words)?;
        shadow_vs_mod = make_mod(&shaders.shadow_vert.spirv.words)?;
        main_vs_mod = make_mod(&shaders.main_vert.spirv.words)?;
        main_fs_mod = make_mod(&shaders.main_frag.spirv.words)?;

        // Compute layout: binding 0 = in_params SSBO, binding 1 = indirect_args SSBO
        let cmp_bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ];
        let cmp_dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 2,
            p_bindings: cmp_bindings.as_ptr(),
        };
        if unsafe {
            (vk_fns.create_descriptor_set_layout)(dev, &cmp_dsl_info, ptr::null(), &mut cmp_dsl)
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::render_graph",
                "vkCreateDescriptorSetLayout(cmp) failed",
            ));
        }
        let cmp_pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &cmp_dsl,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        if unsafe { (dfns.create_pipeline_layout)(dev, &cmp_pl_info, ptr::null(), &mut cmp_pl) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::render_graph",
                "vkCreatePipelineLayout(cmp) failed",
            ));
        }

        // Shadow pass layout: empty descriptor sets
        let shadow_pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 0,
            p_set_layouts: ptr::null(),
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        if unsafe {
            (dfns.create_pipeline_layout)(dev, &shadow_pl_info, ptr::null(), &mut shadow_pl)
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::render_graph",
                "vkCreatePipelineLayout(shadow) failed",
            ));
        }

        // Main pass layout: binding 0 = SampledImage2d (shadow_map_d32), binding 1 = Sampler
        let main_bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ];
        let main_dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 2,
            p_bindings: main_bindings.as_ptr(),
        };
        if unsafe {
            (vk_fns.create_descriptor_set_layout)(dev, &main_dsl_info, ptr::null(), &mut main_dsl)
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::render_graph",
                "vkCreateDescriptorSetLayout(main) failed",
            ));
        }
        let main_pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &main_dsl,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        if unsafe { (dfns.create_pipeline_layout)(dev, &main_pl_info, ptr::null(), &mut main_pl) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::render_graph",
                "vkCreatePipelineLayout(main) failed",
            ));
        }

        // Descriptor pool + sets
        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 2,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
            },
        ];
        let pool_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 2,
            pool_size_count: 3,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        if unsafe { (vk_fns.create_descriptor_pool)(dev, &pool_info, ptr::null(), &mut desc_pool) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::render_graph",
                "vkCreateDescriptorPool failed",
            ));
        }
        let layouts = [cmp_dsl, main_dsl];
        let alloc_info = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 2,
            p_set_layouts: layouts.as_ptr(),
        };
        let mut sets = [VK_NULL_HANDLE; 2];
        if unsafe { (vk_fns.allocate_descriptor_sets)(dev, &alloc_info, sets.as_mut_ptr()) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::render_graph",
                "vkAllocateDescriptorSets failed",
            ));
        }
        let cmp_set = sets[0];
        let main_set = sets[1];

        let cmp_in_bi = VkDescriptorBufferInfo {
            buffer: cmp_in_gpu,
            offset: 0,
            range: cmp_bytes,
        };
        let cmp_out_bi = VkDescriptorBufferInfo {
            buffer: indirect_gpu,
            offset: 0,
            range: cmp_bytes,
        };
        let shadow_img_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: shadow_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let shadow_samp_ii = VkDescriptorImageInfo {
            sampler: shadow_sampler,
            image_view: VK_NULL_HANDLE,
            image_layout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let writes = [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &cmp_in_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &cmp_out_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: main_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: &shadow_img_ii,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: main_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                p_image_info: &shadow_samp_ii,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
        ];
        unsafe { (vk_fns.update_descriptor_sets)(dev, 4, writes.as_ptr(), 0, ptr::null()) };

        // Create Pass 0 Compute Pipeline
        let entry = c"main";
        let cp_info = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: cmp_mod,
                p_name: entry.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            layout: cmp_pl,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        if unsafe {
            (vk_fns.create_compute_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &cp_info,
                ptr::null(),
                &mut cmp_pipeline,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::render_graph",
                "vkCreateComputePipelines failed",
            ));
        }

        // Shared graphics pipeline states
        let vb_bind = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<Vertex3d>() as u32,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let shadow_attrs = [VkVertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: VK_FORMAT_R32G32B32A32_SFLOAT,
            offset: 0,
        }];
        let main_attrs = [
            VkVertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 0,
            },
            VkVertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: VK_FORMAT_R32G32_SFLOAT,
                offset: 16,
            },
            VkVertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 24,
            },
        ];
        let ia = VkPipelineInputAssemblyStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart_enable: 0,
        };
        let vp_state = VkPipelineViewportStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            viewport_count: 1,
            p_viewports: ptr::null(),
            scissor_count: 1,
            p_scissors: ptr::null(),
        };
        let rast = VkPipelineRasterizationStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_clamp_enable: 0,
            rasterizer_discard_enable: 0,
            polygon_mode: VK_POLYGON_MODE_FILL,
            cull_mode: VK_CULL_MODE_BACK_BIT,
            front_face: VK_FRONT_FACE_COUNTER_CLOCKWISE,
            depth_bias_enable: 0,
            depth_bias_constant_factor: 0.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope_factor: 0.0,
            line_width: 1.0,
        };
        let ms = VkPipelineMultisampleStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            rasterization_samples: VK_SAMPLE_COUNT_1_BIT,
            sample_shading_enable: 0,
            min_sample_shading: 1.0,
            p_sample_mask: ptr::null(),
            alpha_to_coverage_enable: 0,
            alpha_to_one_enable: 0,
        };
        let empty_stencil = VkStencilOpState {
            fail_op: 0,
            pass_op: 0,
            depth_fail_op: 0,
            compare_op: 0,
            compare_mask: 0,
            write_mask: 0,
            reference: 0,
        };
        let ds = VkPipelineDepthStencilStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_test_enable: VK_TRUE,
            depth_write_enable: VK_TRUE,
            depth_compare_op: VK_COMPARE_OP_LESS,
            depth_bounds_test_enable: 0,
            stencil_test_enable: 0,
            front: empty_stencil,
            back: empty_stencil,
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
        };
        let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let dyn_info = VkPipelineDynamicStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            dynamic_state_count: 2,
            p_dynamic_states: dyn_states.as_ptr(),
        };

        // Pass 1 Shadow-Map Depth-Only Pipeline (1 vertex stage, 0 color attachments, D32_SFLOAT)
        let shadow_stages = [VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_VERTEX_BIT,
            module: shadow_vs_mod,
            p_name: entry.as_ptr().cast(),
            p_specialization_info: ptr::null(),
        }];
        let shadow_vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &vb_bind,
            vertex_attribute_description_count: 1,
            p_vertex_attribute_descriptions: shadow_attrs.as_ptr(),
        };
        let shadow_cb = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: 0,
            logic_op: 0,
            attachment_count: 0,
            p_attachments: ptr::null(),
            blend_constants: [0.0; 4],
        };
        let shadow_dyn_ren = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 0,
            p_color_attachment_formats: ptr::null(),
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let shadow_gp_info = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const shadow_dyn_ren).cast(),
            flags: 0,
            stage_count: 1,
            p_stages: shadow_stages.as_ptr(),
            p_vertex_input_state: &shadow_vi,
            p_input_assembly_state: &ia,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&raw const ds).cast(),
            p_color_blend_state: &shadow_cb,
            p_dynamic_state: &dyn_info,
            layout: shadow_pl,
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        if unsafe {
            (dfns.create_graphics_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &shadow_gp_info,
                ptr::null(),
                &mut shadow_pipeline,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::render_graph",
                "vkCreateGraphicsPipelines(shadow) failed",
            ));
        }

        // Pass 2 Main Lit 3D Pipeline (RGBA8 + D32_SFLOAT)
        let main_stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: main_vs_mod,
                p_name: entry.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: main_fs_mod,
                p_name: entry.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
        ];
        let main_vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &vb_bind,
            vertex_attribute_description_count: 3,
            p_vertex_attribute_descriptions: main_attrs.as_ptr(),
        };
        let main_blend_att = VkPipelineColorBlendAttachmentState {
            blend_enable: 0,
            src_color_blend_factor: 0,
            dst_color_blend_factor: 0,
            color_blend_op: 0,
            src_alpha_blend_factor: 0,
            dst_alpha_blend_factor: 0,
            alpha_blend_op: 0,
            color_write_mask: VK_COLOR_COMPONENT_ALL,
        };
        let main_cb = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: 0,
            logic_op: 0,
            attachment_count: 1,
            p_attachments: &main_blend_att,
            blend_constants: [0.0; 4],
        };
        let main_color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        let main_dyn_ren = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachment_formats: &main_color_fmt,
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let main_gp_info = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const main_dyn_ren).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: main_stages.as_ptr(),
            p_vertex_input_state: &main_vi,
            p_input_assembly_state: &ia,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&raw const ds).cast(),
            p_color_blend_state: &main_cb,
            p_dynamic_state: &dyn_info,
            layout: main_pl,
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        if unsafe {
            (dfns.create_graphics_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &main_gp_info,
                ptr::null(),
                &mut main_pipeline,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::render_graph",
                "vkCreateGraphicsPipelines(main) failed",
            ));
        }

        // 4. Record staging copies + exact RenderGraph pass schedule using Synchronization2!
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(
                cmd,
                shadow_vb_up,
                shadow_vb_gpu,
                1,
                &[0, 0, shadow_vb_bytes],
            );
            (dfns.cmd_copy_buffer)(
                cmd,
                shadow_ib_up,
                shadow_ib_gpu,
                1,
                &[0, 0, shadow_ib_bytes],
            );
            (dfns.cmd_copy_buffer)(cmd, main_vb_up, main_vb_gpu, 1, &[0, 0, main_vb_bytes]);
            (dfns.cmd_copy_buffer)(cmd, main_ib_up, main_ib_gpu, 1, &[0, 0, main_ib_bytes]);
            (dfns.cmd_copy_buffer)(cmd, cmp_in_up, cmp_in_gpu, 1, &[0, 0, cmp_bytes]);
        }

        // Transfer-to-vertex/compute staging visibility barrier
        let staging_barriers = [
            VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VK_PIPELINE_STAGE_2_COPY_BIT,
                src_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dst_stage_mask: VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
                    | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                    | 0x0000_0004 // VERTEX_INPUT
                    | 0x0000_0008, // INDEX_INPUT
                dst_access_mask: 0x0000_0002 // INDEX_READ
                    | 0x0000_0004 // VERTEX_ATTRIBUTE_READ
                    | 0x0000_0020 // SHADER_READ
                    | 0x0000_0002_0000_0000, // SHADER_STORAGE_READ
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: shadow_vb_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            },
            VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VK_PIPELINE_STAGE_2_COPY_BIT,
                src_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dst_stage_mask: 0x0000_0004 | 0x0000_0008,
                dst_access_mask: 0x0000_0002 | 0x0000_0004,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: shadow_ib_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            },
            VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VK_PIPELINE_STAGE_2_COPY_BIT,
                src_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dst_stage_mask: 0x0000_0004 | 0x0000_0008,
                dst_access_mask: 0x0000_0002 | 0x0000_0004,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: main_vb_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            },
            VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VK_PIPELINE_STAGE_2_COPY_BIT,
                src_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dst_stage_mask: 0x0000_0004 | 0x0000_0008,
                dst_access_mask: 0x0000_0002 | 0x0000_0004,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: main_ib_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            },
            VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VK_PIPELINE_STAGE_2_COPY_BIT,
                src_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dst_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                dst_access_mask: 0x0000_0002_0000_0000,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: cmp_in_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            },
        ];
        let staging_dep = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 0,
            p_memory_barriers: ptr::null(),
            buffer_memory_barrier_count: staging_barriers.len() as u32,
            p_buffer_memory_barriers: staging_barriers.as_ptr(),
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe { (vk_fns.cmd_pipeline_barrier2)(cmd, &staging_dep) };

        let live_targets = GraphLiveTargets {
            indirect_buf: indirect_gpu,
            shadow_img,
            color_img,
            main_depth_img,
            indirect_rid: r_indirect,
            shadow_rid: r_shadow_depth,
            color_rid: r_color,
            main_depth_rid: r_main_depth,
        };

        for sched_pass in &compiled_graph.passes {
            emit_compiled_graph_barriers(&vk_fns, cmd, &sched_pass.pre_barriers, &live_targets);

            match sched_pass.name.as_str() {
                "pass0_compute_indirect_args" => unsafe {
                    (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cmp_pipeline);
                    (vk_fns.cmd_bind_descriptor_sets)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        cmp_pl,
                        0,
                        1,
                        &cmp_set,
                        0,
                        ptr::null(),
                    );
                    (vk_fns.cmd_dispatch)(cmd, 1, 1, 1);
                },
                "pass1_shadow_map_depth" => unsafe {
                    let depth_att = VkRenderingAttachmentInfo {
                        s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                        p_next: ptr::null(),
                        image_view: shadow_view,
                        image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        resolve_mode: 0,
                        resolve_image_view: VK_NULL_HANDLE,
                        resolve_image_layout: 0,
                        load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                        store_op: VK_ATTACHMENT_STORE_OP_STORE,
                        clear_value: VkClearValue {
                            depth_stencil: [1.0f32.to_bits(), 0],
                        },
                    };
                    let ren = VkRenderingInfo {
                        s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                        p_next: ptr::null(),
                        flags: 0,
                        render_area: VkRect2D {
                            offset: [0, 0],
                            extent: [shadow_size, shadow_size],
                        },
                        layer_count: 1,
                        view_mask: 0,
                        color_attachment_count: 0,
                        p_color_attachments: ptr::null(),
                        p_depth_attachment: (&raw const depth_att).cast(),
                        p_stencil_attachment: ptr::null(),
                    };
                    (dfns.cmd_begin_rendering)(cmd, &ren);
                    (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
                    let vp = VkViewport {
                        x: 0.0,
                        y: 0.0,
                        width: shadow_size as f32,
                        height: shadow_size as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    };
                    let sc = VkRect2D {
                        offset: [0, 0],
                        extent: [shadow_size, shadow_size],
                    };
                    (dfns.cmd_set_viewport)(cmd, 0, 1, &vp);
                    (dfns.cmd_set_scissor)(cmd, 0, 1, &sc);
                    let zero_off = 0u64;
                    (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &shadow_vb_gpu, &zero_off);
                    (dfns.cmd_bind_index_buffer)(cmd, shadow_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
                    (dfns.cmd_draw_indexed)(cmd, shadow_indices.len() as u32, 1, 0, 0, 0);
                    (dfns.cmd_end_rendering)(cmd);
                },
                "pass2_main_lit_indirect" => unsafe {
                    let color_att = VkRenderingAttachmentInfo {
                        s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                        p_next: ptr::null(),
                        image_view: color_view,
                        image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        resolve_mode: 0,
                        resolve_image_view: VK_NULL_HANDLE,
                        resolve_image_layout: 0,
                        load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                        store_op: VK_ATTACHMENT_STORE_OP_STORE,
                        clear_value: VkClearValue {
                            color: VkClearColorValue {
                                float32: [0.10, 0.14, 0.22, 1.0],
                            },
                        },
                    };
                    let depth_att = VkRenderingAttachmentInfo {
                        s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                        p_next: ptr::null(),
                        image_view: main_depth_view,
                        image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        resolve_mode: 0,
                        resolve_image_view: VK_NULL_HANDLE,
                        resolve_image_layout: 0,
                        load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                        store_op: VK_ATTACHMENT_STORE_OP_STORE,
                        clear_value: VkClearValue {
                            depth_stencil: [1.0f32.to_bits(), 0],
                        },
                    };
                    let ren = VkRenderingInfo {
                        s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                        p_next: ptr::null(),
                        flags: 0,
                        render_area: VkRect2D {
                            offset: [0, 0],
                            extent: [width, height],
                        },
                        layer_count: 1,
                        view_mask: 0,
                        color_attachment_count: 1,
                        p_color_attachments: &color_att,
                        p_depth_attachment: (&raw const depth_att).cast(),
                        p_stencil_attachment: ptr::null(),
                    };
                    (dfns.cmd_begin_rendering)(cmd, &ren);
                    (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, main_pipeline);
                    (vk_fns.cmd_bind_descriptor_sets)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                        main_pl,
                        0,
                        1,
                        &main_set,
                        0,
                        ptr::null(),
                    );
                    let vp = VkViewport {
                        x: 0.0,
                        y: 0.0,
                        width: width as f32,
                        height: height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    };
                    let sc = VkRect2D {
                        offset: [0, 0],
                        extent: [width, height],
                    };
                    (dfns.cmd_set_viewport)(cmd, 0, 1, &vp);
                    (dfns.cmd_set_scissor)(cmd, 0, 1, &sc);
                    let zero_off = 0u64;
                    (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &main_vb_gpu, &zero_off);
                    (dfns.cmd_bind_index_buffer)(cmd, main_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
                    // Indirect Draw 0: Ground Plane (offset 0, GPU-computed by Pass 0)
                    (vk_fns.cmd_draw_indexed_indirect)(cmd, indirect_gpu, 0, 1, 20);
                    // Indirect Draw 1: Floating Occluder (offset 20, GPU-computed by Pass 0)
                    (vk_fns.cmd_draw_indexed_indirect)(cmd, indirect_gpu, 20, 1, 20);
                    (dfns.cmd_end_rendering)(cmd);
                },
                other => {
                    return Err(AlError::invalid_input(
                        "rhi::render_graph",
                        format!("unexpected pass `{other}`"),
                    ));
                }
            }
        }

        emit_compiled_graph_barriers(&vk_fns, cmd, &compiled_graph.post_barriers, &live_targets);

        // Copy Pass 0's indirect buffer -> HOST_CACHED readback for explicit CPU verification
        let ind_to_xfer = VkBufferMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            src_access_mask: VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            dst_stage_mask: VK_PIPELINE_STAGE_2_COPY_BIT,
            dst_access_mask: VK_ACCESS_2_TRANSFER_READ_BIT,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            buffer: indirect_gpu,
            offset: 0,
            size: VK_WHOLE_SIZE,
        };
        let ind_dep = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 0,
            p_memory_barriers: ptr::null(),
            buffer_memory_barrier_count: 1,
            p_buffer_memory_barriers: &ind_to_xfer,
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe {
            (vk_fns.cmd_pipeline_barrier2)(cmd, &ind_dep);
            (dfns.cmd_copy_buffer)(cmd, indirect_gpu, ind_rb_buf, 1, &[0, 0, 40]);
        }

        let gpu_start = Instant::now();
        let main_sub = vk_dev.submit_and_wait(cmd);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        main_sub?;
        gpu_exec_time_us = gpu_start.elapsed().as_micros().max(1) as u64;

        // Read back indirect buffer args computed by Pass 0
        let mut ind_verified = [expected_indirect[0], expected_indirect[1]];
        unsafe {
            let mut p: *mut c_void = ptr::null_mut();
            if (dfns.map_memory)(dev, ind_rb_mem, 0, 40, 0, &mut p) != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::render_graph",
                    "vkMapMemory(ind_rb) failed",
                ));
            }
            ptr::copy_nonoverlapping(p.cast::<u8>(), ind_verified.as_mut_ptr().cast::<u8>(), 40);
            (dfns.unmap_memory)(dev, ind_rb_mem);
        }
        if ind_verified != expected_indirect {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::render_graph",
                format!(
                    "Pass 0 indirect buffer mismatch: got {ind_verified:?}, expected {expected_indirect:?}"
                ),
            ));
        }

        // Bounded HOST_CACHED chunked framebuffer readback (<= 4 MiB per chunk)
        let mut framebuffer = vec![0u8; (width as usize) * (height as usize) * 4];
        let mut y_off = 0u32;
        let mut chunks = 0u32;
        while y_off < height {
            let rows = M4_3D_READBACK_CHUNK_ROWS.min(height - y_off);
            let copy_bytes = u64::from(width) * u64::from(rows) * 4;
            alloc.begin_frame();
            alloc.submit_readback(&gpu_placed, &rb_handle, copy_bytes, recorder)?;

            let rb_cmd = vk_dev.alloc_and_begin_cmd()?;
            let region = VkBufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: [0, y_off as i32, 0],
                image_extent: [width, rows, 1],
            };
            let host_barrier = VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VK_PIPELINE_STAGE_2_COPY_BIT,
                src_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dst_stage_mask: 0x0000_0000_0000_4000, // HOST
                dst_access_mask: 0x0000_2000,          // HOST_READ
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: rb_buf,
                offset: 0,
                size: copy_bytes,
            };
            let rb_dep = VkDependencyInfo {
                s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                p_next: ptr::null(),
                dependency_flags: 0,
                memory_barrier_count: 0,
                p_memory_barriers: ptr::null(),
                buffer_memory_barrier_count: 1,
                p_buffer_memory_barriers: &host_barrier,
                image_memory_barrier_count: 0,
                p_image_memory_barriers: ptr::null(),
            };
            unsafe {
                (dfns.cmd_copy_image_to_buffer)(
                    rb_cmd,
                    color_img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    rb_buf,
                    1,
                    &region,
                );
                (vk_fns.cmd_pipeline_barrier2)(rb_cmd, &rb_dep);
            }
            let rb_sub = vk_dev.submit_and_wait(rb_cmd);
            unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &rb_cmd) };
            rb_sub?;

            unsafe {
                let mut p: *mut c_void = ptr::null_mut();
                if (dfns.map_memory)(dev, rb_mem, 0, copy_bytes, 0, &mut p) != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::render_graph",
                        "vkMapMemory(rb) failed",
                    ));
                }
                let dst_start = (y_off as usize) * (width as usize) * 4;
                ptr::copy_nonoverlapping(
                    p.cast::<u8>(),
                    framebuffer[dst_start..].as_mut_ptr(),
                    copy_bytes as usize,
                );
                (dfns.unmap_memory)(dev, rb_mem);
            }
            y_off += rows;
            chunks += 1;
        }

        Ok((framebuffer, chunks, ind_verified))
    })();

    unsafe {
        if main_pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, main_pipeline, ptr::null());
        }
        if shadow_pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, shadow_pipeline, ptr::null());
        }
        if cmp_pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, cmp_pipeline, ptr::null());
        }
        if desc_pool != VK_NULL_HANDLE {
            (vk_fns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        if main_pl != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, main_pl, ptr::null());
        }
        if main_dsl != VK_NULL_HANDLE {
            (vk_fns.destroy_descriptor_set_layout)(dev, main_dsl, ptr::null());
        }
        if shadow_pl != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, shadow_pl, ptr::null());
        }
        if cmp_pl != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, cmp_pl, ptr::null());
        }
        if cmp_dsl != VK_NULL_HANDLE {
            (vk_fns.destroy_descriptor_set_layout)(dev, cmp_dsl, ptr::null());
        }
        if main_fs_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, main_fs_mod, ptr::null());
        }
        if main_vs_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, main_vs_mod, ptr::null());
        }
        if shadow_vs_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, shadow_vs_mod, ptr::null());
        }
        if cmp_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, cmp_mod, ptr::null());
        }
        if shadow_sampler != VK_NULL_HANDLE {
            (vk_fns.destroy_sampler)(dev, shadow_sampler, ptr::null());
        }
        if main_depth_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, main_depth_view, ptr::null());
        }
        if color_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, color_view, ptr::null());
        }
        if shadow_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, shadow_view, ptr::null());
        }
        for (buf, mem) in [
            (rb_buf, rb_mem),
            (ind_rb_buf, ind_rb_mem),
            (indirect_gpu, indirect_gpu_mem),
            (cmp_in_gpu, cmp_in_gpu_mem),
            (cmp_in_up, cmp_in_up_mem),
            (main_ib_gpu, main_ib_gpu_mem),
            (main_ib_up, main_ib_up_mem),
            (main_vb_gpu, main_vb_gpu_mem),
            (main_vb_up, main_vb_up_mem),
            (shadow_ib_gpu, shadow_ib_gpu_mem),
            (shadow_ib_up, shadow_ib_up_mem),
            (shadow_vb_gpu, shadow_vb_gpu_mem),
            (shadow_vb_up, shadow_vb_up_mem),
        ] {
            (dfns.destroy_buffer)(dev, buf, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }
        for (img, mem) in [
            (main_depth_img, main_depth_img_mem),
            (color_img, color_img_mem),
            (shadow_img, shadow_img_mem),
        ] {
            (dfns.destroy_image)(dev, img, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }
    }
    let _ = alloc.free_dma_buffer(rb_handle.id, recorder);
    let _ = alloc.release_placed(gpu_placed.id, 1, recorder);

    let (framebuffer, readback_chunks, indirect_args_verified) = exec_res?;

    // 5. Compare GPU framebuffer against pure-Rust CPU 2-pass reference & measure shadow contrast!
    let (ref_fb, _ref_zbuf, covered_pixels, in_shadow_ground, lit_ground) =
        reference_m5_render_graph_scene_rgba8(
            width,
            height,
            shadow_size,
            &shadow_verts,
            &shadow_indices,
            &main_verts,
            &main_indices,
            ground_idx_count,
        );

    let ssim = compute_ssim_rgba8(&framebuffer, &ref_fb, width, height);
    let (diff_pixels, max_channel_diff) = diff_rgba8(&framebuffer, &ref_fb);
    let depth_occlusion_inversions =
        check_m5_depth_inversions(&framebuffer, &ref_fb, width, height);

    let pixel_luma = |px_idx: usize| -> f64 {
        let base = px_idx * 4;
        0.2126 * f64::from(framebuffer[base])
            + 0.7152 * f64::from(framebuffer[base + 1])
            + 0.0722 * f64::from(framebuffer[base + 2])
    };
    let mut shadowed_count = 0usize;
    let mut shadowed_sum = 0.0f64;
    let mut lit_count = 0usize;
    let mut lit_sum = 0.0f64;
    for i in 0..in_shadow_ground.len() {
        if in_shadow_ground[i] {
            shadowed_count += 1;
            shadowed_sum += pixel_luma(i);
        } else if lit_ground[i] {
            lit_count += 1;
            lit_sum += pixel_luma(i);
        }
    }
    let shadowed_mean_luma = if shadowed_count > 0 {
        shadowed_sum / (shadowed_count as f64)
    } else {
        0.0
    };
    let lit_ground_mean_luma = if lit_count > 0 {
        lit_sum / (lit_count as f64)
    } else {
        0.0
    };
    let shadow_contrast_ratio = if shadowed_mean_luma > 0.001 {
        lit_ground_mean_luma / shadowed_mean_luma
    } else {
        0.0
    };

    let fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&framebuffer));
    let sha256_hex_str = sha256_hex(&framebuffer);
    let ref_fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&ref_fb));
    let ref_sha256_hex = sha256_hex(&ref_fb);

    let pass_order: Vec<String> = compiled_graph
        .passes
        .iter()
        .map(|p| p.name.clone())
        .collect();

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert("width".to_owned(), TelemetryValue::U64(u64::from(width)));
        fields.insert("height".to_owned(), TelemetryValue::U64(u64::from(height)));
        fields.insert(
            "shadow_map_size".to_owned(),
            TelemetryValue::U64(u64::from(shadow_size)),
        );
        fields.insert("ssim".to_owned(), TelemetryValue::F64(ssim));
        fields.insert(
            "shadow_contrast_ratio".to_owned(),
            TelemetryValue::F64(shadow_contrast_ratio),
        );
        fields.insert(
            "shadowed_pixels".to_owned(),
            TelemetryValue::U64(shadowed_count as u64),
        );
        fields.insert(
            "depth_occlusion_inversions".to_owned(),
            TelemetryValue::U64(depth_occlusion_inversions as u64),
        );
        fields.insert(
            "gpu_exec_time_us".to_owned(),
            TelemetryValue::U64(gpu_exec_time_us),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "vulkan.m5_render_graph",
            Some(gpu_exec_time_us),
            format!(
                "M5 3-pass RenderGraph (Compute->Shadow->Indirect): SSIM={ssim:.6} shadow_contrast={shadow_contrast_ratio:.2}x inversions={depth_occlusion_inversions}"
            ),
            fields,
        );
        rec.record_visual_hash("vulkan_m5_render_graph", 0, &fnv1a_64_hex);
    }

    Ok(M5RenderGraphRunResult {
        width,
        height,
        shadow_map_size: shadow_size,
        pass_count: compiled_graph.passes.len(),
        pass_order,
        raw_barriers: compiled_graph.raw_barrier_count,
        emitted_barriers: compiled_graph.emitted_barrier_count,
        coalesced_barriers: compiled_graph.coalesced_barrier_count,
        indirect_draw_count: 2,
        indirect_args_verified,
        framebuffer_rgba8: framebuffer,
        ssim,
        diff_pixels,
        max_channel_diff,
        depth_occlusion_inversions,
        covered_pixels,
        shadowed_pixel_count: shadowed_count,
        lit_ground_pixel_count: lit_count,
        shadowed_mean_luma,
        lit_ground_mean_luma,
        shadow_contrast_ratio,
        fnv1a_64_hex,
        sha256_hex: sha256_hex_str,
        ref_fnv1a_64_hex,
        ref_sha256_hex,
        readback_chunks,
        readback_chunk_bytes: chunk_bytes,
        gpu_exec_time_us,
        total_wall_time_us: wall_start.elapsed().as_micros().max(1) as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topological_sort_orders_passes_even_when_registered_out_of_order() {
        let mut graph = RenderGraph::new();
        let indirect_buf = graph.add_buffer("indirect", 256);
        let shadow_img = graph.add_depth_image("shadow", 512, 512);
        let color_img = graph.add_color_image("color", 1280, 720);

        // Register consumer Pass 2 BEFORE producer Pass 1 and Pass 0!
        let p2 = graph.add_pass(
            "main_lit",
            PassKind::Graphics,
            vec![
                PassResourceAccess {
                    resource: indirect_buf,
                    access: GraphAccessState::IndirectRead,
                },
                PassResourceAccess {
                    resource: shadow_img,
                    access: GraphAccessState::FragmentShaderRead,
                },
            ],
            vec![PassResourceAccess {
                resource: color_img,
                access: GraphAccessState::ColorAttachmentWrite,
            }],
            Vec::new(),
        );
        let p1 = graph.add_pass(
            "shadow_depth",
            PassKind::Graphics,
            Vec::new(),
            vec![PassResourceAccess {
                resource: shadow_img,
                access: GraphAccessState::DepthAttachmentWrite,
            }],
            Vec::new(),
        );
        let p0 = graph.add_pass(
            "compute_indirect",
            PassKind::Compute,
            Vec::new(),
            vec![PassResourceAccess {
                resource: indirect_buf,
                access: GraphAccessState::ComputeWrite,
            }],
            Vec::new(),
        );
        graph.mark_export(color_img, GraphAccessState::TransferSrc);

        let compiled = graph.compile().expect("render graph compiles");
        assert_eq!(compiled.execution_order, vec![p1, p0, p2]);
        assert_eq!(compiled.passes[2].name, "main_lit");

        // Verify ComputeWrite -> IndirectRead and DepthAttachmentWrite -> FragmentShaderRead barriers
        let p2_barriers = &compiled.passes[2].pre_barriers;
        assert!(p2_barriers.iter().any(|b| {
            b.resource == indirect_buf
                && b.before == GraphAccessState::ComputeWrite
                && b.after == GraphAccessState::IndirectRead
                && b.src_stage_mask_2 == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                && b.dst_stage_mask_2 == VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
        }));
        assert!(p2_barriers.iter().any(|b| {
            b.resource == shadow_img
                && b.before == GraphAccessState::DepthAttachmentWrite
                && b.after == GraphAccessState::FragmentShaderRead
                && b.old_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                && b.new_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        }));
        assert!(compiled.post_barriers.iter().any(|b| {
            b.resource == color_img
                && b.before == GraphAccessState::ColorAttachmentWrite
                && b.after == GraphAccessState::TransferSrc
                && b.old_layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                && b.new_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        }));
    }

    #[test]
    fn detects_cycles_and_incompatible_resource_accesses() {
        let mut cyclic = RenderGraph::new();
        let buf = cyclic.add_buffer("b", 64);
        let p0 = cyclic.add_pass(
            "p0",
            PassKind::Compute,
            Vec::new(),
            vec![PassResourceAccess {
                resource: buf,
                access: GraphAccessState::ComputeWrite,
            }],
            Vec::new(),
        );
        let p1 = cyclic.add_pass(
            "p1",
            PassKind::Graphics,
            vec![PassResourceAccess {
                resource: buf,
                access: GraphAccessState::IndirectRead,
            }],
            Vec::new(),
            vec![p0],
        );
        // Explicit dependency p1 -> p0 creates a cycle with p0 -> p1!
        cyclic.passes[p0.0 as usize].explicit_deps.push(p1);
        let err = cyclic.compile().expect_err("cycle must fail");
        assert!(err.to_string().contains("cycle"));

        let mut bad_kind = RenderGraph::new();
        let b = bad_kind.add_buffer("not_a_depth_img", 64);
        bad_kind.add_pass(
            "bad",
            PassKind::Graphics,
            Vec::new(),
            vec![PassResourceAccess {
                resource: b,
                access: GraphAccessState::DepthAttachmentWrite,
            }],
            Vec::new(),
        );
        assert!(bad_kind.compile().is_err());
    }

    #[test]
    fn coalesces_redundant_read_barriers_across_passes() {
        let mut graph = RenderGraph::new();
        let shadow = graph.add_depth_image("shadow", 512, 512);
        let c1 = graph.add_color_image("c1", 640, 360);
        let c2 = graph.add_color_image("c2", 640, 360);

        let p_shadow = graph.add_pass(
            "shadow",
            PassKind::Graphics,
            Vec::new(),
            vec![PassResourceAccess {
                resource: shadow,
                access: GraphAccessState::DepthAttachmentWrite,
            }],
            Vec::new(),
        );
        let p_pass_a = graph.add_pass(
            "pass_a",
            PassKind::Graphics,
            vec![
                PassResourceAccess {
                    resource: shadow,
                    access: GraphAccessState::FragmentShaderRead,
                },
                PassResourceAccess {
                    resource: shadow,
                    access: GraphAccessState::FragmentShaderRead,
                },
            ],
            vec![PassResourceAccess {
                resource: c1,
                access: GraphAccessState::ColorAttachmentWrite,
            }],
            vec![p_shadow],
        );
        let _p_pass_b = graph.add_pass(
            "pass_b",
            PassKind::Graphics,
            vec![PassResourceAccess {
                resource: shadow,
                access: GraphAccessState::FragmentShaderRead,
            }],
            vec![PassResourceAccess {
                resource: c2,
                access: GraphAccessState::ColorAttachmentWrite,
            }],
            vec![p_pass_a],
        );

        let compiled = graph.compile().expect("compiles cleanly");
        assert_eq!(compiled.raw_barrier_count, 6);
        assert_eq!(compiled.emitted_barrier_count, 4);
        assert_eq!(compiled.coalesced_barrier_count, 2);
        // pass_b reads shadow in same FragmentShaderRead state -> 0 barrier on shadow!
        assert!(!compiled.passes[2]
            .pre_barriers
            .iter()
            .any(|b| b.resource == shadow));
    }

    #[test]
    fn cpu_reference_2pass_scene_produces_clear_cast_shadow_contrast() {
        let (sv, si, mv, mi, ground_idx, _occ_idx) = build_m5_render_graph_scene_mesh(320, 180);
        let (fb, _zb, covered, in_shadow_ground, lit_ground) =
            reference_m5_render_graph_scene_rgba8(320, 180, 128, &sv, &si, &mv, &mi, ground_idx);
        assert!(covered > 15_000);
        let mut s_cnt = 0usize;
        let mut s_sum = 0.0f64;
        let mut l_cnt = 0usize;
        let mut l_sum = 0.0f64;
        for i in 0..in_shadow_ground.len() {
            let luma = 0.2126 * f64::from(fb[i * 4])
                + 0.7152 * f64::from(fb[i * 4 + 1])
                + 0.0722 * f64::from(fb[i * 4 + 2]);
            if in_shadow_ground[i] {
                s_cnt += 1;
                s_sum += luma;
            } else if lit_ground[i] {
                l_cnt += 1;
                l_sum += luma;
            }
        }
        assert!(s_cnt > 400, "expected clear shadow region, got {s_cnt}");
        assert!(l_cnt > 5000, "expected bright lit ground, got {l_cnt}");
        let ratio = (l_sum / l_cnt as f64) / (s_sum / s_cnt as f64);
        assert!(ratio >= 3.0, "expected >= 3.0x contrast, got {ratio:.2}");
    }
}
