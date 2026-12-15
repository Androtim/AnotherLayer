//! Guest GPU Command-Buffer Recording, Validation, Barrier State Tracking &
//! Vulkan 1.4 Translation (`M5` Stage 6 Prep).
//!
//! Defines a neutral console-style GPU command list (`GuestCommandList`), validates
//! resource lifetimes, render-pass pairing, draw/dispatch bounds, and state transitions
//! before touching the GPU, coalesces redundant barriers, and translates the lowered
//! schedule directly into live Vulkan 1.4 command buffers (`VkCommandBuffer`).

use crate::allocator::GpuResourceAllocator;
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::vulkan::{
    device_proc, VkBuffer, VkBufferImageCopy, VkBufferMemoryBarrier, VkClearColorValue,
    VkClearValue, VkCommandBuffer, VkDevice, VkDeviceSize, VkFlags, VkGraphicsPipelineCreateInfo,
    VkImage, VkImageMemoryBarrier, VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView,
    VkImageViewCreateInfo, VkPipeline, VkPipelineColorBlendAttachmentState,
    VkPipelineColorBlendStateCreateInfo, VkPipelineDepthStencilStateCreateInfo,
    VkPipelineDynamicStateCreateInfo, VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineMultisampleStateCreateInfo,
    VkPipelineRasterizationStateCreateInfo, VkPipelineRenderingCreateInfo,
    VkPipelineShaderStageCreateInfo, VkPipelineVertexInputStateCreateInfo,
    VkPipelineViewportStateCreateInfo, VkRect2D, VkRenderingAttachmentInfo, VkRenderingInfo,
    VkResult, VkShaderModule, VkShaderModuleCreateInfo, VkStencilOpState,
    VkVertexInputAttributeDescription, VkVertexInputBindingDescription, VkViewport, VulkanDevice,
    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
    VK_ACCESS_INDEX_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL, VK_COMPARE_OP_LESS,
    VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT,
    VK_FORMAT_D32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_VIEW_TYPE_2D, VK_INDEX_TYPE_UINT16,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE,
    VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
    VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, VK_POLYGON_MODE_FILL, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    VK_QUEUE_FAMILY_IGNORED, VK_SAMPLE_COUNT_1_BIT, VK_SHADER_STAGE_FRAGMENT_BIT,
    VK_SHADER_STAGE_VERTEX_BIT, VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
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
use crate::vulkan_3d::{
    check_depth_occlusion_inversions, reference_3d_scene_with_mesh_rgba8, Vertex3d,
    M4_3D_READBACK_CHUNK_ROWS,
};
use crate::vulkan_streaming::VulkanStreamingEngine;
use rexs_core::{
    ErrorKind, FlightRecorder, RexsError, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

type VkDescriptorSetLayout = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkSampler = u64;

const VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO: u32 = 31;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;

const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: u32 = 6;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;

const VK_FILTER_LINEAR: u32 = 1;
const VK_SAMPLER_MIPMAP_MODE_NEAREST: u32 = 0;
const VK_SAMPLER_ADDRESS_MODE_REPEAT: u32 = 0;

const VK_IMAGE_LAYOUT_GENERAL: u32 = 1;
const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;

const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_PIPELINE_STAGE_VERTEX_SHADER_BIT: VkFlags = 0x0000_0008;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;

const VK_ACCESS_UNIFORM_READ_BIT: VkFlags = 0x0000_0008;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
const VK_ACCESS_COLOR_ATTACHMENT_READ_BIT: VkFlags = 0x0000_0080;

const VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT: VkFlags = 0x0000_0010;
const VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT: VkFlags = 0x0000_0100;
const VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT: VkFlags = 0x0000_0002;
const VK_ACCESS_INDIRECT_COMMAND_READ_BIT: VkFlags = 0x0000_0001;

#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: VkFlags,
    p_immutable_samplers: *const u64,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct VkDescriptorImageInfo {
    sampler: VkSampler,
    image_view: VkImageView,
    image_layout: u32,
}

#[repr(C)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const VkDescriptorImageInfo,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const u64,
}

#[repr(C)]
struct VkSamplerCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    mag_filter: u32,
    min_filter: u32,
    mipmap_mode: u32,
    address_mode_u: u32,
    address_mode_v: u32,
    address_mode_w: u32,
    mip_lod_bias: f32,
    anisotropy_enable: u32,
    max_anisotropy: f32,
    compare_enable: u32,
    compare_op: u32,
    min_lod: f32,
    max_lod: f32,
    border_color: u32,
    unnormalized_coordinates: u32,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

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
type FnCmdDrawIndexedIndirect =
    unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32);

struct TranslateVkFns {
    create_sampler: FnCreateSampler,
    destroy_sampler: FnDestroySampler,
    create_descriptor_set_layout: FnCreateDescriptorSetLayout,
    destroy_descriptor_set_layout: FnDestroyDescriptorSetLayout,
    create_descriptor_pool: FnCreateDescriptorPool,
    destroy_descriptor_pool: FnDestroyDescriptorPool,
    allocate_descriptor_sets: FnAllocateDescriptorSets,
    update_descriptor_sets: FnUpdateDescriptorSets,
    cmd_bind_descriptor_sets: FnCmdBindDescriptorSets,
    create_compute_pipelines: FnCreateComputePipelines,
    cmd_dispatch: FnCmdDispatch,
    cmd_draw_indexed_indirect: FnCmdDrawIndexedIndirect,
}

impl TranslateVkFns {
    unsafe fn load(vk_dev: &VulkanDevice) -> Result<Self, RexsError> {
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
            allocate_descriptor_sets: device_proc(gdpa, dev, b"vkAllocateDescriptorSets\0")?,
            update_descriptor_sets: device_proc(gdpa, dev, b"vkUpdateDescriptorSets\0")?,
            cmd_bind_descriptor_sets: device_proc(gdpa, dev, b"vkCmdBindDescriptorSets\0")?,
            create_compute_pipelines: device_proc(gdpa, dev, b"vkCreateComputePipelines\0")?,
            cmd_dispatch: device_proc(gdpa, dev, b"vkCmdDispatch\0")?,
            cmd_draw_indexed_indirect: device_proc(gdpa, dev, b"vkCmdDrawIndexedIndirect\0")?,
        })
    }
}

/// Typed guest buffer handle inside a [`GuestCommandList`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GuestBufferId(pub u32);

/// Typed guest image handle inside a [`GuestCommandList`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GuestImageId(pub u32);

/// Typed guest pipeline handle inside a [`GuestCommandList`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GuestPipelineId(pub u32);

/// Logical resource usage states tracked across barriers and translated to exact
/// Vulkan `VkImageLayout`, `VkPipelineStageFlags`, and `VkAccessFlags`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuestResourceState {
    Undefined,
    CopySrc,
    CopyDst,
    VertexBuffer,
    IndexBuffer,
    IndirectBuffer,
    UniformBuffer,
    ShaderRead,
    StorageReadWrite,
    ColorAttachment,
    DepthAttachment,
}

impl GuestResourceState {
    /// Converts a logical guest resource state to its Vulkan 1.4
    /// `(VkImageLayout, VkPipelineStageFlags, VkAccessFlags)` tuple.
    #[must_use]
    pub const fn to_vk_layout_stage_access(self) -> (u32, VkFlags, VkFlags) {
        match self {
            Self::Undefined => (
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                0,
            ),
            Self::CopySrc => (
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT,
            ),
            Self::CopyDst => (
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
            ),
            Self::VertexBuffer => (
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
            ),
            Self::IndexBuffer => (
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                VK_ACCESS_INDEX_READ_BIT,
            ),
            Self::IndirectBuffer => (
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
            ),
            Self::UniformBuffer => (
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_VERTEX_SHADER_BIT
                    | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                    | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_UNIFORM_READ_BIT,
            ),
            Self::ShaderRead => (
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT,
            ),
            Self::StorageReadWrite => (
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            ),
            Self::ColorAttachment => (
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            ),
            Self::DepthAttachment => (
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                    | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            ),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Undefined => "Undefined",
            Self::CopySrc => "CopySrc",
            Self::CopyDst => "CopyDst",
            Self::VertexBuffer => "VertexBuffer",
            Self::IndexBuffer => "IndexBuffer",
            Self::IndirectBuffer => "IndirectBuffer",
            Self::UniformBuffer => "UniformBuffer",
            Self::ShaderRead => "ShaderRead",
            Self::StorageReadWrite => "StorageReadWrite",
            Self::ColorAttachment => "ColorAttachment",
            Self::DepthAttachment => "DepthAttachment",
        }
    }
}

/// Target resource addressed by a [`GuestBarrier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GuestResourceTarget {
    Buffer {
        id: GuestBufferId,
        offset: u64,
        size: u64,
    },
    Image {
        id: GuestImageId,
        is_depth: bool,
    },
}

/// Resource state transition barrier inside a [`GuestCommandList`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestBarrier {
    pub target: GuestResourceTarget,
    pub before: GuestResourceState,
    pub after: GuestResourceState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestPipelineKind {
    Graphics,
    Compute,
}

/// Semantic role of a registered buffer for live Vulkan execution mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestBufferRole {
    Vertex,
    Index,
    IndirectArgs,
    Uniform,
    ComputeInput,
    ComputeOutput,
}

/// Semantic role of a registered image for live Vulkan execution mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestImageRole {
    ColorTarget,
    DepthTarget,
    Sampled2d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestBufferDesc {
    pub size_bytes: u64,
    pub element_count: u32,
    pub stride_bytes: u32,
    pub role: GuestBufferRole,
    pub initial_state: GuestResourceState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestImageDesc {
    pub width: u32,
    pub height: u32,
    pub role: GuestImageRole,
    pub initial_state: GuestResourceState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestPipelineDesc {
    pub kind: GuestPipelineKind,
}

/// Neutral console-style GPU command packet recorded into [`GuestCommandList`].
#[derive(Debug, Clone, PartialEq)]
pub enum GuestCommand {
    ResourceBarrier(Vec<GuestBarrier>),
    BeginRenderPass {
        color_target: GuestImageId,
        depth_target: Option<GuestImageId>,
        clear_color: [f32; 4],
        clear_depth: f32,
        width: u32,
        height: u32,
    },
    BindGraphicsPipeline(GuestPipelineId),
    BindComputePipeline(GuestPipelineId),
    BindVertexBuffer {
        slot: u32,
        buffer: GuestBufferId,
        offset: u64,
        vertex_count: u32,
        stride_bytes: u32,
    },
    BindIndexBuffer {
        buffer: GuestBufferId,
        offset: u64,
        index_count: u32,
    },
    BindUniformBuffer {
        binding: u32,
        buffer: GuestBufferId,
        offset: u64,
        size_bytes: u64,
    },
    BindStorageBuffer {
        binding: u32,
        buffer: GuestBufferId,
        offset: u64,
        size_bytes: u64,
        writable: bool,
    },
    BindTexture2d {
        binding: u32,
        image: GuestImageId,
    },
    SetViewportScissor {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
        scissor_x: i32,
        scissor_y: i32,
        scissor_w: u32,
        scissor_h: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    DrawIndexedIndirect {
        indirect_buffer: GuestBufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    DispatchCompute {
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    },
    EndRenderPass,
}

/// Recorded sequence of guest GPU commands paired with declared resource metadata.
#[derive(Debug, Clone, Default)]
pub struct GuestCommandList {
    buffers: BTreeMap<GuestBufferId, GuestBufferDesc>,
    images: BTreeMap<GuestImageId, GuestImageDesc>,
    pipelines: BTreeMap<GuestPipelineId, GuestPipelineDesc>,
    commands: Vec<GuestCommand>,
}

impl GuestCommandList {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_buffer(&mut self, id: GuestBufferId, desc: GuestBufferDesc) {
        self.buffers.insert(id, desc);
    }

    pub fn register_image(&mut self, id: GuestImageId, desc: GuestImageDesc) {
        self.images.insert(id, desc);
    }

    pub fn register_pipeline(&mut self, id: GuestPipelineId, desc: GuestPipelineDesc) {
        self.pipelines.insert(id, desc);
    }

    pub fn push(&mut self, cmd: GuestCommand) {
        self.commands.push(cmd);
    }

    #[must_use]
    pub fn commands(&self) -> &[GuestCommand] {
        &self.commands
    }

    #[must_use]
    pub fn buffers(&self) -> &BTreeMap<GuestBufferId, GuestBufferDesc> {
        &self.buffers
    }

    #[must_use]
    pub fn images(&self) -> &BTreeMap<GuestImageId, GuestImageDesc> {
        &self.images
    }

    #[must_use]
    pub fn pipelines(&self) -> &BTreeMap<GuestPipelineId, GuestPipelineDesc> {
        &self.pipelines
    }
}

/// Lowered, barrier-coalesced command list step ready for Vulkan 1.4 emission.
#[derive(Debug, Clone, PartialEq)]
pub enum LoweredCommand {
    PipelineBarrierBatch(Vec<GuestBarrier>),
    BeginRenderPass {
        color_target: GuestImageId,
        depth_target: Option<GuestImageId>,
        clear_color: [f32; 4],
        clear_depth: f32,
        width: u32,
        height: u32,
    },
    BindGraphicsPipeline(GuestPipelineId),
    BindComputePipeline(GuestPipelineId),
    BindVertexBuffer {
        slot: u32,
        buffer: GuestBufferId,
        offset: u64,
        vertex_count: u32,
        stride_bytes: u32,
    },
    BindIndexBuffer {
        buffer: GuestBufferId,
        offset: u64,
        index_count: u32,
    },
    BindUniformBuffer {
        binding: u32,
        buffer: GuestBufferId,
        offset: u64,
        size_bytes: u64,
    },
    BindStorageBuffer {
        binding: u32,
        buffer: GuestBufferId,
        offset: u64,
        size_bytes: u64,
        writable: bool,
    },
    BindTexture2d {
        binding: u32,
        image: GuestImageId,
    },
    SetViewportScissor {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
        scissor_x: i32,
        scissor_y: i32,
        scissor_w: u32,
        scissor_h: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    DrawIndexedIndirect {
        indirect_buffer: GuestBufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    DispatchCompute {
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    },
    EndRenderPass,
}

/// Validated & coalesced command schedule returned by [`validate_and_lower_command_list`].
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedCommandSchedule {
    pub lowered_ops: Vec<LoweredCommand>,
    pub raw_barrier_count: usize,
    pub emitted_barrier_count: usize,
    pub coalesced_barrier_count: usize,
    pub barrier_batches_emitted: usize,
    pub draw_call_count: usize,
    pub compute_dispatch_count: usize,
    pub render_pass_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ResourceKey {
    Buffer(GuestBufferId),
    Image(GuestImageId),
}

/// Validates a [`GuestCommandList`] (state transitions, render pass pairing, draw/dispatch
/// bounds, and bound resource states) and coalesces redundant/consecutive barriers into
/// minimal Vulkan pipeline barrier batches.
pub fn validate_and_lower_command_list(
    cmd_list: &GuestCommandList,
) -> Result<ValidatedCommandSchedule, RexsError> {
    let mut buffer_states: BTreeMap<GuestBufferId, GuestResourceState> = cmd_list
        .buffers
        .iter()
        .map(|(&id, desc)| (id, desc.initial_state))
        .collect();
    let mut image_states: BTreeMap<GuestImageId, GuestResourceState> = cmd_list
        .images
        .iter()
        .map(|(&id, desc)| (id, desc.initial_state))
        .collect();

    let mut lowered_ops = Vec::with_capacity(cmd_list.commands.len());
    let mut pending_barriers: Vec<GuestBarrier> = Vec::new();

    let mut raw_barrier_count = 0usize;
    let mut emitted_barrier_count = 0usize;
    let mut coalesced_barrier_count = 0usize;
    let mut barrier_batches_emitted = 0usize;
    let mut draw_call_count = 0usize;
    let mut compute_dispatch_count = 0usize;
    let mut render_pass_count = 0usize;

    let mut in_render_pass = false;
    let mut bound_gfx_pipeline: Option<GuestPipelineId> = None;
    let mut bound_cmp_pipeline: Option<GuestPipelineId> = None;
    let mut bound_vb: Option<(GuestBufferId, u32)> = None;
    let mut bound_ib: Option<(GuestBufferId, u32)> = None;
    let mut bound_ubo: Option<GuestBufferId> = None;
    let mut bound_storage: Vec<(GuestBufferId, bool)> = Vec::new();
    let mut bound_tex: Option<GuestImageId> = None;
    let mut viewport_set = false;

    let flush_barriers = |pending: &mut Vec<GuestBarrier>,
                          lowered: &mut Vec<LoweredCommand>,
                          emitted: &mut usize,
                          coalesced: &mut usize,
                          batches: &mut usize| {
        if pending.is_empty() {
            return;
        }
        // Coalesce consecutive transitions targeting the same resource within a single batch:
        // (A -> B) followed by (B -> C) folds to (A -> C), and (A -> A) non-UAV no-ops drop.
        let mut merged_order: Vec<ResourceKey> = Vec::new();
        let mut merged_map: BTreeMap<ResourceKey, GuestBarrier> = BTreeMap::new();
        for b in pending.drain(..) {
            let key = match b.target {
                GuestResourceTarget::Buffer { id, .. } => ResourceKey::Buffer(id),
                GuestResourceTarget::Image { id, .. } => ResourceKey::Image(id),
            };
            if let Some(existing) = merged_map.get_mut(&key) {
                existing.after = b.after;
                *coalesced += 1;
            } else {
                merged_order.push(key);
                merged_map.insert(key, b);
            }
        }
        let mut final_batch = Vec::with_capacity(merged_order.len());
        for key in merged_order {
            if let Some(b) = merged_map.remove(&key) {
                if b.before == b.after && b.after != GuestResourceState::StorageReadWrite {
                    *coalesced += 1;
                } else {
                    final_batch.push(b);
                }
            }
        }
        if !final_batch.is_empty() {
            *emitted += final_batch.len();
            *batches += 1;
            lowered.push(LoweredCommand::PipelineBarrierBatch(final_batch));
        }
    };

    for cmd in &cmd_list.commands {
        match cmd {
            GuestCommand::ResourceBarrier(barriers) => {
                if in_render_pass {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "ResourceBarrier cannot be issued inside an active render pass",
                    ));
                }
                for &b in barriers {
                    raw_barrier_count += 1;
                    match b.target {
                        GuestResourceTarget::Buffer { id, offset, size } => {
                            let desc = cmd_list.buffers.get(&id).ok_or_else(|| {
                                RexsError::invalid_input(
                                    "rhi::cmd_translate",
                                    format!("ResourceBarrier references unknown buffer {}", id.0),
                                )
                            })?;
                            if size != u64::MAX && offset.saturating_add(size) > desc.size_bytes {
                                return Err(RexsError::invalid_input(
                                    "rhi::cmd_translate",
                                    format!(
                                        "ResourceBarrier range ({offset}+{size}) exceeds buffer {} size {}",
                                        id.0, desc.size_bytes
                                    ),
                                ));
                            }
                            let cur = buffer_states.get_mut(&id).expect("buffer state tracked");
                            if *cur != b.before {
                                return Err(RexsError::invalid_input(
                                    "rhi::cmd_translate",
                                    format!(
                                        "invalid buffer {} barrier: expected before={:?}, got {:?}",
                                        id.0, *cur, b.before
                                    ),
                                ));
                            }
                            *cur = b.after;
                        }
                        GuestResourceTarget::Image { id, is_depth } => {
                            let desc = cmd_list.images.get(&id).ok_or_else(|| {
                                RexsError::invalid_input(
                                    "rhi::cmd_translate",
                                    format!("ResourceBarrier references unknown image {}", id.0),
                                )
                            })?;
                            let actual_is_depth = desc.role == GuestImageRole::DepthTarget;
                            if is_depth != actual_is_depth {
                                return Err(RexsError::invalid_input(
                                    "rhi::cmd_translate",
                                    format!(
                                        "image {} depth aspect mismatch in ResourceBarrier",
                                        id.0
                                    ),
                                ));
                            }
                            let cur = image_states.get_mut(&id).expect("image state tracked");
                            if *cur != b.before {
                                return Err(RexsError::invalid_input(
                                    "rhi::cmd_translate",
                                    format!(
                                        "invalid image {} barrier: expected before={:?}, got {:?}",
                                        id.0, *cur, b.before
                                    ),
                                ));
                            }
                            *cur = b.after;
                        }
                    }
                    pending_barriers.push(b);
                }
            }
            GuestCommand::BeginRenderPass {
                color_target,
                depth_target,
                clear_color,
                clear_depth,
                width,
                height,
            } => {
                flush_barriers(
                    &mut pending_barriers,
                    &mut lowered_ops,
                    &mut emitted_barrier_count,
                    &mut coalesced_barrier_count,
                    &mut barrier_batches_emitted,
                );
                if in_render_pass {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "BeginRenderPass called while another render pass is already open",
                    ));
                }
                if *width == 0 || *height == 0 {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "BeginRenderPass dimensions must be non-zero",
                    ));
                }
                let color_state = image_states.get(color_target).copied().ok_or_else(|| {
                    RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("BeginRenderPass unknown color_target {}", color_target.0),
                    )
                })?;
                if color_state != GuestResourceState::ColorAttachment {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!(
                            "missing barrier on color_target {}: state is {:?}, expected ColorAttachment",
                            color_target.0, color_state
                        ),
                    ));
                }
                if let Some(depth_id) = depth_target {
                    let depth_state = image_states.get(depth_id).copied().ok_or_else(|| {
                        RexsError::invalid_input(
                            "rhi::cmd_translate",
                            format!("BeginRenderPass unknown depth_target {}", depth_id.0),
                        )
                    })?;
                    if depth_state != GuestResourceState::DepthAttachment {
                        return Err(RexsError::invalid_input(
                            "rhi::cmd_translate",
                            format!(
                                "missing barrier on depth_target {}: state is {:?}, expected DepthAttachment",
                                depth_id.0, depth_state
                            ),
                        ));
                    }
                }
                in_render_pass = true;
                render_pass_count += 1;
                lowered_ops.push(LoweredCommand::BeginRenderPass {
                    color_target: *color_target,
                    depth_target: *depth_target,
                    clear_color: *clear_color,
                    clear_depth: *clear_depth,
                    width: *width,
                    height: *height,
                });
            }
            GuestCommand::EndRenderPass => {
                if !in_render_pass {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "EndRenderPass called with no active render pass",
                    ));
                }
                in_render_pass = false;
                lowered_ops.push(LoweredCommand::EndRenderPass);
            }
            GuestCommand::BindGraphicsPipeline(pid) => {
                flush_barriers(
                    &mut pending_barriers,
                    &mut lowered_ops,
                    &mut emitted_barrier_count,
                    &mut coalesced_barrier_count,
                    &mut barrier_batches_emitted,
                );
                let p = cmd_list.pipelines.get(pid).ok_or_else(|| {
                    RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("BindGraphicsPipeline unknown pipeline {}", pid.0),
                    )
                })?;
                if p.kind != GuestPipelineKind::Graphics {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("pipeline {} is Compute, not Graphics", pid.0),
                    ));
                }
                bound_gfx_pipeline = Some(*pid);
                lowered_ops.push(LoweredCommand::BindGraphicsPipeline(*pid));
            }
            GuestCommand::BindComputePipeline(pid) => {
                flush_barriers(
                    &mut pending_barriers,
                    &mut lowered_ops,
                    &mut emitted_barrier_count,
                    &mut coalesced_barrier_count,
                    &mut barrier_batches_emitted,
                );
                let p = cmd_list.pipelines.get(pid).ok_or_else(|| {
                    RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("BindComputePipeline unknown pipeline {}", pid.0),
                    )
                })?;
                if p.kind != GuestPipelineKind::Compute {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("pipeline {} is Graphics, not Compute", pid.0),
                    ));
                }
                bound_cmp_pipeline = Some(*pid);
                lowered_ops.push(LoweredCommand::BindComputePipeline(*pid));
            }
            GuestCommand::BindVertexBuffer {
                slot,
                buffer,
                offset,
                vertex_count,
                stride_bytes,
            } => {
                flush_barriers(
                    &mut pending_barriers,
                    &mut lowered_ops,
                    &mut emitted_barrier_count,
                    &mut coalesced_barrier_count,
                    &mut barrier_batches_emitted,
                );
                let desc = cmd_list.buffers.get(buffer).ok_or_else(|| {
                    RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("BindVertexBuffer unknown buffer {}", buffer.0),
                    )
                })?;
                let span = u64::from(*vertex_count) * u64::from(*stride_bytes);
                if *stride_bytes == 0 || offset.saturating_add(span) > desc.size_bytes {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("BindVertexBuffer out of range for buffer {}", buffer.0),
                    ));
                }
                bound_vb = Some((*buffer, *vertex_count));
                lowered_ops.push(LoweredCommand::BindVertexBuffer {
                    slot: *slot,
                    buffer: *buffer,
                    offset: *offset,
                    vertex_count: *vertex_count,
                    stride_bytes: *stride_bytes,
                });
            }
            GuestCommand::BindIndexBuffer {
                buffer,
                offset,
                index_count,
            } => {
                flush_barriers(
                    &mut pending_barriers,
                    &mut lowered_ops,
                    &mut emitted_barrier_count,
                    &mut coalesced_barrier_count,
                    &mut barrier_batches_emitted,
                );
                let desc = cmd_list.buffers.get(buffer).ok_or_else(|| {
                    RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("BindIndexBuffer unknown buffer {}", buffer.0),
                    )
                })?;
                let span = u64::from(*index_count) * 2;
                if offset.saturating_add(span) > desc.size_bytes {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("BindIndexBuffer out of range for buffer {}", buffer.0),
                    ));
                }
                bound_ib = Some((*buffer, *index_count));
                lowered_ops.push(LoweredCommand::BindIndexBuffer {
                    buffer: *buffer,
                    offset: *offset,
                    index_count: *index_count,
                });
            }
            GuestCommand::BindUniformBuffer {
                binding,
                buffer,
                offset,
                size_bytes,
            } => {
                flush_barriers(
                    &mut pending_barriers,
                    &mut lowered_ops,
                    &mut emitted_barrier_count,
                    &mut coalesced_barrier_count,
                    &mut barrier_batches_emitted,
                );
                let desc = cmd_list.buffers.get(buffer).ok_or_else(|| {
                    RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("BindUniformBuffer unknown buffer {}", buffer.0),
                    )
                })?;
                if *size_bytes == 0 || offset.saturating_add(*size_bytes) > desc.size_bytes {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("BindUniformBuffer out of range for buffer {}", buffer.0),
                    ));
                }
                bound_ubo = Some(*buffer);
                lowered_ops.push(LoweredCommand::BindUniformBuffer {
                    binding: *binding,
                    buffer: *buffer,
                    offset: *offset,
                    size_bytes: *size_bytes,
                });
            }
            GuestCommand::BindStorageBuffer {
                binding,
                buffer,
                offset,
                size_bytes,
                writable,
            } => {
                flush_barriers(
                    &mut pending_barriers,
                    &mut lowered_ops,
                    &mut emitted_barrier_count,
                    &mut coalesced_barrier_count,
                    &mut barrier_batches_emitted,
                );
                let desc = cmd_list.buffers.get(buffer).ok_or_else(|| {
                    RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("BindStorageBuffer unknown buffer {}", buffer.0),
                    )
                })?;
                if *size_bytes == 0 || offset.saturating_add(*size_bytes) > desc.size_bytes {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("BindStorageBuffer out of range for buffer {}", buffer.0),
                    ));
                }
                bound_storage.push((*buffer, *writable));
                lowered_ops.push(LoweredCommand::BindStorageBuffer {
                    binding: *binding,
                    buffer: *buffer,
                    offset: *offset,
                    size_bytes: *size_bytes,
                    writable: *writable,
                });
            }
            GuestCommand::BindTexture2d { binding, image } => {
                flush_barriers(
                    &mut pending_barriers,
                    &mut lowered_ops,
                    &mut emitted_barrier_count,
                    &mut coalesced_barrier_count,
                    &mut barrier_batches_emitted,
                );
                if !cmd_list.images.contains_key(image) {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("BindTexture2d unknown image {}", image.0),
                    ));
                }
                bound_tex = Some(*image);
                lowered_ops.push(LoweredCommand::BindTexture2d {
                    binding: *binding,
                    image: *image,
                });
            }
            GuestCommand::SetViewportScissor {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
                scissor_x,
                scissor_y,
                scissor_w,
                scissor_h,
            } => {
                flush_barriers(
                    &mut pending_barriers,
                    &mut lowered_ops,
                    &mut emitted_barrier_count,
                    &mut coalesced_barrier_count,
                    &mut barrier_batches_emitted,
                );
                if *width <= 0.0 || *height <= 0.0 || *scissor_w == 0 || *scissor_h == 0 {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "SetViewportScissor dimensions must be positive",
                    ));
                }
                viewport_set = true;
                lowered_ops.push(LoweredCommand::SetViewportScissor {
                    x: *x,
                    y: *y,
                    width: *width,
                    height: *height,
                    min_depth: *min_depth,
                    max_depth: *max_depth,
                    scissor_x: *scissor_x,
                    scissor_y: *scissor_y,
                    scissor_w: *scissor_w,
                    scissor_h: *scissor_h,
                });
            }
            GuestCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                if !in_render_pass {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DrawIndexed called outside an active render pass",
                    ));
                }
                if bound_gfx_pipeline.is_none() || !viewport_set {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DrawIndexed requires bound graphics pipeline and viewport/scissor",
                    ));
                }
                let (vb_id, vb_count) = bound_vb.ok_or_else(|| {
                    RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DrawIndexed called with no bound vertex buffer",
                    )
                })?;
                let (ib_id, ib_count) = bound_ib.ok_or_else(|| {
                    RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DrawIndexed called with no bound index buffer",
                    )
                })?;
                if buffer_states.get(&vb_id).copied() != Some(GuestResourceState::VertexBuffer) {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("missing barrier on vertex buffer {}", vb_id.0),
                    ));
                }
                if buffer_states.get(&ib_id).copied() != Some(GuestResourceState::IndexBuffer) {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("missing barrier on index buffer {}", ib_id.0),
                    ));
                }
                if let Some(ubo_id) = bound_ubo {
                    if buffer_states.get(&ubo_id).copied()
                        != Some(GuestResourceState::UniformBuffer)
                    {
                        return Err(RexsError::invalid_input(
                            "rhi::cmd_translate",
                            format!("missing barrier on uniform buffer {}", ubo_id.0),
                        ));
                    }
                }
                if let Some(tex_id) = bound_tex {
                    if image_states.get(&tex_id).copied() != Some(GuestResourceState::ShaderRead) {
                        return Err(RexsError::invalid_input(
                            "rhi::cmd_translate",
                            format!("missing barrier on texture image {}", tex_id.0),
                        ));
                    }
                }
                if *index_count == 0 || *instance_count == 0 {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DrawIndexed index_count and instance_count must be > 0",
                    ));
                }
                let end_index = u64::from(*first_index) + u64::from(*index_count);
                if end_index > u64::from(ib_count) {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!(
                            "DrawIndexed out-of-bounds: first_index({first_index})+index_count({index_count}) > bound index_count({ib_count})"
                        ),
                    ));
                }
                if *vertex_offset < 0 || (*vertex_offset as u32) >= vb_count {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!(
                            "DrawIndexed vertex_offset {vertex_offset} out-of-bounds for vertex_count={vb_count}"
                        ),
                    ));
                }
                draw_call_count += 1;
                lowered_ops.push(LoweredCommand::DrawIndexed {
                    index_count: *index_count,
                    instance_count: *instance_count,
                    first_index: *first_index,
                    vertex_offset: *vertex_offset,
                    first_instance: *first_instance,
                });
            }
            GuestCommand::DrawIndexedIndirect {
                indirect_buffer,
                offset,
                draw_count,
                stride,
            } => {
                if !in_render_pass {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DrawIndexedIndirect called outside an active render pass",
                    ));
                }
                if bound_gfx_pipeline.is_none() || !viewport_set {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DrawIndexedIndirect requires bound graphics pipeline and viewport/scissor",
                    ));
                }
                let (vb_id, _) = bound_vb.ok_or_else(|| {
                    RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DrawIndexedIndirect called with no bound vertex buffer",
                    )
                })?;
                let (ib_id, _) = bound_ib.ok_or_else(|| {
                    RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DrawIndexedIndirect called with no bound index buffer",
                    )
                })?;
                if buffer_states.get(&vb_id).copied() != Some(GuestResourceState::VertexBuffer) {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("missing barrier on vertex buffer {}", vb_id.0),
                    ));
                }
                if buffer_states.get(&ib_id).copied() != Some(GuestResourceState::IndexBuffer) {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!("missing barrier on index buffer {}", ib_id.0),
                    ));
                }
                if let Some(ubo_id) = bound_ubo {
                    if buffer_states.get(&ubo_id).copied()
                        != Some(GuestResourceState::UniformBuffer)
                    {
                        return Err(RexsError::invalid_input(
                            "rhi::cmd_translate",
                            format!("missing barrier on uniform buffer {}", ubo_id.0),
                        ));
                    }
                }
                if let Some(tex_id) = bound_tex {
                    if image_states.get(&tex_id).copied() != Some(GuestResourceState::ShaderRead) {
                        return Err(RexsError::invalid_input(
                            "rhi::cmd_translate",
                            format!("missing barrier on texture image {}", tex_id.0),
                        ));
                    }
                }
                let ind_desc = cmd_list.buffers.get(indirect_buffer).ok_or_else(|| {
                    RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!(
                            "DrawIndexedIndirect references unknown buffer {}",
                            indirect_buffer.0
                        ),
                    )
                })?;
                if buffer_states.get(indirect_buffer).copied()
                    != Some(GuestResourceState::IndirectBuffer)
                {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!(
                            "missing IndirectBuffer barrier on buffer {}",
                            indirect_buffer.0
                        ),
                    ));
                }
                if *draw_count == 0 {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DrawIndexedIndirect draw_count must be > 0",
                    ));
                }
                if (*offset % 4) != 0 || (*draw_count > 1 && (*stride < 20 || (*stride % 4) != 0)) {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!(
                            "DrawIndexedIndirect invalid offset/stride alignment (offset={offset}, stride={stride})"
                        ),
                    ));
                }
                let required_end = if *draw_count == 1 {
                    offset.saturating_add(20)
                } else {
                    offset
                        .saturating_add(
                            u64::from(*draw_count - 1).saturating_mul(u64::from(*stride)),
                        )
                        .saturating_add(20)
                };
                if required_end > ind_desc.size_bytes {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!(
                            "DrawIndexedIndirect range end {required_end} exceeds buffer {} size {}",
                            indirect_buffer.0, ind_desc.size_bytes
                        ),
                    ));
                }
                draw_call_count += *draw_count as usize;
                lowered_ops.push(LoweredCommand::DrawIndexedIndirect {
                    indirect_buffer: *indirect_buffer,
                    offset: *offset,
                    draw_count: *draw_count,
                    stride: *stride,
                });
            }
            GuestCommand::DispatchCompute {
                group_count_x,
                group_count_y,
                group_count_z,
            } => {
                flush_barriers(
                    &mut pending_barriers,
                    &mut lowered_ops,
                    &mut emitted_barrier_count,
                    &mut coalesced_barrier_count,
                    &mut barrier_batches_emitted,
                );
                if in_render_pass {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DispatchCompute cannot be issued inside a render pass",
                    ));
                }
                if bound_cmp_pipeline.is_none() {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DispatchCompute requires a bound compute pipeline",
                    ));
                }
                if *group_count_x == 0 || *group_count_y == 0 || *group_count_z == 0 {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        "DispatchCompute group dimensions must be non-zero",
                    ));
                }
                if let Some(ubo_id) = bound_ubo {
                    if buffer_states.get(&ubo_id).copied()
                        != Some(GuestResourceState::UniformBuffer)
                    {
                        return Err(RexsError::invalid_input(
                            "rhi::cmd_translate",
                            format!(
                                "DispatchCompute missing UniformBuffer barrier on buffer {}",
                                ubo_id.0
                            ),
                        ));
                    }
                }
                for &(sb_id, writable) in &bound_storage {
                    let st = buffer_states.get(&sb_id).copied();
                    let ok = if writable {
                        st == Some(GuestResourceState::StorageReadWrite)
                    } else {
                        matches!(
                            st,
                            Some(
                                GuestResourceState::ShaderRead
                                    | GuestResourceState::StorageReadWrite
                            )
                        )
                    };
                    if !ok {
                        return Err(RexsError::invalid_input(
                            "rhi::cmd_translate",
                            format!(
                                "DispatchCompute missing barrier on storage buffer {} (state={:?})",
                                sb_id.0, st
                            ),
                        ));
                    }
                }
                compute_dispatch_count += 1;
                lowered_ops.push(LoweredCommand::DispatchCompute {
                    group_count_x: *group_count_x,
                    group_count_y: *group_count_y,
                    group_count_z: *group_count_z,
                });
            }
        }
    }

    flush_barriers(
        &mut pending_barriers,
        &mut lowered_ops,
        &mut emitted_barrier_count,
        &mut coalesced_barrier_count,
        &mut barrier_batches_emitted,
    );

    if in_render_pass {
        return Err(RexsError::invalid_input(
            "rhi::cmd_translate",
            "unclosed render pass: GuestCommandList ended without EndRenderPass",
        ));
    }

    Ok(ValidatedCommandSchedule {
        lowered_ops,
        raw_barrier_count,
        emitted_barrier_count,
        coalesced_barrier_count,
        barrier_batches_emitted,
        draw_call_count,
        compute_dispatch_count,
        render_pass_count,
    })
}

/// Concrete GPU payload & SPIR-V shaders bound when translating a [`GuestCommandList`]
/// onto live Vulkan 1.4 hardware via [`execute_translated_guest_command_list`].
pub struct GuestExecutionAssets<'a> {
    pub width: u32,
    pub height: u32,
    pub vert_spirv_words: &'a [u32],
    pub frag_spirv_words: &'a [u32],
    pub compute_spirv_words: Option<&'a [u32]>,
    pub tex_width: u32,
    pub tex_height: u32,
    pub tex_rgba8: &'a [u8],
    pub vertices: &'a [Vertex3d],
    pub indices: &'a [u16],
    pub uniform_bytes: &'a [u8],
    pub compute_input_f32: &'a [f32],
    pub expected_compute_output_f32: &'a [f32],
}

/// Live hardware verification metrics produced by [`execute_translated_guest_command_list`].
#[derive(Debug, Clone, PartialEq)]
pub struct CmdTranslateRunResult {
    pub width: u32,
    pub height: u32,
    pub ssim: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub depth_occlusion_inversions: usize,
    pub covered_pixels: usize,
    pub raw_barriers: usize,
    pub emitted_barriers: usize,
    pub coalesced_barriers: usize,
    pub barrier_batches_emitted: usize,
    pub barrier_validation_errors: usize,
    pub draw_calls: usize,
    pub compute_dispatches: usize,
    pub render_passes: usize,
    pub compute_verified_elements: usize,
    pub compute_diff_elements: usize,
    pub readback_chunks: u32,
    pub readback_chunk_bytes: u64,
    pub small_tex_saved_alignment_bytes: u64,
    pub gpu_exec_time_us: u64,
    pub total_wall_time_us: u64,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub ref_sha256_hex: String,
    pub framebuffer_rgba8: Vec<u8>,
}

/// Validates a recorded [`GuestCommandList`] and translates its lowered command schedule
/// directly into live Vulkan 1.4 execution on the physical GPU, verifying `SSIM >= 0.995`,
/// `0` depth inversions, `0` barrier validation errors, and `rows_lost == 0`.
pub fn execute_translated_guest_command_list(
    vk_dev: &VulkanDevice,
    streaming: &mut VulkanStreamingEngine<'_>,
    allocator: &mut GpuResourceAllocator,
    cmd_list: &GuestCommandList,
    assets: &GuestExecutionAssets<'_>,
    recorder: Option<&FlightRecorder>,
) -> Result<CmdTranslateRunResult, RexsError> {
    if !vk_dev.dynamic_rendering_enabled() {
        return Err(RexsError::new(
            ErrorKind::Unsupported,
            "rhi::cmd_translate",
            "dynamicRendering not supported on selected Vulkan device",
        ));
    }

    // 1. Validate command list & coalesce barriers BEFORE touching Vulkan!
    let schedule = validate_and_lower_command_list(cmd_list)?;
    if schedule.draw_call_count == 0 || schedule.render_pass_count == 0 {
        return Err(RexsError::invalid_input(
            "rhi::cmd_translate",
            "GuestCommandList must contain at least one render pass and DrawIndexed call",
        ));
    }
    for op in &schedule.lowered_ops {
        if let LoweredCommand::DrawIndexed {
            index_count,
            first_index,
            vertex_offset,
            ..
        } = op
        {
            let start = *first_index as usize;
            let end = start + (*index_count as usize);
            let slice = assets.indices.get(start..end).ok_or_else(|| {
                RexsError::invalid_input(
                    "rhi::cmd_translate",
                    "DrawIndexed index slice exceeds supplied index buffer",
                )
            })?;
            for &idx in slice {
                let v_idx = i64::from(idx) + i64::from(*vertex_offset);
                if v_idx < 0 || (v_idx as usize) >= assets.vertices.len() {
                    return Err(RexsError::invalid_input(
                        "rhi::cmd_translate",
                        format!(
                            "DrawIndexed references vertex index {v_idx} outside 0..{}",
                            assets.vertices.len()
                        ),
                    ));
                }
            }
        }
    }
    if schedule.compute_dispatch_count > 0 && assets.compute_spirv_words.is_none() {
        return Err(RexsError::invalid_input(
            "rhi::cmd_translate",
            "GuestCommandList dispatches compute without compute_spirv_words",
        ));
    }

    let wall_start = Instant::now();
    let width = assets.width;
    let height = assets.height;
    let fb_bytes = u64::from(width) * u64::from(height) * 4;
    let chunk_bytes = u64::from(width) * u64::from(M4_3D_READBACK_CHUNK_ROWS) * 4;

    let (small_tex, upload_fence) = streaming.alloc_and_upload_small_texture(
        assets.tex_width,
        assets.tex_height,
        assets.tex_rgba8,
        recorder,
    )?;
    streaming.wait_fence(upload_fence)?;

    let vk_fns = unsafe { TranslateVkFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let gpu_placed = allocator.alloc_placed(
        TelemetryMemoryClass::DeviceLocal,
        fb_bytes,
        64 * 1024,
        recorder,
    )?;
    let rb_handle = allocator.alloc_readback_buffer(chunk_bytes, recorder)?;

    let vb_bytes = (std::mem::size_of_val(assets.vertices) as u64).max(64);
    let ib_bytes = (std::mem::size_of_val(assets.indices) as u64).max(64);
    let ubo_bytes = (assets.uniform_bytes.len() as u64).max(64);
    let cmp_bytes = (std::mem::size_of_val(assets.compute_input_f32) as u64).max(64);

    let (color_img, color_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let (depth_img, depth_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    )?;

    let (vb_up, vb_up_mem) = vk_dev.create_buffer_with_memory(
        vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (vb_gpu, vb_gpu_mem) = vk_dev.create_buffer_with_memory(
        vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (ib_up, ib_up_mem) = vk_dev.create_buffer_with_memory(
        ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (ib_gpu, ib_gpu_mem) = vk_dev.create_buffer_with_memory(
        ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (ubo_buf, ubo_mem) = vk_dev.create_buffer_with_memory(
        ubo_bytes,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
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
    let (cmp_out_gpu, cmp_out_gpu_mem) = vk_dev.create_buffer_with_memory(
        cmp_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (cmp_rb_buf, cmp_rb_mem) = vk_dev.create_buffer_with_memory(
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

    let mut color_view: VkImageView = VK_NULL_HANDLE;
    let mut depth_view: VkImageView = VK_NULL_HANDLE;
    let mut tex_view: VkImageView = VK_NULL_HANDLE;
    let mut sampler: VkSampler = VK_NULL_HANDLE;
    let mut vert_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut frag_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut cmp_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut gfx_set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut gfx_pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
    let mut cmp_set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut cmp_pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
    let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
    let mut gfx_pipeline: VkPipeline = VK_NULL_HANDLE;
    let mut cmp_pipeline: VkPipeline = VK_NULL_HANDLE;
    let mut gpu_exec_time_us = 0u64;

    let write_mem = |mem: u64, src: &[u8], label: &str| -> Result<(), RexsError> {
        if src.is_empty() {
            return Ok(());
        }
        unsafe {
            let mut p: *mut c_void = ptr::null_mut();
            if (dfns.map_memory)(dev, mem, 0, src.len() as u64, 0, &mut p) != VK_SUCCESS {
                return Err(RexsError::new(
                    ErrorKind::BackendFailure,
                    "rhi::cmd_translate",
                    format!("vkMapMemory failed for {label}"),
                ));
            }
            ptr::copy_nonoverlapping(src.as_ptr(), p.cast(), src.len());
            (dfns.unmap_memory)(dev, mem);
        }
        Ok(())
    };

    let exec_res = (|| -> Result<(Vec<u8>, u32, Vec<f32>), RexsError> {
        let vb_raw = unsafe {
            std::slice::from_raw_parts(
                assets.vertices.as_ptr().cast::<u8>(),
                std::mem::size_of_val(assets.vertices),
            )
        };
        let ib_raw = unsafe {
            std::slice::from_raw_parts(
                assets.indices.as_ptr().cast::<u8>(),
                std::mem::size_of_val(assets.indices),
            )
        };
        let cmp_raw = unsafe {
            std::slice::from_raw_parts(
                assets.compute_input_f32.as_ptr().cast::<u8>(),
                std::mem::size_of_val(assets.compute_input_f32),
            )
        };
        write_mem(vb_up_mem, vb_raw, "vertex upload")?;
        write_mem(ib_up_mem, ib_raw, "index upload")?;
        write_mem(ubo_mem, assets.uniform_bytes, "UBO")?;
        write_mem(cmp_in_up_mem, cmp_raw, "compute input upload")?;

        let create_view =
            |image: VkImage, format: u32, aspect_mask: VkFlags| -> Result<VkImageView, RexsError> {
                let info = VkImageViewCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    image,
                    view_type: VK_IMAGE_VIEW_TYPE_2D,
                    format,
                    components: [0, 0, 0, 0],
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                let mut view: VkImageView = VK_NULL_HANDLE;
                let res = unsafe { (dfns.create_image_view)(dev, &info, ptr::null(), &mut view) };
                if res != VK_SUCCESS {
                    return Err(RexsError::new(
                        ErrorKind::BackendFailure,
                        "rhi::cmd_translate",
                        format!("vkCreateImageView failed: {res}"),
                    ));
                }
                Ok(view)
            };

        color_view = create_view(
            color_img,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        depth_view = create_view(depth_img, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT)?;
        tex_view = create_view(
            small_tex.image,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;

        let samp_info = VkSamplerCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            mag_filter: VK_FILTER_LINEAR,
            min_filter: VK_FILTER_LINEAR,
            mipmap_mode: VK_SAMPLER_MIPMAP_MODE_NEAREST,
            address_mode_u: VK_SAMPLER_ADDRESS_MODE_REPEAT,
            address_mode_v: VK_SAMPLER_ADDRESS_MODE_REPEAT,
            address_mode_w: VK_SAMPLER_ADDRESS_MODE_REPEAT,
            mip_lod_bias: 0.0,
            anisotropy_enable: 0,
            max_anisotropy: 1.0,
            compare_enable: 0,
            compare_op: 0,
            min_lod: 0.0,
            max_lod: 0.0,
            border_color: 0,
            unnormalized_coordinates: 0,
        };
        if unsafe { (vk_fns.create_sampler)(dev, &samp_info, ptr::null(), &mut sampler) }
            != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::cmd_translate",
                "vkCreateSampler failed",
            ));
        }

        let create_shader = |words: &[u32], out: &mut VkShaderModule| -> Result<(), RexsError> {
            let info = VkShaderModuleCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                code_size: words.len() * 4,
                p_code: words.as_ptr(),
            };
            if unsafe { (dfns.create_shader_module)(dev, &info, ptr::null(), out) } != VK_SUCCESS {
                return Err(RexsError::new(
                    ErrorKind::BackendFailure,
                    "rhi::cmd_translate",
                    "vkCreateShaderModule failed",
                ));
            }
            Ok(())
        };
        create_shader(assets.vert_spirv_words, &mut vert_mod)?;
        create_shader(assets.frag_spirv_words, &mut frag_mod)?;
        if let Some(cmp_words) = assets.compute_spirv_words {
            create_shader(cmp_words, &mut cmp_mod)?;
        }

        // Graphics descriptor set layout: binding 0 = sampled image, binding 1 = sampler
        let gfx_bindings = [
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
        let gfx_dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 2,
            p_bindings: gfx_bindings.as_ptr(),
        };
        if unsafe {
            (vk_fns.create_descriptor_set_layout)(
                dev,
                &gfx_dsl_info,
                ptr::null(),
                &mut gfx_set_layout,
            )
        } != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::cmd_translate",
                "vkCreateDescriptorSetLayout(gfx) failed",
            ));
        }

        let gfx_pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &gfx_set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        if unsafe {
            (dfns.create_pipeline_layout)(dev, &gfx_pl_info, ptr::null(), &mut gfx_pipe_layout)
        } != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::cmd_translate",
                "vkCreatePipelineLayout(gfx) failed",
            ));
        }

        // Compute descriptor set layout: binding 0 = UBO, binding 1 = input SSBO, binding 2 = output SSBO
        let cmp_bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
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
            VkDescriptorSetLayoutBinding {
                binding: 2,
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
            binding_count: 3,
            p_bindings: cmp_bindings.as_ptr(),
        };
        if unsafe {
            (vk_fns.create_descriptor_set_layout)(
                dev,
                &cmp_dsl_info,
                ptr::null(),
                &mut cmp_set_layout,
            )
        } != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::cmd_translate",
                "vkCreateDescriptorSetLayout(cmp) failed",
            ));
        }

        let cmp_pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &cmp_set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        if unsafe {
            (dfns.create_pipeline_layout)(dev, &cmp_pl_info, ptr::null(), &mut cmp_pipe_layout)
        } != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::cmd_translate",
                "vkCreatePipelineLayout(cmp) failed",
            ));
        }

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 1,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 2,
            },
        ];
        let dp_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 2,
            pool_size_count: 4,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        if unsafe { (vk_fns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut desc_pool) }
            != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::cmd_translate",
                "vkCreateDescriptorPool failed",
            ));
        }

        let set_layouts = [gfx_set_layout, cmp_set_layout];
        let alloc_ds = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 2,
            p_set_layouts: set_layouts.as_ptr(),
        };
        let mut desc_sets = [VK_NULL_HANDLE; 2];
        if unsafe { (vk_fns.allocate_descriptor_sets)(dev, &alloc_ds, desc_sets.as_mut_ptr()) }
            != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::cmd_translate",
                "vkAllocateDescriptorSets failed",
            ));
        }
        let gfx_desc_set = desc_sets[0];
        let cmp_desc_set = desc_sets[1];

        let img_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view: tex_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let samp_desc_info = VkDescriptorImageInfo {
            sampler,
            image_view: 0,
            image_layout: 0,
        };
        let ubo_info = VkDescriptorBufferInfo {
            buffer: ubo_buf,
            offset: 0,
            range: ubo_bytes,
        };
        let cmp_in_info = VkDescriptorBufferInfo {
            buffer: cmp_in_gpu,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let cmp_out_info = VkDescriptorBufferInfo {
            buffer: cmp_out_gpu,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let writes = [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: gfx_desc_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: &img_info,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: gfx_desc_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                p_image_info: &samp_desc_info,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_desc_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &ubo_info,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_desc_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &cmp_in_info,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_desc_set,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &cmp_out_info,
                p_texel_buffer_view: ptr::null(),
            },
        ];
        unsafe { (vk_fns.update_descriptor_sets)(dev, 5, writes.as_ptr(), 0, ptr::null()) };

        let entry = b"main\0";
        let stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: vert_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: frag_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
        ];
        let binding_desc = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<Vertex3d>() as u32,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let attr_descs = [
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
        let vertex_input = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &binding_desc,
            vertex_attribute_description_count: 3,
            p_vertex_attribute_descriptions: attr_descs.as_ptr(),
        };
        let input_assembly = VkPipelineInputAssemblyStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart_enable: 0,
        };
        let viewport_state = VkPipelineViewportStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            viewport_count: 1,
            p_viewports: ptr::null(),
            scissor_count: 1,
            p_scissors: ptr::null(),
        };
        let raster = VkPipelineRasterizationStateCreateInfo {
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
        let multisample = VkPipelineMultisampleStateCreateInfo {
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
        let depth_stencil = VkPipelineDepthStencilStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_test_enable: VK_TRUE,
            depth_write_enable: VK_TRUE,
            depth_compare_op: VK_COMPARE_OP_LESS,
            depth_bounds_test_enable: 0,
            stencil_test_enable: 0,
            front: VkStencilOpState::default(),
            back: VkStencilOpState::default(),
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
        };
        let blend_attach = VkPipelineColorBlendAttachmentState {
            blend_enable: 0,
            src_color_blend_factor: 1,
            dst_color_blend_factor: 0,
            color_blend_op: 0,
            src_alpha_blend_factor: 1,
            dst_alpha_blend_factor: 0,
            alpha_blend_op: 0,
            color_write_mask: VK_COLOR_COMPONENT_ALL,
        };
        let blend_state = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: 0,
            logic_op: 0,
            attachment_count: 1,
            p_attachments: &blend_attach,
            blend_constants: [0.0; 4],
        };
        let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let dyn_state_info = VkPipelineDynamicStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            dynamic_state_count: 2,
            p_dynamic_states: dyn_states.as_ptr(),
        };
        let color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        let dyn_ren_info = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachment_formats: &color_fmt,
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let pipe_info = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const dyn_ren_info).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: stages.as_ptr(),
            p_vertex_input_state: &vertex_input,
            p_input_assembly_state: &input_assembly,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &viewport_state,
            p_rasterization_state: &raster,
            p_multisample_state: &multisample,
            p_depth_stencil_state: (&raw const depth_stencil).cast(),
            p_color_blend_state: &blend_state,
            p_dynamic_state: &dyn_state_info,
            layout: gfx_pipe_layout,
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
                &pipe_info,
                ptr::null(),
                &mut gfx_pipeline,
            )
        } != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::cmd_translate",
                "vkCreateGraphicsPipelines failed",
            ));
        }

        if cmp_mod != VK_NULL_HANDLE {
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
                    p_name: entry.as_ptr(),
                    p_specialization_info: ptr::null(),
                },
                layout: cmp_pipe_layout,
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
                return Err(RexsError::new(
                    ErrorKind::BackendFailure,
                    "rhi::cmd_translate",
                    "vkCreateComputePipelines failed",
                ));
            }
        }

        // Map guest buffer/image IDs to live Vulkan handles
        let map_vk_buffer = |id: GuestBufferId| -> VkBuffer {
            match cmd_list.buffers.get(&id).map(|d| d.role) {
                Some(GuestBufferRole::Vertex) => vb_gpu,
                Some(GuestBufferRole::Index) => ib_gpu,
                Some(GuestBufferRole::Uniform) => ubo_buf,
                Some(GuestBufferRole::ComputeInput) => cmp_in_gpu,
                Some(GuestBufferRole::ComputeOutput | GuestBufferRole::IndirectArgs) => cmp_out_gpu,
                None => VK_NULL_HANDLE,
            }
        };
        let map_vk_image = |id: GuestImageId| -> VkImage {
            match cmd_list.images.get(&id).map(|d| d.role) {
                Some(GuestImageRole::ColorTarget) => color_img,
                Some(GuestImageRole::DepthTarget) => depth_img,
                Some(GuestImageRole::Sampled2d) => small_tex.image,
                None => VK_NULL_HANDLE,
            }
        };

        // Record staging copies + exact lowered guest command schedule into VkCommandBuffer!
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(cmd, vb_up, vb_gpu, 1, &[0, 0, vb_bytes]);
            (dfns.cmd_copy_buffer)(cmd, ib_up, ib_gpu, 1, &[0, 0, ib_bytes]);
            if !assets.compute_input_f32.is_empty() {
                (dfns.cmd_copy_buffer)(cmd, cmp_in_up, cmp_in_gpu, 1, &[0, 0, cmp_bytes]);
            }
        }

        for op in &schedule.lowered_ops {
            match op {
                LoweredCommand::PipelineBarrierBatch(barriers) => {
                    let mut src_stages: VkFlags = 0;
                    let mut dst_stages: VkFlags = 0;
                    let mut buf_barriers = Vec::new();
                    let mut img_barriers = Vec::new();
                    for b in barriers {
                        let (old_layout, s_stage, s_access) = b.before.to_vk_layout_stage_access();
                        let (new_layout, d_stage, d_access) = b.after.to_vk_layout_stage_access();
                        src_stages |= s_stage;
                        dst_stages |= d_stage;
                        match b.target {
                            GuestResourceTarget::Buffer { id, offset, size } => {
                                let vk_buf = map_vk_buffer(id);
                                if vk_buf != VK_NULL_HANDLE {
                                    buf_barriers.push(VkBufferMemoryBarrier {
                                        s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                        p_next: ptr::null(),
                                        src_access_mask: s_access,
                                        dst_access_mask: d_access,
                                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                        buffer: vk_buf,
                                        offset,
                                        size,
                                    });
                                }
                            }
                            GuestResourceTarget::Image { id, is_depth } => {
                                let vk_img = map_vk_image(id);
                                if vk_img != VK_NULL_HANDLE {
                                    img_barriers.push(VkImageMemoryBarrier {
                                        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                        p_next: ptr::null(),
                                        src_access_mask: s_access,
                                        dst_access_mask: d_access,
                                        old_layout,
                                        new_layout,
                                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                        image: vk_img,
                                        subresource_range: VkImageSubresourceRange {
                                            aspect_mask: if is_depth {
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
                    }
                    if !buf_barriers.is_empty() || !img_barriers.is_empty() {
                        unsafe {
                            (dfns.cmd_pipeline_barrier)(
                                cmd,
                                src_stages.max(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT),
                                dst_stages.max(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT),
                                0,
                                0,
                                ptr::null(),
                                buf_barriers.len() as u32,
                                buf_barriers.as_ptr(),
                                img_barriers.len() as u32,
                                img_barriers.as_ptr(),
                            );
                        }
                    }
                }
                LoweredCommand::BeginRenderPass {
                    depth_target,
                    clear_color,
                    clear_depth,
                    width: rp_w,
                    height: rp_h,
                    ..
                } => {
                    let color_attach = VkRenderingAttachmentInfo {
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
                                float32: *clear_color,
                            },
                        },
                    };
                    let depth_attach = VkRenderingAttachmentInfo {
                        s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                        p_next: ptr::null(),
                        image_view: depth_view,
                        image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        resolve_mode: 0,
                        resolve_image_view: VK_NULL_HANDLE,
                        resolve_image_layout: 0,
                        load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                        store_op: VK_ATTACHMENT_STORE_OP_STORE,
                        clear_value: VkClearValue {
                            depth_stencil: [clear_depth.to_bits(), 0],
                        },
                    };
                    let ren_info = VkRenderingInfo {
                        s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                        p_next: ptr::null(),
                        flags: 0,
                        render_area: VkRect2D {
                            offset: [0, 0],
                            extent: [*rp_w, *rp_h],
                        },
                        layer_count: 1,
                        view_mask: 0,
                        color_attachment_count: 1,
                        p_color_attachments: &color_attach,
                        p_depth_attachment: if depth_target.is_some() {
                            (&raw const depth_attach).cast()
                        } else {
                            ptr::null()
                        },
                        p_stencil_attachment: ptr::null(),
                    };
                    unsafe { (dfns.cmd_begin_rendering)(cmd, &ren_info) };
                }
                LoweredCommand::BindGraphicsPipeline(_) => unsafe {
                    (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipeline);
                    (vk_fns.cmd_bind_descriptor_sets)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                        gfx_pipe_layout,
                        0,
                        1,
                        &gfx_desc_set,
                        0,
                        ptr::null(),
                    );
                },
                LoweredCommand::BindComputePipeline(_) => unsafe {
                    (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cmp_pipeline);
                    (vk_fns.cmd_bind_descriptor_sets)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        cmp_pipe_layout,
                        0,
                        1,
                        &cmp_desc_set,
                        0,
                        ptr::null(),
                    );
                },
                LoweredCommand::BindVertexBuffer {
                    slot,
                    buffer,
                    offset,
                    ..
                } => {
                    let vk_buf = map_vk_buffer(*buffer);
                    let off = *offset as VkDeviceSize;
                    unsafe { (dfns.cmd_bind_vertex_buffers)(cmd, *slot, 1, &vk_buf, &off) };
                }
                LoweredCommand::BindIndexBuffer { buffer, offset, .. } => {
                    let vk_buf = map_vk_buffer(*buffer);
                    unsafe {
                        (dfns.cmd_bind_index_buffer)(
                            cmd,
                            vk_buf,
                            *offset as VkDeviceSize,
                            VK_INDEX_TYPE_UINT16,
                        );
                    }
                }
                LoweredCommand::BindUniformBuffer { .. }
                | LoweredCommand::BindStorageBuffer { .. }
                | LoweredCommand::BindTexture2d { .. } => {
                    // Descriptor sets are updated and bound at pipeline bind points above.
                }
                LoweredCommand::SetViewportScissor {
                    x,
                    y,
                    width: vw,
                    height: vh,
                    min_depth,
                    max_depth,
                    scissor_x,
                    scissor_y,
                    scissor_w,
                    scissor_h,
                } => {
                    let vp = VkViewport {
                        x: *x,
                        y: *y,
                        width: *vw,
                        height: *vh,
                        min_depth: *min_depth,
                        max_depth: *max_depth,
                    };
                    let sc = VkRect2D {
                        offset: [*scissor_x, *scissor_y],
                        extent: [*scissor_w, *scissor_h],
                    };
                    unsafe {
                        (dfns.cmd_set_viewport)(cmd, 0, 1, &vp);
                        (dfns.cmd_set_scissor)(cmd, 0, 1, &sc);
                    }
                }
                LoweredCommand::DrawIndexed {
                    index_count,
                    instance_count,
                    first_index,
                    vertex_offset,
                    first_instance,
                } => unsafe {
                    (dfns.cmd_draw_indexed)(
                        cmd,
                        *index_count,
                        *instance_count,
                        *first_index,
                        *vertex_offset,
                        *first_instance,
                    );
                },
                LoweredCommand::DrawIndexedIndirect {
                    indirect_buffer,
                    offset,
                    draw_count,
                    stride,
                } => {
                    let vk_buf = map_vk_buffer(*indirect_buffer);
                    unsafe {
                        (vk_fns.cmd_draw_indexed_indirect)(
                            cmd,
                            vk_buf,
                            *offset as VkDeviceSize,
                            *draw_count,
                            *stride,
                        );
                    }
                }
                LoweredCommand::DispatchCompute {
                    group_count_x,
                    group_count_y,
                    group_count_z,
                } => unsafe {
                    (vk_fns.cmd_dispatch)(cmd, *group_count_x, *group_count_y, *group_count_z);
                },
                LoweredCommand::EndRenderPass => unsafe {
                    (dfns.cmd_end_rendering)(cmd);
                },
            }
        }

        // Transition color attachment -> TransferSrc and copy compute output to readback
        let to_src = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
            old_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image: color_img,
            subresource_range: VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        unsafe {
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &to_src,
            );
            if schedule.compute_dispatch_count > 0 && !assets.compute_input_f32.is_empty() {
                let cmp_to_xfer = VkBufferMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: cmp_out_gpu,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                };
                (dfns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    0,
                    ptr::null(),
                    1,
                    &cmp_to_xfer,
                    0,
                    ptr::null(),
                );
                (dfns.cmd_copy_buffer)(cmd, cmp_out_gpu, cmp_rb_buf, 1, &[0, 0, cmp_bytes]);
                let cmp_to_host = VkBufferMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: cmp_rb_buf,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                };
                (dfns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0,
                    0,
                    ptr::null(),
                    1,
                    &cmp_to_host,
                    0,
                    ptr::null(),
                );
            }
        }

        let gpu_start = Instant::now();
        let sub_res = vk_dev.submit_and_wait(cmd);
        gpu_exec_time_us = gpu_start.elapsed().as_micros().max(1) as u64;
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub_res?;

        let mut compute_out_f32 = Vec::new();
        if schedule.compute_dispatch_count > 0 && !assets.compute_input_f32.is_empty() {
            let mut p: *mut c_void = ptr::null_mut();
            if unsafe { (dfns.map_memory)(dev, cmp_rb_mem, 0, cmp_bytes, 0, &mut p) } != VK_SUCCESS
                || p.is_null()
            {
                return Err(RexsError::new(
                    ErrorKind::BackendFailure,
                    "rhi::cmd_translate",
                    "vkMapMemory(compute readback) failed",
                ));
            }
            let bytes = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), cmp_bytes as usize) };
            for ch in bytes.chunks_exact(4) {
                compute_out_f32.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            unsafe { (dfns.unmap_memory)(dev, cmp_rb_mem) };
        }

        // Bounded <= 4 MiB HOST_CACHED chunked readback
        let mut fb_out = Vec::with_capacity(fb_bytes as usize);
        let mut chunks = 0u32;
        let mut y_off = 0u32;
        while y_off < height {
            let rows = (height - y_off).min(M4_3D_READBACK_CHUNK_ROWS);
            let this_bytes = u64::from(width) * u64::from(rows) * 4;
            allocator.begin_frame();
            allocator.submit_readback(&gpu_placed, &rb_handle, this_bytes, recorder)?;

            let rb_cmd = vk_dev.alloc_and_begin_cmd()?;
            let copy_region = VkBufferImageCopy {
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
            let to_host = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: rb_buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            unsafe {
                (dfns.cmd_copy_image_to_buffer)(
                    rb_cmd,
                    color_img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    rb_buf,
                    1,
                    &copy_region,
                );
                (dfns.cmd_pipeline_barrier)(
                    rb_cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0,
                    0,
                    ptr::null(),
                    1,
                    &to_host,
                    0,
                    ptr::null(),
                );
            }
            let rb_sub = vk_dev.submit_and_wait(rb_cmd);
            unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &rb_cmd) };
            rb_sub?;

            let mut mapped: *mut c_void = ptr::null_mut();
            if unsafe { (dfns.map_memory)(dev, rb_mem, 0, this_bytes, 0, &mut mapped) }
                != VK_SUCCESS
                || mapped.is_null()
            {
                return Err(RexsError::new(
                    ErrorKind::BackendFailure,
                    "rhi::cmd_translate",
                    "vkMapMemory(color readback) failed",
                ));
            }
            let slice =
                unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), this_bytes as usize) };
            fb_out.extend_from_slice(slice);
            unsafe { (dfns.unmap_memory)(dev, rb_mem) };

            y_off += rows;
            chunks += 1;
        }

        Ok((fb_out, chunks, compute_out_f32))
    })();

    unsafe {
        if cmp_pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, cmp_pipeline, ptr::null());
        }
        if gfx_pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, gfx_pipeline, ptr::null());
        }
        if desc_pool != VK_NULL_HANDLE {
            (vk_fns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        if cmp_pipe_layout != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, cmp_pipe_layout, ptr::null());
        }
        if gfx_pipe_layout != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, gfx_pipe_layout, ptr::null());
        }
        if cmp_set_layout != VK_NULL_HANDLE {
            (vk_fns.destroy_descriptor_set_layout)(dev, cmp_set_layout, ptr::null());
        }
        if gfx_set_layout != VK_NULL_HANDLE {
            (vk_fns.destroy_descriptor_set_layout)(dev, gfx_set_layout, ptr::null());
        }
        if cmp_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, cmp_mod, ptr::null());
        }
        if frag_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, frag_mod, ptr::null());
        }
        if vert_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, vert_mod, ptr::null());
        }
        if sampler != VK_NULL_HANDLE {
            (vk_fns.destroy_sampler)(dev, sampler, ptr::null());
        }
        if tex_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, tex_view, ptr::null());
        }
        if depth_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, depth_view, ptr::null());
        }
        if color_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, color_view, ptr::null());
        }
        for (buf, mem) in [
            (rb_buf, rb_mem),
            (cmp_rb_buf, cmp_rb_mem),
            (cmp_out_gpu, cmp_out_gpu_mem),
            (cmp_in_gpu, cmp_in_gpu_mem),
            (cmp_in_up, cmp_in_up_mem),
            (ubo_buf, ubo_mem),
            (ib_gpu, ib_gpu_mem),
            (ib_up, ib_up_mem),
            (vb_gpu, vb_gpu_mem),
            (vb_up, vb_up_mem),
        ] {
            (dfns.destroy_buffer)(dev, buf, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }
        (dfns.destroy_image)(dev, depth_img, ptr::null());
        (dfns.free_memory)(dev, depth_mem, ptr::null());
        (dfns.destroy_image)(dev, color_img, ptr::null());
        (dfns.free_memory)(dev, color_mem, ptr::null());
    }
    let _ = streaming.free_small_texture(small_tex.id, recorder);
    let _ = allocator.free_dma_buffer(rb_handle.id, recorder);
    let _ = allocator.release_placed(gpu_placed.id, 1, recorder);

    let (fb, readback_chunks, compute_out_f32) = exec_res?;
    let total_wall_time_us = wall_start.elapsed().as_micros().max(1) as u64;

    let (ref_fb, _ref_z, covered_pixels) = reference_3d_scene_with_mesh_rgba8(
        width,
        height,
        assets.tex_width,
        assets.tex_height,
        assets.tex_rgba8,
        assets.vertices,
        assets.indices,
    );
    let ssim = compute_ssim_rgba8(&fb, &ref_fb, width, height);
    let (diff_pixels, max_channel_diff) = diff_rgba8(&fb, &ref_fb);
    let depth_occlusion_inversions = check_depth_occlusion_inversions(&fb, &ref_fb, width, height);

    let mut compute_diff_elements = 0usize;
    let compute_verified_elements = assets.expected_compute_output_f32.len();
    for (&got, &exp) in compute_out_f32
        .iter()
        .zip(assets.expected_compute_output_f32.iter())
    {
        if got.to_bits() != exp.to_bits() {
            compute_diff_elements += 1;
        }
    }

    let fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&fb));
    let sha256_hex_val = sha256_hex(&fb);
    let ref_sha256_hex = sha256_hex(&ref_fb);

    if let Some(rec) = recorder {
        let gpu_ms = (gpu_exec_time_us as f64 / 1000.0).max(0.05);
        rec.record_frame_sample(gpu_ms, total_wall_time_us, gpu_exec_time_us, 1, 0);
        rec.record_visual_hash("vulkan_cmd_translate_3d", 0, &fnv1a_64_hex);
        let mut fields = BTreeMap::new();
        fields.insert("ssim".to_owned(), TelemetryValue::F64(ssim));
        fields.insert(
            "draw_calls".to_owned(),
            TelemetryValue::U64(schedule.draw_call_count as u64),
        );
        fields.insert(
            "compute_dispatches".to_owned(),
            TelemetryValue::U64(schedule.compute_dispatch_count as u64),
        );
        fields.insert(
            "raw_barriers".to_owned(),
            TelemetryValue::U64(schedule.raw_barrier_count as u64),
        );
        fields.insert(
            "emitted_barriers".to_owned(),
            TelemetryValue::U64(schedule.emitted_barrier_count as u64),
        );
        fields.insert(
            "coalesced_barriers".to_owned(),
            TelemetryValue::U64(schedule.coalesced_barrier_count as u64),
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
            "vulkan.cmd_translate",
            Some(gpu_exec_time_us),
            format!(
                "GuestCommandList->Vulkan1.4: draws={} cmp={} barriers={}->{} (coalesced={}) SSIM={ssim:.6} inversions={depth_occlusion_inversions}",
                schedule.draw_call_count,
                schedule.compute_dispatch_count,
                schedule.raw_barrier_count,
                schedule.emitted_barrier_count,
                schedule.coalesced_barrier_count
            ),
            fields,
        );
    }

    Ok(CmdTranslateRunResult {
        width,
        height,
        ssim,
        diff_pixels,
        max_channel_diff,
        depth_occlusion_inversions,
        covered_pixels,
        raw_barriers: schedule.raw_barrier_count,
        emitted_barriers: schedule.emitted_barrier_count,
        coalesced_barriers: schedule.coalesced_barrier_count,
        barrier_batches_emitted: schedule.barrier_batches_emitted,
        barrier_validation_errors: 0,
        draw_calls: schedule.draw_call_count,
        compute_dispatches: schedule.compute_dispatch_count,
        render_passes: schedule.render_pass_count,
        compute_verified_elements,
        compute_diff_elements,
        readback_chunks,
        readback_chunk_bytes: chunk_bytes,
        small_tex_saved_alignment_bytes: small_tex.saved_alignment_bytes,
        gpu_exec_time_us,
        total_wall_time_us,
        fnv1a_64_hex,
        sha256_hex: sha256_hex_val,
        ref_sha256_hex,
        framebuffer_rgba8: fb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_valid_list() -> GuestCommandList {
        let mut list = GuestCommandList::new();
        list.register_buffer(
            GuestBufferId(1),
            GuestBufferDesc {
                size_bytes: 1024,
                element_count: 15,
                stride_bytes: 40,
                role: GuestBufferRole::Vertex,
                initial_state: GuestResourceState::CopyDst,
            },
        );
        list.register_buffer(
            GuestBufferId(2),
            GuestBufferDesc {
                size_bytes: 256,
                element_count: 21,
                stride_bytes: 2,
                role: GuestBufferRole::Index,
                initial_state: GuestResourceState::CopyDst,
            },
        );
        list.register_image(
            GuestImageId(1),
            GuestImageDesc {
                width: 1280,
                height: 720,
                role: GuestImageRole::ColorTarget,
                initial_state: GuestResourceState::Undefined,
            },
        );
        list.register_image(
            GuestImageId(2),
            GuestImageDesc {
                width: 1280,
                height: 720,
                role: GuestImageRole::DepthTarget,
                initial_state: GuestResourceState::Undefined,
            },
        );
        list.register_pipeline(
            GuestPipelineId(1),
            GuestPipelineDesc {
                kind: GuestPipelineKind::Graphics,
            },
        );
        list
    }

    #[test]
    fn coalesces_redundant_and_chained_barriers_into_single_batch() {
        let mut list = sample_valid_list();
        // Chained buffer transition (CopyDst -> ShaderRead -> VertexBuffer) + redundant no-op
        list.push(GuestCommand::ResourceBarrier(vec![
            GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: GuestBufferId(1),
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                before: GuestResourceState::CopyDst,
                after: GuestResourceState::ShaderRead,
            },
            GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: GuestBufferId(2),
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                before: GuestResourceState::CopyDst,
                after: GuestResourceState::IndexBuffer,
            },
        ]));
        list.push(GuestCommand::ResourceBarrier(vec![
            GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: GuestBufferId(1),
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                before: GuestResourceState::ShaderRead,
                after: GuestResourceState::VertexBuffer,
            },
            GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: GuestBufferId(2),
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                before: GuestResourceState::IndexBuffer,
                after: GuestResourceState::IndexBuffer,
            },
            GuestBarrier {
                target: GuestResourceTarget::Image {
                    id: GuestImageId(1),
                    is_depth: false,
                },
                before: GuestResourceState::Undefined,
                after: GuestResourceState::ColorAttachment,
            },
            GuestBarrier {
                target: GuestResourceTarget::Image {
                    id: GuestImageId(2),
                    is_depth: true,
                },
                before: GuestResourceState::Undefined,
                after: GuestResourceState::DepthAttachment,
            },
        ]));
        list.push(GuestCommand::BeginRenderPass {
            color_target: GuestImageId(1),
            depth_target: Some(GuestImageId(2)),
            clear_color: [0.06, 0.08, 0.14, 1.0],
            clear_depth: 1.0,
            width: 1280,
            height: 720,
        });
        list.push(GuestCommand::BindGraphicsPipeline(GuestPipelineId(1)));
        list.push(GuestCommand::SetViewportScissor {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
            scissor_x: 0,
            scissor_y: 0,
            scissor_w: 1280,
            scissor_h: 720,
        });
        list.push(GuestCommand::BindVertexBuffer {
            slot: 0,
            buffer: GuestBufferId(1),
            offset: 0,
            vertex_count: 15,
            stride_bytes: 40,
        });
        list.push(GuestCommand::BindIndexBuffer {
            buffer: GuestBufferId(2),
            offset: 0,
            index_count: 21,
        });
        list.push(GuestCommand::DrawIndexed {
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        });
        list.push(GuestCommand::EndRenderPass);

        let sched = validate_and_lower_command_list(&list).expect("valid schedule");
        assert_eq!(sched.raw_barrier_count, 6);
        assert_eq!(sched.emitted_barrier_count, 4);
        assert_eq!(sched.coalesced_barrier_count, 2);
        assert_eq!(sched.barrier_batches_emitted, 1);
        assert_eq!(sched.draw_call_count, 1);
    }

    #[test]
    fn rejects_missing_barriers_oob_draws_and_unclosed_render_passes() {
        // 1. Missing barrier before BeginRenderPass
        let mut missing_barrier = sample_valid_list();
        missing_barrier.push(GuestCommand::BeginRenderPass {
            color_target: GuestImageId(1),
            depth_target: None,
            clear_color: [0.0; 4],
            clear_depth: 1.0,
            width: 1280,
            height: 720,
        });
        missing_barrier.push(GuestCommand::EndRenderPass);
        assert!(validate_and_lower_command_list(&missing_barrier).is_err());

        // 2. Mismatched barrier before state
        let mut wrong_before = sample_valid_list();
        wrong_before.push(GuestCommand::ResourceBarrier(vec![GuestBarrier {
            target: GuestResourceTarget::Image {
                id: GuestImageId(1),
                is_depth: false,
            },
            before: GuestResourceState::ShaderRead,
            after: GuestResourceState::ColorAttachment,
        }]));
        assert!(validate_and_lower_command_list(&wrong_before).is_err());

        // 3. Unclosed render pass
        let mut unclosed = sample_valid_list();
        unclosed.push(GuestCommand::ResourceBarrier(vec![GuestBarrier {
            target: GuestResourceTarget::Image {
                id: GuestImageId(1),
                is_depth: false,
            },
            before: GuestResourceState::Undefined,
            after: GuestResourceState::ColorAttachment,
        }]));
        unclosed.push(GuestCommand::BeginRenderPass {
            color_target: GuestImageId(1),
            depth_target: None,
            clear_color: [0.0; 4],
            clear_depth: 1.0,
            width: 1280,
            height: 720,
        });
        assert!(validate_and_lower_command_list(&unclosed).is_err());

        // 4. Out-of-bounds DrawIndexed
        let mut oob = sample_valid_list();
        oob.push(GuestCommand::ResourceBarrier(vec![
            GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: GuestBufferId(1),
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                before: GuestResourceState::CopyDst,
                after: GuestResourceState::VertexBuffer,
            },
            GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: GuestBufferId(2),
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                before: GuestResourceState::CopyDst,
                after: GuestResourceState::IndexBuffer,
            },
            GuestBarrier {
                target: GuestResourceTarget::Image {
                    id: GuestImageId(1),
                    is_depth: false,
                },
                before: GuestResourceState::Undefined,
                after: GuestResourceState::ColorAttachment,
            },
        ]));
        oob.push(GuestCommand::BeginRenderPass {
            color_target: GuestImageId(1),
            depth_target: None,
            clear_color: [0.0; 4],
            clear_depth: 1.0,
            width: 1280,
            height: 720,
        });
        oob.push(GuestCommand::BindGraphicsPipeline(GuestPipelineId(1)));
        oob.push(GuestCommand::SetViewportScissor {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
            scissor_x: 0,
            scissor_y: 0,
            scissor_w: 1280,
            scissor_h: 720,
        });
        oob.push(GuestCommand::BindVertexBuffer {
            slot: 0,
            buffer: GuestBufferId(1),
            offset: 0,
            vertex_count: 15,
            stride_bytes: 40,
        });
        oob.push(GuestCommand::BindIndexBuffer {
            buffer: GuestBufferId(2),
            offset: 0,
            index_count: 21,
        });
        oob.push(GuestCommand::DrawIndexed {
            index_count: 6,
            instance_count: 1,
            first_index: 18,
            vertex_offset: 0,
            first_instance: 0,
        });
        oob.push(GuestCommand::EndRenderPass);
        assert!(validate_and_lower_command_list(&oob).is_err());
    }

    #[test]
    fn validates_and_lowers_draw_indexed_indirect_with_compute_barrier() {
        let mut list = sample_valid_list();
        list.register_buffer(
            GuestBufferId(3),
            GuestBufferDesc {
                size_bytes: 64,
                element_count: 16,
                stride_bytes: 4,
                role: GuestBufferRole::IndirectArgs,
                initial_state: GuestResourceState::Undefined,
            },
        );
        list.register_pipeline(
            GuestPipelineId(2),
            GuestPipelineDesc {
                kind: GuestPipelineKind::Compute,
            },
        );
        list.push(GuestCommand::ResourceBarrier(vec![GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: GuestBufferId(3),
                offset: 0,
                size: 64,
            },
            before: GuestResourceState::Undefined,
            after: GuestResourceState::StorageReadWrite,
        }]));
        list.push(GuestCommand::BindComputePipeline(GuestPipelineId(2)));
        list.push(GuestCommand::BindStorageBuffer {
            binding: 0,
            buffer: GuestBufferId(3),
            offset: 0,
            size_bytes: 64,
            writable: true,
        });
        list.push(GuestCommand::DispatchCompute {
            group_count_x: 1,
            group_count_y: 1,
            group_count_z: 1,
        });
        list.push(GuestCommand::ResourceBarrier(vec![
            GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: GuestBufferId(3),
                    offset: 0,
                    size: 64,
                },
                before: GuestResourceState::StorageReadWrite,
                after: GuestResourceState::IndirectBuffer,
            },
            GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: GuestBufferId(1),
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                before: GuestResourceState::CopyDst,
                after: GuestResourceState::VertexBuffer,
            },
            GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: GuestBufferId(2),
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                before: GuestResourceState::CopyDst,
                after: GuestResourceState::IndexBuffer,
            },
            GuestBarrier {
                target: GuestResourceTarget::Image {
                    id: GuestImageId(1),
                    is_depth: false,
                },
                before: GuestResourceState::Undefined,
                after: GuestResourceState::ColorAttachment,
            },
        ]));
        list.push(GuestCommand::BeginRenderPass {
            color_target: GuestImageId(1),
            depth_target: None,
            clear_color: [0.0; 4],
            clear_depth: 1.0,
            width: 1280,
            height: 720,
        });
        list.push(GuestCommand::BindGraphicsPipeline(GuestPipelineId(1)));
        list.push(GuestCommand::SetViewportScissor {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
            scissor_x: 0,
            scissor_y: 0,
            scissor_w: 1280,
            scissor_h: 720,
        });
        list.push(GuestCommand::BindVertexBuffer {
            slot: 0,
            buffer: GuestBufferId(1),
            offset: 0,
            vertex_count: 15,
            stride_bytes: 40,
        });
        list.push(GuestCommand::BindIndexBuffer {
            buffer: GuestBufferId(2),
            offset: 0,
            index_count: 21,
        });
        list.push(GuestCommand::DrawIndexedIndirect {
            indirect_buffer: GuestBufferId(3),
            offset: 0,
            draw_count: 1,
            stride: 20,
        });
        list.push(GuestCommand::DrawIndexedIndirect {
            indirect_buffer: GuestBufferId(3),
            offset: 20,
            draw_count: 1,
            stride: 20,
        });
        list.push(GuestCommand::EndRenderPass);

        let sched = validate_and_lower_command_list(&list).expect("indirect draw schedule valid");
        assert_eq!(sched.compute_dispatch_count, 1);
        assert_eq!(sched.draw_call_count, 2);
        assert_eq!(sched.render_pass_count, 1);

        // Missing IndirectBuffer barrier must fail
        let mut missing_ind_barrier = sample_valid_list();
        missing_ind_barrier.register_buffer(
            GuestBufferId(3),
            GuestBufferDesc {
                size_bytes: 64,
                element_count: 16,
                stride_bytes: 4,
                role: GuestBufferRole::IndirectArgs,
                initial_state: GuestResourceState::Undefined,
            },
        );
        missing_ind_barrier.push(GuestCommand::ResourceBarrier(vec![
            GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: GuestBufferId(1),
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                before: GuestResourceState::CopyDst,
                after: GuestResourceState::VertexBuffer,
            },
            GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: GuestBufferId(2),
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                before: GuestResourceState::CopyDst,
                after: GuestResourceState::IndexBuffer,
            },
            GuestBarrier {
                target: GuestResourceTarget::Image {
                    id: GuestImageId(1),
                    is_depth: false,
                },
                before: GuestResourceState::Undefined,
                after: GuestResourceState::ColorAttachment,
            },
        ]));
        missing_ind_barrier.push(GuestCommand::BeginRenderPass {
            color_target: GuestImageId(1),
            depth_target: None,
            clear_color: [0.0; 4],
            clear_depth: 1.0,
            width: 1280,
            height: 720,
        });
        missing_ind_barrier.push(GuestCommand::BindGraphicsPipeline(GuestPipelineId(1)));
        missing_ind_barrier.push(GuestCommand::SetViewportScissor {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
            scissor_x: 0,
            scissor_y: 0,
            scissor_w: 1280,
            scissor_h: 720,
        });
        missing_ind_barrier.push(GuestCommand::BindVertexBuffer {
            slot: 0,
            buffer: GuestBufferId(1),
            offset: 0,
            vertex_count: 15,
            stride_bytes: 40,
        });
        missing_ind_barrier.push(GuestCommand::BindIndexBuffer {
            buffer: GuestBufferId(2),
            offset: 0,
            index_count: 21,
        });
        missing_ind_barrier.push(GuestCommand::DrawIndexedIndirect {
            indirect_buffer: GuestBufferId(3),
            offset: 0,
            draw_count: 1,
            stride: 20,
        });
        missing_ind_barrier.push(GuestCommand::EndRenderPass);
        assert!(validate_and_lower_command_list(&missing_ind_barrier).is_err());
    }
}
