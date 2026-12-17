//! Low-level Vulkan FFI definitions, device function table, and D3D12/DXGI format conversions
//! used internally by [`super::D3d12VkExecutor`].

use crate::vulkan::{
    device_proc, VkBuffer, VkClearValue, VkCommandBuffer, VkDevice, VkDeviceMemory, VkDeviceSize,
    VkExtent2D, VkFence, VkFlags, VkImage, VkImageSubresourceLayers, VkImageSubresourceRange,
    VkImageView, VkPipeline, VkPipelineLayout, VkPipelineShaderStageCreateInfo, VkQueue, VkRect2D,
    VkResult, VkSemaphore, VulkanDevice, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
};
use al_core::AlError;
use std::ffi::c_void;

pub(super) type VkDescriptorSetLayout = u64;
pub(super) type VkDescriptorPool = u64;
pub(super) type VkDescriptorSet = u64;
pub(super) type VkSampler = u64;
pub(super) type VkPipelineCache = u64;
pub(super) type VkQueryPool = u64;

pub(super) const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
pub(super) const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: u32 = 17;
pub(super) const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub(super) const VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO: u32 = 31;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub(super) const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub(super) const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
pub(super) const VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT: u32 = 1_000_081_002;
pub(super) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO: u32 =
    1_000_161_000;

pub(super) const VK_INCOMPLETE: i32 = 5;

pub(super) const VK_QUERY_TYPE_OCCLUSION: u32 = 0;
pub(super) const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
pub(super) const VK_QUERY_CONTROL_PRECISE_BIT: VkFlags = 0x0000_0001;
pub(super) const VK_QUERY_RESULT_64_BIT: u32 = 0x0000_0001;
pub(super) const VK_QUERY_RESULT_WAIT_BIT: u32 = 0x0000_0002;

pub(super) const VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT: VkFlags = 0x0000_0002;
pub(super) const VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT: VkFlags = 0x0000_0002;
pub(super) const VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT: VkFlags = 0x0000_0001;
// Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkDescriptorBindingFlagBits.html
pub(super) const VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT: VkFlags = 0x0000_0004;
pub(super) const BINDLESS_DESCRIPTOR_ARRAY_CAPACITY: u32 = 128;

pub(super) const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
pub(super) const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
pub(super) const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: u32 = 3;
pub(super) const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: u32 = 6;
pub(super) const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub(super) const VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: u32 = 1_000_150_000;

pub(super) const VK_IMAGE_LAYOUT_GENERAL: u32 = 1;
pub(super) const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
pub(super) const VK_ATTACHMENT_LOAD_OP_LOAD: u32 = 0;
pub(super) const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub(super) const VK_SHADER_STAGE_GEOMETRY_BIT: VkFlags = 0x0000_0008;
pub(super) const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
pub(super) const VK_SHADER_STAGE_TASK_BIT_EXT: VkFlags = 0x0000_0040;
pub(super) const VK_SHADER_STAGE_MESH_BIT_EXT: VkFlags = 0x0000_0080;
pub(super) const VK_SHADER_STAGE_ALL_GRAPHICS: VkFlags = 0x0000_001F;
pub(super) const VK_SHADER_STAGE_ALL_RT_KHR: VkFlags = 0x0000_3F00;
pub(super) const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: VkFlags = 0x0000_2000;
pub(super) const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: VkFlags = 0x0001_0000;
pub(super) const VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT: VkFlags = 0x0004_0000;
pub(super) const VK_ACCESS_MEMORY_READ_BIT: VkFlags = 0x0000_8000;
pub(super) const VK_ACCESS_MEMORY_WRITE_BIT: VkFlags = 0x0001_0000;
pub(super) const VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT: VkFlags = 0x0010_0000;
pub(super) const VK_ACCESS_UNIFORM_READ_BIT: VkFlags = 0x0000_0008;
pub(super) const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
pub(super) const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
pub(super) const VK_ACCESS_COLOR_ATTACHMENT_READ_BIT: VkFlags = 0x0000_0080;
pub(super) const VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT: VkFlags = 0x0000_0010;
pub(super) const VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT: VkFlags = 0x0000_0100;
pub(super) const VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT: VkFlags = 0x0000_0200;
pub(super) const VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR: VkFlags = 0x0000_0400;
pub(super) const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkFlags = 0x0002_0000;
pub(super) const VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR: VkFlags =
    0x0008_0000;
pub(super) const VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR: VkFlags = 0x0010_0000;
pub(super) const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkFlags = 0x0000_0002;
pub(super) const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1_000_060_000;
pub(super) const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1_000_244_001;
pub(super) const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR: u32 =
    1_000_150_007;
pub(super) const VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT: VkFlags = 0x0000_0001;

pub(super) const VK_FORMAT_R32_UINT: u32 = 98;
pub(super) const VK_FORMAT_R32_SFLOAT: u32 = 100;
pub(super) const VK_FORMAT_R32G32B32_SFLOAT: u32 = 106;
pub(super) const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;
pub(super) const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;

pub(super) const VK_INDEX_TYPE_UINT16: u32 = 0;
pub(super) const VK_INDEX_TYPE_UINT32: u32 = 1;

pub(super) const VK_POLYGON_MODE_FILL: u32 = 0;
pub(super) const VK_POLYGON_MODE_LINE: u32 = 1;
pub(super) const VK_CULL_MODE_NONE: VkFlags = 0;
pub(super) const VK_CULL_MODE_FRONT_BIT: VkFlags = 1;
pub(super) const VK_CULL_MODE_BACK_BIT: VkFlags = 2;
pub(super) const VK_FRONT_FACE_COUNTER_CLOCKWISE: u32 = 0;
pub(super) const VK_FRONT_FACE_CLOCKWISE: u32 = 1;

pub(super) const VK_PRIMITIVE_TOPOLOGY_POINT_LIST: u32 = 0;
pub(super) const VK_PRIMITIVE_TOPOLOGY_LINE_LIST: u32 = 1;
pub(super) const VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: u32 = 2;
pub(super) const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: u32 = 4;

#[repr(C)]
pub(super) struct VkConditionalRenderingBeginInfoEXT {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: u32,
    pub descriptor_count: u32,
    pub stage_flags: VkFlags,
    pub p_immutable_samplers: *const u64,
}

#[repr(C)]
pub(super) struct VkDescriptorSetLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub binding_count: u32,
    pub p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
pub(super) struct VkDescriptorSetLayoutBindingFlagsCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub binding_count: u32,
    pub p_binding_flags: *const VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkDescriptorPoolSize {
    pub ty: u32,
    pub descriptor_count: u32,
}

#[repr(C)]
pub(super) struct VkDescriptorPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub max_sets: u32,
    pub pool_size_count: u32,
    pub p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub(super) struct VkDescriptorSetAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub descriptor_pool: VkDescriptorPool,
    pub descriptor_set_count: u32,
    pub p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
pub(super) struct VkDescriptorImageInfo {
    pub sampler: VkSampler,
    pub image_view: VkImageView,
    pub image_layout: u32,
}

#[repr(C)]
pub(super) struct VkDescriptorBufferInfo {
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub range: VkDeviceSize,
}

#[repr(C)]
pub(super) struct VkWriteDescriptorSet {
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
pub(super) struct VkSamplerCreateInfo {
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
pub(super) struct VkComputePipelineCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: VkPipelineLayout,
    pub base_pipeline_handle: VkPipeline,
    pub base_pipeline_index: i32,
}

#[repr(C)]
pub(super) struct VkPipelineCacheCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub initial_data_size: usize,
    pub p_initial_data: *const c_void,
}

#[repr(C)]
pub(super) struct VkQueryPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub query_type: u32,
    pub query_count: u32,
    pub pipeline_statistics: VkFlags,
}

#[repr(C)]
pub(super) struct VkImageCopy {
    pub src_subresource: VkImageSubresourceLayers,
    pub src_offset: [i32; 3],
    pub dst_subresource: VkImageSubresourceLayers,
    pub dst_offset: [i32; 3],
    pub extent: [u32; 3],
}

#[repr(C)]
pub(super) struct VkImageResolve {
    pub src_subresource: VkImageSubresourceLayers,
    pub src_offset: [i32; 3],
    pub dst_subresource: VkImageSubresourceLayers,
    pub dst_offset: [i32; 3],
    pub extent: [u32; 3],
}

#[repr(C)]
pub(super) struct VkClearDepthStencilValue {
    pub depth: f32,
    pub stencil: u32,
}

#[repr(C)]
pub(super) struct VkClearAttachment {
    pub aspect_mask: VkFlags,
    pub color_attachment: u32,
    pub clear_value: VkClearValue,
}

#[repr(C)]
pub(super) struct VkClearRect {
    pub rect: VkRect2D,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[repr(C)]
pub(super) struct VkMemoryBarrierRaw {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_access: VkFlags,
    pub dst_access: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkOffset3D {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkImageSubresource {
    pub aspect_mask: VkFlags,
    pub mip_level: u32,
    pub array_layer: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkSparseImageFormatProperties {
    pub aspect_mask: VkFlags,
    pub image_granularity: VkExtent3D,
    pub flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct VkSparseImageMemoryRequirements {
    pub format_properties: VkSparseImageFormatProperties,
    pub image_mip_tail_first_lod: u32,
    pub image_mip_tail_size: VkDeviceSize,
    pub image_mip_tail_offset: VkDeviceSize,
    pub image_mip_tail_stride: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkSparseMemoryBind {
    pub resource_offset: VkDeviceSize,
    pub size: VkDeviceSize,
    pub memory: VkDeviceMemory,
    pub memory_offset: VkDeviceSize,
    pub flags: VkFlags,
}

#[repr(C)]
pub(super) struct VkSparseBufferMemoryBindInfo {
    pub buffer: VkBuffer,
    pub bind_count: u32,
    pub p_binds: *const VkSparseMemoryBind,
}

#[repr(C)]
pub(super) struct VkSparseImageOpaqueMemoryBindInfo {
    pub image: VkImage,
    pub bind_count: u32,
    pub p_binds: *const VkSparseMemoryBind,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkSparseImageMemoryBind {
    pub subresource: VkImageSubresource,
    pub offset: VkOffset3D,
    pub extent: VkExtent3D,
    pub memory: VkDeviceMemory,
    pub memory_offset: VkDeviceSize,
    pub flags: VkFlags,
}

#[repr(C)]
pub(super) struct VkSparseImageMemoryBindInfo {
    pub image: VkImage,
    pub bind_count: u32,
    pub p_binds: *const VkSparseImageMemoryBind,
}

#[repr(C)]
pub(super) struct VkBindSparseInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub wait_semaphore_count: u32,
    pub p_wait_semaphores: *const VkSemaphore,
    pub buffer_bind_count: u32,
    pub p_buffer_binds: *const VkSparseBufferMemoryBindInfo,
    pub image_opaque_bind_count: u32,
    pub p_image_opaque_binds: *const VkSparseImageOpaqueMemoryBindInfo,
    pub image_bind_count: u32,
    pub p_image_binds: *const VkSparseImageMemoryBindInfo,
    pub signal_semaphore_count: u32,
    pub p_signal_semaphores: *const VkSemaphore,
}

pub(super) type FnCreateSampler = unsafe extern "system" fn(
    VkDevice,
    *const VkSamplerCreateInfo,
    *const c_void,
    *mut VkSampler,
) -> VkResult;
pub(super) type FnDestroySampler = unsafe extern "system" fn(VkDevice, VkSampler, *const c_void);
pub(super) type FnCreateDescriptorSetLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
pub(super) type FnDestroyDescriptorSetLayout =
    unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
pub(super) type FnCreateDescriptorPool = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
pub(super) type FnDestroyDescriptorPool =
    unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void);
pub(super) type FnAllocateDescriptorSets = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> VkResult;
pub(super) type FnUpdateDescriptorSets =
    unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
pub(super) type FnCmdBindDescriptorSets = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
pub(super) type FnCreateComputePipelines = unsafe extern "system" fn(
    VkDevice,
    VkPipelineCache,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
pub(super) type FnCreatePipelineCache = unsafe extern "system" fn(
    VkDevice,
    *const VkPipelineCacheCreateInfo,
    *const c_void,
    *mut VkPipelineCache,
) -> VkResult;
pub(super) type FnDestroyPipelineCache =
    unsafe extern "system" fn(VkDevice, VkPipelineCache, *const c_void);
pub(super) type FnGetPipelineCacheData =
    unsafe extern "system" fn(VkDevice, VkPipelineCache, *mut usize, *mut c_void) -> VkResult;
pub(super) type FnCreateQueryPool = unsafe extern "system" fn(
    VkDevice,
    *const VkQueryPoolCreateInfo,
    *const c_void,
    *mut VkQueryPool,
) -> VkResult;
pub(super) type FnDestroyQueryPool =
    unsafe extern "system" fn(VkDevice, VkQueryPool, *const c_void);
pub(super) type FnCmdResetQueryPool =
    unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32, u32);
pub(super) type FnCmdBeginQuery =
    unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32, VkFlags);
pub(super) type FnCmdEndQuery = unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32);
pub(super) type FnCmdCopyQueryPoolResults = unsafe extern "system" fn(
    VkCommandBuffer,
    VkQueryPool,
    u32,
    u32,
    VkBuffer,
    VkDeviceSize,
    VkDeviceSize,
    VkFlags,
);
pub(super) type FnCmdBeginConditionalRenderingEXT =
    unsafe extern "system" fn(VkCommandBuffer, *const VkConditionalRenderingBeginInfoEXT);
pub(super) type FnCmdEndConditionalRenderingEXT = unsafe extern "system" fn(VkCommandBuffer);
pub(super) type FnCmdWriteTimestamp =
    unsafe extern "system" fn(VkCommandBuffer, VkFlags, VkQueryPool, u32);
pub(super) type FnGetQueryPoolResults = unsafe extern "system" fn(
    VkDevice,
    VkQueryPool,
    u32,
    u32,
    usize,
    *mut c_void,
    VkDeviceSize,
    VkFlags,
) -> VkResult;
pub(super) type FnCmdDispatch = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);
pub(super) type FnCmdCopyImage =
    unsafe extern "system" fn(VkCommandBuffer, VkImage, u32, VkImage, u32, u32, *const VkImageCopy);
pub(super) type FnCmdClearDepthStencilImage = unsafe extern "system" fn(
    VkCommandBuffer,
    VkImage,
    u32,
    *const VkClearDepthStencilValue,
    u32,
    *const VkImageSubresourceRange,
);
pub(super) type FnCmdDrawIndexedIndirect =
    unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32);
pub(super) type FnCmdDrawIndirectCount = unsafe extern "system" fn(
    VkCommandBuffer,
    VkBuffer,
    VkDeviceSize,
    VkBuffer,
    VkDeviceSize,
    u32,
    u32,
);
pub(super) type FnCmdDispatchIndirect =
    unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize);
pub(super) type FnCmdDrawMeshTasksEXT = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);
pub(super) type FnCmdClearAttachments = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    *const VkClearAttachment,
    u32,
    *const VkClearRect,
);
pub(super) type FnCmdSetFragmentShadingRateKHR =
    unsafe extern "system" fn(VkCommandBuffer, *const VkExtent2D, *const u32);
pub(super) type FnCmdSetDepthBounds = unsafe extern "system" fn(VkCommandBuffer, f32, f32);
pub(super) type FnGetImageSparseMemoryRequirements =
    unsafe extern "system" fn(VkDevice, VkImage, *mut u32, *mut VkSparseImageMemoryRequirements);
pub(super) type FnQueueBindSparse =
    unsafe extern "system" fn(VkQueue, u32, *const VkBindSparseInfo, VkFence) -> VkResult;
pub(super) type FnCmdFillBuffer =
    unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, u32);
pub(super) type FnCmdResolveImage = unsafe extern "system" fn(
    VkCommandBuffer,
    VkImage,
    u32,
    VkImage,
    u32,
    u32,
    *const VkImageResolve,
);

pub(super) struct D3d12VkFns {
    pub create_sampler: FnCreateSampler,
    pub destroy_sampler: FnDestroySampler,
    pub create_descriptor_set_layout: FnCreateDescriptorSetLayout,
    pub destroy_descriptor_set_layout: FnDestroyDescriptorSetLayout,
    pub create_descriptor_pool: FnCreateDescriptorPool,
    pub destroy_descriptor_pool: FnDestroyDescriptorPool,
    pub allocate_descriptor_sets: FnAllocateDescriptorSets,
    pub update_descriptor_sets: FnUpdateDescriptorSets,
    pub cmd_bind_descriptor_sets: FnCmdBindDescriptorSets,
    pub create_compute_pipelines: FnCreateComputePipelines,
    pub create_pipeline_cache: FnCreatePipelineCache,
    pub destroy_pipeline_cache: FnDestroyPipelineCache,
    pub get_pipeline_cache_data: FnGetPipelineCacheData,
    pub create_query_pool: FnCreateQueryPool,
    pub destroy_query_pool: FnDestroyQueryPool,
    pub cmd_reset_query_pool: FnCmdResetQueryPool,
    pub cmd_begin_query: FnCmdBeginQuery,
    pub cmd_end_query: FnCmdEndQuery,
    pub cmd_copy_query_pool_results: FnCmdCopyQueryPoolResults,
    pub cmd_begin_conditional_rendering_ext: Option<FnCmdBeginConditionalRenderingEXT>,
    pub cmd_end_conditional_rendering_ext: Option<FnCmdEndConditionalRenderingEXT>,
    pub cmd_write_timestamp: FnCmdWriteTimestamp,
    pub get_query_pool_results: FnGetQueryPoolResults,
    pub cmd_dispatch: FnCmdDispatch,
    pub cmd_dispatch_indirect: FnCmdDispatchIndirect,
    pub cmd_copy_image: FnCmdCopyImage,
    pub cmd_resolve_image: FnCmdResolveImage,
    pub cmd_fill_buffer: FnCmdFillBuffer,
    pub cmd_clear_depth_stencil_image: FnCmdClearDepthStencilImage,
    pub cmd_draw_indirect: FnCmdDrawIndexedIndirect,
    pub cmd_draw_indexed_indirect: FnCmdDrawIndexedIndirect,
    pub cmd_draw_indirect_count: Option<FnCmdDrawIndirectCount>,
    pub cmd_draw_indexed_indirect_count: Option<FnCmdDrawIndirectCount>,
    pub cmd_draw_mesh_tasks_ext: Option<FnCmdDrawMeshTasksEXT>,
    pub cmd_clear_attachments: FnCmdClearAttachments,
    pub cmd_set_fragment_shading_rate_khr: Option<FnCmdSetFragmentShadingRateKHR>,
    pub cmd_set_depth_bounds: Option<FnCmdSetDepthBounds>,
    pub get_image_sparse_memory_requirements: Option<FnGetImageSparseMemoryRequirements>,
    pub queue_bind_sparse: Option<FnQueueBindSparse>,
}

impl D3d12VkFns {
    pub(super) unsafe fn load(vk_dev: &VulkanDevice) -> Result<Self, AlError> {
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;
        let dev = vk_dev.vk_device();
        let allow_count = vk_dev.supports_draw_indirect_count();
        let allow_cond = vk_dev.supports_conditional_rendering();
        let allow_mesh = vk_dev.supports_mesh_shader();
        let allow_fsr = vk_dev.supports_fragment_shading_rate();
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
            create_pipeline_cache: device_proc(gdpa, dev, b"vkCreatePipelineCache\0")?,
            destroy_pipeline_cache: device_proc(gdpa, dev, b"vkDestroyPipelineCache\0")?,
            get_pipeline_cache_data: device_proc(gdpa, dev, b"vkGetPipelineCacheData\0")?,
            create_query_pool: device_proc(gdpa, dev, b"vkCreateQueryPool\0")?,
            destroy_query_pool: device_proc(gdpa, dev, b"vkDestroyQueryPool\0")?,
            cmd_reset_query_pool: device_proc(gdpa, dev, b"vkCmdResetQueryPool\0")?,
            cmd_begin_query: device_proc(gdpa, dev, b"vkCmdBeginQuery\0")?,
            cmd_end_query: device_proc(gdpa, dev, b"vkCmdEndQuery\0")?,
            cmd_copy_query_pool_results: device_proc(gdpa, dev, b"vkCmdCopyQueryPoolResults\0")?,
            cmd_begin_conditional_rendering_ext: if allow_cond {
                device_proc(gdpa, dev, b"vkCmdBeginConditionalRenderingEXT\0").ok()
            } else {
                None
            },
            cmd_end_conditional_rendering_ext: if allow_cond {
                device_proc(gdpa, dev, b"vkCmdEndConditionalRenderingEXT\0").ok()
            } else {
                None
            },
            cmd_write_timestamp: device_proc(gdpa, dev, b"vkCmdWriteTimestamp\0")?,
            get_query_pool_results: device_proc(gdpa, dev, b"vkGetQueryPoolResults\0")?,
            cmd_dispatch: device_proc(gdpa, dev, b"vkCmdDispatch\0")?,
            cmd_dispatch_indirect: device_proc(gdpa, dev, b"vkCmdDispatchIndirect\0")?,
            cmd_copy_image: device_proc(gdpa, dev, b"vkCmdCopyImage\0")?,
            cmd_resolve_image: device_proc(gdpa, dev, b"vkCmdResolveImage\0")?,
            cmd_fill_buffer: device_proc(gdpa, dev, b"vkCmdFillBuffer\0")?,
            cmd_clear_depth_stencil_image: device_proc(
                gdpa,
                dev,
                b"vkCmdClearDepthStencilImage\0",
            )?,
            cmd_draw_indirect: device_proc(gdpa, dev, b"vkCmdDrawIndirect\0")?,
            cmd_draw_indexed_indirect: device_proc(gdpa, dev, b"vkCmdDrawIndexedIndirect\0")?,
            cmd_draw_indirect_count: if allow_count {
                device_proc(gdpa, dev, b"vkCmdDrawIndirectCount\0").ok()
            } else {
                None
            },
            cmd_draw_indexed_indirect_count: if allow_count {
                device_proc(gdpa, dev, b"vkCmdDrawIndexedIndirectCount\0").ok()
            } else {
                None
            },
            cmd_draw_mesh_tasks_ext: if allow_mesh {
                device_proc(gdpa, dev, b"vkCmdDrawMeshTasksEXT\0").ok()
            } else {
                None
            },
            cmd_clear_attachments: device_proc(gdpa, dev, b"vkCmdClearAttachments\0")?,
            cmd_set_fragment_shading_rate_khr: if allow_fsr {
                device_proc(gdpa, dev, b"vkCmdSetFragmentShadingRateKHR\0").ok()
            } else {
                None
            },
            cmd_set_depth_bounds: if vk_dev.supports_depth_bounds() {
                device_proc(gdpa, dev, b"vkCmdSetDepthBounds\0").ok()
            } else {
                None
            },
            get_image_sparse_memory_requirements: if vk_dev.supports_sparse_binding() {
                device_proc(gdpa, dev, b"vkGetImageSparseMemoryRequirements\0").ok()
            } else {
                None
            },
            queue_bind_sparse: if vk_dev.supports_sparse_binding() {
                device_proc(gdpa, dev, b"vkQueueBindSparse\0").ok()
            } else {
                None
            },
        })
    }
}

pub(super) fn bc_block_bytes(dxgi_format: u32) -> Option<u32> {
    match dxgi_format {
        70..=72 | 79..=81 => Some(8),
        73..=78 | 82..=84 | 94..=99 => Some(16),
        _ => None,
    }
}

pub(super) fn dxgi_to_vk_image_format(dxgi_format: u32, is_depth: bool) -> u32 {
    if is_depth {
        match dxgi_format {
            53 | 55 => return 124, // VK_FORMAT_D16_UNORM
            19 | 20 | 39 | 40 | 44 | 45 => return VK_FORMAT_D32_SFLOAT,
            _ => {}
        }
    }
    match dxgi_format {
        27 | 28 => VK_FORMAT_R8G8B8A8_UNORM,
        29 => VK_FORMAT_R8G8B8A8_SRGB,
        30 => 41, // VK_FORMAT_R8G8B8A8_UINT
        87 | 90 => VK_FORMAT_B8G8R8A8_UNORM,
        91 => 50, // VK_FORMAT_B8G8R8A8_SRGB
        9 | 10 => VK_FORMAT_R16G16B16A16_SFLOAT,
        15 | 16 => 103, // VK_FORMAT_R32G32_SFLOAT
        24 => 64,       // VK_FORMAT_A2B10G10R10_UNORM_PACK32
        25 => 68,       // VK_FORMAT_A2B10G10R10_UINT_PACK32
        26 => 122,      // VK_FORMAT_B10G11R11_UFLOAT_PACK32
        33 | 34 => 83,  // VK_FORMAT_R16G16_SFLOAT
        35 => 77,       // VK_FORMAT_R16G16_UNORM
        36 => 81,       // VK_FORMAT_R16G16_UINT
        48 | 49 => 16,  // VK_FORMAT_R8G8_UNORM
        53 | 54 => 76,  // VK_FORMAT_R16_SFLOAT
        55 => 124,      // VK_FORMAT_D16_UNORM
        56 => 70,       // VK_FORMAT_R16_UNORM
        60 | 61 => 9,   // VK_FORMAT_R8_UNORM
        62 => 13,       // VK_FORMAT_R8_UINT
        1 | 2 => VK_FORMAT_R32G32B32A32_SFLOAT,
        3 => 107, // VK_FORMAT_R32G32B32A32_UINT
        4 => 108, // VK_FORMAT_R32G32B32A32_SINT
        39 | 41 => VK_FORMAT_R32_SFLOAT,
        40 | 44 | 45 => VK_FORMAT_D32_SFLOAT,
        42 => VK_FORMAT_R32_UINT,
        70 | 71 => 133, // VK_FORMAT_BC1_RGBA_UNORM_BLOCK
        72 => 134,      // VK_FORMAT_BC1_RGBA_SRGB_BLOCK
        73 | 74 => 135, // VK_FORMAT_BC2_UNORM_BLOCK
        75 => 136,      // VK_FORMAT_BC2_SRGB_BLOCK
        76 | 77 => 137, // VK_FORMAT_BC3_UNORM_BLOCK
        78 => 138,      // VK_FORMAT_BC3_SRGB_BLOCK
        79 | 80 => 139, // VK_FORMAT_BC4_UNORM_BLOCK
        81 => 140,      // VK_FORMAT_BC4_SNORM_BLOCK
        82 | 83 => 141, // VK_FORMAT_BC5_UNORM_BLOCK
        84 => 142,      // VK_FORMAT_BC5_SNORM_BLOCK
        94 | 95 => 143, // VK_FORMAT_BC6H_UFLOAT_BLOCK
        96 => 144,      // VK_FORMAT_BC6H_SFLOAT_BLOCK
        97 | 98 => 145, // VK_FORMAT_BC7_UNORM_BLOCK
        99 => 146,      // VK_FORMAT_BC7_SRGB_BLOCK
        _ => VK_FORMAT_R8G8B8A8_UNORM,
    }
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((mant >> 13) as u16).max(1);
    }
    let unbiased = exp - 127;
    if unbiased < -14 {
        return sign;
    }
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    sign | h_exp | h_mant
}

pub(super) fn encode_dxgi_clear_texel(dxgi_format: u32, color_bits: [u32; 4]) -> Vec<u8> {
    let f = [
        f32::from_bits(color_bits[0]),
        f32::from_bits(color_bits[1]),
        f32::from_bits(color_bits[2]),
        f32::from_bits(color_bits[3]),
    ];
    let unorm8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
    let unorm16 = |v: f32| -> u16 { (v.clamp(0.0, 1.0) * 65535.0).round() as u16 };
    match dxgi_format {
        2..=4 => color_bits.iter().flat_map(|w| w.to_le_bytes()).collect(),
        6..=8 => color_bits[..3]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect(),
        10 => f
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect(),
        11 => f.iter().flat_map(|&v| unorm16(v).to_le_bytes()).collect(),
        12..=14 => color_bits
            .iter()
            .flat_map(|&w| (w as u16).to_le_bytes())
            .collect(),
        16..=18 => color_bits[..2]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect(),
        24 => {
            let r = (f[0].clamp(0.0, 1.0) * 1023.0).round() as u32;
            let g = (f[1].clamp(0.0, 1.0) * 1023.0).round() as u32;
            let b = (f[2].clamp(0.0, 1.0) * 1023.0).round() as u32;
            let a = (f[3].clamp(0.0, 1.0) * 3.0).round() as u32;
            (r | (g << 10) | (b << 20) | (a << 30))
                .to_le_bytes()
                .to_vec()
        }
        28 | 29 => vec![unorm8(f[0]), unorm8(f[1]), unorm8(f[2]), unorm8(f[3])],
        30 => vec![
            color_bits[0] as u8,
            color_bits[1] as u8,
            color_bits[2] as u8,
            color_bits[3] as u8,
        ],
        87 | 91 => vec![unorm8(f[2]), unorm8(f[1]), unorm8(f[0]), unorm8(f[3])],
        34 => f[..2]
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect(),
        35 => f[..2]
            .iter()
            .flat_map(|&v| unorm16(v).to_le_bytes())
            .collect(),
        39..=45 => color_bits[0].to_le_bytes().to_vec(),
        49 => vec![unorm8(f[0]), unorm8(f[1])],
        54 => f32_to_f16_bits(f[0]).to_le_bytes().to_vec(),
        56 => unorm16(f[0]).to_le_bytes().to_vec(),
        57 | 59 => (color_bits[0] as u16).to_le_bytes().to_vec(),
        61 => vec![unorm8(f[0])],
        62 | 64 => vec![color_bits[0] as u8],
        _ => vec![unorm8(f[0]), unorm8(f[1]), unorm8(f[2]), unorm8(f[3])],
    }
}

pub(super) fn dxgi_to_vk_vertex_format(dxgi_format: u32) -> u32 {
    match dxgi_format {
        2 => VK_FORMAT_R32G32B32A32_SFLOAT,
        6 => VK_FORMAT_R32G32B32_SFLOAT,
        10 => VK_FORMAT_R16G16B16A16_SFLOAT,
        16 => VK_FORMAT_R32G32_SFLOAT,
        17 => 104, // VK_FORMAT_R32G32_UINT
        24 => 64,  // VK_FORMAT_A2B10G10R10_UNORM_PACK32
        26 => 122, // VK_FORMAT_B10G11R11_UFLOAT_PACK32
        28 => VK_FORMAT_R8G8B8A8_UNORM,
        34 => 83, // VK_FORMAT_R16G16_SFLOAT
        41 => VK_FORMAT_R32_SFLOAT,
        42 => VK_FORMAT_R32_UINT,
        87 => 44, // VK_FORMAT_B8G8R8A8_UNORM
        _ => VK_FORMAT_R32G32B32A32_SFLOAT,
    }
}

pub(super) fn dxgi_format_byte_size(dxgi_format: u32) -> u32 {
    match dxgi_format {
        1..=4 => 16,
        6..=8 => 12,
        9..=22 => 8,
        24..=45 | 87..=91 => 4,
        48..=59 => 2,
        60..=65 => 1,
        _ => 4,
    }
}

pub(super) fn d3d12_address_to_vk(addr: u32) -> u32 {
    match addr {
        1 => 0, // WRAP -> REPEAT
        2 => 1, // MIRROR -> MIRRORED_REPEAT
        3 => 2, // CLAMP -> CLAMP_TO_EDGE
        4 => 3, // BORDER -> CLAMP_TO_BORDER
        5 => 4, // MIRROR_ONCE -> MIRROR_CLAMP_TO_EDGE
        _ => 2,
    }
}

pub(super) fn d3d12_cmp_to_vk(func: u32) -> u32 {
    func.saturating_sub(1).min(7)
}

pub(super) fn d3d12_blend_to_vk(blend: u32) -> u32 {
    match blend {
        1 => 0,   // ZERO
        2 => 1,   // ONE
        3 => 2,   // SRC_COLOR
        4 => 3,   // INV_SRC_COLOR
        5 => 6,   // SRC_ALPHA
        6 => 7,   // INV_SRC_ALPHA
        7 => 8,   // DEST_ALPHA
        8 => 9,   // INV_DEST_ALPHA
        9 => 4,   // DEST_COLOR
        10 => 5,  // INV_DEST_COLOR
        11 => 14, // SRC_ALPHA_SAT
        _ => 1,
    }
}

pub(super) fn d3d12_blend_op_to_vk(op: u32) -> u32 {
    op.saturating_sub(1).min(4)
}

pub(super) fn d3d12_topology_to_vk(topo: u32) -> u32 {
    match topo {
        1 => VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
        2 => VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        3 => VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
        5 => VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
        _ => VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    }
}
