//! Low-level Vulkan FFI definitions, device function table, and D3D12/DXGI format conversions
//! used internally by [`super::D3d12VkExecutor`].

use crate::vulkan::{
    device_proc, VkBuffer, VkClearValue, VkCommandBuffer, VkDevice, VkDeviceMemory, VkDeviceSize,
    VkExtent2D, VkFence, VkFlags, VkImage, VkImageSubresourceLayers, VkImageSubresourceRange,
    VkImageView, VkPipeline, VkPipelineLayout, VkPipelineShaderStageCreateInfo, VkQueue, VkRect2D,
    VkResult, VkSemaphore, VkViewport, VulkanDevice, VK_FORMAT_D32_SFLOAT,
    VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
    VK_PRIMITIVE_TOPOLOGY_PATCH_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
};
use al_core::AlError;
use std::ffi::c_void;

pub(super) type VkDescriptorSetLayout = u64;
pub(super) type VkDescriptorPool = u64;
pub(super) type VkDescriptorSet = u64;
pub(super) type VkSampler = u64;
pub(super) type VkBufferView = u64;
pub(super) type VkPipelineCache = u64;
pub(super) type VkQueryPool = u64;

pub(super) const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
pub(super) const VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO: u32 = 13;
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
pub(super) const VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT: u32 = 1_000_287_000;
pub(super) const VK_BORDER_COLOR_FLOAT_CUSTOM_EXT: u32 = 1_000_287_003;

pub(super) const VK_INCOMPLETE: i32 = 5;

pub(super) const VK_QUERY_TYPE_OCCLUSION: u32 = 0;
pub(super) const VK_QUERY_TYPE_PIPELINE_STATISTICS: u32 = 1;
pub(super) const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
pub(super) const VK_QUERY_CONTROL_PRECISE_BIT: VkFlags = 0x0000_0001;
pub(super) const VK_QUERY_RESULT_64_BIT: u32 = 0x0000_0001;
pub(super) const VK_QUERY_RESULT_WAIT_BIT: u32 = 0x0000_0002;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkQueryPipelineStatisticFlagBits.html
// Bits 0..=10 match D3D12_QUERY_DATA_PIPELINE_STATISTICS field order exactly.
pub(super) const VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT: VkFlags = 0x0001;
pub(super) const VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT: VkFlags = 0x0002;
pub(super) const VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT: VkFlags = 0x0004;
pub(super) const VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT: VkFlags = 0x0008;
pub(super) const VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT: VkFlags = 0x0010;
pub(super) const VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT: VkFlags = 0x0020;
pub(super) const VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT: VkFlags = 0x0040;
pub(super) const VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT: VkFlags = 0x0080;
pub(super) const VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT: VkFlags =
    0x0100;
pub(super) const VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT:
    VkFlags = 0x0200;
pub(super) const VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT: VkFlags = 0x0400;
pub(super) const D3D12_PIPELINE_STATS_VK_MASK: VkFlags = 0x07FF;

pub(super) const VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR: VkFlags = 0x0000_0001;
pub(super) const VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT: VkFlags = 0x0000_0002;
pub(super) const VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT: VkFlags = 0x0000_0002;
pub(super) const VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT: VkFlags = 0x0000_0001;
// Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkDescriptorBindingFlagBits.html
pub(super) const VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT: VkFlags = 0x0000_0004;
pub(super) const BINDLESS_DESCRIPTOR_ARRAY_CAPACITY: u32 = 128;

pub(super) const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
pub(super) const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
pub(super) const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: u32 = 3;
pub(super) const VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: u32 = 4;
pub(super) const VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: u32 = 5;
pub(super) const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: u32 = 6;
pub(super) const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub(super) const VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: u32 = 1_000_150_000;

#[repr(C)]
pub(super) struct VkRenderingFragmentShadingRateAttachmentInfoKHR {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub image_view: crate::vulkan::VkImageView,
    pub image_layout: u32,
    pub shading_rate_attachment_texel_size: crate::vulkan::VkExtent2D,
}

pub(super) const VK_IMAGE_LAYOUT_GENERAL: u32 = 1;
pub(super) const VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL: u32 = 4;
pub(super) const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
pub(super) const VK_ATTACHMENT_LOAD_OP_LOAD: u32 = 0;
pub(super) const VK_ATTACHMENT_LOAD_OP_DONT_CARE: u32 = 2;
pub const VK_RESOLVE_MODE_NONE: u32 = 0;
pub const VK_RESOLVE_MODE_SAMPLE_ZERO_BIT: u32 = 0x0000_0001;
pub const VK_RESOLVE_MODE_AVERAGE_BIT: u32 = 0x0000_0002;
pub const VK_RESOLVE_MODE_MIN_BIT: u32 = 0x0000_0004;
pub const VK_RESOLVE_MODE_MAX_BIT: u32 = 0x0000_0008;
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
pub(super) const VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT: VkFlags = 0x0000_0004;
pub(super) const VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT: VkFlags = 0x0000_0008;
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

pub(super) const VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT: VkFlags = 0x0000_0008;
pub(super) const VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT: VkFlags = 0x0000_0010;
pub(super) const VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT: VkFlags = 0x0000_0020;
pub(super) const VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT: VkFlags = 0x0000_0080;
pub(super) const VK_IMAGE_CREATE_EXTENDED_USAGE_BIT: VkFlags = 0x0000_0100;
pub(super) const VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO: u32 = 1_000_147_000;
pub(super) const VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT: VkFlags = 0x0000_0002;
pub(super) const VK_IMAGE_ASPECT_STENCIL_BIT: VkFlags = 0x0000_0004;

#[repr(C)]
pub(super) struct VkImageFormatListCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub view_format_count: u32,
    pub p_view_formats: *const u32,
}

pub(super) const VK_IMAGE_VIEW_TYPE_1D: u32 = 0;
pub(super) const VK_IMAGE_VIEW_TYPE_2D_VAL: u32 = 1;
pub(super) const VK_IMAGE_VIEW_TYPE_3D: u32 = 2;
pub(super) const VK_IMAGE_VIEW_TYPE_CUBE: u32 = 3;
pub(super) const VK_IMAGE_VIEW_TYPE_1D_ARRAY: u32 = 4;
pub(super) const VK_IMAGE_VIEW_TYPE_2D_ARRAY: u32 = 5;
pub(super) const VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: u32 = 6;

pub(super) const VK_COMPONENT_SWIZZLE_IDENTITY: u32 = 0;
pub(super) const VK_COMPONENT_SWIZZLE_ZERO: u32 = 1;
pub(super) const VK_COMPONENT_SWIZZLE_ONE: u32 = 2;
pub(super) const VK_COMPONENT_SWIZZLE_R: u32 = 3;
pub(super) const VK_COMPONENT_SWIZZLE_G: u32 = 4;
pub(super) const VK_COMPONENT_SWIZZLE_B: u32 = 5;
pub(super) const VK_COMPONENT_SWIZZLE_A: u32 = 6;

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
pub(super) struct VkSamplerCustomBorderColorCreateInfoEXT {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub custom_border_color: [f32; 4],
    pub format: u32,
}

#[repr(C)]
pub(super) struct VkBufferViewCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub buffer: VkBuffer,
    pub format: u32,
    pub offset: VkDeviceSize,
    pub range: VkDeviceSize,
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

pub(super) const VK_STRUCTURE_TYPE_IMAGE_SPARSE_MEMORY_REQUIREMENTS_INFO_2: u32 = 1_000_146_002;
pub(super) const VK_STRUCTURE_TYPE_SPARSE_IMAGE_MEMORY_REQUIREMENTS_2: u32 = 1_000_146_004;

#[repr(C)]
pub(super) struct VkImageSparseMemoryRequirementsInfo2 {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub image: VkImage,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkSparseImageMemoryRequirements2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub memory_requirements: VkSparseImageMemoryRequirements,
}

impl Default for VkSparseImageMemoryRequirements2 {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_SPARSE_IMAGE_MEMORY_REQUIREMENTS_2,
            p_next: std::ptr::null_mut(),
            memory_requirements: VkSparseImageMemoryRequirements::default(),
        }
    }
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
pub(super) type FnCmdPushDescriptorSetKHR = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkWriteDescriptorSet,
);
pub(super) type FnCreateBufferView = unsafe extern "system" fn(
    VkDevice,
    *const VkBufferViewCreateInfo,
    *const c_void,
    *mut VkBufferView,
) -> VkResult;
pub(super) type FnDestroyBufferView =
    unsafe extern "system" fn(VkDevice, VkBufferView, *const c_void);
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
pub(super) type FnMergePipelineCaches =
    unsafe extern "system" fn(VkDevice, VkPipelineCache, u32, *const VkPipelineCache) -> VkResult;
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
pub(super) type FnCmdWriteTimestamp2 =
    unsafe extern "system" fn(VkCommandBuffer, u64, VkQueryPool, u32);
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
pub(super) type FnCmdDrawMeshTasksIndirectEXT =
    unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32);
pub(super) type FnCmdClearAttachments = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    *const VkClearAttachment,
    u32,
    *const VkClearRect,
);
pub(super) type FnCmdSetFragmentShadingRateKHR =
    unsafe extern "system" fn(VkCommandBuffer, *const VkExtent2D, *const u32);
pub(super) type FnCmdSetBlendConstants = unsafe extern "system" fn(VkCommandBuffer, *const f32);
pub(super) type FnCmdSetDepthBias = unsafe extern "system" fn(VkCommandBuffer, f32, f32, f32);
pub(super) type FnCmdSetLineWidth = unsafe extern "system" fn(VkCommandBuffer, f32);
pub(super) type FnCmdSetDepthBounds = unsafe extern "system" fn(VkCommandBuffer, f32, f32);
pub(super) type FnCmdSetStencilReference = unsafe extern "system" fn(VkCommandBuffer, u32, u32);
pub(super) type FnCmdSetViewportWithCount =
    unsafe extern "system" fn(VkCommandBuffer, u32, *const VkViewport);
pub(super) type FnCmdSetScissorWithCount =
    unsafe extern "system" fn(VkCommandBuffer, u32, *const VkRect2D);
pub(super) type FnGetImageSparseMemoryRequirements =
    unsafe extern "system" fn(VkDevice, VkImage, *mut u32, *mut VkSparseImageMemoryRequirements);
pub(super) type FnGetImageSparseMemoryRequirements2 = unsafe extern "system" fn(
    VkDevice,
    *const VkImageSparseMemoryRequirementsInfo2,
    *mut u32,
    *mut VkSparseImageMemoryRequirements2,
);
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
    pub create_buffer_view: FnCreateBufferView,
    pub destroy_buffer_view: FnDestroyBufferView,
    pub create_descriptor_set_layout: FnCreateDescriptorSetLayout,
    pub destroy_descriptor_set_layout: FnDestroyDescriptorSetLayout,
    pub create_descriptor_pool: FnCreateDescriptorPool,
    pub destroy_descriptor_pool: FnDestroyDescriptorPool,
    pub allocate_descriptor_sets: FnAllocateDescriptorSets,
    pub update_descriptor_sets: FnUpdateDescriptorSets,
    pub cmd_bind_descriptor_sets: FnCmdBindDescriptorSets,
    pub cmd_push_descriptor_set_khr: Option<FnCmdPushDescriptorSetKHR>,
    pub create_compute_pipelines: FnCreateComputePipelines,
    pub create_pipeline_cache: FnCreatePipelineCache,
    pub destroy_pipeline_cache: FnDestroyPipelineCache,
    pub get_pipeline_cache_data: FnGetPipelineCacheData,
    pub merge_pipeline_caches: FnMergePipelineCaches,
    pub create_query_pool: FnCreateQueryPool,
    pub destroy_query_pool: FnDestroyQueryPool,
    pub cmd_reset_query_pool: FnCmdResetQueryPool,
    pub cmd_begin_query: FnCmdBeginQuery,
    pub cmd_end_query: FnCmdEndQuery,
    pub cmd_copy_query_pool_results: FnCmdCopyQueryPoolResults,
    pub cmd_begin_conditional_rendering_ext: Option<FnCmdBeginConditionalRenderingEXT>,
    pub cmd_end_conditional_rendering_ext: Option<FnCmdEndConditionalRenderingEXT>,
    pub cmd_write_timestamp: FnCmdWriteTimestamp,
    pub cmd_write_timestamp2: Option<FnCmdWriteTimestamp2>,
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
    #[cfg_attr(not(test), allow(dead_code))]
    pub cmd_draw_mesh_tasks_indirect_ext: Option<FnCmdDrawMeshTasksIndirectEXT>,
    pub cmd_draw_mesh_tasks_indirect_count_ext: Option<FnCmdDrawIndirectCount>,
    pub cmd_clear_attachments: FnCmdClearAttachments,
    pub cmd_set_fragment_shading_rate_khr: Option<FnCmdSetFragmentShadingRateKHR>,
    pub cmd_set_blend_constants: FnCmdSetBlendConstants,
    pub cmd_set_depth_bias: FnCmdSetDepthBias,
    pub cmd_set_line_width: FnCmdSetLineWidth,
    pub cmd_set_depth_bounds: Option<FnCmdSetDepthBounds>,
    pub cmd_set_stencil_reference: FnCmdSetStencilReference,
    pub cmd_set_viewport_with_count: Option<FnCmdSetViewportWithCount>,
    pub cmd_set_scissor_with_count: Option<FnCmdSetScissorWithCount>,
    pub get_image_sparse_memory_requirements: Option<FnGetImageSparseMemoryRequirements>,
    pub get_image_sparse_memory_requirements2: Option<FnGetImageSparseMemoryRequirements2>,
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
            create_buffer_view: device_proc(gdpa, dev, b"vkCreateBufferView\0")?,
            destroy_buffer_view: device_proc(gdpa, dev, b"vkDestroyBufferView\0")?,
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
            cmd_push_descriptor_set_khr: if vk_dev.adapter_info().capabilities.push_descriptor {
                device_proc(gdpa, dev, b"vkCmdPushDescriptorSetKHR\0").ok()
            } else {
                None
            },
            create_compute_pipelines: device_proc(gdpa, dev, b"vkCreateComputePipelines\0")?,
            create_pipeline_cache: device_proc(gdpa, dev, b"vkCreatePipelineCache\0")?,
            destroy_pipeline_cache: device_proc(gdpa, dev, b"vkDestroyPipelineCache\0")?,
            get_pipeline_cache_data: device_proc(gdpa, dev, b"vkGetPipelineCacheData\0")?,
            merge_pipeline_caches: device_proc(gdpa, dev, b"vkMergePipelineCaches\0")?,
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
            cmd_write_timestamp2: if vk_dev.adapter_info().api_version_major > 1
                || vk_dev.adapter_info().api_version_minor >= 3
            {
                device_proc(gdpa, dev, b"vkCmdWriteTimestamp2\0")
                    .or_else(|_| device_proc(gdpa, dev, b"vkCmdWriteTimestamp2KHR\0"))
                    .ok()
            } else {
                None
            },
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
            cmd_draw_mesh_tasks_indirect_ext: if allow_mesh {
                device_proc(gdpa, dev, b"vkCmdDrawMeshTasksIndirectEXT\0").ok()
            } else {
                None
            },
            cmd_draw_mesh_tasks_indirect_count_ext: if allow_mesh {
                device_proc(gdpa, dev, b"vkCmdDrawMeshTasksIndirectCountEXT\0").ok()
            } else {
                None
            },
            cmd_clear_attachments: device_proc(gdpa, dev, b"vkCmdClearAttachments\0")?,
            cmd_set_fragment_shading_rate_khr: if allow_fsr {
                device_proc(gdpa, dev, b"vkCmdSetFragmentShadingRateKHR\0").ok()
            } else {
                None
            },
            cmd_set_blend_constants: device_proc(gdpa, dev, b"vkCmdSetBlendConstants\0")?,
            cmd_set_depth_bias: device_proc(gdpa, dev, b"vkCmdSetDepthBias\0")?,
            cmd_set_line_width: device_proc(gdpa, dev, b"vkCmdSetLineWidth\0")?,
            cmd_set_depth_bounds: if vk_dev.supports_depth_bounds() {
                device_proc(gdpa, dev, b"vkCmdSetDepthBounds\0").ok()
            } else {
                None
            },
            cmd_set_stencil_reference: device_proc(gdpa, dev, b"vkCmdSetStencilReference\0")?,
            cmd_set_viewport_with_count: {
                let info = vk_dev.adapter_info();
                if info.api_version_major > 1
                    || (info.api_version_major == 1 && info.api_version_minor >= 3)
                {
                    device_proc(gdpa, dev, b"vkCmdSetViewportWithCount\0").ok()
                } else {
                    None
                }
            },
            cmd_set_scissor_with_count: {
                let info = vk_dev.adapter_info();
                if info.api_version_major > 1
                    || (info.api_version_major == 1 && info.api_version_minor >= 3)
                {
                    device_proc(gdpa, dev, b"vkCmdSetScissorWithCount\0").ok()
                } else {
                    None
                }
            },
            get_image_sparse_memory_requirements: if vk_dev.supports_sparse_binding() {
                device_proc(gdpa, dev, b"vkGetImageSparseMemoryRequirements\0").ok()
            } else {
                None
            },
            get_image_sparse_memory_requirements2: if vk_dev.supports_sparse_binding() {
                let info = vk_dev.adapter_info();
                if info.api_version_major > 1
                    || (info.api_version_major == 1 && info.api_version_minor >= 1)
                {
                    device_proc(gdpa, dev, b"vkGetImageSparseMemoryRequirements2\0")
                        .or_else(|_| {
                            device_proc(gdpa, dev, b"vkGetImageSparseMemoryRequirements2KHR\0")
                        })
                        .ok()
                } else {
                    None
                }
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

/// Returns `true` when `vk_format` is a 4x4 block-compressed BC1..BC7 format (`131..=146`).
pub(super) const fn vk_format_is_bc(vk_format: u32) -> bool {
    matches!(vk_format, 131..=146)
}

pub(super) const fn vk_format_texel_bytes(vk_format: u32) -> u64 {
    match vk_format {
        107..=109 => 16,
        104..=106 => 12,
        91 | 92 | 95 | 96 | 97 | 101..=103 | 130 => 8,
        9 | 10 | 13 | 14 => 1,
        16 | 17 | 20 | 21 | 70..=76 | 124 => 2,
        _ => 4,
    }
}

pub(super) const fn vk_format_has_stencil(vk_format: u32) -> bool {
    matches!(vk_format, 127..=130)
}

/// Returns `true` for unsigned integer color Vulkan formats.
pub(super) const fn vk_format_is_uint(vk_format: u32) -> bool {
    matches!(
        vk_format,
        13 // R8_UINT
            | 20 // R8G8_UINT
            | 41 // R8G8B8A8_UINT
            | 68 // A2B10G10R10_UINT_PACK32
            | 74 // R16_UINT
            | 81 // R16G16_UINT
            | 95 // R16G16B16A16_UINT
            | 98 // R32_UINT
            | 101 // R32G32_UINT
            | 104 // R32G32B32_UINT
            | 107 // R32G32B32A32_UINT
    )
}

/// Returns `true` for signed integer color Vulkan formats.
pub(super) const fn vk_format_is_sint(vk_format: u32) -> bool {
    matches!(
        vk_format,
        14 // R8_SINT
            | 21 // R8G8_SINT
            | 42 // R8G8B8A8_SINT
            | 69 // A2B10G10R10_SINT_PACK32
            | 75 // R16_SINT
            | 82 // R16G16_SINT
            | 96 // R16G16B16A16_SINT
            | 99 // R32_SINT
            | 102 // R32G32_SINT
            | 105 // R32G32B32_SINT
            | 108 // R32G32B32A32_SINT
    )
}

/// Returns `true` for integer color Vulkan formats that do not support color blending
/// (`VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT` is absent in Vulkan core).
pub(super) const fn vk_format_is_integer(vk_format: u32) -> bool {
    vk_format_is_uint(vk_format) || vk_format_is_sint(vk_format)
}

/// Converts a D3D12 `ClearRenderTargetView` RGBA float array into a `VkClearColorValue`
/// matching the target Vulkan attachment format (`uint32`, `int32`, or `float32`).
pub(super) fn clear_color_value_for_vk_format(
    vk_format: u32,
    color: [f32; 4],
) -> crate::vulkan::VkClearColorValue {
    if vk_format_is_uint(vk_format) {
        let to_u = |v: f32| -> u32 {
            if !v.is_finite() || v <= 0.0 {
                0
            } else if v >= u32::MAX as f32 {
                u32::MAX
            } else {
                v as u32
            }
        };
        crate::vulkan::VkClearColorValue {
            uint32: [
                to_u(color[0]),
                to_u(color[1]),
                to_u(color[2]),
                to_u(color[3]),
            ],
        }
    } else if vk_format_is_sint(vk_format) {
        let to_i = |v: f32| -> i32 {
            if !v.is_finite() {
                0
            } else if v <= i32::MIN as f32 {
                i32::MIN
            } else if v >= i32::MAX as f32 {
                i32::MAX
            } else {
                v as i32
            }
        };
        crate::vulkan::VkClearColorValue {
            int32: [
                to_i(color[0]),
                to_i(color[1]),
                to_i(color[2]),
                to_i(color[3]),
            ],
        }
    } else {
        crate::vulkan::VkClearColorValue { float32: color }
    }
}

pub(super) const fn d3d12_stencil_op_to_vk(op: u32) -> u32 {
    match op {
        2 => 1, // ZERO
        3 => 2, // REPLACE
        4 => 3, // INCREMENT_AND_CLAMP
        5 => 4, // DECREMENT_AND_CLAMP
        6 => 5, // INVERT
        7 => 6, // INCREMENT_AND_WRAP
        8 => 7, // DECREMENT_AND_WRAP
        _ => 0, // KEEP
    }
}

/// Maps a raw `D3D12_LOGIC_OP` enum value (`0..=15`) to its exact Vulkan `VkLogicOp` value.
/// Unknown values fall back to `VK_LOGIC_OP_NO_OP` (`5`).
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_logic_op
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkLogicOp.html
#[must_use]
pub const fn d3d12_logic_op_to_vk(op: u32) -> u32 {
    match op {
        0 => 0,   // CLEAR -> VK_LOGIC_OP_CLEAR
        1 => 15,  // SET -> VK_LOGIC_OP_SET
        2 => 3,   // COPY -> VK_LOGIC_OP_COPY
        3 => 12,  // COPY_INVERTED -> VK_LOGIC_OP_COPY_INVERTED
        4 => 5,   // NOOP -> VK_LOGIC_OP_NO_OP
        5 => 10,  // INVERT -> VK_LOGIC_OP_INVERT
        6 => 1,   // AND -> VK_LOGIC_OP_AND
        7 => 14,  // NAND -> VK_LOGIC_OP_NAND
        8 => 7,   // OR -> VK_LOGIC_OP_OR
        9 => 8,   // NOR -> VK_LOGIC_OP_NOR
        10 => 6,  // XOR -> VK_LOGIC_OP_XOR
        11 => 9,  // EQUIV -> VK_LOGIC_OP_EQUIVALENT
        12 => 2,  // AND_REVERSE -> VK_LOGIC_OP_AND_REVERSE
        13 => 4,  // AND_INVERTED -> VK_LOGIC_OP_AND_INVERTED
        14 => 11, // OR_REVERSE -> VK_LOGIC_OP_OR_REVERSE
        15 => 13, // OR_INVERTED -> VK_LOGIC_OP_OR_INVERTED
        _ => 5,   // default: VK_LOGIC_OP_NO_OP
    }
}

/// Maps a [`super::types::D3d12ExecResolveMode`] to a supported Vulkan `VkResolveModeFlagBits`
/// value, falling back to `VK_RESOLVE_MODE_SAMPLE_ZERO_BIT` when the requested mode is not
/// advertised in `supported_mask`.
#[must_use]
pub const fn d3d12_resolve_mode_to_vk(
    mode: super::types::D3d12ExecResolveMode,
    supported_mask: u32,
) -> u32 {
    let desired = match mode {
        super::types::D3d12ExecResolveMode::Min => VK_RESOLVE_MODE_MIN_BIT,
        super::types::D3d12ExecResolveMode::Max => VK_RESOLVE_MODE_MAX_BIT,
        super::types::D3d12ExecResolveMode::Average => VK_RESOLVE_MODE_AVERAGE_BIT,
        super::types::D3d12ExecResolveMode::Decompress
        | super::types::D3d12ExecResolveMode::SampleZero => VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
    };
    if (supported_mask & desired) != 0 {
        desired
    } else if (supported_mask & VK_RESOLVE_MODE_SAMPLE_ZERO_BIT) != 0 {
        VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
    } else if (supported_mask & VK_RESOLVE_MODE_AVERAGE_BIT) != 0 {
        VK_RESOLVE_MODE_AVERAGE_BIT
    } else if (supported_mask & VK_RESOLVE_MODE_MIN_BIT) != 0 {
        VK_RESOLVE_MODE_MIN_BIT
    } else if (supported_mask & VK_RESOLVE_MODE_MAX_BIT) != 0 {
        VK_RESOLVE_MODE_MAX_BIT
    } else {
        VK_RESOLVE_MODE_NONE
    }
}

pub(super) fn dxgi_to_vk_image_format(dxgi_format: u32, is_depth: bool) -> u32 {
    if is_depth {
        match dxgi_format {
            53 | 55 | 56 => return 124,             // VK_FORMAT_D16_UNORM
            39..=41 => return VK_FORMAT_D32_SFLOAT, // VK_FORMAT_D32_SFLOAT
            44..=47 => return 129,                  // VK_FORMAT_D24_UNORM_S8_UINT
            19..=22 => return 130,                  // VK_FORMAT_D32_SFLOAT_S8_UINT
            _ => {}
        }
    }
    match dxgi_format {
        27 | 28 => VK_FORMAT_R8G8B8A8_UNORM,
        29 => VK_FORMAT_R8G8B8A8_SRGB,
        30 => 41, // VK_FORMAT_R8G8B8A8_UINT
        31 => 38, // VK_FORMAT_R8G8B8A8_SNORM
        32 => 42, // VK_FORMAT_R8G8B8A8_SINT
        87 | 88 | 90 | 92 => VK_FORMAT_B8G8R8A8_UNORM,
        91 | 93 => 50, // VK_FORMAT_B8G8R8A8_SRGB
        9 | 10 => VK_FORMAT_R16G16B16A16_SFLOAT,
        11 => 91,          // VK_FORMAT_R16G16B16A16_UNORM
        12 => 95,          // VK_FORMAT_R16G16B16A16_UINT
        13 => 92,          // VK_FORMAT_R16G16B16A16_SNORM
        14 => 96,          // VK_FORMAT_R16G16B16A16_SINT
        15 | 16 => 103,    // VK_FORMAT_R32G32_SFLOAT
        17 => 101,         // VK_FORMAT_R32G32_UINT
        18 => 102,         // VK_FORMAT_R32G32_SINT
        23 | 24 => 64,     // VK_FORMAT_A2B10G10R10_UNORM_PACK32
        25 => 68,          // VK_FORMAT_A2B10G10R10_UINT_PACK32
        26 => 122,         // VK_FORMAT_B10G11R11_UFLOAT_PACK32
        67 => 123,         // VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
        33 | 34 => 83,     // VK_FORMAT_R16G16_SFLOAT
        35 => 77,          // VK_FORMAT_R16G16_UNORM
        36 => 81,          // VK_FORMAT_R16G16_UINT
        37 => 78,          // VK_FORMAT_R16G16_SNORM
        38 => 82,          // VK_FORMAT_R16G16_SINT
        48 | 49 => 16,     // VK_FORMAT_R8G8_UNORM
        50 => 20,          // VK_FORMAT_R8G8_UINT
        51 => 17,          // VK_FORMAT_R8G8_SNORM
        52 => 21,          // VK_FORMAT_R8G8_SINT
        53 | 54 => 76,     // VK_FORMAT_R16_SFLOAT
        55 => 124,         // VK_FORMAT_D16_UNORM
        56 => 70,          // VK_FORMAT_R16_UNORM
        57 => 74,          // VK_FORMAT_R16_UINT
        58 => 71,          // VK_FORMAT_R16_SNORM
        59 => 75,          // VK_FORMAT_R16_SINT
        60 | 61 | 65 => 9, // VK_FORMAT_R8_UNORM (A8_UNORM backed by R8_UNORM + component swizzle)
        62 => 13,          // VK_FORMAT_R8_UINT
        63 => 10,          // VK_FORMAT_R8_SNORM
        64 => 14,          // VK_FORMAT_R8_SINT
        1 | 2 => VK_FORMAT_R32G32B32A32_SFLOAT,
        3 => 107, // VK_FORMAT_R32G32B32A32_UINT
        4 => 108, // VK_FORMAT_R32G32B32A32_SINT
        39 | 41 | 21 => VK_FORMAT_R32_SFLOAT,
        40 => VK_FORMAT_D32_SFLOAT,
        44..=46 => 129, // VK_FORMAT_D24_UNORM_S8_UINT
        19 | 20 => 130, // VK_FORMAT_D32_SFLOAT_S8_UINT
        22 | 42 | 47 => VK_FORMAT_R32_UINT,
        43 => VK_FORMAT_R32_SFLOAT - 1, // VK_FORMAT_R32_SINT (99)
        70 | 71 => 133,                 // VK_FORMAT_BC1_RGBA_UNORM_BLOCK
        72 => 134,                      // VK_FORMAT_BC1_RGBA_SRGB_BLOCK
        73 | 74 => 135,                 // VK_FORMAT_BC2_UNORM_BLOCK
        75 => 136,                      // VK_FORMAT_BC2_SRGB_BLOCK
        76 | 77 => 137,                 // VK_FORMAT_BC3_UNORM_BLOCK
        78 => 138,                      // VK_FORMAT_BC3_SRGB_BLOCK
        79 | 80 => 139,                 // VK_FORMAT_BC4_UNORM_BLOCK
        81 => 140,                      // VK_FORMAT_BC4_SNORM_BLOCK
        82 | 83 => 141,                 // VK_FORMAT_BC5_UNORM_BLOCK
        84 => 142,                      // VK_FORMAT_BC5_SNORM_BLOCK
        94 | 95 => 143,                 // VK_FORMAT_BC6H_UFLOAT_BLOCK
        96 => 144,                      // VK_FORMAT_BC6H_SFLOAT_BLOCK
        97 | 98 => 145,                 // VK_FORMAT_BC7_UNORM_BLOCK
        99 => 146,                      // VK_FORMAT_BC7_SRGB_BLOCK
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
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -14 {
        // Subnormal IEEE-754 binary16 encoding with round-to-nearest-even.
        let shift = (-14 - unbiased) as u32 + 13;
        if shift > 24 {
            return sign;
        }
        let sig = 0x80_0000u32 | mant;
        let q = sig >> shift;
        let rem = sig & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let round_up = rem > half || (rem == half && (q & 1) != 0);
        return sign | ((q + u32::from(round_up)) as u16);
    }
    let q = (((unbiased + 15) as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1FFF;
    let half = 0x1000;
    let round_up = rem > half || (rem == half && (q & 1) != 0);
    let rounded = q + u32::from(round_up);
    if rounded >= 0x7c00 {
        sign | 0x7c00
    } else {
        sign | (rounded as u16)
    }
}

fn f32_to_rgb9e5_sharedexp(r: f32, g: f32, b: f32) -> u32 {
    // DXGI_FORMAT_R9G9B9E5_SHAREDEXP -> VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
    // Bits: R[0..9], G[9..18], B[18..27], E[27..32], bias = 15, mant_bits = 9.
    const MAX_VAL: f32 = (511.0 / 512.0) * 65536.0; // 65408.0
    const BIAS: i32 = 15;
    const MANT_BITS: i32 = 9;
    let clamp_c = |v: f32| -> f32 {
        if v.is_nan() || v <= 0.0 {
            0.0
        } else if v > MAX_VAL {
            MAX_VAL
        } else {
            v
        }
    };
    let rc = clamp_c(r);
    let gc = clamp_c(g);
    let bc = clamp_c(b);
    let max_c = rc.max(gc).max(bc);
    if max_c == 0.0 {
        return 0;
    }
    let mut exp_shared = (-BIAS - 1).max(max_c.log2().floor() as i32) + 1 + BIAS;
    let mut denom = 2.0f32.powi(exp_shared - BIAS - MANT_BITS);
    let max_s = (max_c / denom + 0.5).floor() as u32;
    if max_s == (1u32 << MANT_BITS) {
        exp_shared += 1;
        denom *= 2.0;
    }
    let exp_clamped = exp_shared.clamp(0, 31) as u32;
    let rm = ((rc / denom + 0.5).floor() as u32).min(0x1FF);
    let gm = ((gc / denom + 0.5).floor() as u32).min(0x1FF);
    let bm = ((bc / denom + 0.5).floor() as u32).min(0x1FF);
    rm | (gm << 9) | (bm << 18) | (exp_clamped << 27)
}

fn f32_to_ufloat(val: f32, mant_bits: u32) -> u32 {
    let exp_mask = 0x1Fu32 << mant_bits;
    let mant_mask = (1u32 << mant_bits) - 1;
    if val.is_nan() {
        return exp_mask | mant_mask;
    }
    if val <= 0.0 {
        return 0;
    }
    let bits = val.to_bits();
    let unbiased = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7F_FFFF;
    if unbiased > 15 {
        return exp_mask;
    }
    if unbiased < -14 {
        // Subnormal encoding: shift implicit leading 1 + mantissa into `mant_bits`
        // with round-to-nearest-even.
        let shift = (-14 - unbiased) as u32 + (23 - mant_bits);
        if shift > 24 {
            return 0;
        }
        let sig = 0x80_0000u32 | mant;
        let q = sig >> shift;
        let rem = sig & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let round_up = rem > half || (rem == half && (q & 1) != 0);
        return q + u32::from(round_up);
    }
    let shift = 23 - mant_bits;
    let q = (((unbiased + 15) as u32) << mant_bits) | (mant >> shift);
    let rem = mant & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let round_up = rem > half || (rem == half && (q & 1) != 0);
    let rounded = q + u32::from(round_up);
    // Clamp overflow into infinity encoding without spilling into the next packed channel.
    if rounded >= exp_mask {
        exp_mask
    } else {
        rounded
    }
}

pub(super) fn encode_dxgi_clear_texel(dxgi_format: u32, color_bits: [u32; 4]) -> Vec<u8> {
    let f = [
        f32::from_bits(color_bits[0]),
        f32::from_bits(color_bits[1]),
        f32::from_bits(color_bits[2]),
        f32::from_bits(color_bits[3]),
    ];
    let unorm8 = |v: f32| -> u8 {
        let s = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        (s * 255.0).round() as u8
    };
    let linear_to_srgb_u8 = |v: f32| -> u8 {
        let s = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        let enc = if s <= 0.003_130_8 {
            s * 12.92
        } else {
            1.055 * s.powf(1.0 / 2.4) - 0.055
        };
        (enc * 255.0).round() as u8
    };
    let unorm10 = |v: f32| -> u32 {
        let s = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        (s * 1023.0).round() as u32
    };
    let unorm2 = |v: f32| -> u32 {
        let s = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        (s * 3.0).round() as u32
    };
    let snorm8 = |v: f32| -> u8 {
        let s = if v.is_nan() { 0.0 } else { v.clamp(-1.0, 1.0) };
        ((s * 127.0).round() as i8) as u8
    };
    let unorm16 = |v: f32| -> u16 {
        let s = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        (s * 65535.0).round() as u16
    };
    let snorm16 = |v: f32| -> u16 {
        let s = if v.is_nan() { 0.0 } else { v.clamp(-1.0, 1.0) };
        ((s * 32767.0).round() as i16) as u16
    };
    match dxgi_format {
        1..=4 => color_bits.iter().flat_map(|w| w.to_le_bytes()).collect(),
        6..=8 => color_bits[..3]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect(),
        9 | 10 => f
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect(),
        11 => f.iter().flat_map(|&v| unorm16(v).to_le_bytes()).collect(),
        12 | 14 => color_bits
            .iter()
            .flat_map(|&w| (w as u16).to_le_bytes())
            .collect(),
        13 => f.iter().flat_map(|&v| snorm16(v).to_le_bytes()).collect(),
        15..=18 => color_bits[..2]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect(),
        23 | 24 => {
            let r = unorm10(f[0]);
            let g = unorm10(f[1]);
            let b = unorm10(f[2]);
            let a = unorm2(f[3]);
            (r | (g << 10) | (b << 20) | (a << 30))
                .to_le_bytes()
                .to_vec()
        }
        25 => {
            let r = color_bits[0] & 0x3ff;
            let g = color_bits[1] & 0x3ff;
            let b = color_bits[2] & 0x3ff;
            let a = color_bits[3] & 0x3;
            (r | (g << 10) | (b << 20) | (a << 30))
                .to_le_bytes()
                .to_vec()
        }
        26 => {
            // DXGI_FORMAT_R11G11B10_FLOAT -> VK_FORMAT_B10G11R11_UFLOAT_PACK32
            let r = f32_to_ufloat(f[0], 6);
            let g = f32_to_ufloat(f[1], 6);
            let b = f32_to_ufloat(f[2], 5);
            (r | (g << 11) | (b << 22)).to_le_bytes().to_vec()
        }
        27 | 28 => vec![unorm8(f[0]), unorm8(f[1]), unorm8(f[2]), unorm8(f[3])],
        29 => vec![
            linear_to_srgb_u8(f[0]),
            linear_to_srgb_u8(f[1]),
            linear_to_srgb_u8(f[2]),
            unorm8(f[3]),
        ],
        30 | 32 => vec![
            color_bits[0] as u8,
            color_bits[1] as u8,
            color_bits[2] as u8,
            color_bits[3] as u8,
        ],
        31 => vec![snorm8(f[0]), snorm8(f[1]), snorm8(f[2]), snorm8(f[3])],
        87 | 88 | 90 | 92 => vec![unorm8(f[2]), unorm8(f[1]), unorm8(f[0]), unorm8(f[3])],
        91 | 93 => vec![
            linear_to_srgb_u8(f[2]),
            linear_to_srgb_u8(f[1]),
            linear_to_srgb_u8(f[0]),
            unorm8(f[3]),
        ],
        33 | 34 => f[..2]
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect(),
        35 => f[..2]
            .iter()
            .flat_map(|&v| unorm16(v).to_le_bytes())
            .collect(),
        36 | 38 => color_bits[..2]
            .iter()
            .flat_map(|&w| (w as u16).to_le_bytes())
            .collect(),
        37 => f[..2]
            .iter()
            .flat_map(|&v| snorm16(v).to_le_bytes())
            .collect(),
        21 | 22 | 39..=45 | 47 => color_bits[0].to_le_bytes().to_vec(),
        48 | 49 => vec![unorm8(f[0]), unorm8(f[1])],
        50 | 52 => vec![color_bits[0] as u8, color_bits[1] as u8],
        51 => vec![snorm8(f[0]), snorm8(f[1])],
        53 | 54 => f32_to_f16_bits(f[0]).to_le_bytes().to_vec(),
        55 | 56 => unorm16(f[0]).to_le_bytes().to_vec(),
        57 | 59 => (color_bits[0] as u16).to_le_bytes().to_vec(),
        58 => snorm16(f[0]).to_le_bytes().to_vec(),
        60 | 61 => vec![unorm8(f[0])],
        62 | 64 => vec![color_bits[0] as u8],
        63 => vec![snorm8(f[0])],
        // DXGI_FORMAT_A8_UNORM is backed by VK_FORMAT_R8_UNORM + component swizzle.
        65 => vec![unorm8(f[3])],
        67 => f32_to_rgb9e5_sharedexp(f[0], f[1], f[2])
            .to_le_bytes()
            .to_vec(),
        _ => vec![unorm8(f[0]), unorm8(f[1]), unorm8(f[2]), unorm8(f[3])],
    }
}

/// Validates and translates D3D12 `SetPredication` parameters to Vulkan
/// `VkConditionalRenderingBeginInfoEXT` `(offset, flags)`.
///
/// Per `VK_EXT_conditional_rendering`, `offset` must be 4-byte aligned and
/// cover a 32-bit predicate value inside `buf_size`.
/// D3D12 `EQUAL_ZERO` (0) skips when value == 0 (`flags = 0`);
/// D3D12 `NOT_EQUAL_ZERO` (1) skips when value != 0 (`INVERTED`).
#[inline]
#[must_use]
pub(super) const fn resolve_conditional_rendering_params(
    offset: u64,
    buf_size: u64,
    op: u32,
) -> Option<(u64, VkFlags)> {
    if (offset & 3) != 0 {
        return None;
    }
    match offset.checked_add(4) {
        Some(end) if end <= buf_size => {
            let flags = if op != 0 {
                VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT
            } else {
                0
            };
            Some((offset, flags))
        }
        _ => None,
    }
}

/// Extracts a uniform 32-bit fill word when a `FillBuffer` pattern can be
/// expressed via `vkCmdFillBuffer`; returns `None` for non-uniform patterns
/// (such as distinct 4-component `uint4` / `float4` UAV clears) so callers
/// use the staging copy fallback instead.
#[inline]
#[must_use]
pub(super) fn fill_buffer_uniform_word(pattern: &[u8]) -> Option<u32> {
    match pattern.len() {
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
    }
}

pub(super) fn dxgi_to_vk_vertex_format(dxgi_format: u32) -> u32 {
    match dxgi_format {
        0 => VK_FORMAT_R32G32B32A32_SFLOAT,
        6 => VK_FORMAT_R32G32B32_SFLOAT,
        7 => 104, // VK_FORMAT_R32G32B32_UINT
        8 => 105, // VK_FORMAT_R32G32B32_SINT
        _ => dxgi_to_vk_image_format(dxgi_format, false),
    }
}

pub(super) fn dxgi_format_byte_size(dxgi_format: u32) -> u32 {
    match dxgi_format {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        23..=47 | 87..=93 => 4,
        48..=59 => 2,
        60..=65 => 1,
        _ => 4,
    }
}

/// Returns the per-texel byte size in a staging buffer for buffer<->image copies.
/// For combined depth/stencil formats, Vulkan copies the depth aspect plane alone
/// (`D32_SFLOAT_S8_UINT` depth plane is 4-byte `f32`, not 8 bytes).
pub(super) fn copy_aspect_texel_bytes(dxgi_format: u32, is_depth: bool, vk_format: u32) -> u32 {
    if is_depth {
        match vk_format {
            124 => 2,             // VK_FORMAT_D16_UNORM
            126 | 129 | 130 => 4, // D32_SFLOAT, D24_UNORM_S8_UINT, D32_SFLOAT_S8_UINT (depth plane)
            _ => dxgi_format_byte_size(dxgi_format),
        }
    } else {
        dxgi_format_byte_size(dxgi_format)
    }
    .max(1)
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

/// Maps a D3D12 `D3D12_BLEND` enum value to a Vulkan `VkBlendFactor`, falling back from
/// `SRC1_*` dual-source factors to single-source `SRC_*` factors when `dualSrcBlend` is unavailable.
pub(super) fn d3d12_blend_to_vk_checked(blend: u32, dual_src_blend_supported: bool) -> u32 {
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
        14 => 10, // BLEND_FACTOR -> CONSTANT_COLOR
        15 => 11, // INV_BLEND_FACTOR -> ONE_MINUS_CONSTANT_COLOR
        16 => {
            if dual_src_blend_supported {
                15 // VK_BLEND_FACTOR_SRC1_COLOR
            } else {
                2 // fallback: SRC_COLOR
            }
        }
        17 => {
            if dual_src_blend_supported {
                16 // VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR
            } else {
                3 // fallback: INV_SRC_COLOR
            }
        }
        18 => {
            if dual_src_blend_supported {
                17 // VK_BLEND_FACTOR_SRC1_ALPHA
            } else {
                6 // fallback: SRC_ALPHA
            }
        }
        19 => {
            if dual_src_blend_supported {
                18 // VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA
            } else {
                7 // fallback: INV_SRC_ALPHA
            }
        }
        20 => 12, // ALPHA_FACTOR -> CONSTANT_ALPHA
        21 => 13, // INV_ALPHA_FACTOR -> ONE_MINUS_CONSTANT_ALPHA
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
        33..=64 => VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
        _ => VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    }
}

/// Returns the patch control-point count (`1..=32`) for a D3D12
/// `D3D_PRIMITIVE_TOPOLOGY_*_CONTROL_POINT_PATCHLIST` (`33..=64`) value.
#[must_use]
pub const fn d3d12_patch_topology_control_points(topo: u32) -> Option<u32> {
    if topo >= 33 && topo <= 64 {
        Some(topo - 32)
    } else {
        None
    }
}

/// Resolves and clamps tessellation `patchControlPoints` into `1..=min(max_patch_size, 32)`.
#[must_use]
pub const fn resolve_tessellation_patch_control_points(
    explicit_cp: u32,
    d3d_topology: u32,
    max_patch_size: u32,
) -> u32 {
    let raw = if let Some(from_topo) = d3d12_patch_topology_control_points(d3d_topology) {
        from_topo
    } else if explicit_cp > 0 {
        explicit_cp
    } else {
        3
    };
    let cap = if max_patch_size == 0 {
        1
    } else if max_patch_size > 32 {
        32
    } else {
        max_patch_size
    };
    if raw < 1 {
        1
    } else if raw > cap {
        cap
    } else {
        raw
    }
}

/// Decodes a raw `D3D12_SHADING_RATE` enum value (`1X1=0x0`, `1X2=0x1`, `2X1=0x4`, `2X2=0x5`,
/// `2X4=0x6`, `4X2=0x9`, `4X4=0xA`) into `(width, height)`.
#[must_use]
pub const fn d3d12_shading_rate_enum_to_size(rate: u32) -> (u32, u32) {
    match rate {
        0x0 => (1, 1),
        0x1 => (1, 2),
        0x4 => (2, 1),
        0x5 => (2, 2),
        0x6 => (2, 4),
        0x9 => (4, 2),
        0xA => (4, 4),
        _ => (1, 1),
    }
}

/// Translates a D3D12 variable fragment shading rate `(width, height)` into a valid Vulkan
/// `VkExtent2D` `(w, h)` clamped to the physical device's `max_fragment_size`.
#[must_use]
pub const fn d3d12_shading_rate_to_vk_extent(
    width: u32,
    height: u32,
    max_size: [u32; 2],
) -> (u32, u32) {
    let max_w = max_size[0];
    let max_h = max_size[1];
    let can_4x4 = max_w >= 4 && max_h >= 4;
    let can_4x2 = max_w >= 4 && max_h >= 2;
    let can_2x4 = max_w >= 2 && max_h >= 4;
    let can_2x2 = max_w >= 2 && max_h >= 2;
    let can_2x1 = max_w >= 2 && max_h >= 1;
    let can_1x2 = max_w >= 1 && max_h >= 2;
    match (width, height) {
        (1, 1) => (1, 1),
        (1, 2) if can_1x2 => (1, 2),
        (2, 1) if can_2x1 => (2, 1),
        (2, 2) if can_2x2 => (2, 2),
        (2, 4) if can_2x4 => (2, 4),
        (2, 4) if can_2x2 => (2, 2),
        (4, 2) if can_4x2 => (4, 2),
        (4, 2) if can_2x2 => (2, 2),
        (4, 4) if can_4x4 => (4, 4),
        (4, 4) if can_4x2 => (4, 2),
        (4, 4) if can_2x4 => (2, 4),
        (4, 4) if can_2x2 => (2, 2),
        (4, _) if can_2x1 => (2, 1),
        (_, 4) if can_1x2 => (1, 2),
        (2, _) if can_2x1 => (2, 1),
        (_, 2) if can_1x2 => (1, 2),
        _ => (1, 1),
    }
}

/// Translates a `D3D12_SHADING_RATE_COMBINER` (`0=PASSTHROUGH`, `1=OVERRIDE`, `2=MIN`, `3=MAX`,
/// `4=SUM`) into a `VkFragmentShadingRateCombinerOpKHR` (`0=KEEP`, `1=REPLACE`, `2=MIN`, `3=MAX`,
/// `4=MUL`), honoring device feature gating (`VUID-vkCmdSetFragmentShadingRateKHR-combinerOps-*`).
#[must_use]
pub const fn d3d12_shading_rate_combiner_to_vk(
    combiner: u32,
    stage_supported: bool,
    non_trivial_supported: bool,
) -> u32 {
    if !stage_supported {
        return 0; // VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR
    }
    match combiner {
        0 => 0,                          // PASSTHROUGH -> KEEP
        1 => 1,                          // OVERRIDE -> REPLACE
        2 if non_trivial_supported => 2, // MIN -> MIN
        3 if non_trivial_supported => 3, // MAX -> MAX
        4 if non_trivial_supported => 4, // SUM -> MUL
        _ => 0,                          // Fallback -> KEEP
    }
}

/// Decodes D3D12 `Shader4ComponentMapping` (`D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING`)
/// into Vulkan `VkComponentMapping` `[r, g, b, a]` swizzles.
///
/// Handles `DXGI_FORMAT_A8_UNORM` (65, emulated via `VK_FORMAT_R8_UNORM` where alpha
/// resides in memory channel R) and `DXGI_FORMAT_B8G8R8X8_*` (88, 93, where unused X8
/// defaults to 1.0).
pub(super) fn decode_d3d12_shader_4_component_mapping(mapping: u32, dxgi_format: u32) -> [u32; 4] {
    let eff_mapping = if mapping == 0 { 0x1688 } else { mapping };
    let is_a8 = dxgi_format == 65;
    let is_stencil_g = matches!(dxgi_format, 22 | 47);
    let is_bgrx = matches!(dxgi_format, 88 | 93);
    let mut out = [0u32; 4];
    for (i, dst) in out.iter_mut().enumerate() {
        let sel = (eff_mapping >> (i * 3)) & 0x7;
        *dst = if is_a8 {
            match sel {
                0 | 1 | 2 | 4 => VK_COMPONENT_SWIZZLE_ZERO,
                3 => VK_COMPONENT_SWIZZLE_R,
                5 => VK_COMPONENT_SWIZZLE_ONE,
                _ => VK_COMPONENT_SWIZZLE_IDENTITY,
            }
        } else if is_stencil_g {
            // D3D12 X24_TYPELESS_G8_UINT / X32_TYPELESS_G8X24_UINT exposes stencil on component 1 (.g),
            // whereas Vulkan VK_IMAGE_ASPECT_STENCIL_BIT views expose stencil on component 0 (.r).
            match sel {
                1 => VK_COMPONENT_SWIZZLE_R,
                0 | 2 | 3 | 4 => VK_COMPONENT_SWIZZLE_ZERO,
                5 => VK_COMPONENT_SWIZZLE_ONE,
                _ => VK_COMPONENT_SWIZZLE_IDENTITY,
            }
        } else {
            match sel {
                0 => VK_COMPONENT_SWIZZLE_R,
                1 => VK_COMPONENT_SWIZZLE_G,
                2 => VK_COMPONENT_SWIZZLE_B,
                3 => {
                    if is_bgrx {
                        VK_COMPONENT_SWIZZLE_ONE
                    } else {
                        VK_COMPONENT_SWIZZLE_A
                    }
                }
                4 => VK_COMPONENT_SWIZZLE_ZERO,
                5 => VK_COMPONENT_SWIZZLE_ONE,
                _ => VK_COMPONENT_SWIZZLE_IDENTITY,
            }
        };
    }
    if out
        == [
            VK_COMPONENT_SWIZZLE_R,
            VK_COMPONENT_SWIZZLE_G,
            VK_COMPONENT_SWIZZLE_B,
            VK_COMPONENT_SWIZZLE_A,
        ]
    {
        [VK_COMPONENT_SWIZZLE_IDENTITY; 4]
    } else {
        out
    }
}

/// Maps `D3D12_SRV_DIMENSION` to `VkImageViewType`, clamped to the backing image's layer count.
pub(super) fn d3d12_srv_view_type(
    view_dimension: u32,
    image_array_layers: u32,
    is_3d: bool,
) -> u32 {
    match view_dimension {
        2 => VK_IMAGE_VIEW_TYPE_1D,
        3 => VK_IMAGE_VIEW_TYPE_1D_ARRAY,
        5 | 7 => VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        8 if is_3d => VK_IMAGE_VIEW_TYPE_3D,
        9 if image_array_layers >= 6 => VK_IMAGE_VIEW_TYPE_CUBE,
        10 if image_array_layers >= 6 => VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
        _ => VK_IMAGE_VIEW_TYPE_2D_VAL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_4_component_mapping_decodes_identity_and_font_swizzles() {
        assert_eq!(
            decode_d3d12_shader_4_component_mapping(0x1688, 28),
            [0, 0, 0, 0]
        );
        assert_eq!(decode_d3d12_shader_4_component_mapping(0, 28), [0, 0, 0, 0]);
        // (R, R, R, G) for R8G8_UNORM font atlas: D3D12_ENCODE(0, 0, 0, 1) = 0x1200
        assert_eq!(
            decode_d3d12_shader_4_component_mapping(0x1200, 49),
            [
                VK_COMPONENT_SWIZZLE_R,
                VK_COMPONENT_SWIZZLE_R,
                VK_COMPONENT_SWIZZLE_R,
                VK_COMPONENT_SWIZZLE_G,
            ]
        );
        // (1, 1, 1, R) for R8_UNORM font atlas: D3D12_ENCODE(5, 5, 5, 0) = 0x116D
        assert_eq!(
            decode_d3d12_shader_4_component_mapping(0x116D, 61),
            [
                VK_COMPONENT_SWIZZLE_ONE,
                VK_COMPONENT_SWIZZLE_ONE,
                VK_COMPONENT_SWIZZLE_ONE,
                VK_COMPONENT_SWIZZLE_R,
            ]
        );
        // (R, R, R, R) with ALWAYS_SET_BIT = 0x1000
        assert_eq!(
            decode_d3d12_shader_4_component_mapping(0x1000, 61),
            [
                VK_COMPONENT_SWIZZLE_R,
                VK_COMPONENT_SWIZZLE_R,
                VK_COMPONENT_SWIZZLE_R,
                VK_COMPONENT_SWIZZLE_R,
            ]
        );
        // A8_UNORM (65) default maps to (0, 0, 0, R)
        assert_eq!(
            decode_d3d12_shader_4_component_mapping(0x1688, 65),
            [
                VK_COMPONENT_SWIZZLE_ZERO,
                VK_COMPONENT_SWIZZLE_ZERO,
                VK_COMPONENT_SWIZZLE_ZERO,
                VK_COMPONENT_SWIZZLE_R,
            ]
        );
    }

    #[test]
    fn dxgi_byte_size_and_vk_texel_bytes_cover_typeless_and_packed_formats() {
        assert_eq!(dxgi_format_byte_size(5), 12); // R32G32B32_TYPELESS
        assert_eq!(dxgi_format_byte_size(46), 4); // R24_UNORM_X8_TYPELESS
        assert_eq!(dxgi_format_byte_size(48), 2); // R8G8_TYPELESS
        assert_eq!(dxgi_format_byte_size(60), 1); // R8_TYPELESS
        assert_eq!(dxgi_format_byte_size(93), 4); // B8G8R8X8_UNORM_SRGB
        assert_eq!(vk_format_texel_bytes(104), 12); // R32G32B32_UINT
        assert_eq!(vk_format_texel_bytes(124), 2); // D16_UNORM
        assert_eq!(vk_format_texel_bytes(130), 8); // D32_SFLOAT_S8_UINT
        assert!(vk_format_is_integer(VK_FORMAT_R32_UINT));
        assert!(vk_format_is_integer(99)); // R32_SINT
        assert!(vk_format_is_integer(68)); // A2B10G10R10_UINT_PACK32
        assert!(vk_format_is_integer(95)); // R16G16B16A16_UINT
        assert!(!vk_format_is_integer(VK_FORMAT_R8G8B8A8_UNORM));
        assert!(!vk_format_is_integer(VK_FORMAT_R16G16B16A16_SFLOAT));
        assert!(!vk_format_is_integer(64)); // A2B10G10R10_UNORM_PACK32
    }

    #[test]
    fn patchlist_topology_and_control_points_map_and_clamp() {
        assert_eq!(d3d12_topology_to_vk(33), VK_PRIMITIVE_TOPOLOGY_PATCH_LIST);
        assert_eq!(d3d12_topology_to_vk(35), VK_PRIMITIVE_TOPOLOGY_PATCH_LIST);
        assert_eq!(d3d12_topology_to_vk(64), VK_PRIMITIVE_TOPOLOGY_PATCH_LIST);
        assert_eq!(
            d3d12_topology_to_vk(32),
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
        );
        assert_eq!(
            d3d12_topology_to_vk(65),
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
        );
        for cp in 1..=32u32 {
            assert_eq!(d3d12_patch_topology_control_points(32 + cp), Some(cp));
            assert_eq!(
                resolve_tessellation_patch_control_points(0, 32 + cp, 32),
                cp
            );
        }
        assert_eq!(d3d12_patch_topology_control_points(4), None);
        assert_eq!(resolve_tessellation_patch_control_points(0, 4, 32), 3);
        assert_eq!(resolve_tessellation_patch_control_points(4, 4, 32), 4);
        assert_eq!(resolve_tessellation_patch_control_points(40, 4, 32), 32);
        assert_eq!(resolve_tessellation_patch_control_points(16, 4, 8), 8);
        assert_eq!(resolve_tessellation_patch_control_points(0, 64, 16), 16);
        assert_eq!(resolve_tessellation_patch_control_points(3, 4, 0), 1);
    }

    #[test]
    fn vrs_shading_rates_and_combiners_map_exactly_and_respect_limits() {
        assert_eq!(d3d12_shading_rate_enum_to_size(0x0), (1, 1));
        assert_eq!(d3d12_shading_rate_enum_to_size(0x1), (1, 2));
        assert_eq!(d3d12_shading_rate_enum_to_size(0x4), (2, 1));
        assert_eq!(d3d12_shading_rate_enum_to_size(0x5), (2, 2));
        assert_eq!(d3d12_shading_rate_enum_to_size(0x6), (2, 4));
        assert_eq!(d3d12_shading_rate_enum_to_size(0x9), (4, 2));
        assert_eq!(d3d12_shading_rate_enum_to_size(0xA), (4, 4));
        assert_eq!(d3d12_shading_rate_enum_to_size(0xFF), (1, 1));

        for &(w, h) in &[(1, 1), (1, 2), (2, 1), (2, 2), (2, 4), (4, 2), (4, 4)] {
            assert_eq!(d3d12_shading_rate_to_vk_extent(w, h, [4, 4]), (w, h));
            assert_eq!(d3d12_shading_rate_to_vk_extent(w, h, [1, 1]), (1, 1));
        }
        assert_eq!(d3d12_shading_rate_to_vk_extent(2, 4, [2, 2]), (2, 2));
        assert_eq!(d3d12_shading_rate_to_vk_extent(4, 2, [2, 2]), (2, 2));
        assert_eq!(d3d12_shading_rate_to_vk_extent(4, 4, [2, 2]), (2, 2));
        assert_eq!(d3d12_shading_rate_to_vk_extent(4, 4, [4, 2]), (4, 2));
        assert_eq!(d3d12_shading_rate_to_vk_extent(2, 4, [4, 2]), (2, 2));
        assert_eq!(d3d12_shading_rate_to_vk_extent(4, 4, [2, 4]), (2, 4));
        assert_eq!(d3d12_shading_rate_to_vk_extent(4, 2, [2, 4]), (2, 2));

        // PASSTHROUGH=0->KEEP(0), OVERRIDE=1->REPLACE(1), MIN=2->MIN(2), MAX=3->MAX(3), SUM=4->MUL(4)
        for c in 0..=4u32 {
            assert_eq!(d3d12_shading_rate_combiner_to_vk(c, true, true), c);
            assert_eq!(d3d12_shading_rate_combiner_to_vk(c, false, true), 0);
        }
        assert_eq!(d3d12_shading_rate_combiner_to_vk(0, true, false), 0);
        assert_eq!(d3d12_shading_rate_combiner_to_vk(1, true, false), 1);
        assert_eq!(d3d12_shading_rate_combiner_to_vk(2, true, false), 0);
        assert_eq!(d3d12_shading_rate_combiner_to_vk(3, true, false), 0);
        assert_eq!(d3d12_shading_rate_combiner_to_vk(4, true, false), 0);
        assert_eq!(d3d12_shading_rate_combiner_to_vk(99, true, true), 0);
    }

    #[test]
    fn conservative_raster_and_tess_abi_layouts_match_vulkan_spec() {
        use crate::vulkan::{
            VkPhysicalDeviceConservativeRasterizationPropertiesEXT,
            VkPipelineRasterizationConservativeStateCreateInfoEXT,
            VkPipelineTessellationStateCreateInfo, VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT,
            VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT,
            VK_CONSERVATIVE_RASTERIZATION_MODE_UNDERESTIMATE_EXT, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT,
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
            VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
        };
        assert_eq!(
            VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
            21
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT,
            1_000_101_000
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
            1_000_101_001
        );
        assert_eq!(VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT, 0);
        assert_eq!(VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT, 1);
        assert_eq!(VK_CONSERVATIVE_RASTERIZATION_MODE_UNDERESTIMATE_EXT, 2);
        assert_eq!(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, 0x0000_0002);
        assert_eq!(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, 0x0000_0004);
        assert_eq!(VK_PRIMITIVE_TOPOLOGY_PATCH_LIST, 10);
        assert_eq!(
            std::mem::size_of::<VkPipelineTessellationStateCreateInfo>(),
            24
        );
        assert_eq!(
            std::mem::size_of::<VkPipelineRasterizationConservativeStateCreateInfoEXT>(),
            32
        );
        assert_eq!(
            std::mem::size_of::<VkPhysicalDeviceConservativeRasterizationPropertiesEXT>(),
            56
        );
    }

    #[test]
    fn clear_texel_encodes_snorm_sint_and_uint_formats_accurately() {
        let neg_one = (-1.0f32).to_bits();
        let half = 0.5f32.to_bits();
        let one = 1.0f32.to_bits();
        let zero = 0.0f32.to_bits();

        // DXGI 31: R8G8B8A8_SNORM
        let sn8 = encode_dxgi_clear_texel(31, [neg_one, zero, one, half]);
        assert_eq!(sn8, vec![(-127i8) as u8, 0, 127, 64]);

        // DXGI 32: R8G8B8A8_SINT
        let si8 = encode_dxgi_clear_texel(32, [(-5i32) as u32, 12, 0, 127]);
        assert_eq!(si8, vec![(-5i8) as u8, 12, 0, 127]);

        // DXGI 13: R16G16B16A16_SNORM
        let sn16 = encode_dxgi_clear_texel(13, [neg_one, zero, one, zero]);
        assert_eq!(sn16.len(), 8);
        assert_eq!(i16::from_le_bytes([sn16[0], sn16[1]]), -32767);
        assert_eq!(i16::from_le_bytes([sn16[2], sn16[3]]), 0);
        assert_eq!(i16::from_le_bytes([sn16[4], sn16[5]]), 32767);

        // DXGI 36 / 37: R16G16_UINT / R16G16_SNORM
        assert_eq!(
            encode_dxgi_clear_texel(36, [0x1234, 0xABCD, 0, 0]),
            vec![0x34, 0x12, 0xCD, 0xAB]
        );
        let rg16_sn = encode_dxgi_clear_texel(37, [neg_one, one, 0, 0]);
        assert_eq!(rg16_sn.len(), 4);
        assert_eq!(i16::from_le_bytes([rg16_sn[0], rg16_sn[1]]), -32767);
        assert_eq!(i16::from_le_bytes([rg16_sn[2], rg16_sn[3]]), 32767);

        // DXGI 50 / 51 / 52: R8G8_UINT / SNORM / SINT
        assert_eq!(
            encode_dxgi_clear_texel(50, [0xAA, 0x55, 0, 0]),
            vec![0xAA, 0x55]
        );
        assert_eq!(
            encode_dxgi_clear_texel(51, [neg_one, one, 0, 0]),
            vec![(-127i8) as u8, 127]
        );
        assert_eq!(
            encode_dxgi_clear_texel(52, [(-12i32) as u32, 34, 0, 0]),
            vec![(-12i8) as u8, 34]
        );

        // DXGI 58 / 63: R16_SNORM / R8_SNORM
        let r16_sn = encode_dxgi_clear_texel(58, [neg_one, 0, 0, 0]);
        assert_eq!(i16::from_le_bytes([r16_sn[0], r16_sn[1]]), -32767);
        assert_eq!(
            encode_dxgi_clear_texel(63, [neg_one, 0, 0, 0]),
            vec![(-127i8) as u8]
        );

        // DXGI 26: R11G11B10_FLOAT (unsigned 11/11/10 packed HDR float)
        let r11_hdr = encode_dxgi_clear_texel(
            26,
            [
                2.5f32.to_bits(),
                5.0f32.to_bits(),
                9.0f32.to_bits(),
                1.0f32.to_bits(),
            ],
        );
        let packed = u32::from_le_bytes([r11_hdr[0], r11_hdr[1], r11_hdr[2], r11_hdr[3]]);
        assert_eq!(packed & 0x7FF, (16u32 << 6) | 16); // 2.5 = 1.25 * 2^1
        assert_eq!((packed >> 11) & 0x7FF, (17u32 << 6) | 16); // 5.0 = 1.25 * 2^2
        assert_eq!((packed >> 22) & 0x3FF, (18u32 << 5) | 4); // 9.0 = 1.125 * 2^3
                                                              // Negative clamps to +0.0 per spec; +Inf encodes to exponent 31, mantissa 0.
        let r11_edge = encode_dxgi_clear_texel(
            26,
            [
                (-1.0f32).to_bits(),
                f32::INFINITY.to_bits(),
                0.0f32.to_bits(),
                0,
            ],
        );
        let packed_edge = u32::from_le_bytes([r11_edge[0], r11_edge[1], r11_edge[2], r11_edge[3]]);
        assert_eq!(packed_edge & 0x7FF, 0);
        assert_eq!((packed_edge >> 11) & 0x7FF, 0x7C0);
        assert_eq!((packed_edge >> 22) & 0x3FF, 0);
    }

    #[test]
    fn clear_texel_audit_covers_all_supported_uncompressed_dxgi_formats() {
        // Verify every non-depth, non-BC format mapped by dxgi_to_vk_image_format produces
        // the exact texel byte length reported by vk_format_texel_bytes.
        let formats: &[u32] = &[
            1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28, 29,
            30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52,
            53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 87, 88, 90, 91, 92, 93,
        ];
        for &dxgi in formats {
            let vk_fmt = dxgi_to_vk_image_format(dxgi, false);
            let expected_len = vk_format_texel_bytes(vk_fmt) as usize;
            let got = encode_dxgi_clear_texel(dxgi, [0x3F80_0000; 4]);
            assert_eq!(
                got.len(),
                expected_len,
                "DXGI format {dxgi} (vk {vk_fmt}) byte length mismatch"
            );
        }

        // Typeless RGBA32F (1) and RG32F (15) preserve raw 32-bit words.
        let f32_bits = [
            1.25f32.to_bits(),
            (-2.5f32).to_bits(),
            3.75f32.to_bits(),
            0.5f32.to_bits(),
        ];
        assert_eq!(encode_dxgi_clear_texel(1, f32_bits).len(), 16);
        assert_eq!(encode_dxgi_clear_texel(2, f32_bits), {
            let mut v = Vec::new();
            for w in f32_bits {
                v.extend_from_slice(&w.to_le_bytes());
            }
            v
        });
        assert_eq!(
            encode_dxgi_clear_texel(15, f32_bits),
            encode_dxgi_clear_texel(16, f32_bits)
        );
        assert_eq!(
            encode_dxgi_clear_texel(41, [f32_bits[0], 0, 0, 0]),
            f32_bits[0].to_le_bytes()
        );

        // sRGB formats encode linear RGB to sRGB while keeping alpha linear.
        let srgb_in = [
            0.25f32.to_bits(),
            0.5f32.to_bits(),
            0.75f32.to_bits(),
            0.6f32.to_bits(),
        ];
        assert_eq!(
            encode_dxgi_clear_texel(29, srgb_in),
            vec![137, 188, 225, 153]
        );
        assert_eq!(
            encode_dxgi_clear_texel(91, srgb_in),
            vec![225, 188, 137, 153]
        );
        assert_eq!(
            encode_dxgi_clear_texel(93, srgb_in),
            vec![225, 188, 137, 153]
        );

        // Linear BGRA / BGRX formats preserve BGRA byte order.
        let rgba_lin = [
            1.0f32.to_bits(),
            0.5f32.to_bits(),
            0.0f32.to_bits(),
            0.25f32.to_bits(),
        ];
        assert_eq!(encode_dxgi_clear_texel(87, rgba_lin), vec![0, 128, 255, 64]);
        assert_eq!(encode_dxgi_clear_texel(88, rgba_lin), vec![0, 128, 255, 64]);
        assert_eq!(encode_dxgi_clear_texel(90, rgba_lin), vec![0, 128, 255, 64]);
        assert_eq!(encode_dxgi_clear_texel(92, rgba_lin), vec![0, 128, 255, 64]);

        // R10G10B10A2_UNORM (24) and R10G10B10A2_UINT (25).
        let r10_unorm = encode_dxgi_clear_texel(
            24,
            [
                1.0f32.to_bits(),
                0.5f32.to_bits(),
                0.0f32.to_bits(),
                (2.0f32 / 3.0f32).to_bits(),
            ],
        );
        let r10_w = u32::from_le_bytes([r10_unorm[0], r10_unorm[1], r10_unorm[2], r10_unorm[3]]);
        assert_eq!(r10_w & 0x3FF, 1023);
        assert_eq!((r10_w >> 10) & 0x3FF, 512);
        assert_eq!((r10_w >> 20) & 0x3FF, 0);
        assert_eq!((r10_w >> 30) & 0x3, 2);
        let r10_uint = encode_dxgi_clear_texel(25, [0x7FF, 0x123, 0x3FF, 0xF]);
        let r10_uw = u32::from_le_bytes([r10_uint[0], r10_uint[1], r10_uint[2], r10_uint[3]]);
        assert_eq!(r10_uw, 0x3FF | (0x123 << 10) | (0x3FF << 20) | (0x3 << 30));

        // R16 / RG16 / RGBA16 float IEEE round-to-nearest-even and subnormals.
        // 0.3f32 rounds to 0x34CD in f16 (truncation would yield 0x34CC).
        let r16_round = encode_dxgi_clear_texel(54, [0.3f32.to_bits(), 0, 0, 0]);
        assert_eq!(u16::from_le_bytes([r16_round[0], r16_round[1]]), 0x34CD);
        // Smallest positive f16 subnormal: 2^-24.
        let sub_bits = 2.0f32.powi(-24).to_bits();
        let r16_sub = encode_dxgi_clear_texel(53, [sub_bits, 0, 0, 0]);
        assert_eq!(u16::from_le_bytes([r16_sub[0], r16_sub[1]]), 0x0001);
        let rg16f = encode_dxgi_clear_texel(33, [1.5f32.to_bits(), (-2.0f32).to_bits(), 0, 0]);
        assert_eq!(u16::from_le_bytes([rg16f[0], rg16f[1]]), 0x3E00);
        assert_eq!(u16::from_le_bytes([rg16f[2], rg16f[3]]), 0xC000);
        let rgba16f = encode_dxgi_clear_texel(
            10,
            [
                1.0f32.to_bits(),
                2.0f32.to_bits(),
                (-0.5f32).to_bits(),
                0.3f32.to_bits(),
            ],
        );
        assert_eq!(u16::from_le_bytes([rgba16f[0], rgba16f[1]]), 0x3C00);
        assert_eq!(u16::from_le_bytes([rgba16f[2], rgba16f[3]]), 0x4000);
        assert_eq!(u16::from_le_bytes([rgba16f[4], rgba16f[5]]), 0xB800);
        assert_eq!(u16::from_le_bytes([rgba16f[6], rgba16f[7]]), 0x34CD);

        // R8G8_UNORM (48/49), R8_UNORM (60/61), and A8_UNORM (65 reads alpha f[3]).
        assert_eq!(
            encode_dxgi_clear_texel(48, [0.25f32.to_bits(), 0.75f32.to_bits(), 0, 0]),
            vec![64, 191]
        );
        assert_eq!(
            encode_dxgi_clear_texel(49, [0.5f32.to_bits(), 1.0f32.to_bits(), 0, 0]),
            vec![128, 255]
        );
        assert_eq!(
            encode_dxgi_clear_texel(60, [0.2f32.to_bits(), 0, 0, 0]),
            vec![51]
        );
        assert_eq!(
            encode_dxgi_clear_texel(61, [0.8f32.to_bits(), 0, 0, 0]),
            vec![204]
        );
        assert_eq!(
            encode_dxgi_clear_texel(
                65,
                [
                    0.1f32.to_bits(),
                    0.2f32.to_bits(),
                    0.3f32.to_bits(),
                    0.75f32.to_bits(),
                ]
            ),
            vec![191]
        );

        // R9G9B9E5_SHAREDEXP (67): (1.0, 2.0, 4.0) -> rm=64, gm=128, bm=256, exp=18.
        let r9 = encode_dxgi_clear_texel(
            67,
            [
                1.0f32.to_bits(),
                2.0f32.to_bits(),
                4.0f32.to_bits(),
                1.0f32.to_bits(),
            ],
        );
        let r9_w = u32::from_le_bytes([r9[0], r9[1], r9[2], r9[3]]);
        assert_eq!(r9_w & 0x1FF, 64);
        assert_eq!((r9_w >> 9) & 0x1FF, 128);
        assert_eq!((r9_w >> 18) & 0x1FF, 256);
        assert_eq!((r9_w >> 27) & 0x1F, 18);
        // Clamp negative/NaN to 0 and overflow to MAX_VAL (65408.0 -> rm=511, exp=31).
        let r9_edge = encode_dxgi_clear_texel(
            67,
            [
                100_000.0f32.to_bits(),
                (-3.0f32).to_bits(),
                f32::NAN.to_bits(),
                0,
            ],
        );
        let r9_ew = u32::from_le_bytes([r9_edge[0], r9_edge[1], r9_edge[2], r9_edge[3]]);
        assert_eq!(r9_ew & 0x1FF, 511);
        assert_eq!((r9_ew >> 9) & 0x1FF, 0);
        assert_eq!((r9_ew >> 18) & 0x1FF, 0);
        assert_eq!((r9_ew >> 27) & 0x1F, 31);

        // NaN inputs safely encode to zero for UNORM/SNORM helpers.
        let nan = f32::NAN.to_bits();
        assert_eq!(encode_dxgi_clear_texel(11, [nan; 4]), vec![0; 8]);
        assert_eq!(encode_dxgi_clear_texel(13, [nan; 4]), vec![0; 8]);
        assert_eq!(encode_dxgi_clear_texel(29, [nan; 4]), vec![0; 4]);
        assert_eq!(encode_dxgi_clear_texel(31, [nan; 4]), vec![0; 4]);
    }

    #[test]
    fn conditional_rendering_params_validate_alignment_bounds_and_op() {
        // EQUAL_ZERO (0) -> flags = 0 (skip when predicate == 0).
        assert_eq!(resolve_conditional_rendering_params(0, 16, 0), Some((0, 0)));
        assert_eq!(
            resolve_conditional_rendering_params(12, 16, 0),
            Some((12, 0))
        );
        // NOT_EQUAL_ZERO (1) -> INVERTED bit (skip when predicate != 0).
        assert_eq!(
            resolve_conditional_rendering_params(8, 16, 1),
            Some((8, VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT))
        );
        // Unaligned offset rejected.
        assert_eq!(resolve_conditional_rendering_params(2, 16, 0), None);
        assert_eq!(resolve_conditional_rendering_params(5, 16, 1), None);
        // Out-of-bounds or overflow rejected.
        assert_eq!(resolve_conditional_rendering_params(16, 16, 0), None);
        assert_eq!(resolve_conditional_rendering_params(14, 16, 0), None);
        assert_eq!(
            resolve_conditional_rendering_params(u64::MAX - 2, u64::MAX, 0),
            None
        );
    }

    #[test]
    fn fill_buffer_uniform_word_distinguishes_uniform_and_distinct_uint4() {
        assert_eq!(fill_buffer_uniform_word(&[]), Some(0));
        assert_eq!(fill_buffer_uniform_word(&[0xAB]), Some(0xABAB_ABAB));
        assert_eq!(fill_buffer_uniform_word(&[0x34, 0x12]), Some(0x1234_1234));
        assert_eq!(
            fill_buffer_uniform_word(&0xDEAD_BEEFu32.to_le_bytes()),
            Some(0xDEAD_BEEF)
        );
        let uniform_u4: Vec<u8> = [0xCAFE_BABEu32; 4]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(fill_buffer_uniform_word(&uniform_u4), Some(0xCAFE_BABE));
        let distinct_u4: Vec<u8> = [0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(fill_buffer_uniform_word(&distinct_u4), None);
        let distinct_f4: Vec<u8> = [1.25f32, -2.5f32, 3.75f32, 0.0625f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(fill_buffer_uniform_word(&distinct_f4), None);
    }

    #[test]
    fn sparse_requirements2_struct_abi_matches_vulkan_spec() {
        assert_eq!(
            VK_STRUCTURE_TYPE_IMAGE_SPARSE_MEMORY_REQUIREMENTS_INFO_2,
            1_000_146_002
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_SPARSE_IMAGE_MEMORY_REQUIREMENTS_2,
            1_000_146_004
        );
        assert_eq!(std::mem::size_of::<VkSparseImageFormatProperties>(), 20);
        assert_eq!(std::mem::size_of::<VkSparseImageMemoryRequirements>(), 48);
        assert_eq!(
            std::mem::offset_of!(VkSparseImageMemoryRequirements, image_mip_tail_first_lod),
            20
        );
        assert_eq!(
            std::mem::offset_of!(VkSparseImageMemoryRequirements, image_mip_tail_size),
            24
        );
        assert_eq!(
            std::mem::offset_of!(VkSparseImageMemoryRequirements, image_mip_tail_offset),
            32
        );
        assert_eq!(
            std::mem::offset_of!(VkSparseImageMemoryRequirements, image_mip_tail_stride),
            40
        );
        assert_eq!(
            std::mem::size_of::<VkImageSparseMemoryRequirementsInfo2>(),
            24
        );
        assert_eq!(
            std::mem::offset_of!(VkImageSparseMemoryRequirementsInfo2, image),
            16
        );
        assert_eq!(std::mem::size_of::<VkSparseImageMemoryRequirements2>(), 64);
        assert_eq!(
            std::mem::offset_of!(VkSparseImageMemoryRequirements2, memory_requirements),
            16
        );
    }
}

#[cfg(test)]
mod vk14_abi_audit_tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn d3d12_vk_exec_ffi_constants_match_vk14_header() {
        assert_eq!(VK_ACCESS_COLOR_ATTACHMENT_READ_BIT, 0x80);
        assert_eq!(VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT, 0x100000);
        assert_eq!(VK_ACCESS_MEMORY_READ_BIT, 0x8000);
        assert_eq!(VK_ACCESS_MEMORY_WRITE_BIT, 0x10000);
        assert_eq!(VK_ACCESS_SHADER_READ_BIT, 0x20);
        assert_eq!(VK_ACCESS_SHADER_WRITE_BIT, 0x40);
        assert_eq!(VK_ACCESS_UNIFORM_READ_BIT, 0x8);
        assert_eq!(VK_ATTACHMENT_LOAD_OP_LOAD, 0);
        assert_eq!(VK_ATTACHMENT_LOAD_OP_DONT_CARE, 2);
        assert_eq!(VK_RESOLVE_MODE_NONE, 0);
        assert_eq!(VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, 1);
        assert_eq!(VK_RESOLVE_MODE_AVERAGE_BIT, 2);
        assert_eq!(VK_RESOLVE_MODE_MIN_BIT, 4);
        assert_eq!(VK_RESOLVE_MODE_MAX_BIT, 8);
        assert_eq!(VK_BORDER_COLOR_FLOAT_CUSTOM_EXT, 1000287003);
        assert_eq!(
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
            0x80000
        );
        assert_eq!(
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
            0x100000
        );
        assert_eq!(VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT, 0x200);
        assert_eq!(VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, 0x100);
        assert_eq!(VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR, 0x400);
        assert_eq!(VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, 0x20000);
        assert_eq!(VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT, 0x8);
        assert_eq!(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, 0x10);
        assert_eq!(VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, 0x4);
        assert_eq!(VK_COMPONENT_SWIZZLE_A, 6);
        assert_eq!(VK_COMPONENT_SWIZZLE_B, 5);
        assert_eq!(VK_COMPONENT_SWIZZLE_G, 4);
        assert_eq!(VK_COMPONENT_SWIZZLE_IDENTITY, 0);
        assert_eq!(VK_COMPONENT_SWIZZLE_ONE, 2);
        assert_eq!(VK_COMPONENT_SWIZZLE_R, 3);
        assert_eq!(VK_COMPONENT_SWIZZLE_ZERO, 1);
        assert_eq!(VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT, 0x1);
        assert_eq!(VK_CULL_MODE_BACK_BIT, 0x2);
        assert_eq!(VK_CULL_MODE_FRONT_BIT, 0x1);
        assert_eq!(VK_CULL_MODE_NONE, 0);
        assert_eq!(VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0x4);
        assert_eq!(VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, 0x1);
        assert_eq!(VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT, 0x2);
        assert_eq!(VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 0x1);
        assert_eq!(
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
            0x2
        );
        assert_eq!(VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1000150000);
        assert_eq!(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2);
        assert_eq!(VK_DESCRIPTOR_TYPE_SAMPLER, 0);
        assert_eq!(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7);
        assert_eq!(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3);
        assert_eq!(VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 5);
        assert_eq!(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 6);
        assert_eq!(VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 4);
        assert_eq!(VK_FORMAT_B8G8R8A8_UNORM, 44);
        assert_eq!(VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, 0x2);
        assert_eq!(VK_FORMAT_R32G32B32_SFLOAT, 106);
        assert_eq!(VK_FORMAT_R32_SFLOAT, 100);
        assert_eq!(VK_FORMAT_R32_UINT, 98);
        assert_eq!(VK_FORMAT_R8G8B8A8_SRGB, 43);
        assert_eq!(VK_FRONT_FACE_CLOCKWISE, 1);
        assert_eq!(VK_FRONT_FACE_COUNTER_CLOCKWISE, 0);
        assert_eq!(VK_IMAGE_ASPECT_STENCIL_BIT, 0x4);
        assert_eq!(VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, 0x20);
        assert_eq!(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, 0x10);
        assert_eq!(VK_IMAGE_CREATE_EXTENDED_USAGE_BIT, 0x100);
        assert_eq!(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, 0x8);
        assert_eq!(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, 4);
        assert_eq!(VK_IMAGE_LAYOUT_GENERAL, 1);
        assert_eq!(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 5);
        assert_eq!(VK_IMAGE_VIEW_TYPE_1D, 0);
        assert_eq!(VK_IMAGE_VIEW_TYPE_1D_ARRAY, 4);
        assert_eq!(VK_IMAGE_VIEW_TYPE_2D_ARRAY, 5);
        assert_eq!(VK_IMAGE_VIEW_TYPE_3D, 2);
        assert_eq!(VK_IMAGE_VIEW_TYPE_CUBE, 3);
        assert_eq!(VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 6);
        assert_eq!(VK_INCOMPLETE, 5);
        assert_eq!(VK_INDEX_TYPE_UINT16, 0);
        assert_eq!(VK_INDEX_TYPE_UINT32, 1);
        assert_eq!(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0x2);
        assert_eq!(VK_PIPELINE_BIND_POINT_COMPUTE, 1);
        assert_eq!(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0x10000);
        assert_eq!(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0x2000);
        assert_eq!(VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT, 0x40000);
        assert_eq!(VK_POLYGON_MODE_FILL, 0);
        assert_eq!(VK_POLYGON_MODE_LINE, 1);
        assert_eq!(VK_PRIMITIVE_TOPOLOGY_LINE_LIST, 1);
        assert_eq!(VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, 2);
        assert_eq!(VK_PRIMITIVE_TOPOLOGY_POINT_LIST, 0);
        assert_eq!(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, 4);
        assert_eq!(VK_QUERY_CONTROL_PRECISE_BIT, 0x1);
        assert_eq!(VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT, 0x20);
        assert_eq!(VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT, 0x40);
        assert_eq!(
            VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT,
            0x400
        );
        assert_eq!(
            VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT,
            0x80
        );
        assert_eq!(
            VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT,
            0x8
        );
        assert_eq!(
            VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT,
            0x10
        );
        assert_eq!(
            VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT,
            0x2
        );
        assert_eq!(VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT, 0x1);
        assert_eq!(
            VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT,
            0x100
        );
        assert_eq!(
            VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT,
            0x200
        );
        assert_eq!(
            VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT,
            0x4
        );
        assert_eq!(VK_QUERY_RESULT_64_BIT, 0x1);
        assert_eq!(VK_QUERY_RESULT_WAIT_BIT, 0x2);
        assert_eq!(VK_QUERY_TYPE_OCCLUSION, 0);
        assert_eq!(VK_QUERY_TYPE_PIPELINE_STATISTICS, 1);
        assert_eq!(VK_QUERY_TYPE_TIMESTAMP, 2);
        assert_eq!(VK_SHADER_STAGE_ALL_GRAPHICS, 31);
        assert_eq!(VK_SHADER_STAGE_COMPUTE_BIT, 0x20);
        assert_eq!(VK_SHADER_STAGE_GEOMETRY_BIT, 0x8);
        assert_eq!(VK_SHADER_STAGE_MESH_BIT_EXT, 0x80);
        assert_eq!(VK_SHADER_STAGE_TASK_BIT_EXT, 0x40);
        assert_eq!(VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, 1000244001);
        assert_eq!(VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, 13);
        assert_eq!(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 29);
        assert_eq!(
            VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
            1000081002
        );
        assert_eq!(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 33);
        assert_eq!(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 34);
        assert_eq!(
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
            1000161000
        );
        assert_eq!(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 32);
        assert_eq!(VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, 1000147000);
        assert_eq!(
            VK_STRUCTURE_TYPE_IMAGE_SPARSE_MEMORY_REQUIREMENTS_INFO_2,
            1000146002
        );
        assert_eq!(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, 1000060000);
        assert_eq!(VK_STRUCTURE_TYPE_MEMORY_BARRIER, 46);
        assert_eq!(VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, 17);
        assert_eq!(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, 11);
        assert_eq!(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, 31);
        assert_eq!(
            VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
            1000287000
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_SPARSE_IMAGE_MEMORY_REQUIREMENTS_2,
            1000146004
        );
        assert_eq!(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 35);
        assert_eq!(
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            1000150007
        );
    }

    #[test]
    fn d3d12_vk_exec_ffi_struct_layouts_match_vk14_header() {
        assert_eq!(size_of::<VkBufferViewCreateInfo>(), 56);
        assert_eq!(offset_of!(VkBufferViewCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkBufferViewCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkBufferViewCreateInfo, flags), 16);
        assert_eq!(offset_of!(VkBufferViewCreateInfo, buffer), 24);
        assert_eq!(offset_of!(VkBufferViewCreateInfo, format), 32);
        assert_eq!(offset_of!(VkBufferViewCreateInfo, offset), 40);
        assert_eq!(offset_of!(VkBufferViewCreateInfo, range), 48);
        assert_eq!(size_of::<VkDescriptorSetLayoutBinding>(), 24);
        assert_eq!(offset_of!(VkDescriptorSetLayoutBinding, binding), 0);
        assert_eq!(offset_of!(VkDescriptorSetLayoutBinding, descriptor_type), 4);
        assert_eq!(
            offset_of!(VkDescriptorSetLayoutBinding, descriptor_count),
            8
        );
        assert_eq!(offset_of!(VkDescriptorSetLayoutBinding, stage_flags), 12);
        assert_eq!(
            offset_of!(VkDescriptorSetLayoutBinding, p_immutable_samplers),
            16
        );
        assert_eq!(size_of::<VkDescriptorSetLayoutCreateInfo>(), 32);
        assert_eq!(offset_of!(VkDescriptorSetLayoutCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkDescriptorSetLayoutCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkDescriptorSetLayoutCreateInfo, flags), 16);
        assert_eq!(
            offset_of!(VkDescriptorSetLayoutCreateInfo, binding_count),
            20
        );
        assert_eq!(offset_of!(VkDescriptorSetLayoutCreateInfo, p_bindings), 24);
        assert_eq!(size_of::<VkDescriptorSetLayoutBindingFlagsCreateInfo>(), 32);
        assert_eq!(
            offset_of!(VkDescriptorSetLayoutBindingFlagsCreateInfo, s_type),
            0
        );
        assert_eq!(
            offset_of!(VkDescriptorSetLayoutBindingFlagsCreateInfo, p_next),
            8
        );
        assert_eq!(
            offset_of!(VkDescriptorSetLayoutBindingFlagsCreateInfo, binding_count),
            16
        );
        assert_eq!(
            offset_of!(VkDescriptorSetLayoutBindingFlagsCreateInfo, p_binding_flags),
            24
        );
        assert_eq!(size_of::<VkDescriptorPoolSize>(), 8);
        assert_eq!(offset_of!(VkDescriptorPoolSize, ty), 0);
        assert_eq!(offset_of!(VkDescriptorPoolSize, descriptor_count), 4);
        assert_eq!(size_of::<VkDescriptorPoolCreateInfo>(), 40);
        assert_eq!(offset_of!(VkDescriptorPoolCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkDescriptorPoolCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkDescriptorPoolCreateInfo, flags), 16);
        assert_eq!(offset_of!(VkDescriptorPoolCreateInfo, max_sets), 20);
        assert_eq!(offset_of!(VkDescriptorPoolCreateInfo, pool_size_count), 24);
        assert_eq!(offset_of!(VkDescriptorPoolCreateInfo, p_pool_sizes), 32);
        assert_eq!(size_of::<VkDescriptorSetAllocateInfo>(), 40);
        assert_eq!(offset_of!(VkDescriptorSetAllocateInfo, s_type), 0);
        assert_eq!(offset_of!(VkDescriptorSetAllocateInfo, p_next), 8);
        assert_eq!(offset_of!(VkDescriptorSetAllocateInfo, descriptor_pool), 16);
        assert_eq!(
            offset_of!(VkDescriptorSetAllocateInfo, descriptor_set_count),
            24
        );
        assert_eq!(offset_of!(VkDescriptorSetAllocateInfo, p_set_layouts), 32);
        assert_eq!(size_of::<VkDescriptorBufferInfo>(), 24);
        assert_eq!(offset_of!(VkDescriptorBufferInfo, buffer), 0);
        assert_eq!(offset_of!(VkDescriptorBufferInfo, offset), 8);
        assert_eq!(offset_of!(VkDescriptorBufferInfo, range), 16);
        assert_eq!(size_of::<VkDescriptorImageInfo>(), 24);
        assert_eq!(offset_of!(VkDescriptorImageInfo, sampler), 0);
        assert_eq!(offset_of!(VkDescriptorImageInfo, image_view), 8);
        assert_eq!(offset_of!(VkDescriptorImageInfo, image_layout), 16);
        assert_eq!(size_of::<VkWriteDescriptorSet>(), 64);
        assert_eq!(offset_of!(VkWriteDescriptorSet, s_type), 0);
        assert_eq!(offset_of!(VkWriteDescriptorSet, p_next), 8);
        assert_eq!(offset_of!(VkWriteDescriptorSet, dst_set), 16);
        assert_eq!(offset_of!(VkWriteDescriptorSet, dst_binding), 24);
        assert_eq!(offset_of!(VkWriteDescriptorSet, dst_array_element), 28);
        assert_eq!(offset_of!(VkWriteDescriptorSet, descriptor_count), 32);
        assert_eq!(offset_of!(VkWriteDescriptorSet, descriptor_type), 36);
        assert_eq!(offset_of!(VkWriteDescriptorSet, p_image_info), 40);
        assert_eq!(offset_of!(VkWriteDescriptorSet, p_buffer_info), 48);
        assert_eq!(offset_of!(VkWriteDescriptorSet, p_texel_buffer_view), 56);
        assert_eq!(size_of::<VkSamplerCreateInfo>(), 80);
        assert_eq!(offset_of!(VkSamplerCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkSamplerCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkSamplerCreateInfo, flags), 16);
        assert_eq!(offset_of!(VkSamplerCreateInfo, mag_filter), 20);
        assert_eq!(offset_of!(VkSamplerCreateInfo, min_filter), 24);
        assert_eq!(offset_of!(VkSamplerCreateInfo, mipmap_mode), 28);
        assert_eq!(offset_of!(VkSamplerCreateInfo, address_mode_u), 32);
        assert_eq!(offset_of!(VkSamplerCreateInfo, address_mode_v), 36);
        assert_eq!(offset_of!(VkSamplerCreateInfo, address_mode_w), 40);
        assert_eq!(offset_of!(VkSamplerCreateInfo, mip_lod_bias), 44);
        assert_eq!(offset_of!(VkSamplerCreateInfo, anisotropy_enable), 48);
        assert_eq!(offset_of!(VkSamplerCreateInfo, max_anisotropy), 52);
        assert_eq!(offset_of!(VkSamplerCreateInfo, compare_enable), 56);
        assert_eq!(offset_of!(VkSamplerCreateInfo, compare_op), 60);
        assert_eq!(offset_of!(VkSamplerCreateInfo, min_lod), 64);
        assert_eq!(offset_of!(VkSamplerCreateInfo, max_lod), 68);
        assert_eq!(offset_of!(VkSamplerCreateInfo, border_color), 72);
        assert_eq!(
            offset_of!(VkSamplerCreateInfo, unnormalized_coordinates),
            76
        );
        assert_eq!(size_of::<VkSamplerCustomBorderColorCreateInfoEXT>(), 40);
        assert_eq!(
            offset_of!(VkSamplerCustomBorderColorCreateInfoEXT, s_type),
            0
        );
        assert_eq!(
            offset_of!(VkSamplerCustomBorderColorCreateInfoEXT, p_next),
            8
        );
        assert_eq!(
            offset_of!(VkSamplerCustomBorderColorCreateInfoEXT, custom_border_color),
            16
        );
        assert_eq!(
            offset_of!(VkSamplerCustomBorderColorCreateInfoEXT, format),
            32
        );
        assert_eq!(size_of::<VkQueryPoolCreateInfo>(), 32);
        assert_eq!(offset_of!(VkQueryPoolCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkQueryPoolCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkQueryPoolCreateInfo, flags), 16);
        assert_eq!(offset_of!(VkQueryPoolCreateInfo, query_type), 20);
        assert_eq!(offset_of!(VkQueryPoolCreateInfo, query_count), 24);
        assert_eq!(offset_of!(VkQueryPoolCreateInfo, pipeline_statistics), 28);
        assert_eq!(size_of::<VkConditionalRenderingBeginInfoEXT>(), 40);
        assert_eq!(offset_of!(VkConditionalRenderingBeginInfoEXT, s_type), 0);
        assert_eq!(offset_of!(VkConditionalRenderingBeginInfoEXT, p_next), 8);
        assert_eq!(offset_of!(VkConditionalRenderingBeginInfoEXT, buffer), 16);
        assert_eq!(offset_of!(VkConditionalRenderingBeginInfoEXT, offset), 24);
        assert_eq!(offset_of!(VkConditionalRenderingBeginInfoEXT, flags), 32);
        assert_eq!(size_of::<VkComputePipelineCreateInfo>(), 96);
        assert_eq!(offset_of!(VkComputePipelineCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkComputePipelineCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkComputePipelineCreateInfo, flags), 16);
        assert_eq!(offset_of!(VkComputePipelineCreateInfo, stage), 24);
        assert_eq!(offset_of!(VkComputePipelineCreateInfo, layout), 72);
        assert_eq!(
            offset_of!(VkComputePipelineCreateInfo, base_pipeline_handle),
            80
        );
        assert_eq!(
            offset_of!(VkComputePipelineCreateInfo, base_pipeline_index),
            88
        );
        assert_eq!(size_of::<VkPipelineCacheCreateInfo>(), 40);
        assert_eq!(offset_of!(VkPipelineCacheCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkPipelineCacheCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkPipelineCacheCreateInfo, flags), 16);
        assert_eq!(offset_of!(VkPipelineCacheCreateInfo, initial_data_size), 24);
        assert_eq!(offset_of!(VkPipelineCacheCreateInfo, p_initial_data), 32);
        assert_eq!(size_of::<VkClearAttachment>(), 24);
        assert_eq!(offset_of!(VkClearAttachment, aspect_mask), 0);
        assert_eq!(offset_of!(VkClearAttachment, color_attachment), 4);
        assert_eq!(offset_of!(VkClearAttachment, clear_value), 8);
        assert_eq!(size_of::<VkClearRect>(), 24);
        assert_eq!(offset_of!(VkClearRect, rect), 0);
        assert_eq!(offset_of!(VkClearRect, base_array_layer), 16);
        assert_eq!(offset_of!(VkClearRect, layer_count), 20);
        assert_eq!(size_of::<VkImageCopy>(), 68);
        assert_eq!(offset_of!(VkImageCopy, src_subresource), 0);
        assert_eq!(offset_of!(VkImageCopy, src_offset), 16);
        assert_eq!(offset_of!(VkImageCopy, dst_subresource), 28);
        assert_eq!(offset_of!(VkImageCopy, dst_offset), 44);
        assert_eq!(offset_of!(VkImageCopy, extent), 56);
        assert_eq!(size_of::<VkImageResolve>(), 68);
        assert_eq!(offset_of!(VkImageResolve, src_subresource), 0);
        assert_eq!(offset_of!(VkImageResolve, src_offset), 16);
        assert_eq!(offset_of!(VkImageResolve, dst_subresource), 28);
        assert_eq!(offset_of!(VkImageResolve, dst_offset), 44);
        assert_eq!(offset_of!(VkImageResolve, extent), 56);
        assert_eq!(size_of::<VkSparseMemoryBind>(), 40);
        assert_eq!(offset_of!(VkSparseMemoryBind, resource_offset), 0);
        assert_eq!(offset_of!(VkSparseMemoryBind, size), 8);
        assert_eq!(offset_of!(VkSparseMemoryBind, memory), 16);
        assert_eq!(offset_of!(VkSparseMemoryBind, memory_offset), 24);
        assert_eq!(offset_of!(VkSparseMemoryBind, flags), 32);
        assert_eq!(size_of::<VkSparseImageMemoryBind>(), 64);
        assert_eq!(offset_of!(VkSparseImageMemoryBind, subresource), 0);
        assert_eq!(offset_of!(VkSparseImageMemoryBind, offset), 12);
        assert_eq!(offset_of!(VkSparseImageMemoryBind, extent), 24);
        assert_eq!(offset_of!(VkSparseImageMemoryBind, memory), 40);
        assert_eq!(offset_of!(VkSparseImageMemoryBind, memory_offset), 48);
        assert_eq!(offset_of!(VkSparseImageMemoryBind, flags), 56);
        assert_eq!(size_of::<VkBindSparseInfo>(), 96);
        assert_eq!(offset_of!(VkBindSparseInfo, s_type), 0);
        assert_eq!(offset_of!(VkBindSparseInfo, p_next), 8);
        assert_eq!(offset_of!(VkBindSparseInfo, wait_semaphore_count), 16);
        assert_eq!(offset_of!(VkBindSparseInfo, p_wait_semaphores), 24);
        assert_eq!(offset_of!(VkBindSparseInfo, buffer_bind_count), 32);
        assert_eq!(offset_of!(VkBindSparseInfo, p_buffer_binds), 40);
        assert_eq!(offset_of!(VkBindSparseInfo, image_opaque_bind_count), 48);
        assert_eq!(offset_of!(VkBindSparseInfo, p_image_opaque_binds), 56);
        assert_eq!(offset_of!(VkBindSparseInfo, image_bind_count), 64);
        assert_eq!(offset_of!(VkBindSparseInfo, p_image_binds), 72);
        assert_eq!(offset_of!(VkBindSparseInfo, signal_semaphore_count), 80);
        assert_eq!(offset_of!(VkBindSparseInfo, p_signal_semaphores), 88);
        assert_eq!(size_of::<VkSparseImageMemoryRequirements>(), 48);
        assert_eq!(
            offset_of!(VkSparseImageMemoryRequirements, format_properties),
            0
        );
        assert_eq!(
            offset_of!(VkSparseImageMemoryRequirements, image_mip_tail_first_lod),
            20
        );
        assert_eq!(
            offset_of!(VkSparseImageMemoryRequirements, image_mip_tail_size),
            24
        );
        assert_eq!(
            offset_of!(VkSparseImageMemoryRequirements, image_mip_tail_offset),
            32
        );
        assert_eq!(
            offset_of!(VkSparseImageMemoryRequirements, image_mip_tail_stride),
            40
        );
        assert_eq!(size_of::<VkSparseImageMemoryRequirements2>(), 64);
        assert_eq!(offset_of!(VkSparseImageMemoryRequirements2, s_type), 0);
        assert_eq!(offset_of!(VkSparseImageMemoryRequirements2, p_next), 8);
        assert_eq!(
            offset_of!(VkSparseImageMemoryRequirements2, memory_requirements),
            16
        );
        assert_eq!(size_of::<VkImageSparseMemoryRequirementsInfo2>(), 24);
        assert_eq!(offset_of!(VkImageSparseMemoryRequirementsInfo2, s_type), 0);
        assert_eq!(offset_of!(VkImageSparseMemoryRequirementsInfo2, p_next), 8);
        assert_eq!(offset_of!(VkImageSparseMemoryRequirementsInfo2, image), 16);
    }

    #[test]
    fn d3d12_vk_exec_mapping_tables_match_vk14_header() {
        assert_eq!(d3d12_stencil_op_to_vk(1), 0);
        assert_eq!(d3d12_stencil_op_to_vk(2), 1);
        assert_eq!(d3d12_stencil_op_to_vk(3), 2);
        assert_eq!(d3d12_stencil_op_to_vk(4), 3);
        assert_eq!(d3d12_stencil_op_to_vk(5), 4);
        assert_eq!(d3d12_stencil_op_to_vk(6), 5);
        assert_eq!(d3d12_stencil_op_to_vk(7), 6);
        assert_eq!(d3d12_stencil_op_to_vk(8), 7);
        let all_modes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
            | VK_RESOLVE_MODE_AVERAGE_BIT
            | VK_RESOLVE_MODE_MIN_BIT
            | VK_RESOLVE_MODE_MAX_BIT;
        assert_eq!(
            d3d12_resolve_mode_to_vk(
                crate::d3d12_vk_exec::D3d12ExecResolveMode::SampleZero,
                all_modes
            ),
            VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
        );
        assert_eq!(
            d3d12_resolve_mode_to_vk(
                crate::d3d12_vk_exec::D3d12ExecResolveMode::Decompress,
                all_modes
            ),
            VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
        );
        assert_eq!(
            d3d12_resolve_mode_to_vk(
                crate::d3d12_vk_exec::D3d12ExecResolveMode::Average,
                all_modes
            ),
            VK_RESOLVE_MODE_AVERAGE_BIT
        );
        assert_eq!(
            d3d12_resolve_mode_to_vk(crate::d3d12_vk_exec::D3d12ExecResolveMode::Min, all_modes),
            VK_RESOLVE_MODE_MIN_BIT
        );
        assert_eq!(
            d3d12_resolve_mode_to_vk(crate::d3d12_vk_exec::D3d12ExecResolveMode::Max, all_modes),
            VK_RESOLVE_MODE_MAX_BIT
        );
        assert_eq!(
            d3d12_resolve_mode_to_vk(
                crate::d3d12_vk_exec::D3d12ExecResolveMode::Average,
                VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
            ),
            VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
        );
        assert_eq!(
            d3d12_resolve_mode_to_vk(crate::d3d12_vk_exec::D3d12ExecResolveMode::Min, 0),
            VK_RESOLVE_MODE_NONE
        );
        assert_eq!(d3d12_address_to_vk(1), 0);
        assert_eq!(d3d12_address_to_vk(2), 1);
        assert_eq!(d3d12_address_to_vk(3), 2);
        assert_eq!(d3d12_address_to_vk(4), 3);
        assert_eq!(d3d12_address_to_vk(5), 4);
        assert_eq!(d3d12_blend_to_vk_checked(1, true), 0);
        assert_eq!(d3d12_blend_to_vk_checked(2, true), 1);
        assert_eq!(d3d12_blend_to_vk_checked(3, true), 2);
        assert_eq!(d3d12_blend_to_vk_checked(4, true), 3);
        assert_eq!(d3d12_blend_to_vk_checked(5, true), 6);
        assert_eq!(d3d12_blend_to_vk_checked(6, true), 7);
        assert_eq!(d3d12_blend_to_vk_checked(7, true), 8);
        assert_eq!(d3d12_blend_to_vk_checked(8, true), 9);
        assert_eq!(d3d12_blend_to_vk_checked(9, true), 4);
        assert_eq!(d3d12_blend_to_vk_checked(10, true), 5);
        assert_eq!(d3d12_blend_to_vk_checked(11, true), 14);
        assert_eq!(d3d12_blend_to_vk_checked(14, true), 10);
        assert_eq!(d3d12_blend_to_vk_checked(15, true), 11);
        assert_eq!(d3d12_blend_to_vk_checked(16, true), 15);
        assert_eq!(d3d12_blend_to_vk_checked(17, true), 16);
        assert_eq!(d3d12_blend_to_vk_checked(18, true), 17);
        assert_eq!(d3d12_blend_to_vk_checked(19, true), 18);
        assert_eq!(d3d12_blend_to_vk_checked(20, true), 12);
        assert_eq!(d3d12_blend_to_vk_checked(21, true), 13);
        assert_eq!(d3d12_blend_op_to_vk(1), 0);
        assert_eq!(d3d12_blend_op_to_vk(5), 4);
        assert_eq!(d3d12_cmp_to_vk(1), 0);
        assert_eq!(d3d12_cmp_to_vk(8), 7);
    }

    #[test]
    fn d3d12_logic_op_maps_all_16_variants() {
        let expected: [(u32, u32); 16] = [
            (0, 0),   // CLEAR
            (1, 15),  // SET
            (2, 3),   // COPY
            (3, 12),  // COPY_INVERTED
            (4, 5),   // NOOP
            (5, 10),  // INVERT
            (6, 1),   // AND
            (7, 14),  // NAND
            (8, 7),   // OR
            (9, 8),   // NOR
            (10, 6),  // XOR
            (11, 9),  // EQUIV
            (12, 2),  // AND_REVERSE
            (13, 4),  // AND_INVERTED
            (14, 11), // OR_REVERSE
            (15, 13), // OR_INVERTED
        ];
        for (d3d, vk) in expected {
            assert_eq!(
                d3d12_logic_op_to_vk(d3d),
                vk,
                "D3D12_LOGIC_OP({d3d}) mismatch"
            );
            assert_eq!(
                super::super::types::D3d12ExecLogicOp::from_raw(d3d).to_vk(),
                vk
            );
        }
        assert_eq!(d3d12_logic_op_to_vk(99), 5);
    }
}
