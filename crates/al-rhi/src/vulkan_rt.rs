//! Live Hardware Vulkan `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` Execution.
//!
//! Builds real GPU BLAS + TLAS acceleration structures, verifies serialized AS storage
//! queries & `vkCmdCopyAccelerationStructureToMemoryKHR`, and executes RDNA2-compiled
//! SPIR-V 1.5 compute and inline `OpRayQueryKHR` shaders on physical hardware.
//!
//! Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_acceleration_structure.html
//! Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_ray_query.html

use crate::allocator::{GpuResourceAllocator, PlacedResourceHandle};
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::vulkan::{
    device_proc, VkBuffer, VkBufferCreateInfo, VkBufferImageCopy, VkBufferMemoryBarrier,
    VkCommandBuffer, VkDevice, VkDeviceMemory, VkDeviceSize, VkFlags, VkImageCreateInfo,
    VkImageMemoryBarrier, VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView,
    VkImageViewCreateInfo, VkMemoryAllocateInfo, VkMemoryRequirements, VkPipeline,
    VkPipelineLayout, VkPipelineLayoutCreateInfo, VkPipelineShaderStageCreateInfo, VkResult,
    VkShaderModule, VkShaderModuleCreateInfo, VulkanDevice, VK_ACCESS_HOST_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_FORMAT_D32_SFLOAT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_VIEW_TYPE_2D,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE,
    VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
    VK_QUEUE_FAMILY_IGNORED, VK_SAMPLE_COUNT_1_BIT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL, VK_SUCCESS, VK_WHOLE_SIZE,
};
use crate::vulkan_streaming::VulkanStreamingEngine;
use crate::GraphicsDevice;
use al_core::{
    AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use al_shader::{
    build_expanded_test_texture_rgba8, compile_m6_wave_ballot_shader,
    compile_m7_bitfield_frexp_ldexp_shader, compile_m7_depth_gather_compute_shader,
    compile_m7_depth_gather_fragment_shader, pkrtz_words_match, reference_4k_rtoff_rgba8,
    reference_4k_rton_rgba8, reference_compute_alu_f32, reference_compute_loop_f32,
    reference_expanded_tex_branch_rgba8, reference_m6_wave_ballot,
    reference_m7_bitfield_frexp_ldexp, reference_m7_depth_gather, reference_pkrtz_f16x2,
    reference_rayquery_triangle_rgba8, reference_ubo_compute_f32, reference_valu_f32,
    CompiledRdna2Shader, WaveTarget, M4_4K_RT_TRIANGLE_VERTICES, M4_TRIANGLE_VERTICES,
    M6_WAVE_BALLOT_THRESHOLD,
};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::{size_of, zeroed};
use std::ptr;
use std::time::Instant;

type VkAccelerationStructureKHR = u64;
type VkDescriptorSetLayout = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkQueryPool = u64;
type VkSampler = u64;

const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
const VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO: u32 = 31;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1_000_060_000;
const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1_000_244_001;

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_acceleration_structure.html
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR: u32 = 1_000_150_000;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR: u32 = 1_000_150_002;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR: u32 = 1_000_150_004;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR: u32 = 1_000_150_005;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR: u32 = 1_000_150_006;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR: u32 = 1_000_150_007;
const VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR: u32 = 1_000_150_011;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR: u32 = 1_000_150_017;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR: u32 = 1_000_150_020;

const VK_FORMAT_R32G32B32_SFLOAT: u32 = 106;
const VK_INDEX_TYPE_NONE_KHR: u32 = 1_000_165_000;
const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: u32 = 6;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: u32 = 1_000_150_000;
const VK_FILTER_NEAREST: u32 = 0;
const VK_SAMPLER_MIPMAP_MODE_NEAREST: u32 = 0;
const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: u32 = 2;
const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;

const VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT: VkFlags = 0x0000_0010;
const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkFlags = 0x0002_0000;
const VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR: VkFlags = 0x0008_0000;
const VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR: VkFlags = 0x0010_0000;
const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkFlags = 0x0000_0002;

const VK_GEOMETRY_TYPE_TRIANGLES_KHR: u32 = 0;
const VK_GEOMETRY_TYPE_INSTANCES_KHR: u32 = 2;
const VK_GEOMETRY_OPAQUE_BIT_KHR: VkFlags = 0x0000_0001;
const VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR: u32 = 0;
const VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR: u32 = 1;
const VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR: VkFlags = 0x0000_0002;
const VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR: VkFlags = 0x0000_0004;
const VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR: u32 = 1;
const VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR: u32 = 0;
const VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR: u32 = 2;

const VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR: u32 = 1_000_150_001;
const VK_QUERY_RESULT_64_BIT: VkFlags = 0x0000_0001;
const VK_QUERY_RESULT_WAIT_BIT: VkFlags = 0x0000_0002;

const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
const VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR: VkFlags = 0x0200_0000;
const VK_ACCESS_UNIFORM_READ_BIT: VkFlags = 0x0000_0008;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
const VK_ACCESS_TRANSFER_READ_BIT: VkFlags = 0x0000_0800;
const VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR: VkFlags = 0x0020_0000;
const VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR: VkFlags = 0x0040_0000;

#[repr(C)]
struct VkMemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: VkFlags,
    dst_access_mask: VkFlags,
}

#[repr(C)]
struct VkMemoryAllocateFlagsInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    device_mask: u32,
}

#[repr(C)]
struct VkBufferDeviceAddressInfo {
    s_type: u32,
    p_next: *const c_void,
    buffer: VkBuffer,
}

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
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
struct VkDescriptorImageInfo {
    sampler: VkSampler,
    image_view: VkImageView,
    image_layout: u32,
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
struct VkWriteDescriptorSetAccelerationStructureKHR {
    s_type: u32,
    p_next: *const c_void,
    acceleration_structure_count: u32,
    p_acceleration_structures: *const VkAccelerationStructureKHR,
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

#[repr(C)]
struct VkQueryPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    query_type: u32,
    query_count: u32,
    pipeline_statistics: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkAccelerationStructureGeometryTrianglesDataKHR {
    s_type: u32,
    p_next: *const c_void,
    vertex_format: u32,
    vertex_data: u64,
    vertex_stride: VkDeviceSize,
    max_vertex: u32,
    index_type: u32,
    index_data: u64,
    transform_data: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkAccelerationStructureGeometryInstancesDataKHR {
    s_type: u32,
    p_next: *const c_void,
    array_of_pointers: u32,
    data: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union VkAccelerationStructureGeometryDataKHR {
    triangles: VkAccelerationStructureGeometryTrianglesDataKHR,
    instances: VkAccelerationStructureGeometryInstancesDataKHR,
    _pad: [u64; 8],
}

#[repr(C)]
struct VkAccelerationStructureGeometryKHR {
    s_type: u32,
    p_next: *const c_void,
    geometry_type: u32,
    geometry: VkAccelerationStructureGeometryDataKHR,
    flags: VkFlags,
}

#[repr(C)]
struct VkAccelerationStructureBuildGeometryInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    ty: u32,
    flags: VkFlags,
    mode: u32,
    src_acceleration_structure: VkAccelerationStructureKHR,
    dst_acceleration_structure: VkAccelerationStructureKHR,
    geometry_count: u32,
    p_geometries: *const VkAccelerationStructureGeometryKHR,
    pp_geometries: *const *const VkAccelerationStructureGeometryKHR,
    scratch_data: u64,
}

#[repr(C)]
struct VkAccelerationStructureBuildRangeInfoKHR {
    primitive_count: u32,
    primitive_offset: u32,
    first_vertex: u32,
    transform_offset: u32,
}

#[repr(C)]
struct VkAccelerationStructureBuildSizesInfoKHR {
    s_type: u32,
    p_next: *mut c_void,
    acceleration_structure_size: VkDeviceSize,
    update_scratch_size: VkDeviceSize,
    build_scratch_size: VkDeviceSize,
}

#[repr(C)]
struct VkAccelerationStructureCreateInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    create_flags: VkFlags,
    buffer: VkBuffer,
    offset: VkDeviceSize,
    size: VkDeviceSize,
    ty: u32,
    device_address: u64,
}

#[repr(C)]
struct VkAccelerationStructureDeviceAddressInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    acceleration_structure: VkAccelerationStructureKHR,
}

#[repr(C)]
struct VkCopyAccelerationStructureToMemoryInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    src: VkAccelerationStructureKHR,
    dst: u64,
    mode: u32,
}

#[repr(C)]
struct VkAccelerationStructureInstanceKHR {
    transform: [[f32; 4]; 3],
    instance_custom_index_and_mask: u32,
    sbt_offset_and_flags: u32,
    acceleration_structure_reference: u64,
}

const _: () = assert!(size_of::<VkAccelerationStructureInstanceKHR>() == 64);

type FnGetBufferDeviceAddress =
    unsafe extern "system" fn(VkDevice, *const VkBufferDeviceAddressInfo) -> u64;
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
type FnCreateComputePipelines = unsafe extern "system" fn(
    VkDevice,
    u64,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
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
type FnCmdDispatch = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);
type FnCreateQueryPool = unsafe extern "system" fn(
    VkDevice,
    *const VkQueryPoolCreateInfo,
    *const c_void,
    *mut VkQueryPool,
) -> VkResult;
type FnDestroyQueryPool = unsafe extern "system" fn(VkDevice, VkQueryPool, *const c_void);
type FnCmdResetQueryPool = unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32, u32);
type FnGetQueryPoolResults = unsafe extern "system" fn(
    VkDevice,
    VkQueryPool,
    u32,
    u32,
    usize,
    *mut c_void,
    VkDeviceSize,
    VkFlags,
) -> VkResult;

type FnGetAccelerationStructureBuildSizesKHR = unsafe extern "system" fn(
    VkDevice,
    u32,
    *const VkAccelerationStructureBuildGeometryInfoKHR,
    *const u32,
    *mut VkAccelerationStructureBuildSizesInfoKHR,
);
type FnCreateAccelerationStructureKHR = unsafe extern "system" fn(
    VkDevice,
    *const VkAccelerationStructureCreateInfoKHR,
    *const c_void,
    *mut VkAccelerationStructureKHR,
) -> VkResult;
type FnDestroyAccelerationStructureKHR =
    unsafe extern "system" fn(VkDevice, VkAccelerationStructureKHR, *const c_void);
type FnGetAccelerationStructureDeviceAddressKHR =
    unsafe extern "system" fn(VkDevice, *const VkAccelerationStructureDeviceAddressInfoKHR) -> u64;
type FnCmdBuildAccelerationStructuresKHR = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    *const VkAccelerationStructureBuildGeometryInfoKHR,
    *const *const VkAccelerationStructureBuildRangeInfoKHR,
);
type FnCmdWriteAccelerationStructuresPropertiesKHR = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    *const VkAccelerationStructureKHR,
    u32,
    VkQueryPool,
    u32,
);
type FnCmdCopyAccelerationStructureToMemoryKHR =
    unsafe extern "system" fn(VkCommandBuffer, *const VkCopyAccelerationStructureToMemoryInfoKHR);

struct RtDeviceFns {
    get_buffer_device_address: FnGetBufferDeviceAddress,
    create_descriptor_set_layout: FnCreateDescriptorSetLayout,
    destroy_descriptor_set_layout: FnDestroyDescriptorSetLayout,
    create_descriptor_pool: FnCreateDescriptorPool,
    destroy_descriptor_pool: FnDestroyDescriptorPool,
    allocate_descriptor_sets: FnAllocateDescriptorSets,
    update_descriptor_sets: FnUpdateDescriptorSets,
    create_compute_pipelines: FnCreateComputePipelines,
    cmd_bind_descriptor_sets: FnCmdBindDescriptorSets,
    cmd_dispatch: FnCmdDispatch,
    create_query_pool: FnCreateQueryPool,
    destroy_query_pool: FnDestroyQueryPool,
    cmd_reset_query_pool: FnCmdResetQueryPool,
    get_query_pool_results: FnGetQueryPoolResults,
    get_as_build_sizes: FnGetAccelerationStructureBuildSizesKHR,
    create_as: FnCreateAccelerationStructureKHR,
    destroy_as: FnDestroyAccelerationStructureKHR,
    get_as_device_address: FnGetAccelerationStructureDeviceAddressKHR,
    cmd_build_as: FnCmdBuildAccelerationStructuresKHR,
    cmd_write_as_properties: FnCmdWriteAccelerationStructuresPropertiesKHR,
    cmd_copy_as_to_memory: FnCmdCopyAccelerationStructureToMemoryKHR,
}

impl RtDeviceFns {
    unsafe fn load(vk_dev: &VulkanDevice) -> Result<Self, AlError> {
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;
        let dev = vk_dev.vk_device();
        let bda = device_proc(gdpa, dev, b"vkGetBufferDeviceAddress\0")
            .or_else(|_| device_proc(gdpa, dev, b"vkGetBufferDeviceAddressKHR\0"))?;
        Ok(Self {
            get_buffer_device_address: bda,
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
            create_compute_pipelines: device_proc(gdpa, dev, b"vkCreateComputePipelines\0")?,
            cmd_bind_descriptor_sets: device_proc(gdpa, dev, b"vkCmdBindDescriptorSets\0")?,
            cmd_dispatch: device_proc(gdpa, dev, b"vkCmdDispatch\0")?,
            create_query_pool: device_proc(gdpa, dev, b"vkCreateQueryPool\0")?,
            destroy_query_pool: device_proc(gdpa, dev, b"vkDestroyQueryPool\0")?,
            cmd_reset_query_pool: device_proc(gdpa, dev, b"vkCmdResetQueryPool\0")?,
            get_query_pool_results: device_proc(gdpa, dev, b"vkGetQueryPoolResults\0")?,
            get_as_build_sizes: device_proc(
                gdpa,
                dev,
                b"vkGetAccelerationStructureBuildSizesKHR\0",
            )?,
            create_as: device_proc(gdpa, dev, b"vkCreateAccelerationStructureKHR\0")?,
            destroy_as: device_proc(gdpa, dev, b"vkDestroyAccelerationStructureKHR\0")?,
            get_as_device_address: device_proc(
                gdpa,
                dev,
                b"vkGetAccelerationStructureDeviceAddressKHR\0",
            )?,
            cmd_build_as: device_proc(gdpa, dev, b"vkCmdBuildAccelerationStructuresKHR\0")?,
            cmd_write_as_properties: device_proc(
                gdpa,
                dev,
                b"vkCmdWriteAccelerationStructuresPropertiesKHR\0",
            )?,
            cmd_copy_as_to_memory: device_proc(
                gdpa,
                dev,
                b"vkCmdCopyAccelerationStructureToMemoryKHR\0",
            )?,
        })
    }
}

/// Result of executing the RDNA2-compiled compute ALU shader on physical Vulkan hardware.
#[derive(Debug, Clone, PartialEq)]
pub struct ComputeAluRunResult {
    pub element_count: usize,
    pub gpu_output: Vec<f32>,
    pub cpu_reference: Vec<f32>,
    pub bit_exact_match: bool,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub exec_time_us: u64,
}

/// Maximum allowed ULP distance between GPU and CPU for the inexact `rsq`/`sqrt` kernel.
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/html/chap41.html#spirvenv-precision-operation
// (Sqrt / InverseSqrt are not correctly rounded; the spec bounds them to a few ULP.)
pub const VALU_MAX_ULP: u32 = 4;

/// Result of running the RDNA2 VALU kernel (`v_rsq_f32`, `v_sqrt_f32`, `v_min_f32`,
/// `v_max_f32`, `v_fma_f32`) on physical Vulkan hardware.
#[derive(Debug, Clone, PartialEq)]
pub struct ValuRunResult {
    pub element_count: usize,
    pub gpu_output: Vec<f32>,
    pub cpu_reference: Vec<f32>,
    /// Largest ULP distance between any GPU and CPU element.
    pub max_ulp_diff: u32,
    /// Number of elements that are bit-identical.
    pub bit_exact_elements: usize,
    pub within_tolerance: bool,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub exec_time_us: u64,
}

/// ULP distance between two finite `f32` values of the same sign class.
fn ulp_distance(a: f32, b: f32) -> u32 {
    // Map the sign-magnitude float bit pattern onto a monotonic integer line.
    let key = |f: f32| -> i64 {
        let bits = f.to_bits() as i64;
        if bits & 0x8000_0000 != 0 {
            -(bits & 0x7FFF_FFFF)
        } else {
            bits
        }
    };
    (key(a) - key(b)).unsigned_abs().min(u64::from(u32::MAX)) as u32
}

/// Runs the compiled VALU kernel on `input` and compares it with
/// [`al_shader::reference_valu_f32`] within [`VALU_MAX_ULP`].
pub fn execute_rdna2_valu(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    compiled: &CompiledRdna2Shader,
    input: &[f32],
    recorder: Option<&FlightRecorder>,
) -> Result<ValuRunResult, AlError> {
    let start = Instant::now();
    let out_bytes = run_rdna2_compute_f32_pipeline(vk_dev, allocator, compiled, input, recorder)?;
    let gpu_output: Vec<f32> = out_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let cpu_reference = reference_valu_f32(input);
    let bit_exact_elements = gpu_output
        .iter()
        .zip(cpu_reference.iter())
        .filter(|(g, r)| g.to_bits() == r.to_bits())
        .count();
    let max_ulp_diff = gpu_output
        .iter()
        .zip(cpu_reference.iter())
        .map(|(g, r)| ulp_distance(*g, *r))
        .max()
        .unwrap_or(0);
    let within_tolerance = gpu_output.len() == cpu_reference.len() && max_ulp_diff <= VALU_MAX_ULP;
    let exec_time_us = start.elapsed().as_micros().max(1) as u64;
    Ok(ValuRunResult {
        element_count: gpu_output.len(),
        gpu_output,
        cpu_reference,
        max_ulp_diff,
        bit_exact_elements,
        within_tolerance,
        fnv1a_64_hex: format!("0x{:016x}", fnv1a_64(&out_bytes)),
        sha256_hex: sha256_hex(&out_bytes),
        exec_time_us,
    })
}

/// Result of running the RDNA2 `v_cvt_pkrtz_f16_f32` kernel on physical Vulkan hardware.
#[derive(Debug, Clone, PartialEq)]
pub struct PkrtzRunResult {
    pub element_count: usize,
    /// Packed `f16x2` words read back from the GPU.
    pub gpu_words: Vec<u32>,
    pub cpu_words: Vec<u32>,
    /// Number of words whose halves do not match the reference (NaNs match as NaN).
    pub mismatched_words: usize,
    pub sha256_hex: String,
    pub exec_time_us: u64,
}

/// Runs the compiled `v_cvt_pkrtz_f16_f32` kernel on `input` and checks every packed word
/// against [`al_shader::reference_pkrtz_f16x2`] (bit-exact, NaN as a class).
pub fn execute_rdna2_pkrtz(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    compiled: &CompiledRdna2Shader,
    input: &[f32],
    recorder: Option<&FlightRecorder>,
) -> Result<PkrtzRunResult, AlError> {
    let start = Instant::now();
    let out_bytes = run_rdna2_compute_f32_pipeline(vk_dev, allocator, compiled, input, recorder)?;
    let gpu_words: Vec<u32> = out_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let cpu_words = reference_pkrtz_f16x2(input);
    let mismatched_words = if gpu_words.len() == cpu_words.len() {
        gpu_words
            .iter()
            .zip(cpu_words.iter())
            .filter(|(g, r)| !pkrtz_words_match(**g, **r))
            .count()
    } else {
        gpu_words.len().max(cpu_words.len())
    };
    Ok(PkrtzRunResult {
        element_count: gpu_words.len(),
        gpu_words,
        cpu_words,
        mismatched_words,
        sha256_hex: sha256_hex(&out_bytes),
        exec_time_us: start.elapsed().as_micros().max(1) as u64,
    })
}

/// Result of executing the RDNA2-compiled counted loop (`OpLoopMerge`) compute shader on
/// physical Vulkan hardware via `HOST_CACHED` staging readback.
#[derive(Debug, Clone, PartialEq)]
pub struct ComputeLoopRunResult {
    pub element_count: usize,
    pub iterations: u32,
    pub gpu_output: Vec<f32>,
    pub cpu_reference: Vec<f32>,
    pub diff_elements: usize,
    pub bit_exact_match: bool,
    pub gpu_fnv1a_64_hex: String,
    pub gpu_sha256_hex: String,
    pub ref_fnv1a_64_hex: String,
    pub ref_sha256_hex: String,
    pub exec_time_us: u64,
}

/// Per-dispatch parity result for one dynamic UBO parameter set.
#[derive(Debug, Clone, PartialEq)]
pub struct UboPassDispatchResult {
    pub param_set_index: usize,
    pub element_count: usize,
    pub diff_elements: usize,
    pub bit_exact_match: bool,
    pub sha256_match: bool,
    pub gpu_fnv1a_64_hex: String,
    pub gpu_sha256_hex: String,
    pub ref_fnv1a_64_hex: String,
    pub ref_sha256_hex: String,
    pub dispatch_time_us: u64,
}

/// Result of executing an RDNA2 SMEM UBO (`s_buffer_load_dwordx4`) SPIR-V 1.5 shader
/// across multiple dynamic UBO parameter sets without pipeline recompilation.
#[derive(Debug, Clone, PartialEq)]
pub struct UboComputeRunResult {
    pub passes: Vec<UboPassDispatchResult>,
    pub total_diff_elements: usize,
    pub all_bit_exact: bool,
    pub all_sha256_match: bool,
    pub exec_time_us: u64,
}

/// Result of executing the RDNA2 `IMAGE_BVH64_INTERSECT_RAY` -> `OpRayQueryKHR` shader
/// against a live hardware BLAS + TLAS on RTX RT Cores.
#[derive(Debug, Clone, PartialEq)]
pub struct RayQueryRunResult {
    pub width: u32,
    pub height: u32,
    pub framebuffer_rgba8: Vec<u8>,
    pub gpu_hit_pixels: usize,
    pub ref_hit_pixels: usize,
    pub ssim: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub ref_fnv1a_64_hex: String,
    pub ref_sha256_hex: String,
    pub blas_size_bytes: u64,
    pub tlas_size_bytes: u64,
    pub serialized_blas_queried_bytes: u64,
    pub serialized_blas_copied_bytes: u64,
    pub serialized_header_size_bytes: u64,
    pub exec_time_us: u64,
}

fn create_bda_buffer(
    vk_dev: &VulkanDevice,
    rt_fns: &RtDeviceFns,
    size: u64,
    usage: VkFlags,
    preferred_mem: VkFlags,
    required_mem: VkFlags,
) -> Result<(VkBuffer, VkDeviceMemory, u64), AlError> {
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let buf_info = VkBufferCreateInfo {
        s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        size: size.max(256),
        usage: usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
        queue_family_index_count: 0,
        p_queue_family_indices: ptr::null(),
    };
    let mut buffer: VkBuffer = VK_NULL_HANDLE;
    let res = unsafe { (dfns.create_buffer)(dev, &buf_info, ptr::null(), &mut buffer) };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan_rt",
            format!("vkCreateBuffer(BDA) failed: {res}"),
        ));
    }

    let mut req: VkMemoryRequirements = unsafe { zeroed() };
    unsafe { (dfns.get_buffer_memory_requirements)(dev, buffer, &mut req) };
    let Some(mem_type) = vk_dev.find_memory_type(req.memory_type_bits, preferred_mem, required_mem)
    else {
        unsafe { (dfns.destroy_buffer)(dev, buffer, ptr::null()) };
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::vulkan_rt",
            "no suitable Vulkan memory type for BDA buffer",
        ));
    };

    let flags_info = VkMemoryAllocateFlagsInfo {
        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        p_next: ptr::null(),
        flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        device_mask: 0,
    };
    let alloc_info = VkMemoryAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        p_next: (&raw const flags_info).cast(),
        allocation_size: req.size,
        memory_type_index: mem_type,
    };
    let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
    let res = unsafe { (dfns.allocate_memory)(dev, &alloc_info, ptr::null(), &mut memory) };
    if res != VK_SUCCESS {
        unsafe { (dfns.destroy_buffer)(dev, buffer, ptr::null()) };
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan_rt",
            format!("vkAllocateMemory(BDA) failed: {res}"),
        ));
    }
    let res = unsafe { (dfns.bind_buffer_memory)(dev, buffer, memory, 0) };
    if res != VK_SUCCESS {
        unsafe {
            (dfns.free_memory)(dev, memory, ptr::null());
            (dfns.destroy_buffer)(dev, buffer, ptr::null());
        }
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan_rt",
            format!("vkBindBufferMemory(BDA) failed: {res}"),
        ));
    }

    let addr_info = VkBufferDeviceAddressInfo {
        s_type: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        p_next: ptr::null(),
        buffer,
    };
    let addr = unsafe { (rt_fns.get_buffer_device_address)(dev, &addr_info) };
    Ok((buffer, memory, addr))
}

unsafe fn upload_host_buffer(
    vk_dev: &VulkanDevice,
    mem: VkDeviceMemory,
    bytes: &[u8],
) -> Result<(), AlError> {
    let mut mapped: *mut c_void = ptr::null_mut();
    let res = (vk_dev.device_fns().map_memory)(
        vk_dev.vk_device(),
        mem,
        0,
        bytes.len() as u64,
        0,
        &mut mapped,
    );
    if res != VK_SUCCESS || mapped.is_null() {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan_rt",
            format!("vkMapMemory upload failed: {res}"),
        ));
    }
    ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.cast(), bytes.len());
    (vk_dev.device_fns().unmap_memory)(vk_dev.vk_device(), mem);
    Ok(())
}

unsafe fn readback_host_buffer(
    vk_dev: &VulkanDevice,
    mem: VkDeviceMemory,
    len: usize,
) -> Result<Vec<u8>, AlError> {
    let mut mapped: *mut c_void = ptr::null_mut();
    let res =
        (vk_dev.device_fns().map_memory)(vk_dev.vk_device(), mem, 0, len as u64, 0, &mut mapped);
    if res != VK_SUCCESS || mapped.is_null() {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan_rt",
            format!("vkMapMemory readback failed: {res}"),
        ));
    }
    let out = std::slice::from_raw_parts(mapped.cast::<u8>(), len).to_vec();
    (vk_dev.device_fns().unmap_memory)(vk_dev.vk_device(), mem);
    Ok(out)
}

/// Executes the RDNA2-compiled compute ALU SPIR-V 1.5 shader on the physical GPU
/// and verifies 100% bit-exact IEEE float parity against `reference_compute_alu_f32`.
pub fn execute_rdna2_compute_alu(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    compiled: &CompiledRdna2Shader,
    input: &[f32],
    recorder: Option<&FlightRecorder>,
) -> Result<ComputeAluRunResult, AlError> {
    let start = Instant::now();
    let out_bytes = run_rdna2_compute_f32_pipeline(vk_dev, allocator, compiled, input, recorder)?;
    let gpu_output: Vec<f32> = out_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let cpu_reference = reference_compute_alu_f32(input);
    let bit_exact_match = gpu_output
        .iter()
        .zip(cpu_reference.iter())
        .all(|(g, r)| g.to_bits() == r.to_bits());

    let hash = fnv1a_64(&out_bytes);
    let fnv1a_64_hex = format!("0x{hash:016x}");
    let sha_hex = sha256_hex(&out_bytes);
    let exec_time_us = start.elapsed().as_micros().max(1) as u64;

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert(
            "elements".to_owned(),
            TelemetryValue::U64(gpu_output.len() as u64),
        );
        fields.insert(
            "bit_exact_match".to_owned(),
            TelemetryValue::Bool(bit_exact_match),
        );
        fields.insert(
            "fnv1a_64_hex".to_owned(),
            TelemetryValue::Str(fnv1a_64_hex.clone()),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "vulkan.rdna2_compute_alu",
            Some(exec_time_us),
            format!(
                "Live Vulkan RDNA2 Compute ALU ({} f32s): bit_exact={} fnv1a={fnv1a_64_hex}",
                gpu_output.len(),
                bit_exact_match
            ),
            fields,
        );
    }

    Ok(ComputeAluRunResult {
        element_count: gpu_output.len(),
        gpu_output,
        cpu_reference,
        bit_exact_match,
        fnv1a_64_hex,
        sha256_hex: sha_hex,
        exec_time_us,
    })
}

/// Executes the RDNA2-compiled counted loop (`OpLoopMerge`) SPIR-V 1.5 shader on the
/// physical GPU and verifies 100% bit-exact IEEE float parity (`diff_elements == 0`,
/// exact SHA-256) against `reference_compute_loop_f32`.
pub fn execute_rdna2_compute_loop(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    compiled: &CompiledRdna2Shader,
    input: &[f32],
    iterations: u32,
    recorder: Option<&FlightRecorder>,
) -> Result<ComputeLoopRunResult, AlError> {
    let start = Instant::now();
    let out_bytes = run_rdna2_compute_f32_pipeline(vk_dev, allocator, compiled, input, recorder)?;
    let gpu_output: Vec<f32> = out_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let cpu_reference = reference_compute_loop_f32(input, iterations);
    let diff_elements = gpu_output
        .iter()
        .zip(cpu_reference.iter())
        .filter(|(g, r)| g.to_bits() != r.to_bits())
        .count();
    let bit_exact_match = diff_elements == 0 && gpu_output.len() == cpu_reference.len();

    let ref_bytes: Vec<u8> = cpu_reference.iter().flat_map(|f| f.to_le_bytes()).collect();
    let gpu_fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&out_bytes));
    let gpu_sha256_hex = sha256_hex(&out_bytes);
    let ref_fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&ref_bytes));
    let ref_sha256_hex = sha256_hex(&ref_bytes);
    let exec_time_us = start.elapsed().as_micros().max(1) as u64;

    if let Some(rec) = recorder {
        rec.record_visual_hash("vulkan_rdna2_compute_loop", 0, &gpu_fnv1a_64_hex);
        let mut fields = BTreeMap::new();
        fields.insert(
            "elements".to_owned(),
            TelemetryValue::U64(gpu_output.len() as u64),
        );
        fields.insert(
            "iterations".to_owned(),
            TelemetryValue::U64(u64::from(iterations)),
        );
        fields.insert(
            "diff_elements".to_owned(),
            TelemetryValue::U64(diff_elements as u64),
        );
        fields.insert(
            "bit_exact_match".to_owned(),
            TelemetryValue::Bool(bit_exact_match),
        );
        fields.insert(
            "gpu_sha256".to_owned(),
            TelemetryValue::Str(gpu_sha256_hex.clone()),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "vulkan.rdna2_compute_loop",
            Some(exec_time_us),
            format!(
                "Live Vulkan RDNA2 OpLoopMerge ({} threads x {} iters): diff_elements={diff_elements} bit_exact={bit_exact_match} sha256={gpu_sha256_hex}",
                gpu_output.len(),
                iterations
            ),
            fields,
        );
    }

    Ok(ComputeLoopRunResult {
        element_count: gpu_output.len(),
        iterations,
        gpu_output,
        cpu_reference,
        diff_elements,
        bit_exact_match,
        gpu_fnv1a_64_hex,
        gpu_sha256_hex,
        ref_fnv1a_64_hex,
        ref_sha256_hex,
        exec_time_us,
    })
}

fn run_rdna2_compute_f32_pipeline(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    compiled: &CompiledRdna2Shader,
    input: &[f32],
    recorder: Option<&FlightRecorder>,
) -> Result<Vec<u8>, AlError> {
    let rt_fns = unsafe { RtDeviceFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let byte_len = std::mem::size_of_val(input) as u64;
    let in_bytes: Vec<u8> = input.iter().flat_map(|f| f.to_le_bytes()).collect();

    let gpu_placed =
        allocator.alloc_placed(TelemetryMemoryClass::DeviceLocal, byte_len, 4096, recorder)?;
    let rb_handle = allocator.alloc_readback_buffer(byte_len, recorder)?;

    let (up_buf, up_mem) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (in_buf, in_mem) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (out_buf, out_mem) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (rb_buf, rb_mem) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    let mut shader_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
    let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
    let mut pipeline: VkPipeline = VK_NULL_HANDLE;

    let exec_res = (|| -> Result<Vec<u8>, AlError> {
        unsafe { upload_host_buffer(vk_dev, up_mem, &in_bytes)? };

        let mod_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: compiled.spirv.words.len() * 4,
            p_code: compiled.spirv.words.as_ptr(),
        };
        let res =
            unsafe { (dfns.create_shader_module)(dev, &mod_info, ptr::null(), &mut shader_mod) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateShaderModule(ALU) failed: {res}"),
            ));
        }

        let bindings = [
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
        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 2,
            p_bindings: bindings.as_ptr(),
        };
        let res = unsafe {
            (rt_fns.create_descriptor_set_layout)(dev, &dsl_info, ptr::null(), &mut set_layout)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorSetLayout failed: {res}"),
            ));
        }

        let pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let res =
            unsafe { (dfns.create_pipeline_layout)(dev, &pl_info, ptr::null(), &mut pipe_layout) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreatePipelineLayout failed: {res}"),
            ));
        }

        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 2,
        };
        let dp_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        let res =
            unsafe { (rt_fns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut desc_pool) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorPool failed: {res}"),
            ));
        }

        let alloc_ds = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &set_layout,
        };
        let mut desc_set: VkDescriptorSet = VK_NULL_HANDLE;
        let res = unsafe { (rt_fns.allocate_descriptor_sets)(dev, &alloc_ds, &mut desc_set) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkAllocateDescriptorSets failed: {res}"),
            ));
        }

        let buf_in_info = VkDescriptorBufferInfo {
            buffer: in_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let buf_out_info = VkDescriptorBufferInfo {
            buffer: out_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let writes = [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_in_info,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_out_info,
                p_texel_buffer_view: ptr::null(),
            },
        ];
        unsafe { (rt_fns.update_descriptor_sets)(dev, 2, writes.as_ptr(), 0, ptr::null()) };

        let entry = b"main\0";
        let cp_info = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let res = unsafe {
            (rt_fns.create_compute_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &cp_info,
                ptr::null(),
                &mut pipeline,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateComputePipelines(ALU) failed: {res}"),
            ));
        }

        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(cmd, up_buf, in_buf, 1, &[0, 0, byte_len]);
            let b_in = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: in_buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0,
                ptr::null(),
                1,
                &b_in,
                0,
                ptr::null(),
            );
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (rt_fns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe_layout,
                0,
                1,
                &desc_set,
                0,
                ptr::null(),
            );
            let groups = (input.len() as u32).div_ceil(64);
            (rt_fns.cmd_dispatch)(cmd, groups, 1, 1);
            let b_out = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: out_buf,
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
                &b_out,
                0,
                ptr::null(),
            );
            (dfns.cmd_copy_buffer)(cmd, out_buf, rb_buf, 1, &[0, 0, byte_len]);
            let b_rb = VkBufferMemoryBarrier {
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
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                0,
                ptr::null(),
                1,
                &b_rb,
                0,
                ptr::null(),
            );
        }

        allocator.submit_readback(&gpu_placed, &rb_handle, byte_len, recorder)?;
        let sub_res = vk_dev.submit_and_wait(cmd);
        unsafe {
            (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd);
        }
        sub_res?;

        unsafe { readback_host_buffer(vk_dev, rb_mem, byte_len as usize) }
    })();

    unsafe {
        if pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, pipeline, ptr::null());
        }
        if desc_pool != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        if pipe_layout != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, pipe_layout, ptr::null());
        }
        if set_layout != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
        }
        if shader_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, shader_mod, ptr::null());
        }
        (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
        (dfns.free_memory)(dev, rb_mem, ptr::null());
        (dfns.destroy_buffer)(dev, out_buf, ptr::null());
        (dfns.free_memory)(dev, out_mem, ptr::null());
        (dfns.destroy_buffer)(dev, in_buf, ptr::null());
        (dfns.free_memory)(dev, in_mem, ptr::null());
        (dfns.destroy_buffer)(dev, up_buf, ptr::null());
        (dfns.free_memory)(dev, up_mem, ptr::null());
    }
    let _ = allocator.free_dma_buffer(rb_handle.id, recorder);
    let _ = allocator.release_placed(gpu_placed.id, 1, recorder);

    exec_res
}

/// Executes an RDNA2 SMEM Uniform Buffer (`s_buffer_load_dwordx4` / `s_buffer_load_dword`)
/// SPIR-V 1.5 compute shader on live Vulkan hardware across multiple UBO parameter sets
/// using a single compiled `VkPipeline` (proving dynamic UBO updates need zero recompile).
pub fn execute_rdna2_ubo_compute(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    spirv_words: &[u32],
    input: &[f32],
    ubo_sets: &[&[[f32; 4]]],
    recorder: Option<&FlightRecorder>,
) -> Result<UboComputeRunResult, AlError> {
    if ubo_sets.is_empty() || input.is_empty() {
        return Err(AlError::invalid_input(
            "rhi::vulkan_rt",
            "execute_rdna2_ubo_compute requires non-empty input and UBO sets",
        ));
    }

    let total_start = Instant::now();
    let rt_fns = unsafe { RtDeviceFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let byte_len = std::mem::size_of_val(input) as u64;
    let max_ubo_vec4s = ubo_sets.iter().map(|s| s.len()).max().unwrap_or(1).max(4);
    let ubo_bytes_len = (max_ubo_vec4s * 16) as u64;
    let in_bytes: Vec<u8> = input.iter().flat_map(|f| f.to_le_bytes()).collect();

    let gpu_placed =
        allocator.alloc_placed(TelemetryMemoryClass::DeviceLocal, byte_len, 4096, recorder)?;
    let rb_handle = allocator.alloc_readback_buffer(byte_len, recorder)?;

    let (ubo_buf, ubo_mem) = vk_dev.create_buffer_with_memory(
        ubo_bytes_len,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (up_buf, up_mem) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (in_buf, in_mem) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (out_buf, out_mem) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (rb_buf, rb_mem) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    let mut shader_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
    let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
    let mut pipeline: VkPipeline = VK_NULL_HANDLE;

    let exec_res = (|| -> Result<Vec<UboPassDispatchResult>, AlError> {
        unsafe { upload_host_buffer(vk_dev, up_mem, &in_bytes)? };

        let mod_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: spirv_words.len() * 4,
            p_code: spirv_words.as_ptr(),
        };
        let res =
            unsafe { (dfns.create_shader_module)(dev, &mod_info, ptr::null(), &mut shader_mod) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateShaderModule(UBO) failed: {res}"),
            ));
        }

        let bindings = [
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
        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 3,
            p_bindings: bindings.as_ptr(),
        };
        let res = unsafe {
            (rt_fns.create_descriptor_set_layout)(dev, &dsl_info, ptr::null(), &mut set_layout)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorSetLayout(UBO) failed: {res}"),
            ));
        }

        let pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let res =
            unsafe { (dfns.create_pipeline_layout)(dev, &pl_info, ptr::null(), &mut pipe_layout) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreatePipelineLayout(UBO) failed: {res}"),
            ));
        }

        let pool_sizes = [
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
            max_sets: 1,
            pool_size_count: 2,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let res =
            unsafe { (rt_fns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut desc_pool) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorPool(UBO) failed: {res}"),
            ));
        }

        let alloc_ds = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &set_layout,
        };
        let mut desc_set: VkDescriptorSet = VK_NULL_HANDLE;
        let res = unsafe { (rt_fns.allocate_descriptor_sets)(dev, &alloc_ds, &mut desc_set) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkAllocateDescriptorSets(UBO) failed: {res}"),
            ));
        }

        let ubo_info = VkDescriptorBufferInfo {
            buffer: ubo_buf,
            offset: 0,
            range: ubo_bytes_len,
        };
        let buf_in_info = VkDescriptorBufferInfo {
            buffer: in_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let buf_out_info = VkDescriptorBufferInfo {
            buffer: out_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let writes = [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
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
                dst_set: desc_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_in_info,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_out_info,
                p_texel_buffer_view: ptr::null(),
            },
        ];
        unsafe { (rt_fns.update_descriptor_sets)(dev, 3, writes.as_ptr(), 0, ptr::null()) };

        let entry = b"main\0";
        let cp_info = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let res = unsafe {
            (rt_fns.create_compute_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &cp_info,
                ptr::null(),
                &mut pipeline,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateComputePipelines(UBO) failed: {res}"),
            ));
        }

        let mut passes = Vec::with_capacity(ubo_sets.len());
        let groups = (input.len() as u32).div_ceil(64);
        for (idx, &ubo_vec4s) in ubo_sets.iter().enumerate() {
            let pass_start = Instant::now();
            let mut ubo_bytes = vec![0u8; ubo_bytes_len as usize];
            for (v_idx, vec4) in ubo_vec4s.iter().enumerate() {
                for (c_idx, &f) in vec4.iter().enumerate() {
                    let off = v_idx * 16 + c_idx * 4;
                    ubo_bytes[off..off + 4].copy_from_slice(&f.to_le_bytes());
                }
            }
            unsafe { upload_host_buffer(vk_dev, ubo_mem, &ubo_bytes)? };

            let cmd = vk_dev.alloc_and_begin_cmd()?;
            unsafe {
                if idx == 0 {
                    (dfns.cmd_copy_buffer)(cmd, up_buf, in_buf, 1, &[0, 0, byte_len]);
                }
                let barriers_in = [
                    VkBufferMemoryBarrier {
                        s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                        p_next: ptr::null(),
                        src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                        dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        buffer: in_buf,
                        offset: 0,
                        size: VK_WHOLE_SIZE,
                    },
                    VkBufferMemoryBarrier {
                        s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                        p_next: ptr::null(),
                        src_access_mask: 0,
                        dst_access_mask: VK_ACCESS_UNIFORM_READ_BIT,
                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        buffer: ubo_buf,
                        offset: 0,
                        size: VK_WHOLE_SIZE,
                    },
                ];
                (dfns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    0,
                    ptr::null(),
                    2,
                    barriers_in.as_ptr(),
                    0,
                    ptr::null(),
                );
                (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                (rt_fns.cmd_bind_descriptor_sets)(
                    cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe_layout,
                    0,
                    1,
                    &desc_set,
                    0,
                    ptr::null(),
                );
                (rt_fns.cmd_dispatch)(cmd, groups, 1, 1);

                let b_out = VkBufferMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: out_buf,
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
                    &b_out,
                    0,
                    ptr::null(),
                );
                (dfns.cmd_copy_buffer)(cmd, out_buf, rb_buf, 1, &[0, 0, byte_len]);
                let b_rb = VkBufferMemoryBarrier {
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
                (dfns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0,
                    0,
                    ptr::null(),
                    1,
                    &b_rb,
                    0,
                    ptr::null(),
                );
            }

            allocator.submit_readback(&gpu_placed, &rb_handle, byte_len, recorder)?;
            let sub_res = vk_dev.submit_and_wait(cmd);
            unsafe {
                (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd);
            }
            sub_res?;

            let out_bytes = unsafe { readback_host_buffer(vk_dev, rb_mem, byte_len as usize)? };
            let gpu_output: Vec<f32> = out_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let cpu_ref = reference_ubo_compute_f32(input, ubo_vec4s);
            let diff_elements = gpu_output
                .iter()
                .zip(cpu_ref.iter())
                .filter(|(g, r)| g.to_bits() != r.to_bits())
                .count();
            let bit_exact_match = diff_elements == 0 && gpu_output.len() == cpu_ref.len();

            let ref_bytes: Vec<u8> = cpu_ref.iter().flat_map(|f| f.to_le_bytes()).collect();
            let gpu_fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&out_bytes));
            let gpu_sha256_hex = sha256_hex(&out_bytes);
            let ref_fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&ref_bytes));
            let ref_sha256_hex = sha256_hex(&ref_bytes);
            let sha256_match = gpu_sha256_hex == ref_sha256_hex;
            let dispatch_time_us = pass_start.elapsed().as_micros().max(1) as u64;

            if let Some(rec) = recorder {
                rec.record_visual_hash(
                    &format!("vulkan_rdna2_ubo_set_{idx}"),
                    idx as u64,
                    &gpu_fnv1a_64_hex,
                );
                let mut fields = BTreeMap::new();
                fields.insert(
                    "param_set_index".to_owned(),
                    TelemetryValue::U64(idx as u64),
                );
                fields.insert(
                    "diff_elements".to_owned(),
                    TelemetryValue::U64(diff_elements as u64),
                );
                fields.insert(
                    "bit_exact_match".to_owned(),
                    TelemetryValue::Bool(bit_exact_match),
                );
                fields.insert(
                    "sha256_match".to_owned(),
                    TelemetryValue::Bool(sha256_match),
                );
                fields.insert(
                    "gpu_sha256".to_owned(),
                    TelemetryValue::Str(gpu_sha256_hex.clone()),
                );
                rec.emit_event(
                    SubsystemDomain::Rhi,
                    "vulkan.rdna2_ubo_compute",
                    Some(dispatch_time_us),
                    format!(
                        "Live Vulkan UBO dispatch #{idx}: diff_elements={diff_elements} bit_exact={bit_exact_match} sha256_match={sha256_match}"
                    ),
                    fields,
                );
            }

            passes.push(UboPassDispatchResult {
                param_set_index: idx,
                element_count: gpu_output.len(),
                diff_elements,
                bit_exact_match,
                sha256_match,
                gpu_fnv1a_64_hex,
                gpu_sha256_hex,
                ref_fnv1a_64_hex,
                ref_sha256_hex,
                dispatch_time_us,
            });
        }
        Ok(passes)
    })();

    unsafe {
        if pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, pipeline, ptr::null());
        }
        if desc_pool != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        if pipe_layout != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, pipe_layout, ptr::null());
        }
        if set_layout != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
        }
        if shader_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, shader_mod, ptr::null());
        }
        (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
        (dfns.free_memory)(dev, rb_mem, ptr::null());
        (dfns.destroy_buffer)(dev, out_buf, ptr::null());
        (dfns.free_memory)(dev, out_mem, ptr::null());
        (dfns.destroy_buffer)(dev, in_buf, ptr::null());
        (dfns.free_memory)(dev, in_mem, ptr::null());
        (dfns.destroy_buffer)(dev, up_buf, ptr::null());
        (dfns.free_memory)(dev, up_mem, ptr::null());
        (dfns.destroy_buffer)(dev, ubo_buf, ptr::null());
        (dfns.free_memory)(dev, ubo_mem, ptr::null());
    }
    let _ = allocator.free_dma_buffer(rb_handle.id, recorder);
    let _ = allocator.release_placed(gpu_placed.id, 1, recorder);

    let passes = exec_res?;
    let total_diff_elements = passes.iter().map(|p| p.diff_elements).sum();
    let all_bit_exact = passes.iter().all(|p| p.bit_exact_match);
    let all_sha256_match = passes.iter().all(|p| p.sha256_match);
    let exec_time_us = total_start.elapsed().as_micros().max(1) as u64;

    Ok(UboComputeRunResult {
        passes,
        total_diff_elements,
        all_bit_exact,
        all_sha256_match,
        exec_time_us,
    })
}

/// Builds hardware BLAS + TLAS on the live Vulkan GPU, queries and runs BLAS serialization
/// (`vkCmdCopyAccelerationStructureToMemoryKHR`), executes the RDNA2 `IMAGE_BVH64_INTERSECT_RAY`
/// -> `OpRayQueryKHR` SPIR-V 1.5 compute shader on RTX RT Cores, and computes SSIM vs
/// `reference_rayquery_triangle_rgba8`.
pub fn execute_rdna2_rayquery_triangle(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    compiled: &CompiledRdna2Shader,
    recorder: Option<&FlightRecorder>,
) -> Result<RayQueryRunResult, AlError> {
    if !vk_dev.supports_hardware_ray_query() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::vulkan_rt",
            "VK_KHR_ray_query + VK_KHR_acceleration_structure not supported on active Vulkan device",
        ));
    }

    let rt_fns = unsafe { RtDeviceFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let width = 64u32;
    let height = 64u32;
    let fb_bytes = u64::from(width) * u64::from(height) * 4;

    let vb_bytes: Vec<u8> = M4_TRIANGLE_VERTICES
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let vb_size = vb_bytes.len() as u64;

    // 1. Allocate vertex upload + DEVICE_ADDRESS vertex buffer
    let (vb_up, vb_up_mem) = vk_dev.create_buffer_with_memory(
        vb_size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (vb_gpu, vb_gpu_mem, vb_addr) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        vb_size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    // Upload vertices first
    let upload_res = (|| -> Result<(), AlError> {
        unsafe { upload_host_buffer(vk_dev, vb_up_mem, &vb_bytes)? };
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(cmd, vb_up, vb_gpu, 1, &[0, 0, vb_size]);
            let b = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: vb_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                0,
                0,
                ptr::null(),
                1,
                &b,
                0,
                ptr::null(),
            );
        }
        let sub = vk_dev.submit_and_wait(cmd);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub
    })();
    if let Err(e) = upload_res {
        unsafe {
            (dfns.destroy_buffer)(dev, vb_gpu, ptr::null());
            (dfns.free_memory)(dev, vb_gpu_mem, ptr::null());
            (dfns.destroy_buffer)(dev, vb_up, ptr::null());
            (dfns.free_memory)(dev, vb_up_mem, ptr::null());
        }
        return Err(e);
    }

    // 2. Query & Build BLAS (with ALLOW_COMPACTION so serialization query is supported)
    let tri_geom = VkAccelerationStructureGeometryKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        p_next: ptr::null(),
        geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
        geometry: VkAccelerationStructureGeometryDataKHR {
            triangles: VkAccelerationStructureGeometryTrianglesDataKHR {
                s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                p_next: ptr::null(),
                vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                vertex_data: vb_addr,
                vertex_stride: 12,
                max_vertex: 2,
                index_type: VK_INDEX_TYPE_NONE_KHR,
                index_data: 0,
                transform_data: 0,
            },
        },
        flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
    };

    let mut blas_build_info = VkAccelerationStructureBuildGeometryInfoKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        p_next: ptr::null(),
        ty: VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        flags: VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
            | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
        mode: VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        src_acceleration_structure: VK_NULL_HANDLE,
        dst_acceleration_structure: VK_NULL_HANDLE,
        geometry_count: 1,
        p_geometries: &tri_geom,
        pp_geometries: ptr::null(),
        scratch_data: 0,
    };
    let mut blas_sizes: VkAccelerationStructureBuildSizesInfoKHR = unsafe { zeroed() };
    blas_sizes.s_type = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    let prim_count = 1u32;
    unsafe {
        (rt_fns.get_as_build_sizes)(
            dev,
            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
            &blas_build_info,
            &prim_count,
            &mut blas_sizes,
        );
    }

    let (blas_buf, blas_mem, _) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        blas_sizes.acceleration_structure_size,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (blas_scratch_buf, blas_scratch_mem, blas_scratch_addr) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        blas_sizes.build_scratch_size + 256,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let blas_scratch_aligned = (blas_scratch_addr + 255) & !255;

    let blas_ci = VkAccelerationStructureCreateInfoKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        p_next: ptr::null(),
        create_flags: 0,
        buffer: blas_buf,
        offset: 0,
        size: blas_sizes.acceleration_structure_size,
        ty: VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        device_address: 0,
    };
    let mut blas: VkAccelerationStructureKHR = VK_NULL_HANDLE;
    let res = unsafe { (rt_fns.create_as)(dev, &blas_ci, ptr::null(), &mut blas) };
    if res != VK_SUCCESS {
        unsafe {
            (dfns.destroy_buffer)(dev, blas_scratch_buf, ptr::null());
            (dfns.free_memory)(dev, blas_scratch_mem, ptr::null());
            (dfns.destroy_buffer)(dev, blas_buf, ptr::null());
            (dfns.free_memory)(dev, blas_mem, ptr::null());
            (dfns.destroy_buffer)(dev, vb_gpu, ptr::null());
            (dfns.free_memory)(dev, vb_gpu_mem, ptr::null());
            (dfns.destroy_buffer)(dev, vb_up, ptr::null());
            (dfns.free_memory)(dev, vb_up_mem, ptr::null());
        }
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan_rt",
            format!("vkCreateAccelerationStructureKHR(BLAS) failed: {res}"),
        ));
    }

    blas_build_info.dst_acceleration_structure = blas;
    blas_build_info.scratch_data = blas_scratch_aligned;
    let blas_range = VkAccelerationStructureBuildRangeInfoKHR {
        primitive_count: 1,
        primitive_offset: 0,
        first_vertex: 0,
        transform_offset: 0,
    };
    let blas_range_ptr: *const VkAccelerationStructureBuildRangeInfoKHR = &blas_range;

    let qp_ci = VkQueryPoolCreateInfo {
        s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        query_type: VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR,
        query_count: 1,
        pipeline_statistics: 0,
    };
    let mut query_pool: VkQueryPool = VK_NULL_HANDLE;
    let qp_res = unsafe { (rt_fns.create_query_pool)(dev, &qp_ci, ptr::null(), &mut query_pool) };

    let mut serialized_queried_bytes = 0u64;
    let blas_build_res = (|| -> Result<(), AlError> {
        if qp_res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateQueryPool(AS serialization) failed: {qp_res}"),
            ));
        }
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (rt_fns.cmd_reset_query_pool)(cmd, query_pool, 0, 1);
            (rt_fns.cmd_build_as)(cmd, 1, &blas_build_info, &blas_range_ptr);
            let b = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                dst_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
            };
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                0,
                1,
                (&raw const b).cast(),
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
            (rt_fns.cmd_write_as_properties)(
                cmd,
                1,
                &blas,
                VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR,
                query_pool,
                0,
            );
        }
        let sub = vk_dev.submit_and_wait(cmd);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub?;

        let qres = unsafe {
            (rt_fns.get_query_pool_results)(
                dev,
                query_pool,
                0,
                1,
                size_of::<u64>(),
                (&raw mut serialized_queried_bytes).cast(),
                size_of::<u64>() as u64,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        };
        if qres != VK_SUCCESS || serialized_queried_bytes < 56 {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!(
                    "serialization size query failed: res={qres} size={serialized_queried_bytes}"
                ),
            ));
        }
        Ok(())
    })();

    if let Err(e) = blas_build_res {
        unsafe {
            if query_pool != VK_NULL_HANDLE {
                (rt_fns.destroy_query_pool)(dev, query_pool, ptr::null());
            }
            (rt_fns.destroy_as)(dev, blas, ptr::null());
            (dfns.destroy_buffer)(dev, blas_scratch_buf, ptr::null());
            (dfns.free_memory)(dev, blas_scratch_mem, ptr::null());
            (dfns.destroy_buffer)(dev, blas_buf, ptr::null());
            (dfns.free_memory)(dev, blas_mem, ptr::null());
            (dfns.destroy_buffer)(dev, vb_gpu, ptr::null());
            (dfns.free_memory)(dev, vb_gpu_mem, ptr::null());
            (dfns.destroy_buffer)(dev, vb_up, ptr::null());
            (dfns.free_memory)(dev, vb_up_mem, ptr::null());
        }
        return Err(e);
    }

    // 3. Execute vkCmdCopyAccelerationStructureToMemoryKHR (serialize BLAS -> GPU buffer -> HOST_CACHED)
    let (ser_gpu_buf, ser_gpu_mem, ser_gpu_addr) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        serialized_queried_bytes + 256,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let ser_aligned_addr = (ser_gpu_addr + 255) & !255;
    let ser_offset = ser_aligned_addr - ser_gpu_addr;
    let (ser_rb_buf, ser_rb_mem) = vk_dev.create_buffer_with_memory(
        serialized_queried_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    let ser_bytes_res = (|| -> Result<Vec<u8>, AlError> {
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        let copy_info = VkCopyAccelerationStructureToMemoryInfoKHR {
            s_type: VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
            p_next: ptr::null(),
            src: blas,
            dst: ser_aligned_addr,
            mode: VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
        };
        unsafe {
            (rt_fns.cmd_copy_as_to_memory)(cmd, &copy_info);
            let b_ser = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: ser_gpu_buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                1,
                &b_ser,
                0,
                ptr::null(),
            );
            (dfns.cmd_copy_buffer)(
                cmd,
                ser_gpu_buf,
                ser_rb_buf,
                1,
                &[ser_offset, 0, serialized_queried_bytes],
            );
            let b_rb = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: ser_rb_buf,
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
                &b_rb,
                0,
                ptr::null(),
            );
        }
        let sub = vk_dev.submit_and_wait(cmd);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub?;
        unsafe { readback_host_buffer(vk_dev, ser_rb_mem, serialized_queried_bytes as usize) }
    })();

    unsafe {
        (dfns.destroy_buffer)(dev, ser_rb_buf, ptr::null());
        (dfns.free_memory)(dev, ser_rb_mem, ptr::null());
        (dfns.destroy_buffer)(dev, ser_gpu_buf, ptr::null());
        (dfns.free_memory)(dev, ser_gpu_mem, ptr::null());
        (rt_fns.destroy_query_pool)(dev, query_pool, ptr::null());
    }
    let ser_bytes = ser_bytes_res?;
    let serialized_header_size_bytes = if ser_bytes.len() >= 40 {
        u64::from_le_bytes(ser_bytes[32..40].try_into().unwrap_or([0; 8]))
    } else {
        0
    };

    // 4. Build TLAS referencing the BLAS device address
    let blas_addr_info = VkAccelerationStructureDeviceAddressInfoKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        p_next: ptr::null(),
        acceleration_structure: blas,
    };
    let blas_device_addr = unsafe { (rt_fns.get_as_device_address)(dev, &blas_addr_info) };

    let instance = VkAccelerationStructureInstanceKHR {
        transform: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        instance_custom_index_and_mask: 0xFFu32 << 24,
        sbt_offset_and_flags: 0,
        acceleration_structure_reference: blas_device_addr,
    };
    let inst_bytes = unsafe {
        std::slice::from_raw_parts(
            (&raw const instance).cast::<u8>(),
            size_of::<VkAccelerationStructureInstanceKHR>(),
        )
    };
    let (inst_up, inst_up_mem) = vk_dev.create_buffer_with_memory(
        inst_bytes.len() as u64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (inst_gpu, inst_gpu_mem, inst_addr) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        inst_bytes.len() as u64,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let tlas_geom = VkAccelerationStructureGeometryKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        p_next: ptr::null(),
        geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
        geometry: VkAccelerationStructureGeometryDataKHR {
            instances: VkAccelerationStructureGeometryInstancesDataKHR {
                s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                p_next: ptr::null(),
                array_of_pointers: 0,
                data: inst_addr,
            },
        },
        flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
    };
    let mut tlas_build_info = VkAccelerationStructureBuildGeometryInfoKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        p_next: ptr::null(),
        ty: VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        flags: VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
        mode: VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        src_acceleration_structure: VK_NULL_HANDLE,
        dst_acceleration_structure: VK_NULL_HANDLE,
        geometry_count: 1,
        p_geometries: &tlas_geom,
        pp_geometries: ptr::null(),
        scratch_data: 0,
    };
    let mut tlas_sizes: VkAccelerationStructureBuildSizesInfoKHR = unsafe { zeroed() };
    tlas_sizes.s_type = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    unsafe {
        (rt_fns.get_as_build_sizes)(
            dev,
            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
            &tlas_build_info,
            &prim_count,
            &mut tlas_sizes,
        );
    }

    let (tlas_buf, tlas_mem, _) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        tlas_sizes.acceleration_structure_size,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (tlas_scratch_buf, tlas_scratch_mem, tlas_scratch_addr) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        tlas_sizes.build_scratch_size + 256,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let tlas_scratch_aligned = (tlas_scratch_addr + 255) & !255;

    let tlas_ci = VkAccelerationStructureCreateInfoKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        p_next: ptr::null(),
        create_flags: 0,
        buffer: tlas_buf,
        offset: 0,
        size: tlas_sizes.acceleration_structure_size,
        ty: VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        device_address: 0,
    };
    let mut tlas: VkAccelerationStructureKHR = VK_NULL_HANDLE;
    let tlas_res = unsafe { (rt_fns.create_as)(dev, &tlas_ci, ptr::null(), &mut tlas) };

    let gpu_placed =
        allocator.alloc_placed(TelemetryMemoryClass::DeviceLocal, fb_bytes, 4096, recorder)?;
    let rb_handle = allocator.alloc_readback_buffer(fb_bytes, recorder)?;
    let (out_buf, out_mem) = vk_dev.create_buffer_with_memory(
        fb_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (rb_buf, rb_mem) = vk_dev.create_buffer_with_memory(
        fb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    let mut shader_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
    let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
    let mut pipeline: VkPipeline = VK_NULL_HANDLE;

    let exec_start = Instant::now();
    let exec_res = (|| -> Result<Vec<u8>, AlError> {
        if tlas_res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateAccelerationStructureKHR(TLAS) failed: {tlas_res}"),
            ));
        }

        unsafe { upload_host_buffer(vk_dev, inst_up_mem, inst_bytes)? };

        let mod_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: compiled.spirv.words.len() * 4,
            p_code: compiled.spirv.words.as_ptr(),
        };
        let res =
            unsafe { (dfns.create_shader_module)(dev, &mod_info, ptr::null(), &mut shader_mod) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateShaderModule(RayQuery) failed: {res}"),
            ));
        }

        let bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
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
        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 2,
            p_bindings: bindings.as_ptr(),
        };
        let res = unsafe {
            (rt_fns.create_descriptor_set_layout)(dev, &dsl_info, ptr::null(), &mut set_layout)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorSetLayout(RT) failed: {res}"),
            ));
        }

        let pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let res =
            unsafe { (dfns.create_pipeline_layout)(dev, &pl_info, ptr::null(), &mut pipe_layout) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreatePipelineLayout(RT) failed: {res}"),
            ));
        }

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 1,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
            },
        ];
        let dp_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 2,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let res =
            unsafe { (rt_fns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut desc_pool) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorPool(RT) failed: {res}"),
            ));
        }

        let alloc_ds = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &set_layout,
        };
        let mut desc_set: VkDescriptorSet = VK_NULL_HANDLE;
        let res = unsafe { (rt_fns.allocate_descriptor_sets)(dev, &alloc_ds, &mut desc_set) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkAllocateDescriptorSets(RT) failed: {res}"),
            ));
        }

        let write_as = VkWriteDescriptorSetAccelerationStructureKHR {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            p_next: ptr::null(),
            acceleration_structure_count: 1,
            p_acceleration_structures: &tlas,
        };
        let buf_out_info = VkDescriptorBufferInfo {
            buffer: out_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let writes = [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: (&raw const write_as).cast(),
                dst_set: desc_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                p_image_info: ptr::null(),
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_out_info,
                p_texel_buffer_view: ptr::null(),
            },
        ];
        unsafe { (rt_fns.update_descriptor_sets)(dev, 2, writes.as_ptr(), 0, ptr::null()) };

        let entry = b"main\0";
        let cp_info = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let res = unsafe {
            (rt_fns.create_compute_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &cp_info,
                ptr::null(),
                &mut pipeline,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateComputePipelines(RayQuery) failed: {res}"),
            ));
        }

        tlas_build_info.dst_acceleration_structure = tlas;
        tlas_build_info.scratch_data = tlas_scratch_aligned;
        let tlas_range = VkAccelerationStructureBuildRangeInfoKHR {
            primitive_count: 1,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        };
        let tlas_range_ptr: *const VkAccelerationStructureBuildRangeInfoKHR = &tlas_range;

        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(cmd, inst_up, inst_gpu, 1, &[0, 0, inst_bytes.len() as u64]);
            let b_inst = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: inst_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                0,
                0,
                ptr::null(),
                1,
                &b_inst,
                0,
                ptr::null(),
            );

            (rt_fns.cmd_build_as)(cmd, 1, &tlas_build_info, &tlas_range_ptr);
            let b_as = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                dst_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR
                    | VK_ACCESS_SHADER_READ_BIT,
            };
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                (&raw const b_as).cast(),
                0,
                ptr::null(),
                0,
                ptr::null(),
            );

            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (rt_fns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe_layout,
                0,
                1,
                &desc_set,
                0,
                ptr::null(),
            );
            (rt_fns.cmd_dispatch)(cmd, width / 8, height / 8, 1);

            let b_out = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: out_buf,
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
                &b_out,
                0,
                ptr::null(),
            );
            (dfns.cmd_copy_buffer)(cmd, out_buf, rb_buf, 1, &[0, 0, fb_bytes]);
            let b_rb = VkBufferMemoryBarrier {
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
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                0,
                ptr::null(),
                1,
                &b_rb,
                0,
                ptr::null(),
            );
        }

        allocator.submit_readback(&gpu_placed, &rb_handle, fb_bytes, recorder)?;
        let sub_res = vk_dev.submit_and_wait(cmd);
        unsafe {
            (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd);
        }
        sub_res?;
        unsafe { readback_host_buffer(vk_dev, rb_mem, fb_bytes as usize) }
    })();

    let exec_time_us = exec_start.elapsed().as_micros().max(1) as u64;

    unsafe {
        if pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, pipeline, ptr::null());
        }
        if desc_pool != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        if pipe_layout != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, pipe_layout, ptr::null());
        }
        if set_layout != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
        }
        if shader_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, shader_mod, ptr::null());
        }
        (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
        (dfns.free_memory)(dev, rb_mem, ptr::null());
        (dfns.destroy_buffer)(dev, out_buf, ptr::null());
        (dfns.free_memory)(dev, out_mem, ptr::null());
        if tlas != VK_NULL_HANDLE {
            (rt_fns.destroy_as)(dev, tlas, ptr::null());
        }
        (dfns.destroy_buffer)(dev, tlas_scratch_buf, ptr::null());
        (dfns.free_memory)(dev, tlas_scratch_mem, ptr::null());
        (dfns.destroy_buffer)(dev, tlas_buf, ptr::null());
        (dfns.free_memory)(dev, tlas_mem, ptr::null());
        (dfns.destroy_buffer)(dev, inst_gpu, ptr::null());
        (dfns.free_memory)(dev, inst_gpu_mem, ptr::null());
        (dfns.destroy_buffer)(dev, inst_up, ptr::null());
        (dfns.free_memory)(dev, inst_up_mem, ptr::null());
        (rt_fns.destroy_as)(dev, blas, ptr::null());
        (dfns.destroy_buffer)(dev, blas_scratch_buf, ptr::null());
        (dfns.free_memory)(dev, blas_scratch_mem, ptr::null());
        (dfns.destroy_buffer)(dev, blas_buf, ptr::null());
        (dfns.free_memory)(dev, blas_mem, ptr::null());
        (dfns.destroy_buffer)(dev, vb_gpu, ptr::null());
        (dfns.free_memory)(dev, vb_gpu_mem, ptr::null());
        (dfns.destroy_buffer)(dev, vb_up, ptr::null());
        (dfns.free_memory)(dev, vb_up_mem, ptr::null());
    }
    let _ = allocator.free_dma_buffer(rb_handle.id, recorder);
    let _ = allocator.release_placed(gpu_placed.id, 1, recorder);

    let fb = exec_res?;
    let (ref_fb, ref_hit_pixels) = reference_rayquery_triangle_rgba8(width, height);
    let ssim = compute_ssim_rgba8(&fb, &ref_fb, width, height);
    let (diff_pixels, max_channel_diff) = diff_rgba8(&fb, &ref_fb);

    // Count GPU triangle hit pixels (triangle pixels have r+g+b near 255 and b0/b1/b2 barycentrics vs sky r=20)
    let gpu_hit_pixels = fb.chunks_exact(4).filter(|p| p[0] != 20).count();

    let hash = fnv1a_64(&fb);
    let fnv1a_64_hex = format!("0x{hash:016x}");
    let sha_hex = sha256_hex(&fb);
    let ref_hash = fnv1a_64(&ref_fb);
    let ref_fnv1a_64_hex = format!("0x{ref_hash:016x}");
    let ref_sha_hex = sha256_hex(&ref_fb);

    if let Some(rec) = recorder {
        let frame_ms = (exec_time_us as f64 / 1000.0).max(0.05);
        rec.record_frame_sample(frame_ms, exec_time_us, exec_time_us, 1, 0);
        rec.record_visual_hash("vulkan_rdna2_rayquery_triangle", 0, &fnv1a_64_hex);
        let mut fields = BTreeMap::new();
        fields.insert("ssim".to_owned(), TelemetryValue::F64(ssim));
        fields.insert(
            "gpu_hit_pixels".to_owned(),
            TelemetryValue::U64(gpu_hit_pixels as u64),
        );
        fields.insert(
            "ref_hit_pixels".to_owned(),
            TelemetryValue::U64(ref_hit_pixels as u64),
        );
        fields.insert(
            "diff_pixels".to_owned(),
            TelemetryValue::U64(diff_pixels as u64),
        );
        fields.insert(
            "blas_size_bytes".to_owned(),
            TelemetryValue::U64(blas_sizes.acceleration_structure_size),
        );
        fields.insert(
            "tlas_size_bytes".to_owned(),
            TelemetryValue::U64(tlas_sizes.acceleration_structure_size),
        );
        fields.insert(
            "serialized_blas_bytes".to_owned(),
            TelemetryValue::U64(ser_bytes.len() as u64),
        );
        fields.insert(
            "fnv1a_64_hex".to_owned(),
            TelemetryValue::Str(fnv1a_64_hex.clone()),
        );
        fields.insert(
            "sha256_hex".to_owned(),
            TelemetryValue::Str(sha_hex.clone()),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "vulkan.rdna2_rayquery_execute",
            Some(exec_time_us),
            format!(
                "Live RTX RayQuery (64x64): hits={gpu_hit_pixels}/{ref_hit_pixels} SSIM={ssim:.6} blas={} B ser={} B fnv1a={fnv1a_64_hex}",
                blas_sizes.acceleration_structure_size,
                ser_bytes.len()
            ),
            fields,
        );
    }

    Ok(RayQueryRunResult {
        width,
        height,
        framebuffer_rgba8: fb,
        gpu_hit_pixels,
        ref_hit_pixels,
        ssim,
        diff_pixels,
        max_channel_diff,
        fnv1a_64_hex,
        sha256_hex: sha_hex,
        ref_fnv1a_64_hex,
        ref_sha256_hex: ref_sha_hex,
        blas_size_bytes: blas_sizes.acceleration_structure_size,
        tlas_size_bytes: tlas_sizes.acceleration_structure_size,
        serialized_blas_queried_bytes: serialized_queried_bytes,
        serialized_blas_copied_bytes: ser_bytes.len() as u64,
        serialized_header_size_bytes,
        exec_time_us,
    })
}

/// Canonical 4K UHD width (`3840`).
pub const M4_4K_WIDTH: u32 = 3840;
/// Canonical 4K UHD height (`2160`).
pub const M4_4K_HEIGHT: u32 = 2160;
/// Bounded readback chunk size (`240` scanlines = `3,686,400` B <= `4 MiB` cap).
pub const M4_4K_READBACK_CHUNK_BYTES: u64 = 3840 * 240 * 4;

/// Output of a live 4K (`3840x2160`) RT OFF or RT ON hardware visual parity gate run.
#[derive(Debug, Clone, PartialEq)]
pub struct Parity4kRunResult {
    pub label: String,
    pub rt_enabled: bool,
    pub width: u32,
    pub height: u32,
    pub pixel_count: usize,
    pub framebuffer_rgba8: Vec<u8>,
    pub gpu_hit_pixels: usize,
    pub ref_hit_pixels: usize,
    pub ssim: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub ref_fnv1a_64_hex: String,
    pub ref_sha256_hex: String,
    pub gpu_exec_time_us: u64,
    pub total_wall_time_us: u64,
    pub readback_chunks: u32,
    pub readback_chunk_bytes: u64,
    pub blas_size_bytes: u64,
    pub tlas_size_bytes: u64,
    pub vram_used_before_bytes: u64,
    pub vram_used_peak_bytes: u64,
    pub vram_budget_bytes: u64,
}

fn readback_device_buffer_chunked(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    gpu_buf: VkBuffer,
    gpu_placed: &PlacedResourceHandle,
    total_bytes: u64,
    chunk_bytes: u64,
    recorder: Option<&FlightRecorder>,
) -> Result<(Vec<u8>, u32), AlError> {
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();
    let alloc_chunk = chunk_bytes.min(total_bytes);

    let rb_handle = allocator.alloc_readback_buffer(alloc_chunk, recorder)?;
    let (rb_buf, rb_mem) = vk_dev.create_buffer_with_memory(
        alloc_chunk,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    let mut out = Vec::with_capacity(total_bytes as usize);
    let mut chunks = 0u32;
    let res = (|| -> Result<(), AlError> {
        let mut offset = 0u64;
        while offset < total_bytes {
            let this_len = (total_bytes - offset).min(alloc_chunk);
            allocator.begin_frame();
            allocator.submit_readback(gpu_placed, &rb_handle, this_len, recorder)?;

            let cmd = vk_dev.alloc_and_begin_cmd()?;
            unsafe {
                (dfns.cmd_copy_buffer)(cmd, gpu_buf, rb_buf, 1, &[offset, 0, this_len]);
                let b_rb = VkBufferMemoryBarrier {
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
                (dfns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0,
                    0,
                    ptr::null(),
                    1,
                    &b_rb,
                    0,
                    ptr::null(),
                );
            }
            let sub_res = vk_dev.submit_and_wait(cmd);
            unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
            sub_res?;

            let slice = unsafe { readback_host_buffer(vk_dev, rb_mem, this_len as usize)? };
            out.extend_from_slice(&slice);
            offset += this_len;
            chunks += 1;
        }
        Ok(())
    })();

    unsafe {
        (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
        (dfns.free_memory)(dev, rb_mem, ptr::null());
    }
    let _ = allocator.free_dma_buffer(rb_handle.id, recorder);

    res?;
    Ok((out, chunks))
}

/// Executes the dynamically compiled RDNA2 4K (`3840x2160`) RT OFF shader on live Vulkan
/// hardware, reads back the 31.64 MiB framebuffer in bounded `<= 4 MiB` `HOST_CACHED` chunks,
/// and validates SSIM & hashes against `reference_4k_rtoff_rgba8`.
pub fn execute_rdna2_4k_rtoff(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    compiled: &CompiledRdna2Shader,
    recorder: Option<&FlightRecorder>,
) -> Result<Parity4kRunResult, AlError> {
    let wall_start = Instant::now();
    let rt_fns = unsafe { RtDeviceFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let width = M4_4K_WIDTH;
    let height = M4_4K_HEIGHT;
    let pixel_count = (width as usize) * (height as usize);
    let fb_bytes = (pixel_count as u64) * 4;

    let before_budget = vk_dev.query_memory_budget()?;
    let gpu_placed =
        allocator.alloc_placed(TelemetryMemoryClass::DeviceLocal, fb_bytes, 4096, recorder)?;
    let (out_buf, out_mem) = vk_dev.create_buffer_with_memory(
        fb_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let mut shader_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
    let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
    let mut pipeline: VkPipeline = VK_NULL_HANDLE;

    let mut gpu_exec_time_us = 0u64;
    let mut vram_used_peak_bytes = before_budget.used_bytes;

    let exec_res = (|| -> Result<(Vec<u8>, u32), AlError> {
        let mod_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: compiled.spirv.words.len() * 4,
            p_code: compiled.spirv.words.as_ptr(),
        };
        let res =
            unsafe { (dfns.create_shader_module)(dev, &mod_info, ptr::null(), &mut shader_mod) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateShaderModule(4K RT OFF) failed: {res}"),
            ));
        }

        let binding = VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: ptr::null(),
        };
        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 1,
            p_bindings: &binding,
        };
        let res = unsafe {
            (rt_fns.create_descriptor_set_layout)(dev, &dsl_info, ptr::null(), &mut set_layout)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorSetLayout(4K RT OFF) failed: {res}"),
            ));
        }

        let pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let res =
            unsafe { (dfns.create_pipeline_layout)(dev, &pl_info, ptr::null(), &mut pipe_layout) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreatePipelineLayout(4K RT OFF) failed: {res}"),
            ));
        }

        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
        };
        let dp_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        let res =
            unsafe { (rt_fns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut desc_pool) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorPool(4K RT OFF) failed: {res}"),
            ));
        }

        let alloc_ds = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &set_layout,
        };
        let mut desc_set: VkDescriptorSet = VK_NULL_HANDLE;
        let res = unsafe { (rt_fns.allocate_descriptor_sets)(dev, &alloc_ds, &mut desc_set) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkAllocateDescriptorSets(4K RT OFF) failed: {res}"),
            ));
        }

        let buf_info = VkDescriptorBufferInfo {
            buffer: out_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let write = VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: desc_set,
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            p_image_info: ptr::null(),
            p_buffer_info: &buf_info,
            p_texel_buffer_view: ptr::null(),
        };
        unsafe { (rt_fns.update_descriptor_sets)(dev, 1, &write, 0, ptr::null()) };

        let entry = b"main\0";
        let cp_info = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let res = unsafe {
            (rt_fns.create_compute_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &cp_info,
                ptr::null(),
                &mut pipeline,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateComputePipelines(4K RT OFF) failed: {res}"),
            ));
        }

        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (rt_fns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe_layout,
                0,
                1,
                &desc_set,
                0,
                ptr::null(),
            );
            (rt_fns.cmd_dispatch)(cmd, width / 8, height / 8, 1);
            let b_out = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: out_buf,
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
                &b_out,
                0,
                ptr::null(),
            );
        }

        let gpu_start = Instant::now();
        let sub_res = vk_dev.submit_and_wait(cmd);
        gpu_exec_time_us = gpu_start.elapsed().as_micros().max(1) as u64;
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub_res?;

        if let Ok(live_b) = vk_dev.query_memory_budget() {
            vram_used_peak_bytes = vram_used_peak_bytes.max(live_b.used_bytes);
        }

        readback_device_buffer_chunked(
            vk_dev,
            allocator,
            out_buf,
            &gpu_placed,
            fb_bytes,
            M4_4K_READBACK_CHUNK_BYTES,
            recorder,
        )
    })();

    unsafe {
        if pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, pipeline, ptr::null());
        }
        if desc_pool != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        if pipe_layout != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, pipe_layout, ptr::null());
        }
        if set_layout != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
        }
        if shader_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, shader_mod, ptr::null());
        }
        (dfns.destroy_buffer)(dev, out_buf, ptr::null());
        (dfns.free_memory)(dev, out_mem, ptr::null());
    }
    let _ = allocator.release_placed(gpu_placed.id, 1, recorder);

    let (fb, readback_chunks) = exec_res?;
    let total_wall_time_us = wall_start.elapsed().as_micros().max(1) as u64;
    let (ref_fb, ref_hit_pixels) = reference_4k_rtoff_rgba8(width, height);
    let ssim = compute_ssim_rgba8(&fb, &ref_fb, width, height);
    let (diff_pixels, max_channel_diff) = diff_rgba8(&fb, &ref_fb);
    let gpu_hit_pixels = fb
        .chunks_exact(4)
        .enumerate()
        .filter(|(idx, p)| {
            let y = idx / (width as usize);
            let v = (y as f32 + 0.5) / (height as f32);
            let sky_g = (((1.0f32 - v) * 0.24 + 0.14) * 255.0 + 0.5) as u8;
            let sky_b = (((1.0f32 - v) * 0.42 + 0.26) * 255.0 + 0.5) as u8;
            p[0] != 18 || p[1].abs_diff(sky_g) > 1 || p[2].abs_diff(sky_b) > 1
        })
        .count();

    let fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&fb));
    let sha_hex = sha256_hex(&fb);
    let ref_fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&ref_fb));
    let ref_sha_hex = sha256_hex(&ref_fb);

    if let Some(rec) = recorder {
        let gpu_ms = (gpu_exec_time_us as f64 / 1000.0).max(0.05);
        rec.record_frame_sample(gpu_ms, total_wall_time_us, gpu_exec_time_us, 1, 0);
        rec.record_visual_hash("vulkan_rdna2_4k_rtoff", 0, &fnv1a_64_hex);
        let mut fields = BTreeMap::new();
        fields.insert("rt_enabled".to_owned(), TelemetryValue::Bool(false));
        fields.insert("ssim".to_owned(), TelemetryValue::F64(ssim));
        fields.insert(
            "diff_pixels".to_owned(),
            TelemetryValue::U64(diff_pixels as u64),
        );
        fields.insert(
            "readback_chunks".to_owned(),
            TelemetryValue::U64(u64::from(readback_chunks)),
        );
        fields.insert(
            "gpu_exec_time_us".to_owned(),
            TelemetryValue::U64(gpu_exec_time_us),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "vulkan.rdna2_4k_rtoff",
            Some(gpu_exec_time_us),
            format!(
                "Live 4K RT OFF (3840x2160): SSIM={ssim:.6} diff_px={diff_pixels} gpu_ms={gpu_ms:.3} chunks={readback_chunks}"
            ),
            fields,
        );
    }

    Ok(Parity4kRunResult {
        label: "m4_4k_rtoff".to_owned(),
        rt_enabled: false,
        width,
        height,
        pixel_count,
        framebuffer_rgba8: fb,
        gpu_hit_pixels,
        ref_hit_pixels,
        ssim,
        diff_pixels,
        max_channel_diff,
        fnv1a_64_hex,
        sha256_hex: sha_hex,
        ref_fnv1a_64_hex,
        ref_sha256_hex: ref_sha_hex,
        gpu_exec_time_us,
        total_wall_time_us,
        readback_chunks,
        readback_chunk_bytes: M4_4K_READBACK_CHUNK_BYTES,
        blas_size_bytes: 0,
        tlas_size_bytes: 0,
        vram_used_before_bytes: before_budget.used_bytes,
        vram_used_peak_bytes,
        vram_budget_bytes: before_budget.budget_bytes,
    })
}

/// Executes the dynamically compiled RDNA2 4K (`3840x2160`) RT ON shader
/// (`IMAGE_BVH64_INTERSECT_RAY` -> `OpRayQueryKHR`) shooting 8,294,400 primary camera rays
/// against a live hardware BLAS + TLAS on RTX RT Cores, reading back in `<= 4 MiB` chunks.
pub fn execute_rdna2_4k_rton(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    compiled: &CompiledRdna2Shader,
    recorder: Option<&FlightRecorder>,
) -> Result<Parity4kRunResult, AlError> {
    if !vk_dev.supports_hardware_ray_query() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::vulkan_rt",
            "VK_KHR_ray_query + VK_KHR_acceleration_structure not supported on active Vulkan device",
        ));
    }

    let wall_start = Instant::now();
    let rt_fns = unsafe { RtDeviceFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let width = M4_4K_WIDTH;
    let height = M4_4K_HEIGHT;
    let pixel_count = (width as usize) * (height as usize);
    let fb_bytes = (pixel_count as u64) * 4;
    let before_budget = vk_dev.query_memory_budget()?;

    let vb_bytes: Vec<u8> = M4_4K_RT_TRIANGLE_VERTICES
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let vb_size = vb_bytes.len() as u64;

    let (vb_up, vb_up_mem) = vk_dev.create_buffer_with_memory(
        vb_size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (vb_gpu, vb_gpu_mem, vb_addr) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        vb_size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let upload_res = (|| -> Result<(), AlError> {
        unsafe { upload_host_buffer(vk_dev, vb_up_mem, &vb_bytes)? };
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(cmd, vb_up, vb_gpu, 1, &[0, 0, vb_size]);
            let b = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: vb_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                0,
                0,
                ptr::null(),
                1,
                &b,
                0,
                ptr::null(),
            );
        }
        let sub = vk_dev.submit_and_wait(cmd);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub
    })();
    if let Err(e) = upload_res {
        unsafe {
            (dfns.destroy_buffer)(dev, vb_gpu, ptr::null());
            (dfns.free_memory)(dev, vb_gpu_mem, ptr::null());
            (dfns.destroy_buffer)(dev, vb_up, ptr::null());
            (dfns.free_memory)(dev, vb_up_mem, ptr::null());
        }
        return Err(e);
    }

    let tri_geom = VkAccelerationStructureGeometryKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        p_next: ptr::null(),
        geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
        geometry: VkAccelerationStructureGeometryDataKHR {
            triangles: VkAccelerationStructureGeometryTrianglesDataKHR {
                s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                p_next: ptr::null(),
                vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                vertex_data: vb_addr,
                vertex_stride: 12,
                max_vertex: 2,
                index_type: VK_INDEX_TYPE_NONE_KHR,
                index_data: 0,
                transform_data: 0,
            },
        },
        flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
    };

    let mut blas_build_info = VkAccelerationStructureBuildGeometryInfoKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        p_next: ptr::null(),
        ty: VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        flags: VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
        mode: VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        src_acceleration_structure: VK_NULL_HANDLE,
        dst_acceleration_structure: VK_NULL_HANDLE,
        geometry_count: 1,
        p_geometries: &tri_geom,
        pp_geometries: ptr::null(),
        scratch_data: 0,
    };
    let mut blas_sizes: VkAccelerationStructureBuildSizesInfoKHR = unsafe { zeroed() };
    blas_sizes.s_type = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    let prim_count = 1u32;
    unsafe {
        (rt_fns.get_as_build_sizes)(
            dev,
            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
            &blas_build_info,
            &prim_count,
            &mut blas_sizes,
        );
    }

    let (blas_buf, blas_mem, _) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        blas_sizes.acceleration_structure_size,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (blas_scratch_buf, blas_scratch_mem, blas_scratch_addr) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        blas_sizes.build_scratch_size + 256,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let blas_scratch_aligned = (blas_scratch_addr + 255) & !255;

    let blas_ci = VkAccelerationStructureCreateInfoKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        p_next: ptr::null(),
        create_flags: 0,
        buffer: blas_buf,
        offset: 0,
        size: blas_sizes.acceleration_structure_size,
        ty: VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        device_address: 0,
    };
    let mut blas: VkAccelerationStructureKHR = VK_NULL_HANDLE;
    let res = unsafe { (rt_fns.create_as)(dev, &blas_ci, ptr::null(), &mut blas) };
    if res != VK_SUCCESS {
        unsafe {
            (dfns.destroy_buffer)(dev, blas_scratch_buf, ptr::null());
            (dfns.free_memory)(dev, blas_scratch_mem, ptr::null());
            (dfns.destroy_buffer)(dev, blas_buf, ptr::null());
            (dfns.free_memory)(dev, blas_mem, ptr::null());
            (dfns.destroy_buffer)(dev, vb_gpu, ptr::null());
            (dfns.free_memory)(dev, vb_gpu_mem, ptr::null());
            (dfns.destroy_buffer)(dev, vb_up, ptr::null());
            (dfns.free_memory)(dev, vb_up_mem, ptr::null());
        }
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan_rt",
            format!("vkCreateAccelerationStructureKHR(4K BLAS) failed: {res}"),
        ));
    }

    blas_build_info.dst_acceleration_structure = blas;
    blas_build_info.scratch_data = blas_scratch_aligned;
    let blas_range = VkAccelerationStructureBuildRangeInfoKHR {
        primitive_count: 1,
        primitive_offset: 0,
        first_vertex: 0,
        transform_offset: 0,
    };
    let blas_range_ptr: *const VkAccelerationStructureBuildRangeInfoKHR = &blas_range;

    let blas_res = (|| -> Result<(), AlError> {
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (rt_fns.cmd_build_as)(cmd, 1, &blas_build_info, &blas_range_ptr);
        }
        let sub = vk_dev.submit_and_wait(cmd);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub
    })();
    if let Err(e) = blas_res {
        unsafe {
            (rt_fns.destroy_as)(dev, blas, ptr::null());
            (dfns.destroy_buffer)(dev, blas_scratch_buf, ptr::null());
            (dfns.free_memory)(dev, blas_scratch_mem, ptr::null());
            (dfns.destroy_buffer)(dev, blas_buf, ptr::null());
            (dfns.free_memory)(dev, blas_mem, ptr::null());
            (dfns.destroy_buffer)(dev, vb_gpu, ptr::null());
            (dfns.free_memory)(dev, vb_gpu_mem, ptr::null());
            (dfns.destroy_buffer)(dev, vb_up, ptr::null());
            (dfns.free_memory)(dev, vb_up_mem, ptr::null());
        }
        return Err(e);
    }

    let blas_addr_info = VkAccelerationStructureDeviceAddressInfoKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        p_next: ptr::null(),
        acceleration_structure: blas,
    };
    let blas_device_addr = unsafe { (rt_fns.get_as_device_address)(dev, &blas_addr_info) };

    let instance = VkAccelerationStructureInstanceKHR {
        transform: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        instance_custom_index_and_mask: 0xFFu32 << 24,
        sbt_offset_and_flags: 0,
        acceleration_structure_reference: blas_device_addr,
    };
    let inst_bytes = unsafe {
        std::slice::from_raw_parts(
            (&raw const instance).cast::<u8>(),
            size_of::<VkAccelerationStructureInstanceKHR>(),
        )
    };
    let (inst_up, inst_up_mem) = vk_dev.create_buffer_with_memory(
        inst_bytes.len() as u64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (inst_gpu, inst_gpu_mem, inst_addr) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        inst_bytes.len() as u64,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let tlas_geom = VkAccelerationStructureGeometryKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        p_next: ptr::null(),
        geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
        geometry: VkAccelerationStructureGeometryDataKHR {
            instances: VkAccelerationStructureGeometryInstancesDataKHR {
                s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                p_next: ptr::null(),
                array_of_pointers: 0,
                data: inst_addr,
            },
        },
        flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
    };
    let mut tlas_build_info = VkAccelerationStructureBuildGeometryInfoKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        p_next: ptr::null(),
        ty: VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        flags: VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
        mode: VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        src_acceleration_structure: VK_NULL_HANDLE,
        dst_acceleration_structure: VK_NULL_HANDLE,
        geometry_count: 1,
        p_geometries: &tlas_geom,
        pp_geometries: ptr::null(),
        scratch_data: 0,
    };
    let mut tlas_sizes: VkAccelerationStructureBuildSizesInfoKHR = unsafe { zeroed() };
    tlas_sizes.s_type = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    unsafe {
        (rt_fns.get_as_build_sizes)(
            dev,
            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
            &tlas_build_info,
            &prim_count,
            &mut tlas_sizes,
        );
    }

    let (tlas_buf, tlas_mem, _) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        tlas_sizes.acceleration_structure_size,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (tlas_scratch_buf, tlas_scratch_mem, tlas_scratch_addr) = create_bda_buffer(
        vk_dev,
        &rt_fns,
        tlas_sizes.build_scratch_size + 256,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let tlas_scratch_aligned = (tlas_scratch_addr + 255) & !255;

    let tlas_ci = VkAccelerationStructureCreateInfoKHR {
        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        p_next: ptr::null(),
        create_flags: 0,
        buffer: tlas_buf,
        offset: 0,
        size: tlas_sizes.acceleration_structure_size,
        ty: VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        device_address: 0,
    };
    let mut tlas: VkAccelerationStructureKHR = VK_NULL_HANDLE;
    let tlas_res = unsafe { (rt_fns.create_as)(dev, &tlas_ci, ptr::null(), &mut tlas) };

    let gpu_placed =
        allocator.alloc_placed(TelemetryMemoryClass::DeviceLocal, fb_bytes, 4096, recorder)?;
    let (out_buf, out_mem) = vk_dev.create_buffer_with_memory(
        fb_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let mut shader_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
    let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
    let mut pipeline: VkPipeline = VK_NULL_HANDLE;

    let mut gpu_exec_time_us = 0u64;
    let mut vram_used_peak_bytes = before_budget.used_bytes;

    let exec_res = (|| -> Result<(Vec<u8>, u32), AlError> {
        if tlas_res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateAccelerationStructureKHR(4K TLAS) failed: {tlas_res}"),
            ));
        }

        unsafe { upload_host_buffer(vk_dev, inst_up_mem, inst_bytes)? };

        let mod_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: compiled.spirv.words.len() * 4,
            p_code: compiled.spirv.words.as_ptr(),
        };
        let res =
            unsafe { (dfns.create_shader_module)(dev, &mod_info, ptr::null(), &mut shader_mod) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateShaderModule(4K RT ON) failed: {res}"),
            ));
        }

        let bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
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
        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 2,
            p_bindings: bindings.as_ptr(),
        };
        let res = unsafe {
            (rt_fns.create_descriptor_set_layout)(dev, &dsl_info, ptr::null(), &mut set_layout)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorSetLayout(4K RT ON) failed: {res}"),
            ));
        }

        let pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let res =
            unsafe { (dfns.create_pipeline_layout)(dev, &pl_info, ptr::null(), &mut pipe_layout) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreatePipelineLayout(4K RT ON) failed: {res}"),
            ));
        }

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 1,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
            },
        ];
        let dp_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 2,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let res =
            unsafe { (rt_fns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut desc_pool) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorPool(4K RT ON) failed: {res}"),
            ));
        }

        let alloc_ds = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &set_layout,
        };
        let mut desc_set: VkDescriptorSet = VK_NULL_HANDLE;
        let res = unsafe { (rt_fns.allocate_descriptor_sets)(dev, &alloc_ds, &mut desc_set) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkAllocateDescriptorSets(4K RT ON) failed: {res}"),
            ));
        }

        let write_as = VkWriteDescriptorSetAccelerationStructureKHR {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            p_next: ptr::null(),
            acceleration_structure_count: 1,
            p_acceleration_structures: &tlas,
        };
        let buf_out_info = VkDescriptorBufferInfo {
            buffer: out_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let writes = [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: (&raw const write_as).cast(),
                dst_set: desc_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                p_image_info: ptr::null(),
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_out_info,
                p_texel_buffer_view: ptr::null(),
            },
        ];
        unsafe { (rt_fns.update_descriptor_sets)(dev, 2, writes.as_ptr(), 0, ptr::null()) };

        let entry = b"main\0";
        let cp_info = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let res = unsafe {
            (rt_fns.create_compute_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &cp_info,
                ptr::null(),
                &mut pipeline,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateComputePipelines(4K RT ON) failed: {res}"),
            ));
        }

        // Build TLAS first so GPU execution timing isolates the 8.29M-ray 4K dispatch.
        tlas_build_info.dst_acceleration_structure = tlas;
        tlas_build_info.scratch_data = tlas_scratch_aligned;
        let tlas_range = VkAccelerationStructureBuildRangeInfoKHR {
            primitive_count: 1,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        };
        let tlas_range_ptr: *const VkAccelerationStructureBuildRangeInfoKHR = &tlas_range;

        let tlas_cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(
                tlas_cmd,
                inst_up,
                inst_gpu,
                1,
                &[0, 0, inst_bytes.len() as u64],
            );
            let b_inst = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: inst_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            (dfns.cmd_pipeline_barrier)(
                tlas_cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                0,
                0,
                ptr::null(),
                1,
                &b_inst,
                0,
                ptr::null(),
            );
            (rt_fns.cmd_build_as)(tlas_cmd, 1, &tlas_build_info, &tlas_range_ptr);
            let b_as = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                dst_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR
                    | VK_ACCESS_SHADER_READ_BIT,
            };
            (dfns.cmd_pipeline_barrier)(
                tlas_cmd,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                (&raw const b_as).cast(),
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        let tlas_sub = vk_dev.submit_and_wait(tlas_cmd);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &tlas_cmd) };
        tlas_sub?;

        // Dispatch 8,294,400 hardware rays (480x270 workgroups of 8x8).
        let rt_cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_bind_pipeline)(rt_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (rt_fns.cmd_bind_descriptor_sets)(
                rt_cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe_layout,
                0,
                1,
                &desc_set,
                0,
                ptr::null(),
            );
            (rt_fns.cmd_dispatch)(rt_cmd, width / 8, height / 8, 1);
            let b_out = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: out_buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            (dfns.cmd_pipeline_barrier)(
                rt_cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                1,
                &b_out,
                0,
                ptr::null(),
            );
        }

        let gpu_start = Instant::now();
        let rt_sub = vk_dev.submit_and_wait(rt_cmd);
        gpu_exec_time_us = gpu_start.elapsed().as_micros().max(1) as u64;
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &rt_cmd) };
        rt_sub?;

        if let Ok(live_b) = vk_dev.query_memory_budget() {
            vram_used_peak_bytes = vram_used_peak_bytes.max(live_b.used_bytes);
        }

        readback_device_buffer_chunked(
            vk_dev,
            allocator,
            out_buf,
            &gpu_placed,
            fb_bytes,
            M4_4K_READBACK_CHUNK_BYTES,
            recorder,
        )
    })();

    unsafe {
        if pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, pipeline, ptr::null());
        }
        if desc_pool != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        if pipe_layout != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, pipe_layout, ptr::null());
        }
        if set_layout != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
        }
        if shader_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, shader_mod, ptr::null());
        }
        (dfns.destroy_buffer)(dev, out_buf, ptr::null());
        (dfns.free_memory)(dev, out_mem, ptr::null());
        if tlas != VK_NULL_HANDLE {
            (rt_fns.destroy_as)(dev, tlas, ptr::null());
        }
        (dfns.destroy_buffer)(dev, tlas_scratch_buf, ptr::null());
        (dfns.free_memory)(dev, tlas_scratch_mem, ptr::null());
        (dfns.destroy_buffer)(dev, tlas_buf, ptr::null());
        (dfns.free_memory)(dev, tlas_mem, ptr::null());
        (dfns.destroy_buffer)(dev, inst_gpu, ptr::null());
        (dfns.free_memory)(dev, inst_gpu_mem, ptr::null());
        (dfns.destroy_buffer)(dev, inst_up, ptr::null());
        (dfns.free_memory)(dev, inst_up_mem, ptr::null());
        (rt_fns.destroy_as)(dev, blas, ptr::null());
        (dfns.destroy_buffer)(dev, blas_scratch_buf, ptr::null());
        (dfns.free_memory)(dev, blas_scratch_mem, ptr::null());
        (dfns.destroy_buffer)(dev, blas_buf, ptr::null());
        (dfns.free_memory)(dev, blas_mem, ptr::null());
        (dfns.destroy_buffer)(dev, vb_gpu, ptr::null());
        (dfns.free_memory)(dev, vb_gpu_mem, ptr::null());
        (dfns.destroy_buffer)(dev, vb_up, ptr::null());
        (dfns.free_memory)(dev, vb_up_mem, ptr::null());
    }
    let _ = allocator.release_placed(gpu_placed.id, 1, recorder);

    let (fb, readback_chunks) = exec_res?;
    let total_wall_time_us = wall_start.elapsed().as_micros().max(1) as u64;
    let (ref_fb, ref_hit_pixels) = reference_4k_rton_rgba8(width, height);
    let ssim = compute_ssim_rgba8(&fb, &ref_fb, width, height);
    let (diff_pixels, max_channel_diff) = diff_rgba8(&fb, &ref_fb);
    // Hit pixels have depth-lit triangle RGB; sky pixels have R = (1-v)*0.18 + 0.05 (<= 0.23, <= 59),
    // Wait: near bottom edge b0 is small, so compare against exact sky red channel at each row y.
    let gpu_hit_pixels = fb
        .chunks_exact(4)
        .enumerate()
        .filter(|(idx, p)| {
            let y = idx / (width as usize);
            let v = (y as f32 + 0.5) / (height as f32);
            let sky_r = (((1.0f32 - v) * 0.18 + 0.05) * 255.0 + 0.5) as u8;
            let sky_g = (((1.0f32 - v) * 0.28 + 0.10) * 255.0 + 0.5) as u8;
            let sky_b = (((1.0f32 - v) * 0.52 + 0.22) * 255.0 + 0.5) as u8;
            p[0].abs_diff(sky_r) > 2 || p[1].abs_diff(sky_g) > 2 || p[2].abs_diff(sky_b) > 2
        })
        .count();

    let fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&fb));
    let sha_hex = sha256_hex(&fb);
    let ref_fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&ref_fb));
    let ref_sha_hex = sha256_hex(&ref_fb);

    if let Some(rec) = recorder {
        let gpu_ms = (gpu_exec_time_us as f64 / 1000.0).max(0.05);
        rec.record_frame_sample(gpu_ms, total_wall_time_us, gpu_exec_time_us, 1, 0);
        rec.record_visual_hash("vulkan_rdna2_4k_rton", 1, &fnv1a_64_hex);
        let mut fields = BTreeMap::new();
        fields.insert("rt_enabled".to_owned(), TelemetryValue::Bool(true));
        fields.insert(
            "rays_dispatched".to_owned(),
            TelemetryValue::U64(pixel_count as u64),
        );
        fields.insert("ssim".to_owned(), TelemetryValue::F64(ssim));
        fields.insert(
            "gpu_hit_pixels".to_owned(),
            TelemetryValue::U64(gpu_hit_pixels as u64),
        );
        fields.insert(
            "ref_hit_pixels".to_owned(),
            TelemetryValue::U64(ref_hit_pixels as u64),
        );
        fields.insert(
            "diff_pixels".to_owned(),
            TelemetryValue::U64(diff_pixels as u64),
        );
        fields.insert(
            "readback_chunks".to_owned(),
            TelemetryValue::U64(u64::from(readback_chunks)),
        );
        fields.insert(
            "gpu_exec_time_us".to_owned(),
            TelemetryValue::U64(gpu_exec_time_us),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "vulkan.rdna2_4k_rton",
            Some(gpu_exec_time_us),
            format!(
                "Live 4K RT ON (3840x2160, 8.29M rays): hits={gpu_hit_pixels}/{ref_hit_pixels} SSIM={ssim:.6} diff_px={diff_pixels} gpu_ms={gpu_ms:.3} chunks={readback_chunks}"
            ),
            fields,
        );
    }

    Ok(Parity4kRunResult {
        label: "m4_4k_rton".to_owned(),
        rt_enabled: true,
        width,
        height,
        pixel_count,
        framebuffer_rgba8: fb,
        gpu_hit_pixels,
        ref_hit_pixels,
        ssim,
        diff_pixels,
        max_channel_diff,
        fnv1a_64_hex,
        sha256_hex: sha_hex,
        ref_fnv1a_64_hex,
        ref_sha256_hex: ref_sha_hex,
        gpu_exec_time_us,
        total_wall_time_us,
        readback_chunks,
        readback_chunk_bytes: M4_4K_READBACK_CHUNK_BYTES,
        blas_size_bytes: blas_sizes.acceleration_structure_size,
        tlas_size_bytes: tlas_sizes.acceleration_structure_size,
        vram_used_before_bytes: before_budget.used_bytes,
        vram_used_peak_bytes,
        vram_budget_bytes: before_budget.budget_bytes,
    })
}

/// Result of executing the expanded RDNA2 shader (structured `if/else` branching +
/// `IMAGE_SAMPLE_LZ` sampling a `DeviceLocal` 4 KiB-pooled RGBA8 texture) on live hardware.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpandedTexBranchRunResult {
    pub width: u32,
    pub height: u32,
    pub texture_width: u32,
    pub texture_height: u32,
    pub then_branch_pixels: usize,
    pub else_branch_pixels: usize,
    pub ssim: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub ref_fnv1a_64_hex: String,
    pub ref_sha256_hex: String,
    pub small_tex_aligned_bytes: u64,
    pub small_tex_saved_alignment_bytes: u64,
    pub observed_vendor_alignment_bytes: u64,
    pub effective_small_tex_alignment_bytes: u64,
    pub exec_time_us: u64,
}

/// Executes the expanded RDNA2 shader (`IMAGE_SAMPLE_LZ` -> `OpImageSampleExplicitLod` +
/// structured `if/else` with `OpSelectionMerge` & `OpPhi`) sampling a real `DeviceLocal`
/// 4 KiB-pooled RGBA8 texture on physical Vulkan hardware and verifies 100% pixel-exact parity.
pub fn execute_rdna2_expanded_tex_branch(
    vk_dev: &VulkanDevice,
    streaming: &mut VulkanStreamingEngine<'_>,
    allocator: &mut GpuResourceAllocator,
    compiled: &CompiledRdna2Shader,
    recorder: Option<&FlightRecorder>,
) -> Result<ExpandedTexBranchRunResult, AlError> {
    let start = Instant::now();
    let rt_fns = unsafe { RtDeviceFns::load(vk_dev)? };
    let gdpa = vk_dev.instance_fns().get_device_proc_addr;
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();
    let create_sampler: FnCreateSampler = unsafe { device_proc(gdpa, dev, b"vkCreateSampler\0")? };
    let destroy_sampler: FnDestroySampler =
        unsafe { device_proc(gdpa, dev, b"vkDestroySampler\0")? };

    let tex_w = 32u32;
    let tex_h = 32u32;
    let tex_rgba = build_expanded_test_texture_rgba8(tex_w, tex_h);
    let (small_tex, upload_fence) =
        streaming.alloc_and_upload_small_texture(tex_w, tex_h, &tex_rgba, recorder)?;
    streaming.wait_fence(upload_fence)?;
    let stream_stats = streaming.stats();

    let width = 64u32;
    let height = 64u32;
    let fb_bytes = u64::from(width) * u64::from(height) * 4;

    let gpu_placed =
        allocator.alloc_placed(TelemetryMemoryClass::DeviceLocal, fb_bytes, 4096, recorder)?;
    let rb_handle = allocator.alloc_readback_buffer(fb_bytes, recorder)?;

    let (out_buf, out_mem) = vk_dev.create_buffer_with_memory(
        fb_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (rb_buf, rb_mem) = vk_dev.create_buffer_with_memory(
        fb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    let mut image_view: VkImageView = VK_NULL_HANDLE;
    let mut sampler: VkSampler = VK_NULL_HANDLE;
    let mut shader_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
    let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
    let mut pipeline: VkPipeline = VK_NULL_HANDLE;

    let exec_res = (|| -> Result<Vec<u8>, AlError> {
        let iv_info = VkImageViewCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image: small_tex.image,
            view_type: VK_IMAGE_VIEW_TYPE_2D,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            components: [0, 0, 0, 0],
            subresource_range: VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        let res = unsafe { (dfns.create_image_view)(dev, &iv_info, ptr::null(), &mut image_view) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateImageView(expanded) failed: {res}"),
            ));
        }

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
            anisotropy_enable: 0,
            max_anisotropy: 1.0,
            compare_enable: 0,
            compare_op: 0,
            min_lod: 0.0,
            max_lod: 0.0,
            border_color: 0,
            unnormalized_coordinates: 0,
        };
        let res = unsafe { create_sampler(dev, &samp_info, ptr::null(), &mut sampler) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateSampler(expanded) failed: {res}"),
            ));
        }

        let mod_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: compiled.spirv.words.len() * 4,
            p_code: compiled.spirv.words.as_ptr(),
        };
        let res =
            unsafe { (dfns.create_shader_module)(dev, &mod_info, ptr::null(), &mut shader_mod) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateShaderModule(expanded) failed: {res}"),
            ));
        }

        let bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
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
        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 3,
            p_bindings: bindings.as_ptr(),
        };
        let res = unsafe {
            (rt_fns.create_descriptor_set_layout)(dev, &dsl_info, ptr::null(), &mut set_layout)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorSetLayout(expanded) failed: {res}"),
            ));
        }

        let pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let res =
            unsafe { (dfns.create_pipeline_layout)(dev, &pl_info, ptr::null(), &mut pipe_layout) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreatePipelineLayout(expanded) failed: {res}"),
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
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
            },
        ];
        let dp_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 3,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let res =
            unsafe { (rt_fns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut desc_pool) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorPool(expanded) failed: {res}"),
            ));
        }

        let alloc_ds = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &set_layout,
        };
        let mut desc_set: VkDescriptorSet = VK_NULL_HANDLE;
        let res = unsafe { (rt_fns.allocate_descriptor_sets)(dev, &alloc_ds, &mut desc_set) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkAllocateDescriptorSets(expanded) failed: {res}"),
            ));
        }

        let img_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let samp_desc_info = VkDescriptorImageInfo {
            sampler,
            image_view: 0,
            image_layout: 0,
        };
        let buf_out_info = VkDescriptorBufferInfo {
            buffer: out_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let writes = [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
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
                dst_set: desc_set,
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
                dst_set: desc_set,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_out_info,
                p_texel_buffer_view: ptr::null(),
            },
        ];
        unsafe { (rt_fns.update_descriptor_sets)(dev, 3, writes.as_ptr(), 0, ptr::null()) };

        let entry = b"main\0";
        let cp_info = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let res = unsafe {
            (rt_fns.create_compute_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &cp_info,
                ptr::null(),
                &mut pipeline,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateComputePipelines(expanded) failed: {res}"),
            ));
        }

        let cmd = vk_dev.alloc_and_begin_cmd()?;
        let tex_barrier = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: 0,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
            old_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image: small_tex.image,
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
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &tex_barrier,
            );
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (rt_fns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe_layout,
                0,
                1,
                &desc_set,
                0,
                ptr::null(),
            );
            (rt_fns.cmd_dispatch)(cmd, width / 8, height / 8, 1);

            let b_out = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: out_buf,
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
                &b_out,
                0,
                ptr::null(),
            );
            (dfns.cmd_copy_buffer)(cmd, out_buf, rb_buf, 1, &[0, 0, fb_bytes]);
            let b_rb = VkBufferMemoryBarrier {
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
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                0,
                ptr::null(),
                1,
                &b_rb,
                0,
                ptr::null(),
            );
        }

        allocator.submit_readback(&gpu_placed, &rb_handle, fb_bytes, recorder)?;
        let sub_res = vk_dev.submit_and_wait(cmd);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub_res?;

        unsafe { readback_host_buffer(vk_dev, rb_mem, fb_bytes as usize) }
    })();

    unsafe {
        if pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, pipeline, ptr::null());
        }
        if desc_pool != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        if pipe_layout != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, pipe_layout, ptr::null());
        }
        if set_layout != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
        }
        if shader_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, shader_mod, ptr::null());
        }
        if sampler != VK_NULL_HANDLE {
            destroy_sampler(dev, sampler, ptr::null());
        }
        if image_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, image_view, ptr::null());
        }
        (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
        (dfns.free_memory)(dev, rb_mem, ptr::null());
        (dfns.destroy_buffer)(dev, out_buf, ptr::null());
        (dfns.free_memory)(dev, out_mem, ptr::null());
    }
    let _ = streaming.free_small_texture(small_tex.id, recorder);
    let _ = allocator.free_dma_buffer(rb_handle.id, recorder);
    let _ = allocator.release_placed(gpu_placed.id, 1, recorder);

    let fb = exec_res?;
    let (ref_fb, then_branch_pixels, else_branch_pixels) =
        reference_expanded_tex_branch_rgba8(width, height, tex_w, tex_h, &tex_rgba);
    let ssim = compute_ssim_rgba8(&fb, &ref_fb, width, height);
    let (diff_pixels, max_channel_diff) = diff_rgba8(&fb, &ref_fb);
    let fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&fb));
    let sha256_hex_val = sha256_hex(&fb);
    let ref_fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&ref_fb));
    let ref_sha256_hex = sha256_hex(&ref_fb);
    let exec_time_us = start.elapsed().as_micros().max(1) as u64;

    if let Some(rec) = recorder {
        rec.record_frame_sample(
            (exec_time_us as f64 / 1000.0).max(0.05),
            exec_time_us,
            exec_time_us,
            1,
            0,
        );
        rec.record_visual_hash("vulkan_rdna2_expanded_tex_branch", 0, &fnv1a_64_hex);
        let mut fields = BTreeMap::new();
        fields.insert("ssim".to_owned(), TelemetryValue::F64(ssim));
        fields.insert(
            "diff_pixels".to_owned(),
            TelemetryValue::U64(diff_pixels as u64),
        );
        fields.insert(
            "small_tex_aligned_bytes".to_owned(),
            TelemetryValue::U64(small_tex.aligned_bytes),
        );
        fields.insert(
            "small_tex_saved_bytes".to_owned(),
            TelemetryValue::U64(small_tex.saved_alignment_bytes),
        );
        fields.insert(
            "fnv1a_64_hex".to_owned(),
            TelemetryValue::Str(fnv1a_64_hex.clone()),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "vulkan.rdna2_expanded_tex_branch",
            Some(exec_time_us),
            format!(
                "Live Vulkan RDNA2 IMAGE_SAMPLE + if/else (64x64): SSIM={ssim:.6} diff_px={diff_pixels} pooled_align={} B saved={} B fnv1a={fnv1a_64_hex}",
                small_tex.aligned_bytes, small_tex.saved_alignment_bytes
            ),
            fields,
        );
    }

    Ok(ExpandedTexBranchRunResult {
        width,
        height,
        texture_width: tex_w,
        texture_height: tex_h,
        then_branch_pixels,
        else_branch_pixels,
        ssim,
        diff_pixels,
        max_channel_diff,
        fnv1a_64_hex,
        sha256_hex: sha256_hex_val,
        ref_fnv1a_64_hex,
        ref_sha256_hex,
        small_tex_aligned_bytes: small_tex.aligned_bytes,
        small_tex_saved_alignment_bytes: small_tex.saved_alignment_bytes,
        observed_vendor_alignment_bytes: stream_stats.observed_vendor_alignment_bytes,
        effective_small_tex_alignment_bytes: stream_stats.effective_small_tex_alignment_bytes,
        exec_time_us,
    })
}

#[cfg(test)]
mod valu_tests {
    use super::ulp_distance;

    #[test]
    fn ulp_distance_handles_neighbours_zero_and_sign() {
        assert_eq!(ulp_distance(1.0, 1.0), 0);
        assert_eq!(ulp_distance(1.0, f32::from_bits(1.0f32.to_bits() + 1)), 1);
        assert_eq!(ulp_distance(1.0, f32::from_bits(1.0f32.to_bits() + 3)), 3);
        // +0.0 and -0.0 are the same point on the line.
        assert_eq!(ulp_distance(0.0, -0.0), 0);
        // Smallest denormals on either side of zero are 2 apart.
        assert_eq!(ulp_distance(f32::from_bits(1), -f32::from_bits(1)), 2);
    }
}

/// Complete live hardware output and verification metrics from [`execute_m6_wave_ballot`].
#[derive(Debug, Clone, PartialEq)]
pub struct M6WaveBallotRunResult {
    pub reported_subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub subgroup_size_control: bool,
    pub wave64_supported: bool,
    pub wave_target_label: String,
    pub lane_count: usize,
    pub rdna2_instructions: usize,
    pub spirv_words: usize,
    pub wave64_ops_lowered: u64,
    pub threshold: f32,
    pub ballot_mismatches: usize,
    pub bit_count_mismatches: usize,
    pub max_abs_diff: f32,
    pub sg0_ballot_lo_hex: String,
    pub sg0_ballot_hi_hex: String,
    pub sg0_bit_count: u32,
    pub sg0_wave_sum: f32,
    pub sg1_ballot_lo_hex: String,
    pub sg1_bit_count: u32,
    pub sg1_wave_sum: f32,
    pub gpu_sha256_hex: String,
    pub ref_sha256_hex: String,
    pub exec_time_us: u64,
}

/// Executes the M6 RDNA2 Subgroup Ballot (`OpGroupNonUniformBallot` +
/// `OpGroupNonUniformBallotBitCount`) and Wave-Wide Float Reduction (`OpGroupNonUniformFAdd`)
/// compute shader on live Vulkan hardware over 64 lanes and compares every lane against
/// [`reference_m6_wave_ballot`].
pub fn execute_m6_wave_ballot(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M6WaveBallotRunResult, AlError> {
    let start = Instant::now();
    let vk_caps = vk_dev.capabilities().vulkan.ok_or_else(|| {
        AlError::new(
            ErrorKind::Unsupported,
            "rhi::vulkan_rt",
            "VulkanCapabilities missing on VulkanDevice",
        )
    })?;
    let reported_sg = if vk_caps.subgroup_size == 0 {
        32
    } else {
        vk_caps.subgroup_size
    };
    let wave_target = if reported_sg >= 64 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };
    let wave_target_label = match wave_target {
        WaveTarget::Wave64 => "wave64".to_owned(),
        WaveTarget::Wave32 => "wave32".to_owned(),
    };

    let compiled = compile_m6_wave_ballot_shader(wave_target, recorder)?;
    let lane_count = 64usize;
    let inputs: Vec<f32> = (0..lane_count)
        .map(|i| ((i % 7) as f32) * 0.4 + 0.25)
        .collect();
    let byte_len = (lane_count * size_of::<u32>()) as u64;
    let in_bytes: Vec<u8> = inputs.iter().flat_map(|f| f.to_le_bytes()).collect();

    let rt_fns = unsafe { RtDeviceFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let gpu_placed = allocator.alloc_placed(
        TelemetryMemoryClass::DeviceLocal,
        byte_len * 5,
        4096,
        recorder,
    )?;
    let rb_handle = allocator.alloc_readback_buffer(byte_len * 4, recorder)?;

    let (up_buf, up_mem) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (in_buf, in_mem) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let mut out_bufs = [0u64; 4];
    let mut out_mems = [0u64; 4];
    let mut rb_bufs = [0u64; 4];
    let mut rb_mems = [0u64; 4];
    for idx in 0..4 {
        let (ob, om) = vk_dev.create_buffer_with_memory(
            byte_len,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        out_bufs[idx] = ob;
        out_mems[idx] = om;
        let (rb, rm) = vk_dev.create_buffer_with_memory(
            byte_len,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        rb_bufs[idx] = rb;
        rb_mems[idx] = rm;
    }

    let mut shader_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
    let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
    let mut pipeline: VkPipeline = VK_NULL_HANDLE;

    let exec_res = (|| -> Result<[Vec<u8>; 4], AlError> {
        unsafe { upload_host_buffer(vk_dev, up_mem, &in_bytes)? };

        let mod_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: compiled.spirv.words.len() * 4,
            p_code: compiled.spirv.words.as_ptr(),
        };
        let res =
            unsafe { (dfns.create_shader_module)(dev, &mod_info, ptr::null(), &mut shader_mod) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateShaderModule(M6WaveBallot) failed: {res}"),
            ));
        }

        let dsl_bindings: Vec<VkDescriptorSetLayoutBinding> = (0..5u32)
            .map(|binding| VkDescriptorSetLayoutBinding {
                binding,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            })
            .collect();
        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: dsl_bindings.len() as u32,
            p_bindings: dsl_bindings.as_ptr(),
        };
        let res = unsafe {
            (rt_fns.create_descriptor_set_layout)(dev, &dsl_info, ptr::null(), &mut set_layout)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorSetLayout(M6WaveBallot) failed: {res}"),
            ));
        }

        let pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let res =
            unsafe { (dfns.create_pipeline_layout)(dev, &pl_info, ptr::null(), &mut pipe_layout) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreatePipelineLayout(M6WaveBallot) failed: {res}"),
            ));
        }

        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 5,
        };
        let dp_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        let res =
            unsafe { (rt_fns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut desc_pool) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateDescriptorPool(M6WaveBallot) failed: {res}"),
            ));
        }

        let alloc_ds = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &set_layout,
        };
        let mut desc_set: VkDescriptorSet = VK_NULL_HANDLE;
        let res = unsafe { (rt_fns.allocate_descriptor_sets)(dev, &alloc_ds, &mut desc_set) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkAllocateDescriptorSets(M6WaveBallot) failed: {res}"),
            ));
        }

        let buf_infos = [
            VkDescriptorBufferInfo {
                buffer: in_buf,
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: out_bufs[0],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: out_bufs[1],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: out_bufs[2],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: out_bufs[3],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
        ];
        let writes: Vec<VkWriteDescriptorSet> = buf_infos
            .iter()
            .enumerate()
            .map(|(binding, info)| VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: desc_set,
                dst_binding: binding as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: info,
                p_texel_buffer_view: ptr::null(),
            })
            .collect();
        unsafe {
            (rt_fns.update_descriptor_sets)(
                dev,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            )
        };

        let entry = b"main\0";
        let cp_info = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let res = unsafe {
            (rt_fns.create_compute_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &cp_info,
                ptr::null(),
                &mut pipeline,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateComputePipelines(M6WaveBallot) failed: {res}"),
            ));
        }

        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(cmd, up_buf, in_buf, 1, &[0, 0, byte_len]);
            let b_in = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: in_buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0,
                ptr::null(),
                1,
                &b_in,
                0,
                ptr::null(),
            );
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (rt_fns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe_layout,
                0,
                1,
                &desc_set,
                0,
                ptr::null(),
            );
            (rt_fns.cmd_dispatch)(cmd, 1, 1, 1);

            let out_barriers: Vec<VkBufferMemoryBarrier> = out_bufs
                .iter()
                .map(|&buf| VkBufferMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: buf,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                })
                .collect();
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                out_barriers.len() as u32,
                out_barriers.as_ptr(),
                0,
                ptr::null(),
            );
            for i in 0..4 {
                (dfns.cmd_copy_buffer)(cmd, out_bufs[i], rb_bufs[i], 1, &[0, 0, byte_len]);
            }
            let rb_barriers: Vec<VkBufferMemoryBarrier> = rb_bufs
                .iter()
                .map(|&buf| VkBufferMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: buf,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                })
                .collect();
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                0,
                ptr::null(),
                rb_barriers.len() as u32,
                rb_barriers.as_ptr(),
                0,
                ptr::null(),
            );
        }
        allocator.submit_readback(&gpu_placed, &rb_handle, byte_len * 4, recorder)?;
        let sub_res = vk_dev.submit_and_wait(cmd);
        unsafe {
            (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd);
        }
        sub_res?;

        Ok([
            unsafe { readback_host_buffer(vk_dev, rb_mems[0], byte_len as usize)? },
            unsafe { readback_host_buffer(vk_dev, rb_mems[1], byte_len as usize)? },
            unsafe { readback_host_buffer(vk_dev, rb_mems[2], byte_len as usize)? },
            unsafe { readback_host_buffer(vk_dev, rb_mems[3], byte_len as usize)? },
        ])
    })();

    unsafe {
        if pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, pipeline, ptr::null());
        }
        if desc_pool != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        if pipe_layout != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, pipe_layout, ptr::null());
        }
        if set_layout != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
        }
        if shader_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, shader_mod, ptr::null());
        }
        (dfns.destroy_buffer)(dev, up_buf, ptr::null());
        (dfns.free_memory)(dev, up_mem, ptr::null());
        (dfns.destroy_buffer)(dev, in_buf, ptr::null());
        (dfns.free_memory)(dev, in_mem, ptr::null());
        for i in 0..4 {
            (dfns.destroy_buffer)(dev, out_bufs[i], ptr::null());
            (dfns.free_memory)(dev, out_mems[i], ptr::null());
            (dfns.destroy_buffer)(dev, rb_bufs[i], ptr::null());
            (dfns.free_memory)(dev, rb_mems[i], ptr::null());
        }
    }
    let _ = allocator.free_dma_buffer(rb_handle.id, recorder);
    let _ = allocator.release_placed(gpu_placed.id, 1, recorder);

    let [lo_bytes, hi_bytes, cnt_bytes, sum_bytes] = exec_res?;
    let to_u32_vec = |b: &[u8]| -> Vec<u32> {
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let gpu_lo = to_u32_vec(&lo_bytes);
    let gpu_hi = to_u32_vec(&hi_bytes);
    let gpu_cnt = to_u32_vec(&cnt_bytes);
    let gpu_sum: Vec<f32> = sum_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let cpu_ref = reference_m6_wave_ballot(&inputs, M6_WAVE_BALLOT_THRESHOLD, reported_sg);
    let mut ballot_mismatches = 0usize;
    let mut bit_count_mismatches = 0usize;
    let mut max_abs_diff = 0.0f32;
    for i in 0..lane_count {
        if gpu_lo[i] != cpu_ref.ballot_lo[i] || gpu_hi[i] != cpu_ref.ballot_hi[i] {
            ballot_mismatches += 1;
        }
        if gpu_cnt[i] != cpu_ref.bit_count[i] {
            bit_count_mismatches += 1;
        }
        let d = (gpu_sum[i] - cpu_ref.wave_sum[i]).abs();
        if d > max_abs_diff || d.is_nan() {
            max_abs_diff = if d.is_nan() { f32::INFINITY } else { d };
        }
    }

    let mut gpu_all = Vec::with_capacity(lo_bytes.len() + hi_bytes.len() + cnt_bytes.len());
    gpu_all.extend_from_slice(&lo_bytes);
    gpu_all.extend_from_slice(&hi_bytes);
    gpu_all.extend_from_slice(&cnt_bytes);
    let mut ref_all = Vec::with_capacity(gpu_all.len());
    ref_all.extend(cpu_ref.ballot_lo.iter().flat_map(|v| v.to_le_bytes()));
    ref_all.extend(cpu_ref.ballot_hi.iter().flat_map(|v| v.to_le_bytes()));
    ref_all.extend(cpu_ref.bit_count.iter().flat_map(|v| v.to_le_bytes()));
    let gpu_sha256_hex = sha256_hex(&gpu_all);
    let ref_sha256_hex = sha256_hex(&ref_all);
    let exec_time_us = start.elapsed().as_micros().max(1) as u64;

    let sg1_idx = (reported_sg as usize).min(lane_count - 1);
    let sg0_ballot_lo_hex = format!("0x{:08x}", gpu_lo[0]);
    let sg0_ballot_hi_hex = format!("0x{:08x}", gpu_hi[0]);
    let sg1_ballot_lo_hex = format!("0x{:08x}", gpu_lo[sg1_idx]);

    if let Some(rec) = recorder {
        rec.record_visual_hash("vulkan_m6_wave_ballot", 0, &gpu_sha256_hex[..16]);
        let mut fields = BTreeMap::new();
        fields.insert(
            "reported_subgroup_size".to_owned(),
            TelemetryValue::U64(u64::from(reported_sg)),
        );
        fields.insert(
            "ballot_mismatches".to_owned(),
            TelemetryValue::U64(ballot_mismatches as u64),
        );
        fields.insert(
            "bit_count_mismatches".to_owned(),
            TelemetryValue::U64(bit_count_mismatches as u64),
        );
        fields.insert(
            "max_abs_diff".to_owned(),
            TelemetryValue::F64(f64::from(max_abs_diff)),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "vulkan.m6_wave_ballot",
            Some(exec_time_us),
            format!(
                "Live Vulkan M6 Subgroup Ballot + FAdd ({wave_target_label}, sg={reported_sg}): ballot_mismatches={ballot_mismatches} bit_count_mismatches={bit_count_mismatches} max_abs_diff={max_abs_diff:.6}"
            ),
            fields,
        );
    }

    Ok(M6WaveBallotRunResult {
        reported_subgroup_size: reported_sg,
        min_subgroup_size: vk_caps.min_subgroup_size,
        max_subgroup_size: vk_caps.max_subgroup_size,
        subgroup_size_control: vk_caps.subgroup_size_control,
        wave64_supported: vk_caps.supports_wave64(),
        wave_target_label,
        lane_count,
        rdna2_instructions: compiled.rdna2_instruction_count,
        spirv_words: compiled.spirv.words.len(),
        wave64_ops_lowered: compiled.ir_module.telemetry.wave64_ops_lowered,
        threshold: M6_WAVE_BALLOT_THRESHOLD,
        ballot_mismatches,
        bit_count_mismatches,
        max_abs_diff,
        sg0_ballot_lo_hex,
        sg0_ballot_hi_hex,
        sg0_bit_count: gpu_cnt[0],
        sg0_wave_sum: gpu_sum[0],
        sg1_ballot_lo_hex,
        sg1_bit_count: gpu_cnt[sg1_idx],
        sg1_wave_sum: gpu_sum[sg1_idx],
        gpu_sha256_hex,
        ref_sha256_hex,
        exec_time_us,
    })
}

/// Live hardware parity result for M7 RDNA2 graphics shader ISA coverage:
/// `v_bfe_u32`, `v_bfe_i32`, `v_bfi_b32`, `v_frexp_mant_f32`, `v_ldexp_f32`,
/// `image_sample_c_lz` (`OpImageSampleDrefExplicitLod`), `image_sample_c` (`OpImageSampleDrefImplicitLod`),
/// and `image_gather4` (`OpImageGather`).
#[derive(Debug, Clone)]
pub struct M7ShaderIsaParityResult {
    pub lane_count: usize,
    pub bitfield_mismatches: usize,
    pub frexp_ldexp_mismatches: usize,
    pub dref_mismatches: usize,
    pub gather4_mismatches: usize,
    pub total_mismatches: usize,
    pub dref_pass_count: usize,
    pub fragment_dref_module_ok: bool,
    pub max_abs_float_diff: f32,
    pub exec_time_us: u64,
}

/// Executes M7 extended RDNA2 graphics shader ISA parity tests across 64 lanes on live Vulkan hardware.
#[allow(clippy::too_many_lines)]
pub fn execute_m7_shader_isa_parity(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M7ShaderIsaParityResult, AlError> {
    let start = Instant::now();
    let lane_count = 64usize;
    let byte_len = (lane_count * 4) as u64;
    let rt_fns = unsafe { RtDeviceFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();
    let gdpa = vk_dev.instance_fns().get_device_proc_addr;
    let create_sampler: FnCreateSampler = unsafe { device_proc(gdpa, dev, b"vkCreateSampler\0")? };
    let destroy_sampler: FnDestroySampler =
        unsafe { device_proc(gdpa, dev, b"vkDestroySampler\0")? };

    let gpu_placed = allocator.alloc_placed(
        TelemetryMemoryClass::DeviceLocal,
        byte_len * 16,
        4096,
        recorder,
    )?;

    // ---- Pass A: v_bfe_u32 / v_bfe_i32 / v_bfi_b32 / v_frexp_mant_f32 / v_ldexp_f32 ----
    let bf_compiled = compile_m7_bitfield_frexp_ldexp_shader(WaveTarget::Wave32, recorder)?;
    let in_u32: Vec<u32> = (0..lane_count)
        .map(|i| {
            let base = 0x1020_3040u32.wrapping_add((i as u32) * 0x0103_7015);
            if i % 2 == 1 {
                base | 0x0008_0000
            } else {
                base & !0x0008_0000
            }
        })
        .collect();
    let in_f32: Vec<f32> = (0..lane_count)
        .map(|i| ((i as f32) - 31.5) * 1.375)
        .collect();
    let bf_ref = reference_m7_bitfield_frexp_ldexp(&in_u32, &in_f32);

    let (bf_u32_up, bf_u32_up_m) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (bf_f32_up, bf_f32_up_m) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (bf_u32_in, bf_u32_in_m) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (bf_f32_in, bf_f32_in_m) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let mut bf_outs = [0u64; 5];
    let mut bf_out_ms = [0u64; 5];
    let mut bf_rbs = [0u64; 5];
    let mut bf_rb_ms = [0u64; 5];
    for idx in 0..5 {
        let (ob, om) = vk_dev.create_buffer_with_memory(
            byte_len,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        bf_outs[idx] = ob;
        bf_out_ms[idx] = om;
        let (rb, rm) = vk_dev.create_buffer_with_memory(
            byte_len,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        bf_rbs[idx] = rb;
        bf_rb_ms[idx] = rm;
    }

    let mut bf_mod = VK_NULL_HANDLE;
    let mut bf_dsl = VK_NULL_HANDLE;
    let mut bf_pl = VK_NULL_HANDLE;
    let mut bf_dp = VK_NULL_HANDLE;
    let mut bf_pipe = VK_NULL_HANDLE;

    let bf_res = (|| -> Result<[Vec<u8>; 5], AlError> {
        let u32_bytes: Vec<u8> = in_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f32_bytes: Vec<u8> = in_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        unsafe {
            upload_host_buffer(vk_dev, bf_u32_up_m, &u32_bytes)?;
            upload_host_buffer(vk_dev, bf_f32_up_m, &f32_bytes)?;
        }
        let mod_ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: bf_compiled.spirv.words.len() * 4,
            p_code: bf_compiled.spirv.words.as_ptr(),
        };
        let r = unsafe { (dfns.create_shader_module)(dev, &mod_ci, ptr::null(), &mut bf_mod) };
        if r != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateShaderModule(M7Bitfield) failed: {r}"),
            ));
        }
        let dsl_b: Vec<VkDescriptorSetLayoutBinding> = (0..7u32)
            .map(|b| VkDescriptorSetLayoutBinding {
                binding: b,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            })
            .collect();
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 7,
            p_bindings: dsl_b.as_ptr(),
        };
        unsafe { (rt_fns.create_descriptor_set_layout)(dev, &dsl_ci, ptr::null(), &mut bf_dsl) };
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &bf_dsl,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        unsafe { (dfns.create_pipeline_layout)(dev, &pl_ci, ptr::null(), &mut bf_pl) };
        let ps = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 7,
        };
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 1,
            p_pool_sizes: &ps,
        };
        unsafe { (rt_fns.create_descriptor_pool)(dev, &dp_ci, ptr::null(), &mut bf_dp) };
        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: bf_dp,
            descriptor_set_count: 1,
            p_set_layouts: &bf_dsl,
        };
        let mut ds = VK_NULL_HANDLE;
        unsafe { (rt_fns.allocate_descriptor_sets)(dev, &ds_ai, &mut ds) };
        let b_infos = [
            VkDescriptorBufferInfo {
                buffer: bf_u32_in,
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: bf_f32_in,
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: bf_outs[0],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: bf_outs[1],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: bf_outs[2],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: bf_outs[3],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: bf_outs[4],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
        ];
        let writes: Vec<VkWriteDescriptorSet> = b_infos
            .iter()
            .enumerate()
            .map(|(b, info)| VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: ds,
                dst_binding: b as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: info,
                p_texel_buffer_view: ptr::null(),
            })
            .collect();
        unsafe { (rt_fns.update_descriptor_sets)(dev, 7, writes.as_ptr(), 0, ptr::null()) };
        let entry = b"main\0";
        let cp_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: bf_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: bf_pl,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let r = unsafe {
            (rt_fns.create_compute_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &cp_ci,
                ptr::null(),
                &mut bf_pipe,
            )
        };
        if r != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateComputePipelines(M7Bitfield) failed: {r}"),
            ));
        }

        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(cmd, bf_u32_up, bf_u32_in, 1, &[0, 0, byte_len]);
            (dfns.cmd_copy_buffer)(cmd, bf_f32_up, bf_f32_in, 1, &[0, 0, byte_len]);
            let in_b = [bf_u32_in, bf_f32_in].map(|buf| VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            });
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0,
                ptr::null(),
                2,
                in_b.as_ptr(),
                0,
                ptr::null(),
            );
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bf_pipe);
            (rt_fns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                bf_pl,
                0,
                1,
                &ds,
                0,
                ptr::null(),
            );
            (rt_fns.cmd_dispatch)(cmd, 1, 1, 1);
            let out_b = bf_outs.map(|buf| VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            });
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                5,
                out_b.as_ptr(),
                0,
                ptr::null(),
            );
            for i in 0..5 {
                (dfns.cmd_copy_buffer)(cmd, bf_outs[i], bf_rbs[i], 1, &[0, 0, byte_len]);
            }
            let rb_b = bf_rbs.map(|buf| VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            });
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                0,
                ptr::null(),
                5,
                rb_b.as_ptr(),
                0,
                ptr::null(),
            );
        }
        let sub = vk_dev.submit_and_wait(cmd);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub?;
        Ok([
            unsafe { readback_host_buffer(vk_dev, bf_rb_ms[0], byte_len as usize)? },
            unsafe { readback_host_buffer(vk_dev, bf_rb_ms[1], byte_len as usize)? },
            unsafe { readback_host_buffer(vk_dev, bf_rb_ms[2], byte_len as usize)? },
            unsafe { readback_host_buffer(vk_dev, bf_rb_ms[3], byte_len as usize)? },
            unsafe { readback_host_buffer(vk_dev, bf_rb_ms[4], byte_len as usize)? },
        ])
    })();

    unsafe {
        if bf_pipe != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, bf_pipe, ptr::null());
        }
        if bf_dp != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_pool)(dev, bf_dp, ptr::null());
        }
        if bf_pl != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, bf_pl, ptr::null());
        }
        if bf_dsl != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_set_layout)(dev, bf_dsl, ptr::null());
        }
        if bf_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, bf_mod, ptr::null());
        }
        for (b, m) in [
            (bf_u32_up, bf_u32_up_m),
            (bf_f32_up, bf_f32_up_m),
            (bf_u32_in, bf_u32_in_m),
            (bf_f32_in, bf_f32_in_m),
        ] {
            (dfns.destroy_buffer)(dev, b, ptr::null());
            (dfns.free_memory)(dev, m, ptr::null());
        }
        for i in 0..5 {
            (dfns.destroy_buffer)(dev, bf_outs[i], ptr::null());
            (dfns.free_memory)(dev, bf_out_ms[i], ptr::null());
            (dfns.destroy_buffer)(dev, bf_rbs[i], ptr::null());
            (dfns.free_memory)(dev, bf_rb_ms[i], ptr::null());
        }
    }
    let bf_bytes = bf_res?;

    // ---- Pass B: image_sample_c_lz (OpImageSampleDrefExplicitLod) + image_gather4 (OpImageGather) ----
    let dg_compiled = compile_m7_depth_gather_compute_shader(WaveTarget::Wave32, recorder)?;
    let dg_frag_compiled = compile_m7_depth_gather_fragment_shader(WaveTarget::Wave32, recorder)?;
    let mut frag_mod = VK_NULL_HANDLE;
    let frag_mod_ci = VkShaderModuleCreateInfo {
        s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        code_size: dg_frag_compiled.spirv.words.len() * 4,
        p_code: dg_frag_compiled.spirv.words.as_ptr(),
    };
    let fragment_dref_module_ok = unsafe {
        let r = (dfns.create_shader_module)(dev, &frag_mod_ci, ptr::null(), &mut frag_mod);
        if frag_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, frag_mod, ptr::null());
        }
        r == VK_SUCCESS
    };

    let tex_w = 16u32;
    let tex_h = 16u32;
    let mut depth_tex = Vec::with_capacity((tex_w * tex_h) as usize);
    let mut color_rgba8 = Vec::with_capacity((tex_w * tex_h * 4) as usize);
    for y in 0..tex_h {
        for x in 0..tex_w {
            depth_tex.push(0.15 + 0.70 * ((x + y) as f32 / 30.0));
            let r = ((x * 16 + 7) & 0xFF) as u8;
            let g = (((x * 13 + y * 19 + 11) * 3) & 0xFF) as u8;
            let b = ((y * 16 + 13) & 0xFF) as u8;
            color_rgba8.extend_from_slice(&[r, g, b, 255]);
        }
    }

    let mut in_dref = Vec::with_capacity(lane_count);
    let mut in_u = Vec::with_capacity(lane_count);
    let mut in_v = Vec::with_capacity(lane_count);
    for i in 0..lane_count {
        let tx = (i % 8) * 2 + 1;
        let ty = (i / 8) * 2 + 1;
        let u = (tx as f32) / (tex_w as f32);
        let v = (ty as f32) / (tex_h as f32);
        let td = depth_tex[ty * (tex_w as usize) + tx];
        let dref = if i % 2 == 0 { td - 0.12 } else { td + 0.12 };
        in_dref.push(dref);
        in_u.push(u);
        in_v.push(v);
    }
    let dg_ref = reference_m7_depth_gather(
        &in_dref,
        &in_u,
        &in_v,
        &depth_tex,
        &color_rgba8,
        tex_w,
        tex_h,
        1,
    );

    let depth_bytes: Vec<u8> = depth_tex.iter().flat_map(|f| f.to_le_bytes()).collect();
    let (depth_up, depth_up_m) = vk_dev.create_buffer_with_memory(
        depth_bytes.len() as u64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (col_up, col_up_m) = vk_dev.create_buffer_with_memory(
        color_rgba8.len() as u64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let mut dg_in_ups = [0u64; 3];
    let mut dg_in_up_ms = [0u64; 3];
    let mut dg_ins = [0u64; 3];
    let mut dg_in_ms = [0u64; 3];
    for idx in 0..3 {
        let (u, um) = vk_dev.create_buffer_with_memory(
            byte_len,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        dg_in_ups[idx] = u;
        dg_in_up_ms[idx] = um;
        let (b, m) = vk_dev.create_buffer_with_memory(
            byte_len,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        dg_ins[idx] = b;
        dg_in_ms[idx] = m;
    }

    let mut dg_outs = [0u64; 5];
    let mut dg_out_ms = [0u64; 5];
    let mut dg_rbs = [0u64; 5];
    let mut dg_rb_ms = [0u64; 5];
    for idx in 0..5 {
        let (ob, om) = vk_dev.create_buffer_with_memory(
            byte_len,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        dg_outs[idx] = ob;
        dg_out_ms[idx] = om;
        let (rb, rm) = vk_dev.create_buffer_with_memory(
            byte_len,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        dg_rbs[idx] = rb;
        dg_rb_ms[idx] = rm;
    }

    let create_2d_img =
        |fmt: u32, aspect: VkFlags| -> Result<(u64, VkDeviceMemory, VkImageView), AlError> {
            let img_ci = VkImageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                image_type: VK_IMAGE_TYPE_2D,
                format: fmt,
                extent: [tex_w, tex_h, 1],
                mip_levels: 1,
                array_layers: 1,
                samples: VK_SAMPLE_COUNT_1_BIT,
                tiling: VK_IMAGE_TILING_OPTIMAL,
                usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
                queue_family_index_count: 0,
                p_queue_family_indices: ptr::null(),
                initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            };
            let mut img = VK_NULL_HANDLE;
            let r = unsafe { (dfns.create_image)(dev, &img_ci, ptr::null(), &mut img) };
            if r != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::vulkan_rt",
                    format!("vkCreateImage(M7ISA) failed: {r}"),
                ));
            }
            let mut req: VkMemoryRequirements = unsafe { zeroed() };
            unsafe { (dfns.get_image_memory_requirements)(dev, img, &mut req) };
            let mem_ty = vk_dev
                .find_memory_type(req.memory_type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)
                .ok_or_else(|| {
                    AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::vulkan_rt",
                        "no DEVICE_LOCAL memory for M7ISA texture",
                    )
                })?;
            let ai = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: ptr::null(),
                allocation_size: req.size,
                memory_type_index: mem_ty,
            };
            let mut mem = VK_NULL_HANDLE;
            unsafe { (dfns.allocate_memory)(dev, &ai, ptr::null(), &mut mem) };
            unsafe { (dfns.bind_image_memory)(dev, img, mem, 0) };
            let iv_ci = VkImageViewCreateInfo {
                s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                image: img,
                view_type: VK_IMAGE_VIEW_TYPE_2D,
                format: fmt,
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
            unsafe { (dfns.create_image_view)(dev, &iv_ci, ptr::null(), &mut view) };
            Ok((img, mem, view))
        };

    let (d_img, d_mem, d_view) = create_2d_img(VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT)?;
    let (c_img, c_mem, c_view) =
        create_2d_img(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT)?;

    let mut cmp_samp = VK_NULL_HANDLE;
    let mut gath_samp = VK_NULL_HANDLE;
    let mut dg_mod = VK_NULL_HANDLE;
    let mut dg_dsl = VK_NULL_HANDLE;
    let mut dg_pl = VK_NULL_HANDLE;
    let mut dg_dp = VK_NULL_HANDLE;
    let mut dg_pipe = VK_NULL_HANDLE;

    let dg_res = (|| -> Result<[Vec<u8>; 5], AlError> {
        let dref_bytes: Vec<u8> = in_dref.iter().flat_map(|f| f.to_le_bytes()).collect();
        let u_bytes: Vec<u8> = in_u.iter().flat_map(|f| f.to_le_bytes()).collect();
        let v_bytes: Vec<u8> = in_v.iter().flat_map(|f| f.to_le_bytes()).collect();
        unsafe {
            upload_host_buffer(vk_dev, depth_up_m, &depth_bytes)?;
            upload_host_buffer(vk_dev, col_up_m, &color_rgba8)?;
            upload_host_buffer(vk_dev, dg_in_up_ms[0], &dref_bytes)?;
            upload_host_buffer(vk_dev, dg_in_up_ms[1], &u_bytes)?;
            upload_host_buffer(vk_dev, dg_in_up_ms[2], &v_bytes)?;
        }

        let cmp_samp_ci = VkSamplerCreateInfo {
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
            anisotropy_enable: 0,
            max_anisotropy: 1.0,
            compare_enable: 1,
            compare_op: 3, // VK_COMPARE_OP_LESS_OR_EQUAL
            min_lod: 0.0,
            max_lod: 0.0,
            border_color: 0,
            unnormalized_coordinates: 0,
        };
        unsafe { (create_sampler)(dev, &cmp_samp_ci, ptr::null(), &mut cmp_samp) };
        let gath_samp_ci = VkSamplerCreateInfo {
            compare_enable: 0,
            compare_op: 0,
            ..cmp_samp_ci
        };
        unsafe { (create_sampler)(dev, &gath_samp_ci, ptr::null(), &mut gath_samp) };

        let mod_ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: dg_compiled.spirv.words.len() * 4,
            p_code: dg_compiled.spirv.words.as_ptr(),
        };
        let r = unsafe { (dfns.create_shader_module)(dev, &mod_ci, ptr::null(), &mut dg_mod) };
        if r != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateShaderModule(M7DepthGather) failed: {r}"),
            ));
        }

        let dsl_types = [
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_DESCRIPTOR_TYPE_SAMPLER,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_DESCRIPTOR_TYPE_SAMPLER,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        ];
        let dsl_b: Vec<VkDescriptorSetLayoutBinding> = dsl_types
            .iter()
            .enumerate()
            .map(|(b, &ty)| VkDescriptorSetLayoutBinding {
                binding: b as u32,
                descriptor_type: ty,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            })
            .collect();
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: dsl_b.len() as u32,
            p_bindings: dsl_b.as_ptr(),
        };
        unsafe { (rt_fns.create_descriptor_set_layout)(dev, &dsl_ci, ptr::null(), &mut dg_dsl) };
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &dg_dsl,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        unsafe { (dfns.create_pipeline_layout)(dev, &pl_ci, ptr::null(), &mut dg_pl) };
        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 8,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 2,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 2,
            },
        ];
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 3,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        unsafe { (rt_fns.create_descriptor_pool)(dev, &dp_ci, ptr::null(), &mut dg_dp) };
        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: dg_dp,
            descriptor_set_count: 1,
            p_set_layouts: &dg_dsl,
        };
        let mut ds = VK_NULL_HANDLE;
        unsafe { (rt_fns.allocate_descriptor_sets)(dev, &ds_ai, &mut ds) };

        let b_infos = [
            VkDescriptorBufferInfo {
                buffer: dg_ins[0],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: dg_ins[1],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: dg_ins[2],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: dg_outs[0],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: dg_outs[1],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: dg_outs[2],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: dg_outs[3],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: dg_outs[4],
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
        ];
        let img_d_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view: d_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let samp_d_info = VkDescriptorImageInfo {
            sampler: cmp_samp,
            image_view: 0,
            image_layout: 0,
        };
        let img_c_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view: c_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let samp_c_info = VkDescriptorImageInfo {
            sampler: gath_samp,
            image_view: 0,
            image_layout: 0,
        };

        let mut writes = Vec::with_capacity(12);
        for (i, b_info) in b_infos.iter().take(3).enumerate() {
            writes.push(VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: ds,
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: b_info,
                p_texel_buffer_view: ptr::null(),
            });
        }
        writes.push(VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: ds,
            dst_binding: 3,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            p_image_info: &img_d_info,
            p_buffer_info: ptr::null(),
            p_texel_buffer_view: ptr::null(),
        });
        writes.push(VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: ds,
            dst_binding: 4,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
            p_image_info: &samp_d_info,
            p_buffer_info: ptr::null(),
            p_texel_buffer_view: ptr::null(),
        });
        writes.push(VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: ds,
            dst_binding: 5,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            p_image_info: &img_c_info,
            p_buffer_info: ptr::null(),
            p_texel_buffer_view: ptr::null(),
        });
        writes.push(VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: ds,
            dst_binding: 6,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
            p_image_info: &samp_c_info,
            p_buffer_info: ptr::null(),
            p_texel_buffer_view: ptr::null(),
        });
        for i in 0..5 {
            writes.push(VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: ds,
                dst_binding: (7 + i) as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &b_infos[3 + i],
                p_texel_buffer_view: ptr::null(),
            });
        }
        unsafe {
            (rt_fns.update_descriptor_sets)(
                dev,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            )
        };

        let entry = b"main\0";
        let cp_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: dg_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: dg_pl,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let r = unsafe {
            (rt_fns.create_compute_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &cp_ci,
                ptr::null(),
                &mut dg_pipe,
            )
        };
        if r != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_rt",
                format!("vkCreateComputePipelines(M7DepthGather) failed: {r}"),
            ));
        }

        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            for i in 0..3 {
                (dfns.cmd_copy_buffer)(cmd, dg_in_ups[i], dg_ins[i], 1, &[0, 0, byte_len]);
            }
            let img_undef_to_dst = [
                VkImageMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: 0,
                    dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                    new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    image: d_img,
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_DEPTH_BIT,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                },
                VkImageMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: 0,
                    dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                    new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    image: c_img,
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                },
            ];
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                2,
                img_undef_to_dst.as_ptr(),
            );
            let d_copy = VkBufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_DEPTH_BIT,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: [0, 0, 0],
                image_extent: [tex_w, tex_h, 1],
            };
            let c_copy = VkBufferImageCopy {
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                ..d_copy
            };
            (dfns.cmd_copy_buffer_to_image)(
                cmd,
                depth_up,
                d_img,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &d_copy,
            );
            (dfns.cmd_copy_buffer_to_image)(
                cmd,
                col_up,
                c_img,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &c_copy,
            );
            let in_buf_b = dg_ins.map(|buf| VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            });
            let img_dst_to_ro = [
                VkImageMemoryBarrier {
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                    old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    ..img_undef_to_dst[0]
                },
                VkImageMemoryBarrier {
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                    old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    ..img_undef_to_dst[1]
                },
            ];
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                0,
                ptr::null(),
                3,
                in_buf_b.as_ptr(),
                2,
                img_dst_to_ro.as_ptr(),
            );
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dg_pipe);
            (rt_fns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                dg_pl,
                0,
                1,
                &ds,
                0,
                ptr::null(),
            );
            (rt_fns.cmd_dispatch)(cmd, 1, 1, 1);

            let out_b = dg_outs.map(|buf| VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            });
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                5,
                out_b.as_ptr(),
                0,
                ptr::null(),
            );
            for i in 0..5 {
                (dfns.cmd_copy_buffer)(cmd, dg_outs[i], dg_rbs[i], 1, &[0, 0, byte_len]);
            }
            let rb_b = dg_rbs.map(|buf| VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            });
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                0,
                ptr::null(),
                5,
                rb_b.as_ptr(),
                0,
                ptr::null(),
            );
        }
        let sub = vk_dev.submit_and_wait(cmd);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub?;
        Ok([
            unsafe { readback_host_buffer(vk_dev, dg_rb_ms[0], byte_len as usize)? },
            unsafe { readback_host_buffer(vk_dev, dg_rb_ms[1], byte_len as usize)? },
            unsafe { readback_host_buffer(vk_dev, dg_rb_ms[2], byte_len as usize)? },
            unsafe { readback_host_buffer(vk_dev, dg_rb_ms[3], byte_len as usize)? },
            unsafe { readback_host_buffer(vk_dev, dg_rb_ms[4], byte_len as usize)? },
        ])
    })();

    unsafe {
        if dg_pipe != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, dg_pipe, ptr::null());
        }
        if dg_dp != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_pool)(dev, dg_dp, ptr::null());
        }
        if dg_pl != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, dg_pl, ptr::null());
        }
        if dg_dsl != VK_NULL_HANDLE {
            (rt_fns.destroy_descriptor_set_layout)(dev, dg_dsl, ptr::null());
        }
        if dg_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, dg_mod, ptr::null());
        }
        if cmp_samp != VK_NULL_HANDLE {
            (destroy_sampler)(dev, cmp_samp, ptr::null());
        }
        if gath_samp != VK_NULL_HANDLE {
            (destroy_sampler)(dev, gath_samp, ptr::null());
        }
        (dfns.destroy_image_view)(dev, d_view, ptr::null());
        (dfns.destroy_image)(dev, d_img, ptr::null());
        (dfns.free_memory)(dev, d_mem, ptr::null());
        (dfns.destroy_image_view)(dev, c_view, ptr::null());
        (dfns.destroy_image)(dev, c_img, ptr::null());
        (dfns.free_memory)(dev, c_mem, ptr::null());
        for (b, m) in [(depth_up, depth_up_m), (col_up, col_up_m)] {
            (dfns.destroy_buffer)(dev, b, ptr::null());
            (dfns.free_memory)(dev, m, ptr::null());
        }
        for i in 0..3 {
            (dfns.destroy_buffer)(dev, dg_in_ups[i], ptr::null());
            (dfns.free_memory)(dev, dg_in_up_ms[i], ptr::null());
            (dfns.destroy_buffer)(dev, dg_ins[i], ptr::null());
            (dfns.free_memory)(dev, dg_in_ms[i], ptr::null());
        }
        for i in 0..5 {
            (dfns.destroy_buffer)(dev, dg_outs[i], ptr::null());
            (dfns.free_memory)(dev, dg_out_ms[i], ptr::null());
            (dfns.destroy_buffer)(dev, dg_rbs[i], ptr::null());
            (dfns.free_memory)(dev, dg_rb_ms[i], ptr::null());
        }
    }
    let _ = allocator.release_placed(gpu_placed.id, 1, recorder);
    let dg_bytes = dg_res?;

    let to_u32 = |b: &[u8]| -> Vec<u32> {
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let to_f32 = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let gpu_bfe_u = to_u32(&bf_bytes[0]);
    let gpu_bfe_i = to_u32(&bf_bytes[1]);
    let gpu_bfi = to_u32(&bf_bytes[2]);
    let gpu_frexp = to_f32(&bf_bytes[3]);
    let gpu_ldexp = to_f32(&bf_bytes[4]);

    let gpu_dref = to_f32(&dg_bytes[0]);
    let gpu_gx = to_f32(&dg_bytes[1]);
    let gpu_gy = to_f32(&dg_bytes[2]);
    let gpu_gz = to_f32(&dg_bytes[3]);
    let gpu_gw = to_f32(&dg_bytes[4]);

    let mut bitfield_mismatches = 0usize;
    let mut frexp_ldexp_mismatches = 0usize;
    let mut dref_mismatches = 0usize;
    let mut gather4_mismatches = 0usize;
    let mut max_abs_float_diff = 0.0f32;
    let mut dref_pass_count = 0usize;

    for i in 0..lane_count {
        if gpu_bfe_u[i] != bf_ref.bfe_u32[i]
            || gpu_bfe_i[i] != bf_ref.bfe_i32[i]
            || gpu_bfi[i] != bf_ref.bfi_b32[i]
        {
            bitfield_mismatches += 1;
        }
        let d_fr = (gpu_frexp[i] - bf_ref.frexp_mant[i]).abs();
        let d_ld = (gpu_ldexp[i] - bf_ref.ldexp_out[i]).abs();
        max_abs_float_diff = max_abs_float_diff.max(d_fr).max(d_ld);
        if d_fr > 1e-6 || d_ld > 1e-5 || d_fr.is_nan() || d_ld.is_nan() {
            frexp_ldexp_mismatches += 1;
        }

        if (gpu_dref[i] - dg_ref.dref_compare[i]).abs() > 1e-5 {
            dref_mismatches += 1;
        }
        if gpu_dref[i] > 0.5 {
            dref_pass_count += 1;
        }
        for (g, r) in [
            (gpu_gx[i], dg_ref.gather_x[i]),
            (gpu_gy[i], dg_ref.gather_y[i]),
            (gpu_gz[i], dg_ref.gather_z[i]),
            (gpu_gw[i], dg_ref.gather_w[i]),
        ] {
            let d = (g - r).abs();
            max_abs_float_diff = max_abs_float_diff.max(d);
            if d > 1e-4 || d.is_nan() {
                gather4_mismatches += 1;
            }
        }
    }

    let total_mismatches =
        bitfield_mismatches + frexp_ldexp_mismatches + dref_mismatches + gather4_mismatches;
    let exec_time_us = start.elapsed().as_micros().max(1) as u64;

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert(
            "lane_count".to_owned(),
            TelemetryValue::U64(lane_count as u64),
        );
        fields.insert(
            "total_mismatches".to_owned(),
            TelemetryValue::U64(total_mismatches as u64),
        );
        fields.insert(
            "dref_pass_count".to_owned(),
            TelemetryValue::U64(dref_pass_count as u64),
        );
        fields.insert(
            "fragment_dref_module_ok".to_owned(),
            TelemetryValue::Bool(fragment_dref_module_ok),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "vulkan.m7_shader_isa_parity",
            Some(exec_time_us),
            format!(
                "Live Vulkan M7 RDNA2 Graphics ISA Parity (64 lanes): total_mismatches={total_mismatches} dref_pass={dref_pass_count}/64 max_diff={max_abs_float_diff:.6}"
            ),
            fields,
        );
    }

    Ok(M7ShaderIsaParityResult {
        lane_count,
        bitfield_mismatches,
        frexp_ldexp_mismatches,
        dref_mismatches,
        gather4_mismatches,
        total_mismatches,
        dref_pass_count,
        fragment_dref_module_ok,
        max_abs_float_diff,
        exec_time_us,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_m7_extended_rdna2_graphics_isa_parity_passes_on_vulkan_hardware() {
        let _guard = crate::gpu_test_lock();
        let vk_dev = match VulkanDevice::new_best_hardware(None) {
            Ok(d) => d,
            Err(_) => return,
        };
        if !vk_dev.capabilities().supports_baseline_bindless() {
            return;
        }
        let mut alloc = GpuResourceAllocator::new(Default::default());
        let res = execute_m7_shader_isa_parity(&vk_dev, &mut alloc, None)
            .expect("M7 RDNA2 shader ISA parity");
        assert_eq!(res.lane_count, 64);
        assert_eq!(res.bitfield_mismatches, 0);
        assert_eq!(res.frexp_ldexp_mismatches, 0);
        assert_eq!(res.dref_mismatches, 0);
        assert_eq!(res.gather4_mismatches, 0);
        assert_eq!(res.total_mismatches, 0);
        assert!(res.fragment_dref_module_ok);
        assert_eq!(res.dref_pass_count, 32);
    }
}
