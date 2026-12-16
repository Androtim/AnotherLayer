//! Stage 8 (`M7`) Hardware Ray-Traced Shadows + 1-Bounce Reflections Hybrid PBR Pipeline
//! (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`, `--m7-rt-hybrid`).
//!
//! Vulkan-only (runs identically on Windows and Linux without D3D12 dependencies):
//! - **GPU BLAS + Multi-Instance TLAS:** Builds `4` distinct hardware BLAS triangle meshes
//!   (mirror floor, box/pillar/monolith, icosahedron polyhedron, architectural overhead arch)
//!   instantiated into a `10`-instance TLAS including an off-screen overhead light-colored arch
//!   strictly behind/above the camera (`z = +7.2`, `0` primary pixels) that SSR could never see.
//! - **Pass 1 (Graphics Raster G-Buffer `1280x720`):** Renders on-screen instances (`0..=8`) into
//!   `g_normal_id` (`RGBA32F`), `g_world_pos` (`RGBA32F`), and `D32_SFLOAT` depth.
//! - **Pass 2 (Compute `16x16` `VK_KHR_ray_query` Hybrid RT):** Traces hardware
//!   `OpRayQueryInitializeKHR` sun shadow rays AND 1-bounce hardware RT reflection rays off the
//!   mirror-finish floor & chrome mirror monolith (plus reflection shadow rays), visibly reflecting
//!   both scene pillars/polyhedra and the off-screen overhead arch, and compares against an exact
//!   CPU analytical raytracer oracle (`SSIM >= 0.999`, `0` NaN/Inf).

use crate::allocator::GpuResourceAllocator;
use crate::deferred_mrt::{
    create_shader_mod, create_view_2d, readback_host_vec, upload_host_slice,
};
use crate::hdr_post::SpirvBuilder;
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::render_graph::{
    GraphAccessState, GraphVkFns, PassKind, PassResourceAccess, RenderGraph,
    VkComputePipelineCreateInfo, VkDependencyInfo, VkDescriptorBufferInfo, VkDescriptorImageInfo,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayout, VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo,
    VkImageMemoryBarrier2, VkSampler, VkSamplerCreateInfo, VkWriteDescriptorSet,
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use crate::vulkan::{
    device_proc, VkBuffer, VkBufferCreateInfo, VkBufferMemoryBarrier, VkClearColorValue,
    VkClearValue, VkCommandBuffer, VkDevice, VkDeviceMemory, VkDeviceSize, VkFlags,
    VkGraphicsPipelineCreateInfo, VkImage, VkImageCreateInfo, VkImageSubresourceRange, VkImageView,
    VkMemoryAllocateInfo, VkMemoryRequirements, VkPipelineColorBlendAttachmentState,
    VkPipelineColorBlendStateCreateInfo, VkPipelineDepthStencilStateCreateInfo,
    VkPipelineDynamicStateCreateInfo, VkPipelineInputAssemblyStateCreateInfo,
    VkPipelineLayoutCreateInfo, VkPipelineMultisampleStateCreateInfo,
    VkPipelineRasterizationStateCreateInfo, VkPipelineRenderingCreateInfo,
    VkPipelineShaderStageCreateInfo, VkPipelineVertexInputStateCreateInfo,
    VkPipelineViewportStateCreateInfo, VkRect2D, VkRenderingAttachmentInfo, VkRenderingInfo,
    VkResult, VkStencilOpState, VkVertexInputAttributeDescription, VkVertexInputBindingDescription,
    VkViewport, VulkanDevice, VK_ACCESS_HOST_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL,
    VK_COMPARE_OP_LESS, VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT,
    VK_FALSE, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT, VK_INDEX_TYPE_UINT16,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE,
    VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_POLYGON_MODE_FILL,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_QUEUE_FAMILY_IGNORED, VK_SAMPLE_COUNT_1_BIT,
    VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL, VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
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
    VK_SUCCESS, VK_TRUE, VK_VERTEX_INPUT_RATE_VERTEX, VK_WHOLE_SIZE,
};
use crate::vulkan_3d::{M4_3D_HEIGHT, M4_3D_WIDTH};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::{size_of, zeroed};
use std::ptr;
use std::time::Instant;

pub(crate) type VkAccelerationStructureKHR = u64;

const VK_SAMPLER_MIPMAP_MODE_NEAREST: u32 = 0;
const VK_FILTER_NEAREST: u32 = 0;

const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1_000_060_000;
const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1_000_244_001;
pub(crate) const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR: u32 =
    1_000_150_000;
pub(crate) const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR: u32 =
    1_000_150_002;
pub(crate) const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR: u32 =
    1_000_150_004;
pub(crate) const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR: u32 =
    1_000_150_005;
pub(crate) const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR: u32 = 1_000_150_006;
pub(crate) const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR: u32 =
    1_000_150_007;
pub(crate) const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR: u32 = 1_000_150_017;
pub(crate) const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR: u32 = 1_000_150_020;

pub(crate) const VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: u32 = 1_000_150_000;
pub(crate) const VK_FORMAT_R32G32B32_SFLOAT: u32 = 106;
pub(crate) const VK_INDEX_TYPE_NONE_KHR: u32 = 1_000_165_000;
const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkFlags = 0x0002_0000;
pub(crate) const VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR: VkFlags =
    0x0008_0000;
pub(crate) const VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR: VkFlags = 0x0010_0000;
const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkFlags = 0x0000_0002;
pub(crate) const VK_GEOMETRY_TYPE_TRIANGLES_KHR: u32 = 0;
pub(crate) const VK_GEOMETRY_TYPE_INSTANCES_KHR: u32 = 2;
pub(crate) const VK_GEOMETRY_OPAQUE_BIT_KHR: VkFlags = 0x0000_0001;
pub(crate) const VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR: u32 = 0;
pub(crate) const VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR: u32 = 1;
pub(crate) const VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR: VkFlags = 0x0000_0004;
pub(crate) const VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR: u32 = 1;
pub(crate) const VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR: u32 = 0;
pub(crate) const VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR: VkFlags = 0x0200_0000;
pub(crate) const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
pub(crate) const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
pub(crate) const VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR: VkFlags = 0x0020_0000;
pub(crate) const VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR: VkFlags = 0x0040_0000;

const GLSL_ROUND: u32 = 1;
const GLSL_FLOOR: u32 = 8;
const GLSL_POW: u32 = 26;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;

/// Render width (`1280`).
pub const M7_RT_WIDTH: u32 = M4_3D_WIDTH;
/// Render height (`720`).
pub const M7_RT_HEIGHT: u32 = M4_3D_HEIGHT;
/// Number of distinct GPU BLAS meshes (`4`).
pub const M7_RT_BLAS_COUNT: usize = 4;
/// Number of TLAS instances (`10`, including off-screen overhead arch `#9`).
pub const M7_RT_INSTANCE_COUNT: usize = 10;
/// Instance index of the off-screen overhead light-colored arch behind/above the camera.
pub const M7_RT_OFFSCREEN_ARCH_ID: usize = 9;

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
pub(crate) struct VkBufferDeviceAddressInfo {
    s_type: u32,
    p_next: *const c_void,
    buffer: VkBuffer,
}

#[repr(C)]
pub(crate) struct VkWriteDescriptorSetAccelerationStructureKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) acceleration_structure_count: u32,
    pub(crate) p_acceleration_structures: *const VkAccelerationStructureKHR,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkAccelerationStructureGeometryTrianglesDataKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) vertex_format: u32,
    pub(crate) vertex_data: u64,
    pub(crate) vertex_stride: VkDeviceSize,
    pub(crate) max_vertex: u32,
    pub(crate) index_type: u32,
    pub(crate) index_data: u64,
    pub(crate) transform_data: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkAccelerationStructureGeometryInstancesDataKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) array_of_pointers: u32,
    pub(crate) data: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union VkAccelerationStructureGeometryDataKHR {
    pub(crate) triangles: VkAccelerationStructureGeometryTrianglesDataKHR,
    pub(crate) instances: VkAccelerationStructureGeometryInstancesDataKHR,
    pub(crate) _pad: [u64; 8],
}

#[repr(C)]
pub(crate) struct VkAccelerationStructureGeometryKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) geometry_type: u32,
    pub(crate) geometry: VkAccelerationStructureGeometryDataKHR,
    pub(crate) flags: VkFlags,
}

#[repr(C)]
pub(crate) struct VkAccelerationStructureBuildGeometryInfoKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) ty: u32,
    pub(crate) flags: VkFlags,
    pub(crate) mode: u32,
    pub(crate) src_acceleration_structure: VkAccelerationStructureKHR,
    pub(crate) dst_acceleration_structure: VkAccelerationStructureKHR,
    pub(crate) geometry_count: u32,
    pub(crate) p_geometries: *const VkAccelerationStructureGeometryKHR,
    pub(crate) pp_geometries: *const *const VkAccelerationStructureGeometryKHR,
    pub(crate) scratch_data: u64,
}

#[repr(C)]
pub(crate) struct VkAccelerationStructureBuildRangeInfoKHR {
    pub(crate) primitive_count: u32,
    pub(crate) primitive_offset: u32,
    pub(crate) first_vertex: u32,
    pub(crate) transform_offset: u32,
}

#[repr(C)]
pub(crate) struct VkAccelerationStructureBuildSizesInfoKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) acceleration_structure_size: VkDeviceSize,
    pub(crate) update_scratch_size: VkDeviceSize,
    pub(crate) build_scratch_size: VkDeviceSize,
}

#[repr(C)]
pub(crate) struct VkAccelerationStructureCreateInfoKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) create_flags: VkFlags,
    pub(crate) buffer: VkBuffer,
    pub(crate) offset: VkDeviceSize,
    pub(crate) size: VkDeviceSize,
    pub(crate) ty: u32,
    pub(crate) device_address: u64,
}

#[repr(C)]
pub(crate) struct VkAccelerationStructureDeviceAddressInfoKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) acceleration_structure: VkAccelerationStructureKHR,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkAccelerationStructureInstanceKHR {
    pub(crate) transform: [[f32; 4]; 3],
    pub(crate) instance_custom_index_and_mask: u32,
    pub(crate) sbt_offset_and_flags: u32,
    pub(crate) acceleration_structure_reference: u64,
}

const _: () = assert!(size_of::<VkAccelerationStructureInstanceKHR>() == 64);

type FnGetBufferDeviceAddress =
    unsafe extern "system" fn(VkDevice, *const VkBufferDeviceAddressInfo) -> u64;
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

pub(crate) struct RtHybridFns {
    pub(crate) get_buffer_device_address: FnGetBufferDeviceAddress,
    pub(crate) get_as_build_sizes: FnGetAccelerationStructureBuildSizesKHR,
    pub(crate) create_as: FnCreateAccelerationStructureKHR,
    pub(crate) destroy_as: FnDestroyAccelerationStructureKHR,
    pub(crate) get_as_device_address: FnGetAccelerationStructureDeviceAddressKHR,
    pub(crate) cmd_build_as: FnCmdBuildAccelerationStructuresKHR,
}

impl RtHybridFns {
    pub(crate) unsafe fn load(vk_dev: &VulkanDevice) -> Result<Self, AlError> {
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;
        let dev = vk_dev.vk_device();
        let bda = device_proc(gdpa, dev, b"vkGetBufferDeviceAddress\0")
            .or_else(|_| device_proc(gdpa, dev, b"vkGetBufferDeviceAddressKHR\0"))?;
        Ok(Self {
            get_buffer_device_address: bda,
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
        })
    }
}

/// 32-byte raster G-buffer vertex (`pos_inst_id`, `normal_pad`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexRtHybrid3d {
    pub pos_inst_id: [f32; 4],
    pub normal_pad: [f32; 4],
}

const _: () = assert!(size_of::<VertexRtHybrid3d>() == 32);

/// 16-float (`4` `vec4`s) per-instance material & normal-transform record shared by GPU and CPU oracle.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtHybridInstanceGpu {
    pub nmat_r0_tri_base: [f32; 4],
    pub nmat_r1_emissive: [f32; 4],
    pub nmat_r2_metal: [f32; 4],
    pub albedo_rough: [f32; 4],
}

const _: () = assert!(size_of::<RtHybridInstanceGpu>() == 64);

/// 12-vec4 (`192`-byte) std140 uniform buffer shared across Pass 1 and Pass 2.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RtHybridUniforms {
    pub vp: [[f32; 4]; 4],     // 0..4
    pub inv_vp: [[f32; 4]; 4], // 4..8
    pub cam_pos_w: [f32; 4],   // 8: [cx, cy, cz, width]
    pub sun_dir_h: [f32; 4],   // 9: [sx, sy, sz, height]
    pub sun_col_pad: [f32; 4], // 10: [sr, sg, sb, 0]
    pub sky_horizon: [f32; 4], // 11
    pub sky_zenith: [f32; 4],  // 12
}

const UBO_VEC4_COUNT: usize = 13;
const _: () = assert!(size_of::<RtHybridUniforms>() == UBO_VEC4_COUNT * 16);

#[derive(Debug, Clone)]
pub struct BlasMeshData {
    pub name: &'static str,
    pub positions: Vec<[f32; 3]>,
    pub tri_normals: Vec<[f32; 4]>,
    pub tri_base: u32,
}

#[derive(Debug, Clone)]
pub struct TlasInstanceDesc {
    pub blas_index: usize,
    pub custom_index: u32,
    pub transform_3x4: [[f32; 4]; 3],
    pub normal_mat_3x3: [[f32; 3]; 3],
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub emissive: f32,
    pub visible_in_primary_raster: bool,
}

/// Complete scene data for both live Vulkan BLAS/TLAS construction and CPU analytical raytracer oracle.
#[derive(Debug, Clone)]
pub struct RtHybridSceneData {
    pub blas_meshes: Vec<BlasMeshData>,
    pub instances: Vec<TlasInstanceDesc>,
    pub instance_gpu: Vec<RtHybridInstanceGpu>,
    pub all_tri_normals: Vec<[f32; 4]>,
    pub raster_vertices: Vec<VertexRtHybrid3d>,
    pub raster_indices: Vec<u16>,
    pub total_tlas_triangles: usize,
    pub depth_ref_points: Vec<[f32; 3]>,
}

/// Live hardware output and verification metrics from [`execute_m7_rt_hybrid`].
#[derive(Debug, Clone)]
pub struct M7RtHybridRunResult {
    pub width: u32,
    pub height: u32,
    pub blas_count: usize,
    pub tlas_instance_count: usize,
    pub total_tlas_triangles: usize,
    pub shadowed_pixels_gpu: u32,
    pub shadowed_pixels_oracle: usize,
    pub shadow_contrast_ratio: f64,
    pub reflection_hit_pixels_gpu: u32,
    pub reflection_hit_pixels_oracle: usize,
    pub offscreen_arch_reflection_hits_gpu: u32,
    pub offscreen_arch_reflection_hits_oracle: usize,
    pub offscreen_arch_primary_pixels: usize,
    pub ssim_vs_oracle: f64,
    pub diff_pixels_vs_oracle: usize,
    pub max_channel_diff_vs_oracle: u8,
    pub nan_inf_pixels: usize,
    pub depth_occlusion_inversions: usize,
    pub pass_count: usize,
    pub raw_barriers: usize,
    pub emitted_barriers: usize,
    pub gpu_us: u128,
    pub total_wall_time_us: u128,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub oracle_sha256_hex: String,
    pub framebuffer_rgba8: Vec<u8>,
}

// ============================================================================
// Pure Math, Camera & Scene Construction
// ============================================================================

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn mul3_s(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l2 = dot3(v, v).max(1e-12);
    let inv = 1.0 / l2.sqrt();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

#[inline]
pub(crate) fn mat4_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] =
                a[0][r] * b[c][0] + a[1][r] * b[c][1] + a[2][r] * b[c][2] + a[3][r] * b[c][3];
        }
    }
    out
}

#[inline]
fn mat4_mul_vec4(m: &[[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
        m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
    ]
}

pub(crate) fn mat4_inverse(m: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut a = [0.0f64; 16];
    for c in 0..4 {
        for r in 0..4 {
            a[c * 4 + r] = f64::from(m[c][r]);
        }
    }
    let mut inv = [0.0f64; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14]
        + a[13] * a[6] * a[11]
        - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14]
        - a[12] * a[6] * a[11]
        + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13]
        + a[12] * a[5] * a[11]
        - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13]
        - a[12] * a[5] * a[10]
        + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14]
        - a[13] * a[2] * a[11]
        + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14]
        + a[12] * a[2] * a[11]
        - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13]
        - a[12] * a[1] * a[11]
        + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13]
        + a[12] * a[1] * a[10]
        - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14]
        + a[13] * a[2] * a[7]
        - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14]
        - a[12] * a[2] * a[7]
        + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13]
        + a[12] * a[1] * a[7]
        - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13]
        - a[12] * a[1] * a[6]
        + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10]
        - a[9] * a[2] * a[7]
        + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10]
        + a[8] * a[2] * a[7]
        - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9]
        - a[8] * a[1] * a[7]
        + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9]
        + a[8] * a[1] * a[6]
        - a[8] * a[2] * a[5];

    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    let inv_det = if det.abs() > 1e-12 { 1.0 / det } else { 1.0 };
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = (inv[c * 4 + r] * inv_det) as f32;
        }
    }
    out
}

pub(crate) fn build_camera_vp(
    eye: [f32; 3],
    target: [f32; 3],
    fov_y_deg: f32,
    aspect: f32,
    near: f32,
    far: f32,
) -> ([[f32; 4]; 4], [[f32; 4]; 4]) {
    let f = normalize3(sub3(target, eye));
    let s = normalize3(cross3(f, [0.0, 1.0, 0.0]));
    let u = cross3(s, f);
    let view = [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1.0],
    ];
    let tan_half = (fov_y_deg.to_radians() * 0.5).tan();
    let fy = 1.0 / tan_half;
    let fx = fy / aspect;
    let proj = [
        [fx, 0.0, 0.0, 0.0],
        [0.0, -fy, 0.0, 0.0],
        [0.0, 0.0, far / (near - far), -1.0],
        [0.0, 0.0, (far * near) / (near - far), 0.0],
    ];
    let vp = mat4_mul(&proj, &view);
    let inv_vp = mat4_inverse(&vp);
    (vp, inv_vp)
}

pub(crate) fn build_trs_matrix(
    pos: [f32; 3],
    rot_xyz_deg: [f32; 3],
    scale: [f32; 3],
) -> ([[f32; 4]; 3], [[f32; 3]; 3]) {
    let (rx, ry, rz) = (
        rot_xyz_deg[0].to_radians(),
        rot_xyz_deg[1].to_radians(),
        rot_xyz_deg[2].to_radians(),
    );
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();

    // R = Rz * Ry * Rx
    let r = [
        [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
        [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
        [-sy, cy * sx, cx * cy],
    ];

    let xform = [
        [
            r[0][0] * scale[0],
            r[0][1] * scale[1],
            r[0][2] * scale[2],
            pos[0],
        ],
        [
            r[1][0] * scale[0],
            r[1][1] * scale[1],
            r[1][2] * scale[2],
            pos[1],
        ],
        [
            r[2][0] * scale[0],
            r[2][1] * scale[1],
            r[2][2] * scale[2],
            pos[2],
        ],
    ];

    // Normal matrix = (R * S)^(-T) = R * S^(-1)
    let inv_s = [
        1.0 / scale[0].max(1e-5),
        1.0 / scale[1].max(1e-5),
        1.0 / scale[2].max(1e-5),
    ];
    let nmat = [
        [r[0][0] * inv_s[0], r[0][1] * inv_s[1], r[0][2] * inv_s[2]],
        [r[1][0] * inv_s[0], r[1][1] * inv_s[1], r[1][2] * inv_s[2]],
        [r[2][0] * inv_s[0], r[2][1] * inv_s[1], r[2][2] * inv_s[2]],
    ];
    (xform, nmat)
}

#[inline]
pub(crate) fn xform_point(m: &[[f32; 4]; 3], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

#[inline]
pub(crate) fn xform_normal(m: &[[f32; 3]; 3], n: [f32; 3]) -> [f32; 3] {
    normalize3([
        m[0][0] * n[0] + m[0][1] * n[1] + m[0][2] * n[2],
        m[1][0] * n[0] + m[1][1] * n[1] + m[1][2] * n[2],
        m[2][0] * n[0] + m[2][1] * n[1] + m[2][2] * n[2],
    ])
}

fn push_tri(
    positions: &mut Vec<[f32; 3]>,
    tri_normals: &mut Vec<[f32; 4]>,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) {
    let n = normalize3(cross3(sub3(b, a), sub3(c, a)));
    positions.push(a);
    positions.push(b);
    positions.push(c);
    tri_normals.push([n[0], n[1], n[2], 0.0]);
}

fn push_box(
    positions: &mut Vec<[f32; 3]>,
    tri_normals: &mut Vec<[f32; 4]>,
    min: [f32; 3],
    max: [f32; 3],
) {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let faces = [
        // +Z
        ([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]),
        // -Z
        ([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]),
        // +X
        ([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]),
        // -X
        ([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]),
        // +Y
        ([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]),
        // -Y
        ([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]),
    ];
    for (p0, p1, p2, p3) in faces {
        push_tri(positions, tri_normals, p0, p1, p2);
        push_tri(positions, tri_normals, p0, p2, p3);
    }
}

fn build_floor_blas(tri_base: u32) -> BlasMeshData {
    let mut positions = Vec::new();
    let mut tri_normals = Vec::new();
    let s = 14.0f32;
    push_tri(
        &mut positions,
        &mut tri_normals,
        [-s, 0.0, s],
        [s, 0.0, s],
        [s, 0.0, -s],
    );
    push_tri(
        &mut positions,
        &mut tri_normals,
        [-s, 0.0, s],
        [s, 0.0, -s],
        [-s, 0.0, -s],
    );
    BlasMeshData {
        name: "floor_quad",
        positions,
        tri_normals,
        tri_base,
    }
}

fn build_box_blas(tri_base: u32) -> BlasMeshData {
    let mut positions = Vec::new();
    let mut tri_normals = Vec::new();
    push_box(&mut positions, &mut tri_normals, [-0.5; 3], [0.5; 3]);
    BlasMeshData {
        name: "unit_box",
        positions,
        tri_normals,
        tri_base,
    }
}

fn build_icosahedron_blas(tri_base: u32) -> BlasMeshData {
    let phi = (1.0f32 + 5.0f32.sqrt()) * 0.5;
    let raw_v = [
        [-1.0, phi, 0.0],
        [1.0, phi, 0.0],
        [-1.0, -phi, 0.0],
        [1.0, -phi, 0.0],
        [0.0, -1.0, phi],
        [0.0, 1.0, phi],
        [0.0, -1.0, -phi],
        [0.0, 1.0, -phi],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
    ];
    let v: Vec<[f32; 3]> = raw_v.into_iter().map(normalize3).collect();
    let faces: [[usize; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    let mut positions = Vec::with_capacity(60);
    let mut tri_normals = Vec::with_capacity(20);
    for [i0, i1, i2] in faces {
        push_tri(&mut positions, &mut tri_normals, v[i0], v[i1], v[i2]);
    }
    BlasMeshData {
        name: "icosahedron",
        positions,
        tri_normals,
        tri_base,
    }
}

fn build_arch_blas(tri_base: u32) -> BlasMeshData {
    // Segmented architectural arch spanning x in [-1, 1], y in [0, 1], z in [-0.25, 0.25].
    let mut positions = Vec::new();
    let mut tri_normals = Vec::new();
    // Left & right support columns
    push_box(
        &mut positions,
        &mut tri_normals,
        [-1.0, 0.0, -0.25],
        [-0.74, 0.58, 0.25],
    );
    push_box(
        &mut positions,
        &mut tri_normals,
        [0.74, 0.0, -0.25],
        [1.0, 0.58, 0.25],
    );
    // 7 curved arch blocks forming a bold overhead arc
    let segs = 7usize;
    for i in 0..segs {
        let t = (i as f32 + 0.5) / (segs as f32);
        let ang = std::f32::consts::PI * (1.0 - t);
        let cx = ang.cos() * 0.87;
        let cy = 0.52 + ang.sin() * 0.46;
        let half_w = 0.20;
        let half_h = 0.14;
        push_box(
            &mut positions,
            &mut tri_normals,
            [cx - half_w, cy - half_h, -0.25],
            [cx + half_w, cy + half_h, 0.25],
        );
    }
    BlasMeshData {
        name: "overhead_arch",
        positions,
        tri_normals,
        tri_base,
    }
}

/// Builds the 4-BLAS, 10-instance TLAS hybrid ray-tracing scene.
#[must_use]
pub fn build_m7_rt_hybrid_scene() -> RtHybridSceneData {
    let b0 = build_floor_blas(0);
    let tri1 = b0.tri_normals.len() as u32;
    let b1 = build_box_blas(tri1);
    let tri2 = tri1 + b1.tri_normals.len() as u32;
    let b2 = build_icosahedron_blas(tri2);
    let tri3 = tri2 + b2.tri_normals.len() as u32;
    let b3 = build_arch_blas(tri3);

    let blas_meshes = vec![b0, b1, b2, b3];
    let mut all_tri_normals = Vec::new();
    for m in &blas_meshes {
        all_tri_normals.extend_from_slice(&m.tri_normals);
    }

    type InstanceSpec = (
        usize,
        [f32; 3],
        [f32; 3],
        [f32; 3],
        [f32; 3],
        f32,
        f32,
        f32,
        bool,
    );
    let specs: [InstanceSpec; M7_RT_INSTANCE_COUNT] = [
        // 0: Mirror-finish floor (metallic dark chrome/slate)
        (
            0,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.24, 0.27, 0.32],
            0.03,
            0.88,
            0.0,
            true,
        ),
        // 1: Central Chrome Mirror Monolith tilted -7 deg around X so front normal points +Y/+Z toward off-screen arch!
        (
            1,
            [0.0, 2.05, -3.5],
            [-7.0, 0.0, 0.0],
            [2.6, 4.1, 0.45],
            [0.92, 0.94, 0.98],
            0.02,
            0.97,
            0.0,
            true,
        ),
        // 2: Crimson front-left pillar
        (
            1,
            [-3.0, 1.65, -2.2],
            [0.0, 18.0, 0.0],
            [0.72, 3.3, 0.72],
            [0.88, 0.16, 0.22],
            0.48,
            0.05,
            0.0,
            true,
        ),
        // 3: Amber-gold front-right pillar
        (
            1,
            [3.0, 1.65, -2.2],
            [0.0, -18.0, 0.0],
            [0.72, 3.3, 0.72],
            [0.96, 0.64, 0.12],
            0.42,
            0.12,
            0.0,
            true,
        ),
        // 4: Cobalt-blue back-left pillar
        (
            1,
            [-2.2, 2.0, -5.5],
            [0.0, 12.0, 0.0],
            [0.82, 4.0, 0.82],
            [0.16, 0.44, 0.94],
            0.45,
            0.05,
            0.0,
            true,
        ),
        // 5: Emerald-teal back-right pillar
        (
            1,
            [2.2, 2.0, -5.5],
            [0.0, -12.0, 0.0],
            [0.82, 4.0, 0.82],
            [0.10, 0.80, 0.54],
            0.45,
            0.05,
            0.0,
            true,
        ),
        // 6: Floating rotated Coral-Gold Icosahedron (left)
        (
            2,
            [-1.55, 1.80, -1.2],
            [24.0, 38.0, 14.0],
            [0.62, 0.62, 0.62],
            [0.96, 0.40, 0.24],
            0.22,
            0.35,
            0.0,
            true,
        ),
        // 7: Floating rotated Cyan-Ice Icosahedron (right)
        (
            2,
            [1.55, 1.92, -1.3],
            [-20.0, -34.0, 26.0],
            [0.62, 0.62, 0.62],
            [0.18, 0.86, 0.96],
            0.20,
            0.40,
            0.0,
            true,
        ),
        // 8: Overhead Sun-Occluder Pergola Cross-Beam casting crisp diagonal RT shadows
        (
            1,
            [0.55, 4.05, -1.45],
            [0.0, -10.0, 0.0],
            [5.8, 0.26, 0.52],
            [0.74, 0.70, 0.66],
            0.60,
            0.0,
            0.0,
            true,
        ),
        // 9: Off-screen Overhead Light-Colored Arch behind & above the camera (z = +7.2, cam_z = +4.8)
        // SSR can NEVER see this, yet the Chrome Mirror Monolith reflects it clearly!
        (
            3,
            [0.0, 1.4, 7.2],
            [0.0, 0.0, 0.0],
            [4.4, 4.4, 1.1],
            [0.99, 0.95, 0.78],
            0.50,
            0.0,
            1.15,
            false,
        ),
    ];

    let mut instances = Vec::with_capacity(M7_RT_INSTANCE_COUNT);
    let mut instance_gpu = Vec::with_capacity(M7_RT_INSTANCE_COUNT);
    let mut raster_vertices = Vec::new();
    let mut raster_indices = Vec::new();
    let mut total_tlas_triangles = 0usize;

    for (
        idx,
        &(blas_idx, pos, rot, scale, albedo, roughness, metallic, emissive, visible_raster),
    ) in specs.iter().enumerate()
    {
        let (transform_3x4, normal_mat_3x3) = build_trs_matrix(pos, rot, scale);
        let mesh = &blas_meshes[blas_idx];
        total_tlas_triangles += mesh.tri_normals.len();
        instances.push(TlasInstanceDesc {
            blas_index: blas_idx,
            custom_index: idx as u32,
            transform_3x4,
            normal_mat_3x3,
            albedo,
            roughness,
            metallic,
            emissive,
            visible_in_primary_raster: visible_raster,
        });
        instance_gpu.push(RtHybridInstanceGpu {
            nmat_r0_tri_base: [
                normal_mat_3x3[0][0],
                normal_mat_3x3[0][1],
                normal_mat_3x3[0][2],
                mesh.tri_base as f32,
            ],
            nmat_r1_emissive: [
                normal_mat_3x3[1][0],
                normal_mat_3x3[1][1],
                normal_mat_3x3[1][2],
                emissive,
            ],
            nmat_r2_metal: [
                normal_mat_3x3[2][0],
                normal_mat_3x3[2][1],
                normal_mat_3x3[2][2],
                metallic,
            ],
            albedo_rough: [albedo[0], albedo[1], albedo[2], roughness],
        });

        if visible_raster {
            let inst_id_f = (idx + 1) as f32;
            for (tri_i, n_local) in mesh.tri_normals.iter().enumerate() {
                let n_world = xform_normal(&normal_mat_3x3, [n_local[0], n_local[1], n_local[2]]);
                for k in 0..3 {
                    let p_world = xform_point(&transform_3x4, mesh.positions[tri_i * 3 + k]);
                    let v_idx = raster_vertices.len() as u16;
                    raster_vertices.push(VertexRtHybrid3d {
                        pos_inst_id: [p_world[0], p_world[1], p_world[2], inst_id_f],
                        normal_pad: [n_world[0], n_world[1], n_world[2], 0.0],
                    });
                    raster_indices.push(v_idx);
                }
            }
        }
    }

    let depth_ref_points = vec![
        [-1.55, 1.80, -0.58], // front-left floating icosahedron
        [-3.00, 1.65, -1.84], // front-left crimson pillar
        [0.00, 2.05, -3.27],  // central chrome monolith
        [-2.20, 2.00, -5.09], // back-left cobalt pillar
    ];

    RtHybridSceneData {
        blas_meshes,
        instances,
        instance_gpu,
        all_tri_normals,
        raster_vertices,
        raster_indices,
        total_tlas_triangles,
        depth_ref_points,
    }
}

fn default_uniforms(width: u32, height: u32) -> RtHybridUniforms {
    let eye = [0.0f32, 2.35, 4.8];
    let target = [0.0f32, 1.45, -3.2];
    let (vp, inv_vp) = build_camera_vp(
        eye,
        target,
        54.0,
        (width as f32) / (height as f32),
        0.1,
        60.0,
    );
    let sun_dir = normalize3([0.52, 0.72, 0.46]);
    RtHybridUniforms {
        vp,
        inv_vp,
        cam_pos_w: [eye[0], eye[1], eye[2], width as f32],
        sun_dir_h: [sun_dir[0], sun_dir[1], sun_dir[2], height as f32],
        sun_col_pad: [3.1, 2.75, 2.25, 0.0],
        sky_horizon: [0.58, 0.72, 0.88, 0.0],
        sky_zenith: [0.14, 0.30, 0.62, 0.0],
    }
}

// ============================================================================
// Pure-Rust CPU Analytical Raytracer Oracle
// ============================================================================

#[inline]
fn ray_tri_intersect(
    ro: [f32; 3],
    rd: [f32; 3],
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    tmin: f32,
    tmax: f32,
) -> Option<f32> {
    let e1 = sub3(v1, v0);
    let e2 = sub3(v2, v0);
    let pvec = cross3(rd, e2);
    let det = dot3(e1, pvec);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(ro, v0);
    let u = dot3(tvec, pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(rd, qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot3(e2, qvec) * inv_det;
    if t >= tmin && t <= tmax {
        Some(t)
    } else {
        None
    }
}

struct RayHit {
    t: f32,
    inst_idx: usize,
    normal: [f32; 3],
}

struct CpuWorldTri {
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    n: [f32; 3],
}

struct CpuWorldInstance {
    inst_idx: usize,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    tris: Vec<CpuWorldTri>,
}

#[inline]
fn ray_aabb_hit(ro: [f32; 3], inv_rd: [f32; 3], bmin: [f32; 3], bmax: [f32; 3], tmax: f32) -> bool {
    let tx0 = (bmin[0] - ro[0]) * inv_rd[0];
    let tx1 = (bmax[0] - ro[0]) * inv_rd[0];
    let ty0 = (bmin[1] - ro[1]) * inv_rd[1];
    let ty1 = (bmax[1] - ro[1]) * inv_rd[1];
    let tz0 = (bmin[2] - ro[2]) * inv_rd[2];
    let tz1 = (bmax[2] - ro[2]) * inv_rd[2];
    let t_enter = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(0.0);
    let t_exit = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(tmax);
    t_exit >= t_enter
}

fn build_cpu_world_bvh(scene: &RtHybridSceneData) -> Vec<CpuWorldInstance> {
    let mut out = Vec::with_capacity(scene.instances.len());
    for (inst_idx, inst) in scene.instances.iter().enumerate() {
        let mesh = &scene.blas_meshes[inst.blas_index];
        let mut aabb_min = [f32::INFINITY; 3];
        let mut aabb_max = [f32::NEG_INFINITY; 3];
        let mut tris = Vec::with_capacity(mesh.tri_normals.len());
        for (tri_i, n_loc) in mesh.tri_normals.iter().enumerate() {
            let v0 = xform_point(&inst.transform_3x4, mesh.positions[tri_i * 3]);
            let v1 = xform_point(&inst.transform_3x4, mesh.positions[tri_i * 3 + 1]);
            let v2 = xform_point(&inst.transform_3x4, mesh.positions[tri_i * 3 + 2]);
            for p in [v0, v1, v2] {
                for a in 0..3 {
                    aabb_min[a] = aabb_min[a].min(p[a]);
                    aabb_max[a] = aabb_max[a].max(p[a]);
                }
            }
            let n = xform_normal(&inst.normal_mat_3x3, [n_loc[0], n_loc[1], n_loc[2]]);
            tris.push(CpuWorldTri { v0, v1, v2, n });
        }
        for a in 0..3 {
            aabb_min[a] -= 1e-4;
            aabb_max[a] += 1e-4;
        }
        out.push(CpuWorldInstance {
            inst_idx,
            aabb_min,
            aabb_max,
            tris,
        });
    }
    out
}

fn trace_tlas_cpu(
    world: &[CpuWorldInstance],
    ro: [f32; 3],
    rd: [f32; 3],
    tmin: f32,
    tmax: f32,
    any_hit: bool,
) -> Option<RayHit> {
    let inv_rd = [
        if rd[0].abs() > 1e-12 {
            1.0 / rd[0]
        } else {
            1e12 * rd[0].signum()
        },
        if rd[1].abs() > 1e-12 {
            1.0 / rd[1]
        } else {
            1e12 * rd[1].signum()
        },
        if rd[2].abs() > 1e-12 {
            1.0 / rd[2]
        } else {
            1e12 * rd[2].signum()
        },
    ];
    let mut best_t = tmax;
    let mut best: Option<RayHit> = None;

    for inst in world {
        if !ray_aabb_hit(ro, inv_rd, inst.aabb_min, inst.aabb_max, best_t) {
            continue;
        }
        for tri in &inst.tris {
            if let Some(t) = ray_tri_intersect(ro, rd, tri.v0, tri.v1, tri.v2, tmin, best_t) {
                best_t = t;
                best = Some(RayHit {
                    t,
                    inst_idx: inst.inst_idx,
                    normal: tri.n,
                });
                if any_hit {
                    return best;
                }
            }
        }
    }
    best
}

#[inline]
fn eval_sky_cpu(dir: [f32; 3], ubo: &RtHybridUniforms) -> [f32; 3] {
    let t = dir[1].clamp(0.0, 1.0);
    let mix_sky = [
        ubo.sky_horizon[0] + (ubo.sky_zenith[0] - ubo.sky_horizon[0]) * t,
        ubo.sky_horizon[1] + (ubo.sky_zenith[1] - ubo.sky_horizon[1]) * t,
        ubo.sky_horizon[2] + (ubo.sky_zenith[2] - ubo.sky_horizon[2]) * t,
    ];
    let sun = [ubo.sun_dir_h[0], ubo.sun_dir_h[1], ubo.sun_dir_h[2]];
    let sdot = dot3(dir, sun).max(0.0);
    let glow = sdot.powf(48.0) * 1.35 + sdot.powf(6.0) * 0.12;
    [
        mix_sky[0] + ubo.sun_col_pad[0] * glow,
        mix_sky[1] + ubo.sun_col_pad[1] * glow,
        mix_sky[2] + ubo.sun_col_pad[2] * glow,
    ]
}

#[inline]
fn floor_checker_albedo(base: [f32; 3], pos: [f32; 3]) -> [f32; 3] {
    let cx = (pos[0] * 0.75).floor();
    let cz = (pos[2] * 0.75).floor();
    let sum = cx + cz;
    let parity = sum - (sum * 0.5).floor() * 2.0;
    let scale = if parity > 0.5 { 1.18 } else { 0.72 };
    [base[0] * scale, base[1] * scale, base[2] * scale]
}

#[allow(clippy::too_many_arguments)]
fn shade_pbr_cpu(
    pos: [f32; 3],
    n: [f32; 3],
    view_dir: [f32; 3],
    inst_idx: usize,
    inst: &TlasInstanceDesc,
    sun_vis: f32,
    ubo: &RtHybridUniforms,
) -> [f32; 3] {
    let albedo = if inst_idx == 0 {
        floor_checker_albedo(inst.albedo, pos)
    } else {
        inst.albedo
    };
    let sun_dir = [ubo.sun_dir_h[0], ubo.sun_dir_h[1], ubo.sun_dir_h[2]];
    let ndotl = dot3(n, sun_dir).max(0.0);
    let h = normalize3(add3(sun_dir, view_dir));
    let ndoth = dot3(n, h).max(0.0);
    let spec_pow = 8.0 + (1.0 - inst.roughness) * 96.0;
    let spec = ndoth.powf(spec_pow) * (0.15 + 0.55 * inst.metallic);

    let diff_scale = (1.0 - inst.metallic * 0.65) * ndotl * sun_vis;
    let sky_hemi = 0.5 + 0.5 * n[1];
    let amb = [
        (0.11 + 0.14 * sky_hemi) * albedo[0],
        (0.13 + 0.16 * sky_hemi) * albedo[1],
        (0.18 + 0.22 * sky_hemi) * albedo[2],
    ];
    let sun = ubo.sun_col_pad;
    let spec_tint = [
        0.25 + 0.75 * albedo[0],
        0.25 + 0.75 * albedo[1],
        0.25 + 0.75 * albedo[2],
    ];
    [
        amb[0]
            + albedo[0] * sun[0] * diff_scale
            + spec_tint[0] * sun[0] * spec * sun_vis
            + albedo[0] * inst.emissive,
        amb[1]
            + albedo[1] * sun[1] * diff_scale
            + spec_tint[1] * sun[1] * spec * sun_vis
            + albedo[1] * inst.emissive,
        amb[2]
            + albedo[2] * sun[2] * diff_scale
            + spec_tint[2] * sun[2] * spec * sun_vis
            + albedo[2] * inst.emissive,
    ]
}

#[inline]
fn aces_encode_u8(x: f32) -> u8 {
    let num = x * (2.51 * x + 0.03);
    let den = x * (2.43 * x + 0.59) + 0.14;
    let tm = (num / den).clamp(0.0, 1.0);
    let srgb = tm.powf(1.0 / 2.2);
    (srgb * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// CPU analytical raytracer oracle output for [`execute_m7_rt_hybrid`].
pub struct RtHybridOracleOutput {
    pub rgba8: Vec<u8>,
    pub shadowed_pixels: usize,
    pub reflection_hit_pixels: usize,
    pub offscreen_arch_reflection_hits: usize,
    pub offscreen_arch_primary_pixels: usize,
    pub shadow_contrast_ratio: f64,
}

/// Runs the exact CPU analytical raytracer oracle across `1280x720`.
#[must_use]
pub fn reference_m7_rt_hybrid_cpu(
    scene: &RtHybridSceneData,
    width: u32,
    height: u32,
) -> RtHybridOracleOutput {
    let ubo = default_uniforms(width, height);
    let cam_pos = [ubo.cam_pos_w[0], ubo.cam_pos_w[1], ubo.cam_pos_w[2]];
    let mut rgba8 = vec![0u8; (width * height * 4) as usize];
    let mut shadowed_pixels = 0usize;
    let mut reflection_hit_pixels = 0usize;
    let mut offscreen_arch_reflection_hits = 0usize;
    let mut offscreen_arch_primary_pixels = 0usize;
    let mut lit_floor_sum = 0.0f64;
    let mut lit_floor_cnt = 0u64;
    let mut sh_floor_sum = 0.0f64;
    let mut sh_floor_cnt = 0u64;

    let world = build_cpu_world_bvh(scene);
    let sun_dir = [ubo.sun_dir_h[0], ubo.sun_dir_h[1], ubo.sun_dir_h[2]];

    for y in 0..height {
        let ndc_y = 2.0 * ((y as f32 + 0.5) / (height as f32)) - 1.0;
        for x in 0..width {
            let ndc_x = 2.0 * ((x as f32 + 0.5) / (width as f32)) - 1.0;
            let p_near = mat4_mul_vec4(&ubo.inv_vp, [ndc_x, ndc_y, 0.0, 1.0]);
            let p_far = mat4_mul_vec4(&ubo.inv_vp, [ndc_x, ndc_y, 1.0, 1.0]);
            let wn = [
                p_near[0] / p_near[3],
                p_near[1] / p_near[3],
                p_near[2] / p_near[3],
            ];
            let wf = [
                p_far[0] / p_far[3],
                p_far[1] / p_far[3],
                p_far[2] / p_far[3],
            ];
            let rd = normalize3(sub3(wf, wn));

            let primary_hit = trace_tlas_cpu(&world, cam_pos, rd, 0.01, 60.0, false);
            if let Some(ref h) = primary_hit {
                if h.inst_idx == M7_RT_OFFSCREEN_ARCH_ID {
                    offscreen_arch_primary_pixels += 1;
                }
            }

            let hdr = if let Some(hit) = primary_hit {
                let pos = add3(cam_pos, mul3_s(rd, hit.t));
                let n = hit.normal;
                let inst = &scene.instances[hit.inst_idx];
                let view_dir = mul3_s(rd, -1.0);
                let sh_ro = add3(pos, mul3_s(n, 0.02));
                let in_shadow = trace_tlas_cpu(&world, sh_ro, sun_dir, 0.001, 80.0, true).is_some();
                if in_shadow {
                    shadowed_pixels += 1;
                }
                let sun_vis = if in_shadow { 0.0 } else { 1.0 };
                let mut col = shade_pbr_cpu(pos, n, view_dir, hit.inst_idx, inst, sun_vis, &ubo);

                if inst.metallic > 0.25 || inst.roughness < 0.40 {
                    let ndotv = dot3(n, view_dir).max(0.0);
                    let r_dir = normalize3(sub3(rd, mul3_s(n, 2.0 * dot3(rd, n))));
                    let r_ro = add3(pos, mul3_s(n, 0.02));
                    let refl_col = if let Some(rhit) =
                        trace_tlas_cpu(&world, r_ro, r_dir, 0.001, 80.0, false)
                    {
                        reflection_hit_pixels += 1;
                        if rhit.inst_idx == M7_RT_OFFSCREEN_ARCH_ID {
                            offscreen_arch_reflection_hits += 1;
                        }
                        let rpos = add3(r_ro, mul3_s(r_dir, rhit.t));
                        let rn = rhit.normal;
                        let rinst = &scene.instances[rhit.inst_idx];
                        let r_in_sh = if rinst.emissive > 0.5 {
                            false
                        } else {
                            let r_sh_ro = add3(rpos, mul3_s(rn, 0.02));
                            trace_tlas_cpu(&world, r_sh_ro, sun_dir, 0.001, 80.0, true).is_some()
                        };
                        let r_vis = if r_in_sh { 0.0 } else { 1.0 };
                        shade_pbr_cpu(
                            rpos,
                            rn,
                            mul3_s(r_dir, -1.0),
                            rhit.inst_idx,
                            rinst,
                            r_vis,
                            &ubo,
                        )
                    } else {
                        eval_sky_cpu(r_dir, &ubo)
                    };

                    let f0 = if hit.inst_idx == 1 {
                        0.82
                    } else if hit.inst_idx == 0 {
                        0.48
                    } else {
                        0.15 + 0.55 * inst.metallic
                    };
                    let fresnel =
                        (f0 + (1.0 - f0) * (1.0 - ndotv).powf(5.0)) * (1.0 - inst.roughness);
                    col = [
                        col[0] * (1.0 - fresnel * 0.72) + refl_col[0] * fresnel,
                        col[1] * (1.0 - fresnel * 0.72) + refl_col[1] * fresnel,
                        col[2] * (1.0 - fresnel * 0.72) + refl_col[2] * fresnel,
                    ];
                }

                if hit.inst_idx == 0 {
                    let luma = 0.2126 * f64::from(col[0])
                        + 0.7152 * f64::from(col[1])
                        + 0.0722 * f64::from(col[2]);
                    if in_shadow {
                        sh_floor_sum += luma;
                        sh_floor_cnt += 1;
                    } else {
                        lit_floor_sum += luma;
                        lit_floor_cnt += 1;
                    }
                }
                col
            } else {
                eval_sky_cpu(rd, &ubo)
            };

            let off = ((y * width + x) as usize) * 4;
            rgba8[off] = aces_encode_u8(hdr[0]);
            rgba8[off + 1] = aces_encode_u8(hdr[1]);
            rgba8[off + 2] = aces_encode_u8(hdr[2]);
            rgba8[off + 3] = 255;
        }
    }

    let lit_mean = lit_floor_sum / (lit_floor_cnt.max(1) as f64);
    let sh_mean = sh_floor_sum / (sh_floor_cnt.max(1) as f64);
    let shadow_contrast_ratio = lit_mean / sh_mean.max(1e-4);

    RtHybridOracleOutput {
        rgba8,
        shadowed_pixels,
        reflection_hit_pixels,
        offscreen_arch_reflection_hits,
        offscreen_arch_primary_pixels,
        shadow_contrast_ratio,
    }
}

// ============================================================================
// SPIR-V 1.5 Shaders (Pass 1 Raster G-Buffer + Pass 2 Compute RayQuery Hybrid)
// ============================================================================

/// Builds Pass 1 Graphics Vertex SPIR-V 1.5 shader (`VertexRtHybrid3d` -> `gl_Position`, `world_pos`, `normal_inst`).
#[must_use]
pub fn build_m7_rt_gbuffer_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let in_pos_inst = s.id();
    let in_norm_pad = s.id();
    let gl_pos = s.id();
    let out_norm_inst = s.id();
    let out_world_pos = s.id();
    let ubo_var = s.id();

    s.emit(17, &[1]); // Shader
    let glsl = s.ext_inst_import("GLSL.std.450");
    s.emit(14, &[0, 1]);
    s.entry_point(
        0,
        main_id,
        "main",
        &[
            in_pos_inst,
            in_norm_pad,
            gl_pos,
            out_norm_inst,
            out_world_pos,
            ubo_var,
        ],
    );

    s.emit(71, &[gl_pos, 11, 0]); // BuiltIn Position
    s.emit(71, &[in_pos_inst, 30, 0]);
    s.emit(71, &[in_norm_pad, 30, 1]);
    s.emit(71, &[out_norm_inst, 30, 0]);
    s.emit(71, &[out_world_pos, 30, 1]);

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_i32 = s.id();
    let t_u32 = s.id();
    let t_v4 = s.id();
    let t_arr_ubo = s.id();
    let t_st_ubo = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(71, &[t_arr_ubo, 6, 16]);
    s.emit(71, &[t_st_ubo, 2]);
    s.emit(72, &[t_st_ubo, 0, 35, 0]);
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(23, &[t_v4, t_f32, 4]);
    let c_u32_13 = s.id();
    s.emit(43, &[t_u32, c_u32_13, UBO_VEC4_COUNT as u32]);
    s.emit(28, &[t_arr_ubo, t_v4, c_u32_13]);
    s.emit(30, &[t_st_ubo, t_arr_ubo]);
    s.emit(32, &[t_ptr_ubo, 2, t_st_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

    let c_i32_0 = s.id();
    s.emit(43, &[t_i32, c_i32_0, 0]);
    let mut c_u32 = [0u32; 4];
    for (i, slot) in c_u32.iter_mut().enumerate() {
        *slot = s.id();
        s.emit(43, &[t_u32, *slot, i as u32]);
    }
    let c_f1 = s.id();
    s.emit(43, &[t_f32, c_f1, 1.0f32.to_bits()]);

    s.emit(59, &[t_ptr_in_v4, in_pos_inst, 1]);
    s.emit(59, &[t_ptr_in_v4, in_norm_pad, 1]);
    s.emit(59, &[t_ptr_out_v4, gl_pos, 3]);
    s.emit(59, &[t_ptr_out_v4, out_norm_inst, 3]);
    s.emit(59, &[t_ptr_out_v4, out_world_pos, 3]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);

    let _ = glsl;
    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let v_pos_inst = s.id();
    let v_norm_pad = s.id();
    s.emit(61, &[t_v4, v_pos_inst, in_pos_inst]);
    s.emit(61, &[t_v4, v_norm_pad, in_norm_pad]);

    let mut xyzw = [0u32; 4];
    for (i, slot) in xyzw.iter_mut().enumerate() {
        *slot = s.id();
        s.emit(81, &[t_f32, *slot, v_pos_inst, i as u32]);
    }
    let world_pos4 = s.id();
    s.emit(80, &[t_v4, world_pos4, xyzw[0], xyzw[1], xyzw[2], c_f1]);

    // Multiply VP (ubo[0..4]) * world_pos4
    let mut cols = [0u32; 4];
    for i in 0..4 {
        let p = s.id();
        s.emit(65, &[t_ptr_ubo_v4, p, ubo_var, c_i32_0, c_u32[i]]);
        cols[i] = s.id();
        s.emit(61, &[t_v4, cols[i], p]);
    }
    let t0 = s.id();
    let t1 = s.id();
    let t2 = s.id();
    let t3 = s.id();
    s.emit(142, &[t_v4, t0, cols[0], xyzw[0]]);
    s.emit(142, &[t_v4, t1, cols[1], xyzw[1]]);
    s.emit(142, &[t_v4, t2, cols[2], xyzw[2]]);
    s.emit(142, &[t_v4, t3, cols[3], c_f1]);
    let s01 = s.id();
    let s23 = s.id();
    let clip = s.id();
    s.emit(129, &[t_v4, s01, t0, t1]);
    s.emit(129, &[t_v4, s23, t2, t3]);
    s.emit(129, &[t_v4, clip, s01, s23]);

    let nx = s.id();
    let ny = s.id();
    let nz = s.id();
    s.emit(81, &[t_f32, nx, v_norm_pad, 0]);
    s.emit(81, &[t_f32, ny, v_norm_pad, 1]);
    s.emit(81, &[t_f32, nz, v_norm_pad, 2]);
    let norm_inst = s.id();
    s.emit(80, &[t_v4, norm_inst, nx, ny, nz, xyzw[3]]);

    s.emit(62, &[gl_pos, clip]);
    s.emit(62, &[out_norm_inst, norm_inst]);
    s.emit(62, &[out_world_pos, world_pos4]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 1 Graphics Fragment SPIR-V 1.5 shader outputting `RT0 = normal_inst` and `RT1 = world_pos`.
#[must_use]
pub fn build_m7_rt_gbuffer_frag_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let in_norm_inst = s.id();
    let in_world_pos = s.id();
    let rt0 = s.id();
    let rt1 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(4, main_id, "main", &[in_norm_inst, in_world_pos, rt0, rt1]);
    s.emit(16, &[main_id, 7]); // OriginUpperLeft

    s.emit(71, &[in_norm_inst, 30, 0]);
    s.emit(71, &[in_world_pos, 30, 1]);
    s.emit(71, &[rt0, 30, 0]);
    s.emit(71, &[rt1, 30, 1]);

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v4 = s.id();
    let t_ptr_in = s.id();
    let t_ptr_out = s.id();

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(32, &[t_ptr_in, 1, t_v4]);
    s.emit(32, &[t_ptr_out, 3, t_v4]);

    s.emit(59, &[t_ptr_in, in_norm_inst, 1]);
    s.emit(59, &[t_ptr_in, in_world_pos, 1]);
    s.emit(59, &[t_ptr_out, rt0, 3]);
    s.emit(59, &[t_ptr_out, rt1, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);
    let v0 = s.id();
    let v1 = s.id();
    s.emit(61, &[t_v4, v0, in_norm_inst]);
    s.emit(61, &[t_v4, v1, in_world_pos]);
    s.emit(62, &[rt0, v0]);
    s.emit(62, &[rt1, v1]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 2 Compute `VK_KHR_ray_query` Hybrid RT Shadows + 1-Bounce Reflections SPIR-V 1.5 shader.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_m7_rt_hybrid_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let fn_sky = s.id();
    let fn_shadow = s.id();
    let fn_shade = s.id();

    let gid_var = s.id();
    let ubo_var = s.id();
    let tlas_var = s.id();
    let img_ni_var = s.id();
    let img_wp_var = s.id();
    let samp_var = s.id();
    let inst_var = s.id();
    let norm_var = s.id();
    let out_var = s.id();
    let stats_var = s.id();

    // 1. Capabilities + Extension
    s.emit(17, &[1]); // Shader
    s.emit(17, &[4472]); // RayQueryKHR
    let mut ext_ops = Vec::new();
    SpirvBuilder::emit_str_words(&mut ext_ops, "SPV_KHR_ray_query");
    s.emit(10, &ext_ops);

    let glsl = s.ext_inst_import("GLSL.std.450");
    s.emit(14, &[0, 1]);
    s.entry_point(
        5,
        main_id,
        "main",
        &[
            gid_var, ubo_var, tlas_var, img_ni_var, img_wp_var, samp_var, inst_var, norm_var,
            out_var, stats_var,
        ],
    );
    s.emit(16, &[main_id, 17, 16, 16, 1]); // LocalSize 16x16x1

    // Decorations
    s.emit(71, &[gid_var, 11, 28]); // BuiltIn GlobalInvocationId
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);
    s.emit(71, &[tlas_var, 34, 0]);
    s.emit(71, &[tlas_var, 33, 1]);
    s.emit(71, &[img_ni_var, 34, 0]);
    s.emit(71, &[img_ni_var, 33, 2]);
    s.emit(71, &[img_wp_var, 34, 0]);
    s.emit(71, &[img_wp_var, 33, 3]);
    s.emit(71, &[samp_var, 34, 0]);
    s.emit(71, &[samp_var, 33, 4]);
    s.emit(71, &[inst_var, 34, 0]);
    s.emit(71, &[inst_var, 33, 5]);
    s.emit(71, &[inst_var, 24]); // NonWritable
    s.emit(71, &[norm_var, 34, 0]);
    s.emit(71, &[norm_var, 33, 6]);
    s.emit(71, &[norm_var, 24]);
    s.emit(71, &[out_var, 34, 0]);
    s.emit(71, &[out_var, 33, 7]);
    s.emit(71, &[stats_var, 34, 0]);
    s.emit(71, &[stats_var, 33, 8]);

    let t_void = s.id();
    let t_bool = s.id();
    let t_f32 = s.id();
    let t_i32 = s.id();
    let t_u32 = s.id();
    let t_v2 = s.id();
    let t_v3 = s.id();
    let t_v4 = s.id();
    let t_v3u = s.id();
    let t_fn_void = s.id();
    let t_fn_sky = s.id();
    let t_fn_shadow = s.id();
    let t_fn_shade = s.id();

    let t_arr_ubo = s.id();
    let t_st_ubo = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();
    let t_arr_f = s.id();
    let t_st_inst = s.id();
    let t_ptr_inst = s.id();
    let t_st_norm = s.id();
    let t_ptr_norm = s.id();
    let t_ptr_sb_f = s.id();
    let t_arr_u = s.id();
    let t_st_out = s.id();
    let t_ptr_out = s.id();
    let t_st_stats = s.id();
    let t_ptr_stats = s.id();
    let t_ptr_sb_u = s.id();

    let t_accel = s.id();
    let t_ptr_accel = s.id();
    let t_rq = s.id();
    let t_ptr_fn_rq = s.id();
    let t_img = s.id();
    let t_ptr_img = s.id();
    let t_samp = s.id();
    let t_ptr_samp = s.id();
    let t_simg = s.id();
    let t_ptr_in_v3u = s.id();
    let t_ptr_fn_v3 = s.id();

    s.emit(71, &[t_arr_ubo, 6, 16]);
    s.emit(71, &[t_st_ubo, 2]);
    s.emit(72, &[t_st_ubo, 0, 35, 0]);
    s.emit(71, &[t_arr_f, 6, 4]);
    s.emit(71, &[t_st_inst, 2]);
    s.emit(72, &[t_st_inst, 0, 35, 0]);
    s.emit(71, &[t_st_norm, 2]);
    s.emit(72, &[t_st_norm, 0, 35, 0]);
    s.emit(71, &[t_arr_u, 6, 4]);
    s.emit(71, &[t_st_out, 2]);
    s.emit(72, &[t_st_out, 0, 35, 0]);
    s.emit(71, &[t_st_stats, 2]);
    s.emit(72, &[t_st_stats, 0, 35, 0]);

    // Types
    s.emit(19, &[t_void]);
    s.emit(20, &[t_bool]);
    s.emit(22, &[t_f32, 32]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(23, &[t_v2, t_f32, 2]);
    s.emit(23, &[t_v3, t_f32, 3]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(33, &[t_fn_void, t_void]);
    s.emit(33, &[t_fn_sky, t_v3, t_v3]);
    s.emit(33, &[t_fn_shadow, t_f32, t_v3, t_v3]);
    // fn_shade(pos: v3, n: v3, view_dir: v3, albedo: v3, rough: f32, metal: f32, emissive: f32, sun_vis: f32, is_floor: u32) -> v3
    s.emit(
        33,
        &[
            t_fn_shade, t_v3, t_v3, t_v3, t_v3, t_v3, t_f32, t_f32, t_f32, t_f32, t_u32,
        ],
    );

    let c_u32_13 = s.id();
    s.emit(43, &[t_u32, c_u32_13, UBO_VEC4_COUNT as u32]);
    s.emit(28, &[t_arr_ubo, t_v4, c_u32_13]);
    s.emit(30, &[t_st_ubo, t_arr_ubo]);
    s.emit(32, &[t_ptr_ubo, 2, t_st_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4]);

    s.emit(29, &[t_arr_f, t_f32]);
    s.emit(30, &[t_st_inst, t_arr_f]);
    s.emit(32, &[t_ptr_inst, 12, t_st_inst]);
    s.emit(30, &[t_st_norm, t_arr_f]);
    s.emit(32, &[t_ptr_norm, 12, t_st_norm]);
    s.emit(32, &[t_ptr_sb_f, 12, t_f32]);

    s.emit(29, &[t_arr_u, t_u32]);
    s.emit(30, &[t_st_out, t_arr_u]);
    s.emit(32, &[t_ptr_out, 12, t_st_out]);
    s.emit(30, &[t_st_stats, t_arr_u]);
    s.emit(32, &[t_ptr_stats, 12, t_st_stats]);
    s.emit(32, &[t_ptr_sb_u, 12, t_u32]);

    s.emit(5341, &[t_accel]);
    s.emit(32, &[t_ptr_accel, 0, t_accel]);
    s.emit(4472, &[t_rq]);
    s.emit(32, &[t_ptr_fn_rq, 7, t_rq]);

    s.emit(25, &[t_img, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(32, &[t_ptr_img, 0, t_img]);
    s.emit(26, &[t_samp]);
    s.emit(32, &[t_ptr_samp, 0, t_samp]);
    s.emit(27, &[t_simg, t_img]);
    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_fn_v3, 7, t_v3]);

    // Constants
    let c_i0 = s.id();
    s.emit(43, &[t_i32, c_i0, 0]);
    let mut u_consts: BTreeMap<u32, u32> = BTreeMap::new();
    for u in [
        0u32,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        24,
        0xFF,
        0x01,
        0x05,
        M7_RT_OFFSCREEN_ARCH_ID as u32,
    ] {
        let id = s.id();
        s.emit(43, &[t_u32, id, u]);
        u_consts.insert(u, id);
    }
    let mut f_consts: BTreeMap<u32, u32> = BTreeMap::new();
    for f in [
        0.0f32, 0.001, 0.02, 0.03, 0.04, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18, 0.22, 0.25,
        0.35, 0.40, 0.48, 0.50, 0.55, 0.59, 0.65, 0.72, 0.75, 0.82, 0.99, 1.0, 1.18, 1.35, 2.0,
        2.43, 2.51, 5.0, 6.0, 8.0, 48.0, 60.0, 80.0, 96.0, 255.0, 0.45454547,
    ] {
        let b = f.to_bits();
        f_consts.entry(b).or_insert_with(|| {
            let id = s.id();
            s.emit(43, &[t_f32, id, b]);
            id
        });
    }
    let f_val = |v: f32| -> u32 { f_consts[&v.to_bits()] };

    // Global variables
    s.emit(59, &[t_ptr_in_v3u, gid_var, 1]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_accel, tlas_var, 0]);
    s.emit(59, &[t_ptr_img, img_ni_var, 0]);
    s.emit(59, &[t_ptr_img, img_wp_var, 0]);
    s.emit(59, &[t_ptr_samp, samp_var, 0]);
    s.emit(59, &[t_ptr_inst, inst_var, 12]);
    s.emit(59, &[t_ptr_norm, norm_var, 12]);
    s.emit(59, &[t_ptr_out, out_var, 12]);
    s.emit(59, &[t_ptr_stats, stats_var, 12]);

    // Helpers for building SPIR-V expressions cleanly
    let ld_ubo = |s: &mut SpirvBuilder, idx: u32| -> u32 {
        let p = s.id();
        s.emit(65, &[t_ptr_ubo_v4, p, ubo_var, c_i0, u_consts[&idx]]);
        let v = s.id();
        s.emit(61, &[t_v4, v, p]);
        v
    };
    let v4_to_v3 = |s: &mut SpirvBuilder, v4: u32| -> u32 {
        let x = s.id();
        let y = s.id();
        let z = s.id();
        s.emit(81, &[t_f32, x, v4, 0]);
        s.emit(81, &[t_f32, y, v4, 1]);
        s.emit(81, &[t_f32, z, v4, 2]);
        let v3 = s.id();
        s.emit(80, &[t_v3, v3, x, y, z]);
        v3
    };
    let dot_v3 = |s: &mut SpirvBuilder, a: u32, b: u32| -> u32 {
        let d = s.id();
        s.emit(148, &[t_f32, d, a, b]); // OpDot
        d
    };
    let norm_v3 = |s: &mut SpirvBuilder, v: u32| -> u32 {
        let out = s.id();
        s.emit(12, &[t_v3, out, glsl, 69, v]); // GLSL Normalize = 69
        out
    };
    let fclamp = |s: &mut SpirvBuilder, x: u32, lo: u32, hi: u32| -> u32 {
        let r = s.id();
        s.emit(12, &[t_f32, r, glsl, GLSL_FCLAMP, x, lo, hi]);
        r
    };
    let fmax = |s: &mut SpirvBuilder, a: u32, b: u32| -> u32 {
        let r = s.id();
        s.emit(12, &[t_f32, r, glsl, GLSL_FMAX, a, b]);
        r
    };
    let fpow = |s: &mut SpirvBuilder, a: u32, b: u32| -> u32 {
        let r = s.id();
        s.emit(12, &[t_f32, r, glsl, GLSL_POW, a, b]);
        r
    };

    // ---- Function 1: fn_sky(dir: vec3) -> vec3 ----
    {
        s.emit(54, &[t_v3, fn_sky, 0, t_fn_sky]);
        let p_dir = s.id();
        s.emit(55, &[t_v3, p_dir]);
        let lbl = s.id();
        s.emit(248, &[lbl]);

        let dir_y = s.id();
        s.emit(81, &[t_f32, dir_y, p_dir, 1]);
        let t = fclamp(&mut s, dir_y, f_val(0.0), f_val(1.0));
        let ubo11 = ld_ubo(&mut s, 11);
        let hor = v4_to_v3(&mut s, ubo11);
        let ubo12 = ld_ubo(&mut s, 12);
        let zen = v4_to_v3(&mut s, ubo12);
        let diff_hz = s.id();
        s.emit(131, &[t_v3, diff_hz, zen, hor]);
        let scaled = s.id();
        s.emit(142, &[t_v3, scaled, diff_hz, t]); // OpVectorTimesScalar
        let mix_sky = s.id();
        s.emit(129, &[t_v3, mix_sky, hor, scaled]);

        let ubo9 = ld_ubo(&mut s, 9);
        let sun_dir = v4_to_v3(&mut s, ubo9);
        let ubo10 = ld_ubo(&mut s, 10);
        let sun_col = v4_to_v3(&mut s, ubo10);
        let d_raw = dot_v3(&mut s, p_dir, sun_dir);
        let sdot = fmax(&mut s, d_raw, f_val(0.0));
        let p48 = fpow(&mut s, sdot, f_val(48.0));
        let p6 = fpow(&mut s, sdot, f_val(6.0));
        let g0 = s.id();
        s.emit(133, &[t_f32, g0, p48, f_val(1.35)]);
        let g1 = s.id();
        s.emit(133, &[t_f32, g1, p6, f_val(0.12)]);
        let glow = s.id();
        s.emit(129, &[t_f32, glow, g0, g1]);
        let sun_glow = s.id();
        s.emit(142, &[t_v3, sun_glow, sun_col, glow]);
        let out = s.id();
        s.emit(129, &[t_v3, out, mix_sky, sun_glow]);
        s.emit(254, &[out]); // OpReturnValue
        s.emit(56, &[]);
    }

    // ---- Function 2: fn_shadow(origin: vec3, dir: vec3) -> f32 ----
    {
        s.emit(54, &[t_f32, fn_shadow, 0, t_fn_shadow]);
        let p_ro = s.id();
        let p_rd = s.id();
        s.emit(55, &[t_v3, p_ro]);
        s.emit(55, &[t_v3, p_rd]);
        let lbl_entry = s.id();
        s.emit(248, &[lbl_entry]);
        let rq = s.id();
        s.emit(59, &[t_ptr_fn_rq, rq, 7]); // Function variable MUST be in entry block!
        let accel = s.id();
        s.emit(61, &[t_accel, accel, tlas_var]);
        s.emit(
            4473,
            &[
                rq,
                accel,
                u_consts[&0x05],
                u_consts[&0xFF],
                p_ro,
                f_val(0.001),
                p_rd,
                f_val(80.0),
            ],
        );
        let lbl_head = s.id();
        let lbl_body = s.id();
        let lbl_merge = s.id();
        let lbl_cont = s.id();
        s.emit(249, &[lbl_head]);
        s.emit(248, &[lbl_head]);
        let proc = s.id();
        s.emit(4477, &[t_bool, proc, rq]);
        s.emit(246, &[lbl_merge, lbl_cont, 0]);
        s.emit(250, &[proc, lbl_body, lbl_merge]);
        s.emit(248, &[lbl_body]);
        s.emit(249, &[lbl_cont]);
        s.emit(248, &[lbl_cont]);
        s.emit(249, &[lbl_head]);
        s.emit(248, &[lbl_merge]);
        let itype = s.id();
        s.emit(4479, &[t_u32, itype, rq, u_consts[&1]]);
        let missed = s.id();
        s.emit(170, &[t_bool, missed, itype, u_consts[&0]]);
        let vis = s.id();
        s.emit(169, &[t_f32, vis, missed, f_val(1.0), f_val(0.0)]);
        s.emit(254, &[vis]);
        s.emit(56, &[]);
    }

    // ---- Function 3: fn_shade(pos, n, view_dir, albedo, rough, metal, emissive, sun_vis, is_floor) -> vec3 ----
    {
        s.emit(54, &[t_v3, fn_shade, 0, t_fn_shade]);
        let p_pos = s.id();
        let p_n = s.id();
        let p_v = s.id();
        let p_alb = s.id();
        let p_rough = s.id();
        let p_metal = s.id();
        let p_emis = s.id();
        let p_vis = s.id();
        let p_is_floor = s.id();
        for p in [
            (t_v3, p_pos),
            (t_v3, p_n),
            (t_v3, p_v),
            (t_v3, p_alb),
            (t_f32, p_rough),
            (t_f32, p_metal),
            (t_f32, p_emis),
            (t_f32, p_vis),
            (t_u32, p_is_floor),
        ] {
            s.emit(55, &[p.0, p.1]);
        }
        let lbl_e = s.id();
        s.emit(248, &[lbl_e]);

        // Floor checker modulation
        let px = s.id();
        let pz = s.id();
        s.emit(81, &[t_f32, px, p_pos, 0]);
        s.emit(81, &[t_f32, pz, p_pos, 2]);
        let px_s = s.id();
        let pz_s = s.id();
        s.emit(133, &[t_f32, px_s, px, f_val(0.75)]);
        s.emit(133, &[t_f32, pz_s, pz, f_val(0.75)]);
        let fx = s.id();
        let fz = s.id();
        s.emit(12, &[t_f32, fx, glsl, GLSL_FLOOR, px_s]);
        s.emit(12, &[t_f32, fz, glsl, GLSL_FLOOR, pz_s]);
        let sum_f = s.id();
        s.emit(129, &[t_f32, sum_f, fx, fz]);
        let half_s = s.id();
        s.emit(133, &[t_f32, half_s, sum_f, f_val(0.5)]);
        let fl_half = s.id();
        s.emit(12, &[t_f32, fl_half, glsl, GLSL_FLOOR, half_s]);
        let two_fl = s.id();
        s.emit(133, &[t_f32, two_fl, fl_half, f_val(2.0)]);
        let parity = s.id();
        s.emit(131, &[t_f32, parity, sum_f, two_fl]);
        let odd_b = s.id();
        s.emit(186, &[t_bool, odd_b, parity, f_val(0.5)]);
        let chk_scale = s.id();
        s.emit(169, &[t_f32, chk_scale, odd_b, f_val(1.18), f_val(0.72)]);
        let is_fl_b = s.id();
        s.emit(171, &[t_bool, is_fl_b, p_is_floor, u_consts[&0]]); // OpINotEqual
        let alb_scale = s.id();
        s.emit(169, &[t_f32, alb_scale, is_fl_b, chk_scale, f_val(1.0)]);
        let albedo = s.id();
        s.emit(142, &[t_v3, albedo, p_alb, alb_scale]);

        let ubo9 = ld_ubo(&mut s, 9);
        let sun_dir = v4_to_v3(&mut s, ubo9);
        let ubo10 = ld_ubo(&mut s, 10);
        let sun_col = v4_to_v3(&mut s, ubo10);
        let ndotl_raw = dot_v3(&mut s, p_n, sun_dir);
        let ndotl = fmax(&mut s, ndotl_raw, f_val(0.0));

        let hv_sum = s.id();
        s.emit(129, &[t_v3, hv_sum, sun_dir, p_v]);
        let h = norm_v3(&mut s, hv_sum);
        let ndoth_raw = dot_v3(&mut s, p_n, h);
        let ndoth = fmax(&mut s, ndoth_raw, f_val(0.0));
        let one_m_r = s.id();
        s.emit(131, &[t_f32, one_m_r, f_val(1.0), p_rough]);
        let r96 = s.id();
        s.emit(133, &[t_f32, r96, one_m_r, f_val(96.0)]);
        let spec_pow = s.id();
        s.emit(129, &[t_f32, spec_pow, f_val(8.0), r96]);
        let ndh_p = fpow(&mut s, ndoth, spec_pow);
        let m55 = s.id();
        s.emit(133, &[t_f32, m55, p_metal, f_val(0.55)]);
        let spec_w = s.id();
        s.emit(129, &[t_f32, spec_w, f_val(0.15), m55]);
        let spec = s.id();
        s.emit(133, &[t_f32, spec, ndh_p, spec_w]);

        let m65 = s.id();
        s.emit(133, &[t_f32, m65, p_metal, f_val(0.65)]);
        let diff_m = s.id();
        s.emit(131, &[t_f32, diff_m, f_val(1.0), m65]);
        let diff_nl = s.id();
        s.emit(133, &[t_f32, diff_nl, diff_m, ndotl]);
        let diff_scale = s.id();
        s.emit(133, &[t_f32, diff_scale, diff_nl, p_vis]);

        let ny = s.id();
        s.emit(81, &[t_f32, ny, p_n, 1]);
        let ny_half = s.id();
        s.emit(133, &[t_f32, ny_half, ny, f_val(0.5)]);
        let sky_hemi = s.id();
        s.emit(129, &[t_f32, sky_hemi, f_val(0.5), ny_half]);

        let amb_base = s.id();
        s.emit(80, &[t_v3, amb_base, f_val(0.11), f_val(0.13), f_val(0.18)]);
        let amb_sky_k = s.id();
        s.emit(
            80,
            &[t_v3, amb_sky_k, f_val(0.14), f_val(0.16), f_val(0.22)],
        );
        let amb_sky = s.id();
        s.emit(142, &[t_v3, amb_sky, amb_sky_k, sky_hemi]);
        let amb_tint = s.id();
        s.emit(129, &[t_v3, amb_tint, amb_base, amb_sky]);
        let amb = s.id();
        s.emit(133, &[t_v3, amb, amb_tint, albedo]);

        let alb_sun = s.id();
        s.emit(133, &[t_v3, alb_sun, albedo, sun_col]);
        let diff_term = s.id();
        s.emit(142, &[t_v3, diff_term, alb_sun, diff_scale]);

        let c_025_v3 = s.id();
        s.emit(80, &[t_v3, c_025_v3, f_val(0.25), f_val(0.25), f_val(0.25)]);
        let alb_075 = s.id();
        s.emit(142, &[t_v3, alb_075, albedo, f_val(0.75)]);
        let spec_tint = s.id();
        s.emit(129, &[t_v3, spec_tint, c_025_v3, alb_075]);
        let spec_sun = s.id();
        s.emit(133, &[t_v3, spec_sun, spec_tint, sun_col]);
        let spec_s = s.id();
        s.emit(133, &[t_f32, spec_s, spec, p_vis]);
        let spec_term = s.id();
        s.emit(142, &[t_v3, spec_term, spec_sun, spec_s]);

        let emis_term = s.id();
        s.emit(142, &[t_v3, emis_term, albedo, p_emis]);

        let s01 = s.id();
        let s23 = s.id();
        let total = s.id();
        s.emit(129, &[t_v3, s01, amb, diff_term]);
        s.emit(129, &[t_v3, s23, spec_term, emis_term]);
        s.emit(129, &[t_v3, total, s01, s23]);
        s.emit(254, &[total]);
        s.emit(56, &[]);
    }

    // ---- Main Compute Function ----
    {
        s.emit(54, &[t_void, main_id, 0, t_fn_void]);
        let lbl_entry = s.id();
        s.emit(248, &[lbl_entry]);

        // Function-scope variables MUST precede all instructions in entry block
        let rq_refl = s.id();
        s.emit(59, &[t_ptr_fn_rq, rq_refl, 7]);
        let var_hdr = s.id();
        s.emit(59, &[t_ptr_fn_v3, var_hdr, 7]);
        let var_refl_col = s.id();
        s.emit(59, &[t_ptr_fn_v3, var_refl_col, 7]);

        let gid = s.id();
        s.emit(61, &[t_v3u, gid, gid_var]);
        let gx = s.id();
        let gy = s.id();
        s.emit(81, &[t_u32, gx, gid, 0]);
        s.emit(81, &[t_u32, gy, gid, 1]);

        let cam_w = ld_ubo(&mut s, 8);
        let sun_h = ld_ubo(&mut s, 9);
        let w_f = s.id();
        let h_f = s.id();
        s.emit(81, &[t_f32, w_f, cam_w, 3]);
        s.emit(81, &[t_f32, h_f, sun_h, 3]);
        let w_u = s.id();
        let h_u = s.id();
        s.emit(109, &[t_u32, w_u, w_f]);
        s.emit(109, &[t_u32, h_u, h_f]);

        let in_x = s.id();
        let in_y = s.id();
        let in_bounds = s.id();
        s.emit(176, &[t_bool, in_x, gx, w_u]);
        s.emit(176, &[t_bool, in_y, gy, h_u]);
        s.emit(167, &[t_bool, in_bounds, in_x, in_y]);

        let lbl_run = s.id();
        let lbl_done = s.id();
        s.emit(247, &[lbl_done, 0]);
        s.emit(250, &[in_bounds, lbl_run, lbl_done]);

        s.emit(248, &[lbl_run]);
        let gx_f = s.id();
        let gy_f = s.id();
        s.emit(112, &[t_f32, gx_f, gx]);
        s.emit(112, &[t_f32, gy_f, gy]);
        let cx = s.id();
        let cy = s.id();
        s.emit(129, &[t_f32, cx, gx_f, f_val(0.5)]);
        s.emit(129, &[t_f32, cy, gy_f, f_val(0.5)]);
        let u_uv = s.id();
        let v_uv = s.id();
        s.emit(136, &[t_f32, u_uv, cx, w_f]);
        s.emit(136, &[t_f32, v_uv, cy, h_f]);
        let uv = s.id();
        s.emit(80, &[t_v2, uv, u_uv, v_uv]);

        // Reconstruct primary camera ray from inv_vp (ubo[4..8])
        let u2 = s.id();
        let v2 = s.id();
        s.emit(133, &[t_f32, u2, u_uv, f_val(2.0)]);
        s.emit(133, &[t_f32, v2, v_uv, f_val(2.0)]);
        let ndc_x = s.id();
        let ndc_y = s.id();
        s.emit(131, &[t_f32, ndc_x, u2, f_val(1.0)]);
        s.emit(131, &[t_f32, ndc_y, v2, f_val(1.0)]);

        let mut ivp = [0u32; 4];
        for (i, slot) in ivp.iter_mut().enumerate() {
            *slot = ld_ubo(&mut s, 4 + i as u32);
        }
        let mul_inv_vp = |s: &mut SpirvBuilder, z_val: u32| -> u32 {
            let t0 = s.id();
            let t1 = s.id();
            let t2 = s.id();
            let t3 = s.id();
            s.emit(142, &[t_v4, t0, ivp[0], ndc_x]);
            s.emit(142, &[t_v4, t1, ivp[1], ndc_y]);
            s.emit(142, &[t_v4, t2, ivp[2], z_val]);
            s.emit(142, &[t_v4, t3, ivp[3], f_val(1.0)]);
            let s01 = s.id();
            let s23 = s.id();
            let p4 = s.id();
            s.emit(129, &[t_v4, s01, t0, t1]);
            s.emit(129, &[t_v4, s23, t2, t3]);
            s.emit(129, &[t_v4, p4, s01, s23]);
            let pw = s.id();
            s.emit(81, &[t_f32, pw, p4, 3]);
            let p3 = v4_to_v3(s, p4);
            let inv_w = s.id();
            s.emit(136, &[t_f32, inv_w, f_val(1.0), pw]);
            let out3 = s.id();
            s.emit(142, &[t_v3, out3, p3, inv_w]);
            out3
        };
        let wn = mul_inv_vp(&mut s, f_val(0.0));
        let wf = mul_inv_vp(&mut s, f_val(1.0));
        let rd_raw = s.id();
        s.emit(131, &[t_v3, rd_raw, wf, wn]);
        let rd = norm_v3(&mut s, rd_raw);

        // Sample G-buffer g_normal_id (binding 2) & g_world_pos (binding 3)
        let img_ni = s.id();
        let img_wp = s.id();
        let samp = s.id();
        let si_ni = s.id();
        let si_wp = s.id();
        s.emit(61, &[t_img, img_ni, img_ni_var]);
        s.emit(61, &[t_img, img_wp, img_wp_var]);
        s.emit(61, &[t_samp, samp, samp_var]);
        s.emit(86, &[t_simg, si_ni, img_ni, samp]);
        s.emit(86, &[t_simg, si_wp, img_wp, samp]);
        let g_ni = s.id();
        let g_wp = s.id();
        s.emit(88, &[t_v4, g_ni, si_ni, uv, 0x2, f_val(0.0)]);
        s.emit(88, &[t_v4, g_wp, si_wp, uv, 0x2, f_val(0.0)]);

        let inst_plus_1 = s.id();
        s.emit(81, &[t_f32, inst_plus_1, g_ni, 3]);
        let has_hit = s.id();
        s.emit(186, &[t_bool, has_hit, inst_plus_1, f_val(0.5)]);

        let lbl_hit = s.id();
        let lbl_miss = s.id();
        let lbl_after_hit = s.id();
        s.emit(247, &[lbl_after_hit, 0]);
        s.emit(250, &[has_hit, lbl_hit, lbl_miss]);

        // Miss: Sky
        s.emit(248, &[lbl_miss]);
        let sky_col = s.id();
        s.emit(57, &[t_v3, sky_col, fn_sky, rd]);
        s.emit(62, &[var_hdr, sky_col]);
        s.emit(249, &[lbl_after_hit]);

        // Surface Hit: Shadow Ray + Shading + 1-Bounce RT Reflection
        s.emit(248, &[lbl_hit]);
        let inst_r = s.id();
        s.emit(12, &[t_f32, inst_r, glsl, GLSL_ROUND, inst_plus_1]);
        let inst_u1 = s.id();
        s.emit(109, &[t_u32, inst_u1, inst_r]);
        let inst_id = s.id();
        s.emit(130, &[t_u32, inst_id, inst_u1, u_consts[&1]]);

        // Load instance record (16 floats per instance)
        let ld_inst_f = |s: &mut SpirvBuilder, base_idx: u32, off: u32| -> u32 {
            let idx = s.id();
            s.emit(128, &[t_u32, idx, base_idx, u_consts[&off]]);
            let p = s.id();
            s.emit(65, &[t_ptr_sb_f, p, inst_var, c_i0, idx]);
            let v = s.id();
            s.emit(61, &[t_f32, v, p]);
            v
        };
        let base_p = s.id();
        s.emit(132, &[t_u32, base_p, inst_id, u_consts[&16]]);
        let p_emis = ld_inst_f(&mut s, base_p, 7);
        let p_metal = ld_inst_f(&mut s, base_p, 11);
        let p_alb_r = ld_inst_f(&mut s, base_p, 12);
        let p_alb_g = ld_inst_f(&mut s, base_p, 13);
        let p_alb_b = ld_inst_f(&mut s, base_p, 14);
        let p_rough = ld_inst_f(&mut s, base_p, 15);
        let p_albedo = s.id();
        s.emit(80, &[t_v3, p_albedo, p_alb_r, p_alb_g, p_alb_b]);

        let pos = v4_to_v3(&mut s, g_wp);
        let n_raw = v4_to_v3(&mut s, g_ni);
        let n = norm_v3(&mut s, n_raw);
        let view_dir = s.id();
        s.emit(127, &[t_v3, view_dir, rd]); // OpFNegate = 127

        let ubo9_m = ld_ubo(&mut s, 9);
        let sun_dir = v4_to_v3(&mut s, ubo9_m);
        let bias_n = s.id();
        s.emit(142, &[t_v3, bias_n, n, f_val(0.02)]);
        let sh_ro = s.id();
        s.emit(129, &[t_v3, sh_ro, pos, bias_n]);
        let sun_vis = s.id();
        s.emit(57, &[t_f32, sun_vis, fn_shadow, sh_ro, sun_dir]);

        // Atomic stats[0] += 1 if sun_vis < 0.5
        let in_sh_b = s.id();
        s.emit(184, &[t_bool, in_sh_b, sun_vis, f_val(0.5)]);
        let lbl_sh_stat = s.id();
        let lbl_after_sh_stat = s.id();
        s.emit(247, &[lbl_after_sh_stat, 0]);
        s.emit(250, &[in_sh_b, lbl_sh_stat, lbl_after_sh_stat]);
        s.emit(248, &[lbl_sh_stat]);
        let p_st0 = s.id();
        s.emit(65, &[t_ptr_sb_u, p_st0, stats_var, c_i0, u_consts[&0]]);
        let _old0 = s.id();
        s.emit(
            234,
            &[
                t_u32,
                _old0,
                p_st0,
                u_consts[&1],
                u_consts[&0],
                u_consts[&1],
            ],
        );
        s.emit(249, &[lbl_after_sh_stat]);
        s.emit(248, &[lbl_after_sh_stat]);

        let is_floor_b = s.id();
        s.emit(170, &[t_bool, is_floor_b, inst_id, u_consts[&0]]);
        let is_floor_u = s.id();
        s.emit(
            169,
            &[t_u32, is_floor_u, is_floor_b, u_consts[&1], u_consts[&0]],
        );

        let direct_col = s.id();
        s.emit(
            57,
            &[
                t_v3, direct_col, fn_shade, pos, n, view_dir, p_albedo, p_rough, p_metal, p_emis,
                sun_vis, is_floor_u,
            ],
        );

        // 1-bounce reflection check: metallic > 0.25 || rough < 0.40
        let refl_m = s.id();
        let refl_r = s.id();
        let do_refl = s.id();
        s.emit(186, &[t_bool, refl_m, p_metal, f_val(0.25)]);
        s.emit(184, &[t_bool, refl_r, p_rough, f_val(0.40)]);
        s.emit(166, &[t_bool, do_refl, refl_m, refl_r]); // OpLogicalOr = 166

        let lbl_refl = s.id();
        let lbl_no_refl = s.id();
        let lbl_after_refl = s.id();
        s.emit(247, &[lbl_after_refl, 0]);
        s.emit(250, &[do_refl, lbl_refl, lbl_no_refl]);

        s.emit(248, &[lbl_no_refl]);
        s.emit(62, &[var_hdr, direct_col]);
        s.emit(249, &[lbl_after_refl]);

        s.emit(248, &[lbl_refl]);
        let rdn = dot_v3(&mut s, rd, n);
        let two_rdn = s.id();
        s.emit(133, &[t_f32, two_rdn, rdn, f_val(2.0)]);
        let n_scaled = s.id();
        s.emit(142, &[t_v3, n_scaled, n, two_rdn]);
        let r_dir_raw = s.id();
        s.emit(131, &[t_v3, r_dir_raw, rd, n_scaled]);
        let r_dir = norm_v3(&mut s, r_dir_raw);

        let accel2 = s.id();
        s.emit(61, &[t_accel, accel2, tlas_var]);
        s.emit(
            4473,
            &[
                rq_refl,
                accel2,
                u_consts[&0x01],
                u_consts[&0xFF],
                sh_ro,
                f_val(0.001),
                r_dir,
                f_val(80.0),
            ],
        );
        let lbl_rh = s.id();
        let lbl_rb = s.id();
        let lbl_rm = s.id();
        let lbl_rc = s.id();
        s.emit(249, &[lbl_rh]);
        s.emit(248, &[lbl_rh]);
        let r_proc = s.id();
        s.emit(4477, &[t_bool, r_proc, rq_refl]);
        s.emit(246, &[lbl_rm, lbl_rc, 0]);
        s.emit(250, &[r_proc, lbl_rb, lbl_rm]);
        s.emit(248, &[lbl_rb]);
        s.emit(249, &[lbl_rc]);
        s.emit(248, &[lbl_rc]);
        s.emit(249, &[lbl_rh]);
        s.emit(248, &[lbl_rm]);

        let r_itype = s.id();
        s.emit(4479, &[t_u32, r_itype, rq_refl, u_consts[&1]]);
        let r_hit_b = s.id();
        s.emit(171, &[t_bool, r_hit_b, r_itype, u_consts[&0]]);

        let lbl_rhit = s.id();
        let lbl_rmiss = s.id();
        let lbl_after_rhit = s.id();
        s.emit(247, &[lbl_after_rhit, 0]);
        s.emit(250, &[r_hit_b, lbl_rhit, lbl_rmiss]);

        s.emit(248, &[lbl_rmiss]);
        let r_sky = s.id();
        s.emit(57, &[t_v3, r_sky, fn_sky, r_dir]);
        s.emit(62, &[var_refl_col, r_sky]);
        s.emit(249, &[lbl_after_rhit]);

        s.emit(248, &[lbl_rhit]);
        // stats[1] += 1 (reflection hit)
        let p_st1 = s.id();
        s.emit(65, &[t_ptr_sb_u, p_st1, stats_var, c_i0, u_consts[&1]]);
        let _old1 = s.id();
        s.emit(
            234,
            &[
                t_u32,
                _old1,
                p_st1,
                u_consts[&1],
                u_consts[&0],
                u_consts[&1],
            ],
        );

        let hit_t = s.id();
        s.emit(6018, &[t_f32, hit_t, rq_refl, u_consts[&1]]);
        let r_inst = s.id();
        s.emit(6019, &[t_u32, r_inst, rq_refl, u_consts[&1]]); // OpRayQueryGetIntersectionInstanceCustomIndexKHR
        let r_prim = s.id();
        s.emit(6023, &[t_u32, r_prim, rq_refl, u_consts[&1]]); // OpRayQueryGetIntersectionPrimitiveIndexKHR

        // stats[2] += 1 if r_inst == OFFSCREEN_ARCH_ID
        let is_arch = s.id();
        s.emit(
            170,
            &[
                t_bool,
                is_arch,
                r_inst,
                u_consts[&(M7_RT_OFFSCREEN_ARCH_ID as u32)],
            ],
        );
        let lbl_arch_st = s.id();
        let lbl_after_arch_st = s.id();
        s.emit(247, &[lbl_after_arch_st, 0]);
        s.emit(250, &[is_arch, lbl_arch_st, lbl_after_arch_st]);
        s.emit(248, &[lbl_arch_st]);
        let p_st2 = s.id();
        s.emit(65, &[t_ptr_sb_u, p_st2, stats_var, c_i0, u_consts[&2]]);
        let _old2 = s.id();
        s.emit(
            234,
            &[
                t_u32,
                _old2,
                p_st2,
                u_consts[&1],
                u_consts[&0],
                u_consts[&1],
            ],
        );
        s.emit(249, &[lbl_after_arch_st]);
        s.emit(248, &[lbl_after_arch_st]);

        // Load hit instance data
        let r_base = s.id();
        s.emit(132, &[t_u32, r_base, r_inst, u_consts[&16]]);
        let mut r_vals = [0u32; 16];
        for (k, slot) in r_vals.iter_mut().enumerate() {
            *slot = ld_inst_f(&mut s, r_base, k as u32);
        }
        let tri_base_f = r_vals[3];
        let tri_base_r = s.id();
        s.emit(12, &[t_f32, tri_base_r, glsl, GLSL_ROUND, tri_base_f]);
        let tri_base_u = s.id();
        s.emit(109, &[t_u32, tri_base_u, tri_base_r]);
        let tri_idx = s.id();
        s.emit(128, &[t_u32, tri_idx, tri_base_u, r_prim]);
        let n_off = s.id();
        s.emit(132, &[t_u32, n_off, tri_idx, u_consts[&4]]);

        let ld_norm_f = |s: &mut SpirvBuilder, off: u32| -> u32 {
            let idx = s.id();
            s.emit(128, &[t_u32, idx, n_off, u_consts[&off]]);
            let p = s.id();
            s.emit(65, &[t_ptr_sb_f, p, norm_var, c_i0, idx]);
            let v = s.id();
            s.emit(61, &[t_f32, v, p]);
            v
        };
        let lnx = ld_norm_f(&mut s, 0);
        let lny = ld_norm_f(&mut s, 1);
        let lnz = ld_norm_f(&mut s, 2);
        let ln_v3 = s.id();
        s.emit(80, &[t_v3, ln_v3, lnx, lny, lnz]);
        let nr0 = s.id();
        let nr1 = s.id();
        let nr2 = s.id();
        s.emit(80, &[t_v3, nr0, r_vals[0], r_vals[1], r_vals[2]]);
        s.emit(80, &[t_v3, nr1, r_vals[4], r_vals[5], r_vals[6]]);
        s.emit(80, &[t_v3, nr2, r_vals[8], r_vals[9], r_vals[10]]);
        let wnx = dot_v3(&mut s, nr0, ln_v3);
        let wny = dot_v3(&mut s, nr1, ln_v3);
        let wnz = dot_v3(&mut s, nr2, ln_v3);
        let rn_raw = s.id();
        s.emit(80, &[t_v3, rn_raw, wnx, wny, wnz]);
        let r_n = norm_v3(&mut s, rn_raw);

        let r_step = s.id();
        s.emit(142, &[t_v3, r_step, r_dir, hit_t]);
        let r_pos = s.id();
        s.emit(129, &[t_v3, r_pos, sh_ro, r_step]);

        let r_emis = r_vals[7];
        let r_metal = r_vals[11];
        let r_alb = s.id();
        s.emit(80, &[t_v3, r_alb, r_vals[12], r_vals[13], r_vals[14]]);
        let r_rough = r_vals[15];

        let r_emis_b = s.id();
        s.emit(186, &[t_bool, r_emis_b, r_emis, f_val(0.5)]);
        let r_sh_bias = s.id();
        s.emit(142, &[t_v3, r_sh_bias, r_n, f_val(0.02)]);
        let r_sh_ro = s.id();
        s.emit(129, &[t_v3, r_sh_ro, r_pos, r_sh_bias]);
        // Only trace reflection shadow ray if not emissive
        let lbl_rsh = s.id();
        let lbl_rsh_skip = s.id();
        let lbl_rsh_merge = s.id();
        s.emit(247, &[lbl_rsh_merge, 0]);
        s.emit(250, &[r_emis_b, lbl_rsh_skip, lbl_rsh]);
        s.emit(248, &[lbl_rsh_skip]);
        s.emit(249, &[lbl_rsh_merge]);
        s.emit(248, &[lbl_rsh]);
        let r_vis_traced = s.id();
        s.emit(57, &[t_f32, r_vis_traced, fn_shadow, r_sh_ro, sun_dir]);
        s.emit(249, &[lbl_rsh_merge]);
        s.emit(248, &[lbl_rsh_merge]);
        let r_vis = s.id();
        s.emit(
            245,
            &[
                t_f32,
                r_vis,
                f_val(1.0),
                lbl_rsh_skip,
                r_vis_traced,
                lbl_rsh,
            ],
        );

        let r_view = s.id();
        s.emit(127, &[t_v3, r_view, r_dir]);
        let r_is_fl_b = s.id();
        s.emit(170, &[t_bool, r_is_fl_b, r_inst, u_consts[&0]]);
        let r_is_fl_u = s.id();
        s.emit(
            169,
            &[t_u32, r_is_fl_u, r_is_fl_b, u_consts[&1], u_consts[&0]],
        );
        let r_shaded = s.id();
        s.emit(
            57,
            &[
                t_v3, r_shaded, fn_shade, r_pos, r_n, r_view, r_alb, r_rough, r_metal, r_emis,
                r_vis, r_is_fl_u,
            ],
        );
        s.emit(62, &[var_refl_col, r_shaded]);
        s.emit(249, &[lbl_after_rhit]);

        s.emit(248, &[lbl_after_rhit]);
        let refl_col = s.id();
        s.emit(61, &[t_v3, refl_col, var_refl_col]);
        // Fresnel weight matching CPU oracle
        let is_mono_b = s.id();
        s.emit(170, &[t_bool, is_mono_b, inst_id, u_consts[&1]]);
        let f0_other_m = s.id();
        s.emit(133, &[t_f32, f0_other_m, p_metal, f_val(0.55)]);
        let f0_other = s.id();
        s.emit(129, &[t_f32, f0_other, f_val(0.15), f0_other_m]);
        let f0_fl_or_o = s.id();
        s.emit(169, &[t_f32, f0_fl_or_o, is_floor_b, f_val(0.48), f0_other]);
        let f0 = s.id();
        s.emit(169, &[t_f32, f0, is_mono_b, f_val(0.82), f0_fl_or_o]);

        let ndotv_raw = dot_v3(&mut s, n, view_dir);
        let ndotv = fmax(&mut s, ndotv_raw, f_val(0.0));
        let one_m_nv = s.id();
        s.emit(131, &[t_f32, one_m_nv, f_val(1.0), ndotv]);
        let sch_p = fpow(&mut s, one_m_nv, f_val(5.0));
        let one_m_f0 = s.id();
        s.emit(131, &[t_f32, one_m_f0, f_val(1.0), f0]);
        let sch_t = s.id();
        s.emit(133, &[t_f32, sch_t, one_m_f0, sch_p]);
        let sch = s.id();
        s.emit(129, &[t_f32, sch, f0, sch_t]);
        let one_m_rough = s.id();
        s.emit(131, &[t_f32, one_m_rough, f_val(1.0), p_rough]);
        let fresnel = s.id();
        s.emit(133, &[t_f32, fresnel, sch, one_m_rough]);

        let f72 = s.id();
        s.emit(133, &[t_f32, f72, fresnel, f_val(0.72)]);
        let dir_w = s.id();
        s.emit(131, &[t_f32, dir_w, f_val(1.0), f72]);
        let dir_part = s.id();
        s.emit(142, &[t_v3, dir_part, direct_col, dir_w]);
        let refl_part = s.id();
        s.emit(142, &[t_v3, refl_part, refl_col, fresnel]);
        let combined = s.id();
        s.emit(129, &[t_v3, combined, dir_part, refl_part]);
        s.emit(62, &[var_hdr, combined]);
        s.emit(249, &[lbl_after_refl]);

        s.emit(248, &[lbl_after_refl]);
        s.emit(249, &[lbl_after_hit]);

        // ACES Filmic + sRGB + NaN/Inf check + pack RGBA8 into out_rgba8[gy * w + gx]
        s.emit(248, &[lbl_after_hit]);
        let hdr_final = s.id();
        s.emit(61, &[t_v3, hdr_final, var_hdr]);
        // Check each channel for NaN (OpIsNan = 156) or Inf (OpIsInf = 157)
        let mut bad_any: Option<u32> = None;
        for c in 0..3u32 {
            let xc = s.id();
            s.emit(81, &[t_f32, xc, hdr_final, c]);
            let isn = s.id();
            let isi = s.id();
            let bad_c = s.id();
            s.emit(156, &[t_bool, isn, xc]);
            s.emit(157, &[t_bool, isi, xc]);
            s.emit(166, &[t_bool, bad_c, isn, isi]);
            bad_any = Some(match bad_any {
                None => bad_c,
                Some(prev) => {
                    let comb = s.id();
                    s.emit(166, &[t_bool, comb, prev, bad_c]);
                    comb
                }
            });
        }
        let lbl_nan_st = s.id();
        let lbl_after_nan = s.id();
        s.emit(247, &[lbl_after_nan, 0]);
        s.emit(250, &[bad_any.unwrap(), lbl_nan_st, lbl_after_nan]);
        s.emit(248, &[lbl_nan_st]);
        let p_st3 = s.id();
        s.emit(65, &[t_ptr_sb_u, p_st3, stats_var, c_i0, u_consts[&3]]);
        let _old3 = s.id();
        s.emit(
            234,
            &[
                t_u32,
                _old3,
                p_st3,
                u_consts[&1],
                u_consts[&0],
                u_consts[&1],
            ],
        );
        s.emit(249, &[lbl_after_nan]);
        s.emit(248, &[lbl_after_nan]);

        let mut ch_u8 = [0u32; 3];
        for (c, slot) in ch_u8.iter_mut().enumerate() {
            let x = s.id();
            s.emit(81, &[t_f32, x, hdr_final, c as u32]);
            let x251 = s.id();
            s.emit(133, &[t_f32, x251, x, f_val(2.51)]);
            let num_in = s.id();
            s.emit(129, &[t_f32, num_in, x251, f_val(0.03)]);
            let num = s.id();
            s.emit(133, &[t_f32, num, x, num_in]);
            let x243 = s.id();
            s.emit(133, &[t_f32, x243, x, f_val(2.43)]);
            let den_in = s.id();
            s.emit(129, &[t_f32, den_in, x243, f_val(0.59)]);
            let den_mul = s.id();
            s.emit(133, &[t_f32, den_mul, x, den_in]);
            let den = s.id();
            s.emit(129, &[t_f32, den, den_mul, f_val(0.14)]);
            let div = s.id();
            s.emit(136, &[t_f32, div, num, den]);
            let tm = fclamp(&mut s, div, f_val(0.0), f_val(1.0));
            let srgb = fpow(&mut s, tm, f_val(0.45454547));
            let sc = s.id();
            s.emit(133, &[t_f32, sc, srgb, f_val(255.0)]);
            let rounded = s.id();
            s.emit(129, &[t_f32, rounded, sc, f_val(0.5)]);
            let cl = fclamp(&mut s, rounded, f_val(0.0), f_val(255.0));
            *slot = s.id();
            s.emit(109, &[t_u32, *slot, cl]);
        }
        let g_sh = s.id();
        let b_sh = s.id();
        let a_sh = s.id();
        s.emit(196, &[t_u32, g_sh, ch_u8[1], u_consts[&8]]);
        s.emit(196, &[t_u32, b_sh, ch_u8[2], u_consts[&16]]);
        s.emit(196, &[t_u32, a_sh, u_consts[&0xFF], u_consts[&24]]);
        let rg = s.id();
        let ba = s.id();
        let packed = s.id();
        s.emit(197, &[t_u32, rg, ch_u8[0], g_sh]);
        s.emit(197, &[t_u32, ba, b_sh, a_sh]);
        s.emit(197, &[t_u32, packed, rg, ba]);

        let row_off = s.id();
        let pix_idx = s.id();
        s.emit(132, &[t_u32, row_off, gy, w_u]);
        s.emit(128, &[t_u32, pix_idx, row_off, gx]);
        let p_out = s.id();
        s.emit(65, &[t_ptr_sb_u, p_out, out_var, c_i0, pix_idx]);
        s.emit(62, &[p_out, packed]);

        s.emit(249, &[lbl_done]);
        s.emit(248, &[lbl_done]);
        s.emit(253, &[]);
        s.emit(56, &[]);
    }

    s.finish()
}

// ============================================================================
// Vulkan Resource Helpers & Live Hardware Execution
// ============================================================================

pub(crate) struct GpuImg {
    pub(crate) image: VkImage,
    pub(crate) memory: VkDeviceMemory,
    pub(crate) view: VkImageView,
}

pub(crate) unsafe fn create_rt_img(
    vk_dev: &VulkanDevice,
    width: u32,
    height: u32,
    format: u32,
    usage: VkFlags,
    aspect: VkFlags,
) -> Result<GpuImg, AlError> {
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();
    let info = VkImageCreateInfo {
        s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        image_type: VK_IMAGE_TYPE_2D,
        format,
        extent: [width, height, 1],
        mip_levels: 1,
        array_layers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_OPTIMAL,
        usage,
        sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
        queue_family_index_count: 0,
        p_queue_family_indices: ptr::null(),
        initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut image = VK_NULL_HANDLE;
    let res = (dfns.create_image)(dev, &info, ptr::null(), &mut image);
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::rt_hybrid",
            format!("vkCreateImage failed: {res}"),
        ));
    }
    let mut req: VkMemoryRequirements = zeroed();
    (dfns.get_image_memory_requirements)(dev, image, &mut req);
    let mem_ty = vk_dev
        .find_memory_type(req.memory_type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)
        .ok_or_else(|| {
            AlError::new(
                ErrorKind::BackendFailure,
                "rhi::rt_hybrid",
                "no DEVICE_LOCAL memory type for image",
            )
        })?;
    let alloc_info = VkMemoryAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        p_next: ptr::null(),
        allocation_size: req.size,
        memory_type_index: mem_ty,
    };
    let mut memory = VK_NULL_HANDLE;
    let res = (dfns.allocate_memory)(dev, &alloc_info, ptr::null(), &mut memory);
    if res != VK_SUCCESS {
        (dfns.destroy_image)(dev, image, ptr::null());
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::rt_hybrid",
            format!("vkAllocateMemory(image) failed: {res}"),
        ));
    }
    let res = (dfns.bind_image_memory)(dev, image, memory, 0);
    if res != VK_SUCCESS {
        (dfns.free_memory)(dev, memory, ptr::null());
        (dfns.destroy_image)(dev, image, ptr::null());
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::rt_hybrid",
            format!("vkBindImageMemory failed: {res}"),
        ));
    }
    let view = create_view_2d(vk_dev, image, format, aspect, 1)?;
    Ok(GpuImg {
        image,
        memory,
        view,
    })
}

pub(crate) unsafe fn create_bda_buf(
    vk_dev: &VulkanDevice,
    rt_fns: &RtHybridFns,
    size: u64,
    usage: VkFlags,
    mem_flags: VkFlags,
) -> Result<(VkBuffer, VkDeviceMemory, u64), AlError> {
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();
    let info = VkBufferCreateInfo {
        s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        size: size.max(16),
        usage: usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
        queue_family_index_count: 0,
        p_queue_family_indices: ptr::null(),
    };
    let mut buf = VK_NULL_HANDLE;
    let res = (dfns.create_buffer)(dev, &info, ptr::null(), &mut buf);
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::rt_hybrid",
            format!("vkCreateBuffer(BDA) failed: {res}"),
        ));
    }
    let mut req: VkMemoryRequirements = zeroed();
    (dfns.get_buffer_memory_requirements)(dev, buf, &mut req);
    let mem_ty = vk_dev
        .find_memory_type(req.memory_type_bits, mem_flags, mem_flags)
        .ok_or_else(|| {
            AlError::new(
                ErrorKind::BackendFailure,
                "rhi::rt_hybrid",
                "no suitable memory type for BDA buffer",
            )
        })?;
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
        memory_type_index: mem_ty,
    };
    let mut mem = VK_NULL_HANDLE;
    let res = (dfns.allocate_memory)(dev, &alloc_info, ptr::null(), &mut mem);
    if res != VK_SUCCESS {
        (dfns.destroy_buffer)(dev, buf, ptr::null());
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::rt_hybrid",
            format!("vkAllocateMemory(BDA) failed: {res}"),
        ));
    }
    let res = (dfns.bind_buffer_memory)(dev, buf, mem, 0);
    if res != VK_SUCCESS {
        (dfns.free_memory)(dev, mem, ptr::null());
        (dfns.destroy_buffer)(dev, buf, ptr::null());
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::rt_hybrid",
            format!("vkBindBufferMemory(BDA) failed: {res}"),
        ));
    }
    let addr_info = VkBufferDeviceAddressInfo {
        s_type: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        p_next: ptr::null(),
        buffer: buf,
    };
    let addr = (rt_fns.get_buffer_device_address)(dev, &addr_info);
    Ok((buf, mem, addr))
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn emit_img_barrier(
    vk_dev: &VulkanDevice,
    gfns: &GraphVkFns,
    cmd: VkCommandBuffer,
    image: VkImage,
    aspect: VkFlags,
    src_stage: u64,
    src_access: u64,
    dst_stage: u64,
    dst_access: u64,
    old_layout: u32,
    new_layout: u32,
) {
    let barrier = VkImageMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        p_next: ptr::null(),
        src_stage_mask: src_stage,
        src_access_mask: src_access,
        dst_stage_mask: dst_stage,
        dst_access_mask: dst_access,
        old_layout,
        new_layout,
        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
        image,
        subresource_range: VkImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        },
    };
    let dep = VkDependencyInfo {
        s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        p_next: ptr::null(),
        dependency_flags: 0,
        memory_barrier_count: 0,
        p_memory_barriers: ptr::null(),
        buffer_memory_barrier_count: 0,
        p_buffer_memory_barriers: ptr::null(),
        image_memory_barrier_count: 1,
        p_image_memory_barriers: &barrier,
    };
    let _ = vk_dev;
    (gfns.cmd_pipeline_barrier2)(cmd, &dep);
}

pub(crate) struct BlasGpuHolder {
    pub(crate) as_handle: VkAccelerationStructureKHR,
    pub(crate) as_buf: VkBuffer,
    pub(crate) as_mem: VkDeviceMemory,
    pub(crate) vb_up: VkBuffer,
    pub(crate) vb_up_mem: VkDeviceMemory,
    pub(crate) vb_gpu: VkBuffer,
    pub(crate) vb_gpu_mem: VkDeviceMemory,
    pub(crate) scratch_buf: VkBuffer,
    pub(crate) scratch_mem: VkDeviceMemory,
    pub(crate) device_addr: u64,
}

/// Executes the live `1280x720` Vulkan 1.4 Hybrid RT Shadows + 1-Bounce Reflections pipeline
/// on physical hardware and validates against [`reference_m7_rt_hybrid_cpu`].
#[allow(clippy::too_many_lines)]
pub fn execute_m7_rt_hybrid(
    vk_dev: &mut VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M7RtHybridRunResult, AlError> {
    let wall_t0 = Instant::now();
    if !vk_dev.supports_hardware_ray_query() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::rt_hybrid",
            "VK_KHR_acceleration_structure / VK_KHR_ray_query not supported on active device",
        ));
    }

    let width = M7_RT_WIDTH;
    let height = M7_RT_HEIGHT;
    let scene = build_m7_rt_hybrid_scene();
    let ubo = default_uniforms(width, height);

    let mut rg = RenderGraph::new();
    let res_ni = rg.add_color_image("g_normal_id", width, height);
    let res_wp = rg.add_color_image("g_world_pos", width, height);
    let res_depth = rg.add_depth_image("g_depth", width, height);
    let res_out = rg.add_buffer("out_rgba8", u64::from(width) * u64::from(height) * 4);

    let p1 = rg.add_pass(
        "pass1_gbuffer",
        PassKind::Graphics,
        Vec::new(),
        vec![
            PassResourceAccess {
                resource: res_ni,
                access: GraphAccessState::ColorAttachmentWrite,
            },
            PassResourceAccess {
                resource: res_wp,
                access: GraphAccessState::ColorAttachmentWrite,
            },
            PassResourceAccess {
                resource: res_depth,
                access: GraphAccessState::DepthAttachmentWrite,
            },
        ],
        Vec::new(),
    );
    let p2 = rg.add_pass(
        "pass2_rayquery_hybrid",
        PassKind::Compute,
        vec![
            PassResourceAccess {
                resource: res_ni,
                access: GraphAccessState::FragmentShaderRead,
            },
            PassResourceAccess {
                resource: res_wp,
                access: GraphAccessState::FragmentShaderRead,
            },
        ],
        vec![PassResourceAccess {
            resource: res_out,
            access: GraphAccessState::ComputeWrite,
        }],
        vec![p1],
    );
    let _p3 = rg.add_pass(
        "pass3_readback",
        PassKind::Transfer,
        vec![PassResourceAccess {
            resource: res_out,
            access: GraphAccessState::TransferSrc,
        }],
        Vec::new(),
        vec![p2],
    );
    let compiled_rg = rg.compile()?;

    let rt_fns = unsafe { RtHybridFns::load(vk_dev)? };
    let gfns = unsafe { GraphVkFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let fb_bytes = u64::from(width) * u64::from(height) * 4;
    let gpu_placed = allocator.alloc_placed(
        al_core::TelemetryMemoryClass::DeviceLocal,
        fb_bytes,
        4096,
        recorder,
    )?;

    let vs_spv = build_m7_rt_gbuffer_vert_spv();
    let fs_spv = build_m7_rt_gbuffer_frag_spv();
    let cs_spv = build_m7_rt_hybrid_comp_spv();

    let mut blas_holders: Vec<BlasGpuHolder> = Vec::new();
    let mut tlas: VkAccelerationStructureKHR = VK_NULL_HANDLE;
    let mut tlas_buf = VK_NULL_HANDLE;
    let mut tlas_mem = VK_NULL_HANDLE;
    let mut tlas_scratch_buf = VK_NULL_HANDLE;
    let mut tlas_scratch_mem = VK_NULL_HANDLE;
    let mut inst_up = VK_NULL_HANDLE;
    let mut inst_up_mem = VK_NULL_HANDLE;
    let mut inst_gpu = VK_NULL_HANDLE;
    let mut inst_gpu_mem = VK_NULL_HANDLE;

    let mut img_ni: Option<GpuImg> = None;
    let mut img_wp: Option<GpuImg> = None;
    let mut img_depth: Option<GpuImg> = None;
    let mut nearest_samp: VkSampler = VK_NULL_HANDLE;

    let mut ubo_buf = VK_NULL_HANDLE;
    let mut ubo_mem = VK_NULL_HANDLE;
    let mut vb_buf = VK_NULL_HANDLE;
    let mut vb_mem = VK_NULL_HANDLE;
    let mut ib_buf = VK_NULL_HANDLE;
    let mut ib_mem = VK_NULL_HANDLE;
    let mut inst_ssbo_buf = VK_NULL_HANDLE;
    let mut inst_ssbo_mem = VK_NULL_HANDLE;
    let mut norm_ssbo_buf = VK_NULL_HANDLE;
    let mut norm_ssbo_mem = VK_NULL_HANDLE;
    let mut out_buf = VK_NULL_HANDLE;
    let mut out_mem = VK_NULL_HANDLE;
    let mut out_rb = VK_NULL_HANDLE;
    let mut out_rb_mem = VK_NULL_HANDLE;
    let mut stats_buf = VK_NULL_HANDLE;
    let mut stats_mem = VK_NULL_HANDLE;
    let mut stats_zero_up = VK_NULL_HANDLE;
    let mut stats_zero_up_mem = VK_NULL_HANDLE;
    let mut stats_rb = VK_NULL_HANDLE;
    let mut stats_rb_mem = VK_NULL_HANDLE;

    let mut vs_mod = VK_NULL_HANDLE;
    let mut fs_mod = VK_NULL_HANDLE;
    let mut cs_mod = VK_NULL_HANDLE;
    let mut gfx_dsl: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut cmp_dsl: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut gfx_pl = VK_NULL_HANDLE;
    let mut cmp_pl = VK_NULL_HANDLE;
    let mut desc_pool = VK_NULL_HANDLE;
    let mut gfx_pipe = VK_NULL_HANDLE;
    let mut cmp_pipe = VK_NULL_HANDLE;

    let mut gpu_us = 0u128;

    let run_res = (|| -> Result<(Vec<u8>, [u32; 4]), AlError> {
        // 1. Build all 4 GPU BLAS meshes
        for mesh in &scene.blas_meshes {
            let vb_bytes: Vec<u8> = mesh
                .positions
                .iter()
                .flat_map(|p| [p[0].to_le_bytes(), p[1].to_le_bytes(), p[2].to_le_bytes()].concat())
                .collect();
            let vb_sz = vb_bytes.len() as u64;
            let (vb_up, vb_up_mem) = vk_dev.create_buffer_with_memory(
                vb_sz,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            )?;
            let (vb_gpu, vb_gpu_mem, vb_addr) = unsafe {
                create_bda_buf(
                    vk_dev,
                    &rt_fns,
                    vb_sz,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT
                        | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                )?
            };
            unsafe { upload_host_slice(vk_dev, vb_up_mem, &vb_bytes)? };

            let cmd = vk_dev.alloc_and_begin_cmd()?;
            unsafe {
                (dfns.cmd_copy_buffer)(cmd, vb_up, vb_gpu, 1, &[0, 0, vb_sz]);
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
            sub?;

            let tri_count = mesh.tri_normals.len() as u32;
            let tri_geom = VkAccelerationStructureGeometryKHR {
                s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                p_next: ptr::null(),
                geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                geometry: VkAccelerationStructureGeometryDataKHR {
                    triangles: VkAccelerationStructureGeometryTrianglesDataKHR {
                        s_type:
                            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                        p_next: ptr::null(),
                        vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                        vertex_data: vb_addr,
                        vertex_stride: 12,
                        max_vertex: (mesh.positions.len() as u32).saturating_sub(1),
                        index_type: VK_INDEX_TYPE_NONE_KHR,
                        index_data: 0,
                        transform_data: 0,
                    },
                },
                flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
            };
            let mut build_info = VkAccelerationStructureBuildGeometryInfoKHR {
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
            let mut sizes: VkAccelerationStructureBuildSizesInfoKHR = unsafe { zeroed() };
            sizes.s_type = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
            unsafe {
                (rt_fns.get_as_build_sizes)(
                    dev,
                    VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                    &build_info,
                    &tri_count,
                    &mut sizes,
                );
            }

            let (as_buf, as_mem, _) = unsafe {
                create_bda_buf(
                    vk_dev,
                    &rt_fns,
                    sizes.acceleration_structure_size,
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                )?
            };
            let (scratch_buf, scratch_mem, scratch_addr) = unsafe {
                create_bda_buf(
                    vk_dev,
                    &rt_fns,
                    sizes.build_scratch_size + 256,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                )?
            };
            let scratch_aligned = (scratch_addr + 255) & !255;

            let as_ci = VkAccelerationStructureCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                p_next: ptr::null(),
                create_flags: 0,
                buffer: as_buf,
                offset: 0,
                size: sizes.acceleration_structure_size,
                ty: VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                device_address: 0,
            };
            let mut as_handle = VK_NULL_HANDLE;
            let res = unsafe { (rt_fns.create_as)(dev, &as_ci, ptr::null(), &mut as_handle) };
            if res != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::rt_hybrid",
                    format!(
                        "vkCreateAccelerationStructureKHR(BLAS `{}`) failed: {res}",
                        mesh.name
                    ),
                ));
            }

            build_info.dst_acceleration_structure = as_handle;
            build_info.scratch_data = scratch_aligned;
            let range = VkAccelerationStructureBuildRangeInfoKHR {
                primitive_count: tri_count,
                primitive_offset: 0,
                first_vertex: 0,
                transform_offset: 0,
            };
            let range_ptr: *const VkAccelerationStructureBuildRangeInfoKHR = &range;
            let cmd = vk_dev.alloc_and_begin_cmd()?;
            unsafe { (rt_fns.cmd_build_as)(cmd, 1, &build_info, &range_ptr) };
            let sub = vk_dev.submit_and_wait(cmd);
            unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
            sub?;

            let addr_info = VkAccelerationStructureDeviceAddressInfoKHR {
                s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
                p_next: ptr::null(),
                acceleration_structure: as_handle,
            };
            let device_addr = unsafe { (rt_fns.get_as_device_address)(dev, &addr_info) };
            blas_holders.push(BlasGpuHolder {
                as_handle,
                as_buf,
                as_mem,
                vb_up,
                vb_up_mem,
                vb_gpu,
                vb_gpu_mem,
                scratch_buf,
                scratch_mem,
                device_addr,
            });
        }

        // 2. Build 10-Instance TLAS
        let vk_instances: Vec<VkAccelerationStructureInstanceKHR> = scene
            .instances
            .iter()
            .map(|inst| VkAccelerationStructureInstanceKHR {
                transform: inst.transform_3x4,
                instance_custom_index_and_mask: (0xFFu32 << 24) | (inst.custom_index & 0x00FF_FFFF),
                sbt_offset_and_flags: 0,
                acceleration_structure_reference: blas_holders[inst.blas_index].device_addr,
            })
            .collect();
        let inst_bytes_len =
            (vk_instances.len() * size_of::<VkAccelerationStructureInstanceKHR>()) as u64;
        let (iu, ium) = vk_dev.create_buffer_with_memory(
            inst_bytes_len,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        inst_up = iu;
        inst_up_mem = ium;
        unsafe { upload_host_slice(vk_dev, inst_up_mem, &vk_instances)? };

        let (ig, igm, inst_addr) = unsafe {
            create_bda_buf(
                vk_dev,
                &rt_fns,
                inst_bytes_len,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT
                    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            )?
        };
        inst_gpu = ig;
        inst_gpu_mem = igm;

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
        let inst_count_u32 = vk_instances.len() as u32;
        let mut tlas_sizes: VkAccelerationStructureBuildSizesInfoKHR = unsafe { zeroed() };
        tlas_sizes.s_type = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        unsafe {
            (rt_fns.get_as_build_sizes)(
                dev,
                VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                &tlas_build_info,
                &inst_count_u32,
                &mut tlas_sizes,
            );
        }
        let (tb, tm, _) = unsafe {
            create_bda_buf(
                vk_dev,
                &rt_fns,
                tlas_sizes.acceleration_structure_size,
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            )?
        };
        tlas_buf = tb;
        tlas_mem = tm;
        let (tsb, tsm, tlas_scratch_addr) = unsafe {
            create_bda_buf(
                vk_dev,
                &rt_fns,
                tlas_sizes.build_scratch_size + 256,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            )?
        };
        tlas_scratch_buf = tsb;
        tlas_scratch_mem = tsm;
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
        let res = unsafe { (rt_fns.create_as)(dev, &tlas_ci, ptr::null(), &mut tlas) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::rt_hybrid",
                format!("vkCreateAccelerationStructureKHR(TLAS) failed: {res}"),
            ));
        }

        tlas_build_info.dst_acceleration_structure = tlas;
        tlas_build_info.scratch_data = tlas_scratch_aligned;
        let tlas_range = VkAccelerationStructureBuildRangeInfoKHR {
            primitive_count: inst_count_u32,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        };
        let tlas_range_ptr: *const VkAccelerationStructureBuildRangeInfoKHR = &tlas_range;
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(cmd, inst_up, inst_gpu, 1, &[0, 0, inst_bytes_len]);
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
        }
        let sub = vk_dev.submit_and_wait(cmd);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub?;

        // 3. Create G-buffer images, buffers & sampler
        img_ni = Some(unsafe {
            create_rt_img(
                vk_dev,
                width,
                height,
                VK_FORMAT_R32G32B32A32_SFLOAT,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT,
            )?
        });
        img_wp = Some(unsafe {
            create_rt_img(
                vk_dev,
                width,
                height,
                VK_FORMAT_R32G32B32A32_SFLOAT,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT,
            )?
        });
        img_depth = Some(unsafe {
            create_rt_img(
                vk_dev,
                width,
                height,
                VK_FORMAT_D32_SFLOAT,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT,
            )?
        });

        let samp_ci = VkSamplerCreateInfo {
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
            compare_op: 0,
            min_lod: 0.0,
            max_lod: 0.0,
            border_color: 0,
            unnormalized_coordinates: VK_FALSE,
        };
        let res = unsafe { (gfns.create_sampler)(dev, &samp_ci, ptr::null(), &mut nearest_samp) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::rt_hybrid",
                format!("vkCreateSampler failed: {res}"),
            ));
        }

        let hv_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let rb_flags = hv_flags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

        let (ub, um) = vk_dev.create_buffer_with_memory(
            size_of::<RtHybridUniforms>() as u64,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            hv_flags,
            hv_flags,
        )?;
        ubo_buf = ub;
        ubo_mem = um;
        unsafe { upload_host_slice(vk_dev, ubo_mem, &[ubo])? };

        let vb_sz = (scene.raster_vertices.len() * size_of::<VertexRtHybrid3d>()) as u64;
        let (vb, vm) = vk_dev.create_buffer_with_memory(
            vb_sz,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            hv_flags,
            hv_flags,
        )?;
        vb_buf = vb;
        vb_mem = vm;
        unsafe { upload_host_slice(vk_dev, vb_mem, &scene.raster_vertices)? };

        let ib_sz = (scene.raster_indices.len() * size_of::<u16>()) as u64;
        let (ib, im) = vk_dev.create_buffer_with_memory(
            ib_sz,
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            hv_flags,
            hv_flags,
        )?;
        ib_buf = ib;
        ib_mem = im;
        unsafe { upload_host_slice(vk_dev, ib_mem, &scene.raster_indices)? };

        let inst_ssbo_sz = (scene.instance_gpu.len() * size_of::<RtHybridInstanceGpu>()) as u64;
        let (isb, ism) = vk_dev.create_buffer_with_memory(
            inst_ssbo_sz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            hv_flags,
            hv_flags,
        )?;
        inst_ssbo_buf = isb;
        inst_ssbo_mem = ism;
        unsafe { upload_host_slice(vk_dev, inst_ssbo_mem, &scene.instance_gpu)? };

        let norm_ssbo_sz = (scene.all_tri_normals.len() * size_of::<[f32; 4]>()) as u64;
        let (nsb, nsm) = vk_dev.create_buffer_with_memory(
            norm_ssbo_sz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            hv_flags,
            hv_flags,
        )?;
        norm_ssbo_buf = nsb;
        norm_ssbo_mem = nsm;
        unsafe { upload_host_slice(vk_dev, norm_ssbo_mem, &scene.all_tri_normals)? };

        let (ob, om) = vk_dev.create_buffer_with_memory(
            fb_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        out_buf = ob;
        out_mem = om;
        let (orb, orbm) = vk_dev.create_buffer_with_memory(
            fb_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            rb_flags,
            hv_flags,
        )?;
        out_rb = orb;
        out_rb_mem = orbm;

        let (sb, sm) = vk_dev.create_buffer_with_memory(
            16,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        stats_buf = sb;
        stats_mem = sm;
        let (szu, szum) = vk_dev.create_buffer_with_memory(
            16,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            hv_flags,
            hv_flags,
        )?;
        stats_zero_up = szu;
        stats_zero_up_mem = szum;
        unsafe { upload_host_slice(vk_dev, stats_zero_up_mem, &[0u32; 4])? };
        let (srb, srbm) = vk_dev.create_buffer_with_memory(
            16,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            rb_flags,
            hv_flags,
        )?;
        stats_rb = srb;
        stats_rb_mem = srbm;

        // 4. Create shaders, descriptor layouts, pipelines
        vs_mod = unsafe { create_shader_mod(vk_dev, &vs_spv)? };
        fs_mod = unsafe { create_shader_mod(vk_dev, &fs_spv)? };
        cs_mod = unsafe { create_shader_mod(vk_dev, &cs_spv)? };

        let gfx_binding = VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_VERTEX_BIT,
            p_immutable_samplers: ptr::null(),
        };
        let gfx_dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 1,
            p_bindings: &gfx_binding,
        };
        let res = unsafe {
            (gfns.create_descriptor_set_layout)(dev, &gfx_dsl_ci, ptr::null(), &mut gfx_dsl)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::rt_hybrid",
                format!("create gfx dsl failed: {res}"),
            ));
        }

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
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 3,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 4,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 5,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 6,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 7,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 8,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ];
        let cmp_dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: cmp_bindings.len() as u32,
            p_bindings: cmp_bindings.as_ptr(),
        };
        let res = unsafe {
            (gfns.create_descriptor_set_layout)(dev, &cmp_dsl_ci, ptr::null(), &mut cmp_dsl)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::rt_hybrid",
                format!("create cmp dsl failed: {res}"),
            ));
        }

        let gfx_pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &gfx_dsl,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        unsafe { (dfns.create_pipeline_layout)(dev, &gfx_pl_ci, ptr::null(), &mut gfx_pl) };
        let cmp_pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &cmp_dsl,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        unsafe { (dfns.create_pipeline_layout)(dev, &cmp_pl_ci, ptr::null(), &mut cmp_pl) };

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 2,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 1,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 2,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 4,
            },
        ];
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 2,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let res =
            unsafe { (gfns.create_descriptor_pool)(dev, &dp_ci, ptr::null(), &mut desc_pool) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::rt_hybrid",
                format!("create descriptor pool failed: {res}"),
            ));
        }

        let layouts = [gfx_dsl, cmp_dsl];
        let mut sets = [VK_NULL_HANDLE; 2];
        let alloc_ds = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 2,
            p_set_layouts: layouts.as_ptr(),
        };
        let res = unsafe { (gfns.allocate_descriptor_sets)(dev, &alloc_ds, sets.as_mut_ptr()) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::rt_hybrid",
                format!("allocate descriptor sets failed: {res}"),
            ));
        }
        let (gfx_set, cmp_set) = (sets[0], sets[1]);

        let ubo_bi = VkDescriptorBufferInfo {
            buffer: ubo_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let as_write_ext = VkWriteDescriptorSetAccelerationStructureKHR {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            p_next: ptr::null(),
            acceleration_structure_count: 1,
            p_acceleration_structures: &tlas,
        };
        let img_ni_info = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: img_ni.as_ref().unwrap().view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let img_wp_info = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: img_wp.as_ref().unwrap().view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let samp_info = VkDescriptorImageInfo {
            sampler: nearest_samp,
            image_view: VK_NULL_HANDLE,
            image_layout: 0,
        };
        let inst_bi = VkDescriptorBufferInfo {
            buffer: inst_ssbo_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let norm_bi = VkDescriptorBufferInfo {
            buffer: norm_ssbo_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let out_bi = VkDescriptorBufferInfo {
            buffer: out_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };
        let stats_bi = VkDescriptorBufferInfo {
            buffer: stats_buf,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };

        let writes = [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: gfx_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &ubo_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &ubo_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: (&raw const as_write_ext).cast(),
                dst_set: cmp_set,
                dst_binding: 1,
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
                dst_set: cmp_set,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: &img_ni_info,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_set,
                dst_binding: 3,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: &img_wp_info,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_set,
                dst_binding: 4,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                p_image_info: &samp_info,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_set,
                dst_binding: 5,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &inst_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_set,
                dst_binding: 6,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &norm_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_set,
                dst_binding: 7,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &out_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_set,
                dst_binding: 8,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &stats_bi,
                p_texel_buffer_view: ptr::null(),
            },
        ];
        unsafe {
            (gfns.update_descriptor_sets)(dev, writes.len() as u32, writes.as_ptr(), 0, ptr::null())
        };

        // Graphics Pipeline (Pass 1)
        let entry = b"main\0";
        let color_fmts = [VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT];
        let ren_ci = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 2,
            p_color_attachment_formats: color_fmts.as_ptr(),
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let v_bind = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<VertexRtHybrid3d>() as u32,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let v_attrs = [
            VkVertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 0,
            },
            VkVertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 16,
            },
        ];
        let vi_state = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &v_bind,
            vertex_attribute_description_count: 2,
            p_vertex_attribute_descriptions: v_attrs.as_ptr(),
        };
        let ia_state = VkPipelineInputAssemblyStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart_enable: VK_FALSE,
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
        let rast_state = VkPipelineRasterizationStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_clamp_enable: VK_FALSE,
            rasterizer_discard_enable: VK_FALSE,
            polygon_mode: VK_POLYGON_MODE_FILL,
            cull_mode: VK_CULL_MODE_BACK_BIT,
            front_face: 0, // VK_FRONT_FACE_COUNTER_CLOCKWISE
            depth_bias_enable: VK_FALSE,
            depth_bias_constant_factor: 0.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope_factor: 0.0,
            line_width: 1.0,
        };
        let ms_state = VkPipelineMultisampleStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            rasterization_samples: VK_SAMPLE_COUNT_1_BIT,
            sample_shading_enable: VK_FALSE,
            min_sample_shading: 1.0,
            p_sample_mask: ptr::null(),
            alpha_to_coverage_enable: VK_FALSE,
            alpha_to_one_enable: VK_FALSE,
        };
        let dummy_st = VkStencilOpState {
            fail_op: 0,
            pass_op: 0,
            depth_fail_op: 0,
            compare_op: 0,
            compare_mask: 0,
            write_mask: 0,
            reference: 0,
        };
        let ds_state = VkPipelineDepthStencilStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_test_enable: VK_TRUE,
            depth_write_enable: VK_TRUE,
            depth_compare_op: VK_COMPARE_OP_LESS,
            depth_bounds_test_enable: VK_FALSE,
            stencil_test_enable: VK_FALSE,
            front: dummy_st,
            back: dummy_st,
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
        };
        let mrt_blends = [
            VkPipelineColorBlendAttachmentState {
                blend_enable: VK_FALSE,
                src_color_blend_factor: 0,
                dst_color_blend_factor: 0,
                color_blend_op: 0,
                src_alpha_blend_factor: 0,
                dst_alpha_blend_factor: 0,
                alpha_blend_op: 0,
                color_write_mask: VK_COLOR_COMPONENT_ALL,
            },
            VkPipelineColorBlendAttachmentState {
                blend_enable: VK_FALSE,
                src_color_blend_factor: 0,
                dst_color_blend_factor: 0,
                color_blend_op: 0,
                src_alpha_blend_factor: 0,
                dst_alpha_blend_factor: 0,
                alpha_blend_op: 0,
                color_write_mask: VK_COLOR_COMPONENT_ALL,
            },
        ];
        let cb_state = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: VK_FALSE,
            logic_op: 0,
            attachment_count: 2,
            p_attachments: mrt_blends.as_ptr(),
            blend_constants: [0.0; 4],
        };
        let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let dyn_state = VkPipelineDynamicStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            dynamic_state_count: 2,
            p_dynamic_states: dyn_states.as_ptr(),
        };
        let gfx_stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: vs_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: fs_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
        ];
        let gfx_pipe_ci = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const ren_ci).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: gfx_stages.as_ptr(),
            p_vertex_input_state: &vi_state,
            p_input_assembly_state: &ia_state,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast_state,
            p_multisample_state: &ms_state,
            p_depth_stencil_state: (&raw const ds_state).cast(),
            p_color_blend_state: &cb_state,
            p_dynamic_state: &dyn_state,
            layout: gfx_pl,
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let res = unsafe {
            (dfns.create_graphics_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &gfx_pipe_ci,
                ptr::null(),
                &mut gfx_pipe,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::rt_hybrid",
                format!("create graphics pipeline failed: {res}"),
            ));
        }

        let cmp_pipe_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: cs_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: cmp_pl,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let res = unsafe {
            (gfns.create_compute_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &cmp_pipe_ci,
                ptr::null(),
                &mut cmp_pipe,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::rt_hybrid",
                format!("create rayquery compute pipeline failed: {res}"),
            ));
        }

        // 5. Execute Pass 1 (G-Buffer) + Pass 2 (RayQuery Shadows + Reflections) + Readback
        let gpu_t0 = Instant::now();
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(cmd, stats_zero_up, stats_buf, 1, &[0, 0, 16]);
            let b_fill = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: stats_buf,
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
                &b_fill,
                0,
                ptr::null(),
            );

            emit_img_barrier(
                vk_dev,
                &gfns,
                cmd,
                img_ni.as_ref().unwrap().image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            );
            emit_img_barrier(
                vk_dev,
                &gfns,
                cmd,
                img_wp.as_ref().unwrap().image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            );
            emit_img_barrier(
                vk_dev,
                &gfns,
                cmd,
                img_depth.as_ref().unwrap().image,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            );

            let color_atts = [
                VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: img_ni.as_ref().unwrap().view,
                    image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    resolve_mode: 0,
                    resolve_image_view: VK_NULL_HANDLE,
                    resolve_image_layout: 0,
                    load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: VkClearValue {
                        color: VkClearColorValue { float32: [0.0; 4] },
                    },
                },
                VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: img_wp.as_ref().unwrap().view,
                    image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    resolve_mode: 0,
                    resolve_image_view: VK_NULL_HANDLE,
                    resolve_image_layout: 0,
                    load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: VkClearValue {
                        color: VkClearColorValue { float32: [0.0; 4] },
                    },
                },
            ];
            let depth_att = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: img_depth.as_ref().unwrap().view,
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
            let ren_info = VkRenderingInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                render_area: VkRect2D {
                    offset: [0, 0],
                    extent: [width, height],
                },
                layer_count: 1,
                view_mask: 0,
                color_attachment_count: 2,
                p_color_attachments: color_atts.as_ptr(),
                p_depth_attachment: (&raw const depth_att).cast(),
                p_stencil_attachment: ptr::null(),
            };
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
            let zero_off = 0u64;

            (dfns.cmd_begin_rendering)(cmd, &ren_info);
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
            (dfns.cmd_set_viewport)(cmd, 0, 1, &vp);
            (dfns.cmd_set_scissor)(cmd, 0, 1, &sc);
            (gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                gfx_pl,
                0,
                1,
                &gfx_set,
                0,
                ptr::null(),
            );
            (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &vb_buf, &zero_off);
            (dfns.cmd_bind_index_buffer)(cmd, ib_buf, 0, VK_INDEX_TYPE_UINT16);
            (dfns.cmd_draw_indexed)(cmd, scene.raster_indices.len() as u32, 1, 0, 0, 0);
            (dfns.cmd_end_rendering)(cmd);

            emit_img_barrier(
                vk_dev,
                &gfns,
                cmd,
                img_ni.as_ref().unwrap().image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            );
            emit_img_barrier(
                vk_dev,
                &gfns,
                cmd,
                img_wp.as_ref().unwrap().image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            );

            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cmp_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                cmp_pl,
                0,
                1,
                &cmp_set,
                0,
                ptr::null(),
            );
            (gfns.cmd_dispatch)(cmd, width.div_ceil(16), height.div_ceil(16), 1);

            let out_b = [
                VkBufferMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: 0x0000_0040,
                    dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: out_buf,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                VkBufferMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: 0x0000_0040,
                    dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: stats_buf,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
            ];
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                out_b.len() as u32,
                out_b.as_ptr(),
                0,
                ptr::null(),
            );
            (dfns.cmd_copy_buffer)(cmd, out_buf, out_rb, 1, &[0, 0, fb_bytes]);
            (dfns.cmd_copy_buffer)(cmd, stats_buf, stats_rb, 1, &[0, 0, 16]);
            let rb_b = [
                VkBufferMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: out_rb,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                VkBufferMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: stats_rb,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
            ];
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                0,
                ptr::null(),
                rb_b.len() as u32,
                rb_b.as_ptr(),
                0,
                ptr::null(),
            );
        }
        let sub = vk_dev.submit_and_wait(cmd);
        gpu_us = gpu_t0.elapsed().as_micros().max(1);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub?;

        let rgba8: Vec<u8> = unsafe { readback_host_vec(vk_dev, out_rb_mem, fb_bytes as usize)? };
        let stats_u32: Vec<u32> = unsafe { readback_host_vec(vk_dev, stats_rb_mem, 4)? };
        Ok((
            rgba8,
            [stats_u32[0], stats_u32[1], stats_u32[2], stats_u32[3]],
        ))
    })();

    // Clean up all Vulkan objects deterministically
    unsafe {
        if cmp_pipe != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, cmp_pipe, ptr::null());
        }
        if gfx_pipe != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, gfx_pipe, ptr::null());
        }
        if desc_pool != VK_NULL_HANDLE {
            (gfns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        if cmp_pl != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, cmp_pl, ptr::null());
        }
        if gfx_pl != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, gfx_pl, ptr::null());
        }
        if cmp_dsl != VK_NULL_HANDLE {
            (gfns.destroy_descriptor_set_layout)(dev, cmp_dsl, ptr::null());
        }
        if gfx_dsl != VK_NULL_HANDLE {
            (gfns.destroy_descriptor_set_layout)(dev, gfx_dsl, ptr::null());
        }
        for m in [cs_mod, fs_mod, vs_mod] {
            if m != VK_NULL_HANDLE {
                (dfns.destroy_shader_module)(dev, m, ptr::null());
            }
        }
        if nearest_samp != VK_NULL_HANDLE {
            (gfns.destroy_sampler)(dev, nearest_samp, ptr::null());
        }
        for img in [img_depth, img_wp, img_ni].into_iter().flatten() {
            (dfns.destroy_image_view)(dev, img.view, ptr::null());
            (dfns.destroy_image)(dev, img.image, ptr::null());
            (dfns.free_memory)(dev, img.memory, ptr::null());
        }
        for (b, m) in [
            (stats_rb, stats_rb_mem),
            (stats_zero_up, stats_zero_up_mem),
            (stats_buf, stats_mem),
            (out_rb, out_rb_mem),
            (out_buf, out_mem),
            (norm_ssbo_buf, norm_ssbo_mem),
            (inst_ssbo_buf, inst_ssbo_mem),
            (ib_buf, ib_mem),
            (vb_buf, vb_mem),
            (ubo_buf, ubo_mem),
        ] {
            if b != VK_NULL_HANDLE {
                (dfns.destroy_buffer)(dev, b, ptr::null());
            }
            if m != VK_NULL_HANDLE {
                (dfns.free_memory)(dev, m, ptr::null());
            }
        }
        if tlas != VK_NULL_HANDLE {
            (rt_fns.destroy_as)(dev, tlas, ptr::null());
        }
        for (b, m) in [
            (tlas_scratch_buf, tlas_scratch_mem),
            (tlas_buf, tlas_mem),
            (inst_gpu, inst_gpu_mem),
            (inst_up, inst_up_mem),
        ] {
            if b != VK_NULL_HANDLE {
                (dfns.destroy_buffer)(dev, b, ptr::null());
            }
            if m != VK_NULL_HANDLE {
                (dfns.free_memory)(dev, m, ptr::null());
            }
        }
        for bh in blas_holders {
            if bh.as_handle != VK_NULL_HANDLE {
                (rt_fns.destroy_as)(dev, bh.as_handle, ptr::null());
            }
            for (b, m) in [
                (bh.scratch_buf, bh.scratch_mem),
                (bh.as_buf, bh.as_mem),
                (bh.vb_gpu, bh.vb_gpu_mem),
                (bh.vb_up, bh.vb_up_mem),
            ] {
                if b != VK_NULL_HANDLE {
                    (dfns.destroy_buffer)(dev, b, ptr::null());
                }
                if m != VK_NULL_HANDLE {
                    (dfns.free_memory)(dev, m, ptr::null());
                }
            }
        }
    }
    let _ = allocator.release_placed(gpu_placed.id, 1, recorder);

    let (framebuffer_rgba8, stats) = run_res?;
    let oracle = reference_m7_rt_hybrid_cpu(&scene, width, height);
    let ssim_vs_oracle = compute_ssim_rgba8(&framebuffer_rgba8, &oracle.rgba8, width, height);
    let (diff_pixels_vs_oracle, max_channel_diff_vs_oracle) =
        diff_rgba8(&framebuffer_rgba8, &oracle.rgba8);
    let total_wall_time_us = wall_t0.elapsed().as_micros().max(1);
    let fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&framebuffer_rgba8));
    let sha256_hex_str = sha256_hex(&framebuffer_rgba8);
    let oracle_sha256_hex = sha256_hex(&oracle.rgba8);

    // Check depth ordering across scene reference points
    let mut prev_ndc_z = -1.0f32;
    let mut depth_occlusion_inversions = 0usize;
    for pt in &scene.depth_ref_points {
        let clip = mat4_mul_vec4(&ubo.vp, [pt[0], pt[1], pt[2], 1.0]);
        let ndc_z = clip[2] / clip[3];
        if ndc_z <= prev_ndc_z || ndc_z <= 0.0 || ndc_z >= 1.0 {
            depth_occlusion_inversions += 1;
        }
        prev_ndc_z = ndc_z;
    }

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert("width".to_owned(), TelemetryValue::U64(u64::from(width)));
        fields.insert("height".to_owned(), TelemetryValue::U64(u64::from(height)));
        fields.insert(
            "tlas_instances".to_owned(),
            TelemetryValue::U64(scene.instances.len() as u64),
        );
        fields.insert(
            "shadowed_pixels".to_owned(),
            TelemetryValue::U64(u64::from(stats[0])),
        );
        fields.insert(
            "offscreen_arch_refl_hits".to_owned(),
            TelemetryValue::U64(u64::from(stats[2])),
        );
        fields.insert(
            "ssim_vs_oracle".to_owned(),
            TelemetryValue::F64(ssim_vs_oracle),
        );
        fields.insert("gpu_us".to_owned(), TelemetryValue::U64(gpu_us as u64));
        rec.emit_event(
            SubsystemDomain::Rhi,
            "rhi.m7_rt_hybrid",
            Some(total_wall_time_us as u64),
            format!(
                "M7 RT Hybrid {}x{} ({} BLAS, {} TLAS inst): SSIM={:.6}, shadows={}px, offscreen_arch_hits={}, gpu={}us",
                width, height, scene.blas_meshes.len(), scene.instances.len(), ssim_vs_oracle, stats[0], stats[2], gpu_us
            ),
            fields,
        );
    }

    Ok(M7RtHybridRunResult {
        width,
        height,
        blas_count: scene.blas_meshes.len(),
        tlas_instance_count: scene.instances.len(),
        total_tlas_triangles: scene.total_tlas_triangles,
        shadowed_pixels_gpu: stats[0],
        shadowed_pixels_oracle: oracle.shadowed_pixels,
        shadow_contrast_ratio: oracle.shadow_contrast_ratio,
        reflection_hit_pixels_gpu: stats[1],
        reflection_hit_pixels_oracle: oracle.reflection_hit_pixels,
        offscreen_arch_reflection_hits_gpu: stats[2],
        offscreen_arch_reflection_hits_oracle: oracle.offscreen_arch_reflection_hits,
        offscreen_arch_primary_pixels: oracle.offscreen_arch_primary_pixels,
        ssim_vs_oracle,
        diff_pixels_vs_oracle,
        max_channel_diff_vs_oracle,
        nan_inf_pixels: stats[3] as usize,
        depth_occlusion_inversions,
        pass_count: compiled_rg.passes.len(),
        raw_barriers: compiled_rg.raw_barrier_count,
        emitted_barriers: compiled_rg.emitted_barrier_count,
        gpu_us,
        total_wall_time_us,
        fnv1a_64_hex,
        sha256_hex: sha256_hex_str,
        oracle_sha256_hex,
        framebuffer_rgba8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_hybrid_scene_and_cpu_oracle_produce_shadows_and_offscreen_arch_reflections() {
        let scene = build_m7_rt_hybrid_scene();
        assert_eq!(scene.blas_meshes.len(), M7_RT_BLAS_COUNT);
        assert_eq!(scene.instances.len(), M7_RT_INSTANCE_COUNT);
        assert!(scene.instances.len() >= 8);

        let vs = build_m7_rt_gbuffer_vert_spv();
        let fs = build_m7_rt_gbuffer_frag_spv();
        let cs = build_m7_rt_hybrid_comp_spv();
        for spv in [&vs, &fs, &cs] {
            assert_eq!(spv[0], 0x0723_0203);
            assert_eq!(spv[1], 0x0001_0500);
        }

        let oracle = reference_m7_rt_hybrid_cpu(&scene, 160, 90);
        assert_eq!(oracle.offscreen_arch_primary_pixels, 0);
        assert!(oracle.shadowed_pixels > 500);
        assert!(oracle.reflection_hit_pixels > 1000);
        assert!(oracle.offscreen_arch_reflection_hits > 100);
        assert!(oracle.shadow_contrast_ratio > 1.3);
    }

    #[test]
    fn live_m7_rt_hybrid_passes_on_vulkan_hardware() {
        let _guard = crate::gpu_test_lock();
        let mut vk_dev = match VulkanDevice::new_best_hardware(None) {
            Ok(d) => d,
            Err(_) => return,
        };
        if !vk_dev.supports_hardware_ray_query() {
            return;
        }
        let mut alloc = GpuResourceAllocator::new(Default::default());
        let res = execute_m7_rt_hybrid(&mut vk_dev, &mut alloc, None).expect("m7 rt hybrid");
        assert_eq!(res.width, 1280);
        assert_eq!(res.height, 720);
        assert_eq!(res.offscreen_arch_primary_pixels, 0);
        assert!(res.ssim_vs_oracle >= 0.999);
        assert!(res.shadowed_pixels_gpu > 20_000);
        assert!(res.offscreen_arch_reflection_hits_gpu > 2_000);
        assert_eq!(res.nan_inf_pixels, 0);
        assert_eq!(res.depth_occlusion_inversions, 0);
    }
}
