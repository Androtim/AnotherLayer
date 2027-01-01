//! Hardware Vulkan `VK_KHR_acceleration_structure` + `VK_KHR_ray_tracing_pipeline` execution
//! for D3D12 DXR guests (`BuildRaytracingAccelerationStructure`, `ID3D12StateObject`,
//! `GetShaderIdentifier`, `DispatchRays`).

use super::barriers::{direct_global_rw_stage_mask, transition_image_layout_for_queue};
use super::descriptors::{
    extract_descriptor_array_counts_into, extract_spirv_entry_point_name,
    extract_storage_image_kinds_into, extract_texel_buffer_bindings_into,
    for_each_storage_image_id, CompiledPsoSetLayout, DescriptorArrayLen, DescriptorWriteScratch,
};
use super::ffi::{
    VK_ACCESS_SHADER_READ_BIT,
    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
    VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR, VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
    VK_FORMAT_R32G32B32_SFLOAT, VK_IMAGE_LAYOUT_GENERAL, VK_INDEX_TYPE_UINT16,
    VK_INDEX_TYPE_UINT32, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, VK_SHADER_STAGE_ALL_RT_KHR,
    VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
};
use super::memory::GpuBufferRes;
use super::types::{
    D3d12ExecBoundSlot, D3d12ExecQueueKind, D3d12ExecRtAsInputs, D3d12ExecRtDispatchTableRegion,
    D3d12ExecRtGeomSpec, D3d12ExecRtPrebuildInfo, D3d12ExecRtPsoSpec, D3d12ExecRtShaderStage,
    D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec,
};
use super::D3d12VkExecutor;
use crate::vulkan::{
    device_proc, VkBuffer, VkBufferCreateInfo, VkCommandBuffer, VkDevice, VkDeviceMemory,
    VkDeviceSize, VkFlags, VkMemoryAllocateInfo, VkMemoryRequirements, VkPipeline,
    VkPipelineLayout, VkPipelineShaderStageCreateInfo, VkResult, VulkanDevice,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL, VK_SUCCESS,
};
use al_core::{AlError, ErrorKind};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::zeroed;
use std::ptr;
use std::sync::Arc;

pub(super) type VkAccelerationStructureKHR = u64;
pub(super) type VkDeviceAddress = u64;

const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR: u32 = 1_000_150_000;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR: u32 = 1_000_150_002;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR: u32 = 1_000_150_003;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR: u32 = 1_000_150_004;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR: u32 = 1_000_150_005;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR: u32 = 1_000_150_006;
const VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR: u32 = 1_000_150_015;
const VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR: u32 = 1_000_150_016;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR: u32 = 1_000_150_017;
const VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR: u32 = 1_000_150_020;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;

const VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR: u32 = 1_000_165_000;
const VK_INDEX_TYPE_NONE_KHR: u32 = 1_000_165_000;
const VK_GEOMETRY_TYPE_TRIANGLES_KHR: u32 = 0;
const VK_GEOMETRY_TYPE_AABBS_KHR: u32 = 1;
const VK_GEOMETRY_TYPE_INSTANCES_KHR: u32 = 2;
const VK_GEOMETRY_OPAQUE_BIT_KHR: VkFlags = 0x0000_0001;
const VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR: u32 = 0;
const VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR: u32 = 1;
const VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR: VkFlags = 0x0000_0001;
const VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR: VkFlags = 0x0000_0002;
const VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR: VkFlags = 0x0000_0004;
const VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR: VkFlags = 0x0000_0008;
const VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR: u32 = 1;
const VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR: u32 = 0;
const VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR: u32 = 1;

/// D3D12 `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS` bit values.
pub const D3D12_RT_AS_BUILD_FLAG_NONE: u32 = 0x00;
pub const D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE: u32 = 0x01;
pub const D3D12_RT_AS_BUILD_FLAG_ALLOW_COMPACTION: u32 = 0x02;
pub const D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE: u32 = 0x04;
pub const D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_BUILD: u32 = 0x08;
pub const D3D12_RT_AS_BUILD_FLAG_MINIMIZE_MEMORY: u32 = 0x10;
pub const D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE: u32 = 0x20;

/// Translates D3D12 acceleration structure build flags to Vulkan
/// `(VkBuildAccelerationStructureFlagsKHR, VkBuildAccelerationStructureModeKHR)`.
#[must_use]
pub fn d3d12_rt_as_build_flags_to_vk(d3d12_flags: u32) -> (VkFlags, u32) {
    let mut vk_flags = 0u32;
    if (d3d12_flags & D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE) != 0 {
        vk_flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    }
    if (d3d12_flags & D3D12_RT_AS_BUILD_FLAG_ALLOW_COMPACTION) != 0 {
        vk_flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    }
    if (d3d12_flags & D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE) != 0 {
        vk_flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    } else if (d3d12_flags & D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_BUILD) != 0 {
        vk_flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    }
    let mode = if (d3d12_flags & D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE) != 0 {
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
    } else {
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR
    };
    (vk_flags, mode)
}
pub(super) const VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR: VkFlags = 0x0200_0000;
pub(super) const VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR: VkFlags = 0x0020_0000;
const VK_ACCESS_UNIFORM_READ_BIT: VkFlags = 0x0000_0008;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
const VK_ACCESS_MEMORY_READ_BIT: VkFlags = 0x0000_8000;
const VK_ACCESS_MEMORY_WRITE_BIT: VkFlags = 0x0001_0000;
const VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR: VkFlags = 0x0020_0000;
const VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR: VkFlags = 0x0040_0000;

const VK_SHADER_STAGE_RAYGEN_BIT_KHR: VkFlags = 0x0000_0100;
const VK_SHADER_STAGE_ANY_HIT_BIT_KHR: VkFlags = 0x0000_0200;
const VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR: VkFlags = 0x0000_0400;
const VK_SHADER_STAGE_MISS_BIT_KHR: VkFlags = 0x0000_0800;
const VK_SHADER_STAGE_INTERSECTION_BIT_KHR: VkFlags = 0x0000_1000;
const VK_SHADER_STAGE_CALLABLE_BIT_KHR: VkFlags = 0x0000_2000;

const VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR: u32 = 0;
const VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR: u32 = 1;
const VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR: u32 = 2;
const VK_SHADER_UNUSED_KHR: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VkMemoryAllocateFlagsInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub device_mask: u32,
}

#[repr(C)]
struct VkBufferDeviceAddressInfo {
    s_type: u32,
    p_next: *const c_void,
    buffer: VkBuffer,
}

#[repr(C)]
struct VkMemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: VkFlags,
    dst_access_mask: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
union VkDeviceOrHostAddressKHR {
    device_address: VkDeviceAddress,
    host_address: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
union VkDeviceOrHostAddressConstKHR {
    device_address: VkDeviceAddress,
    host_address: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkAccelerationStructureGeometryTrianglesDataKHR {
    s_type: u32,
    p_next: *const c_void,
    vertex_format: u32,
    vertex_data: VkDeviceOrHostAddressConstKHR,
    vertex_stride: VkDeviceSize,
    max_vertex: u32,
    index_type: u32,
    index_data: VkDeviceOrHostAddressConstKHR,
    transform_data: VkDeviceOrHostAddressConstKHR,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkAccelerationStructureGeometryAabbsDataKHR {
    s_type: u32,
    p_next: *const c_void,
    data: VkDeviceOrHostAddressConstKHR,
    stride: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkAccelerationStructureGeometryInstancesDataKHR {
    s_type: u32,
    p_next: *const c_void,
    array_of_pointers: u32,
    data: VkDeviceOrHostAddressConstKHR,
}

#[repr(C)]
#[derive(Clone, Copy)]
union VkAccelerationStructureGeometryDataKHR {
    triangles: VkAccelerationStructureGeometryTrianglesDataKHR,
    aabbs: VkAccelerationStructureGeometryAabbsDataKHR,
    instances: VkAccelerationStructureGeometryInstancesDataKHR,
}

#[repr(C)]
#[derive(Clone, Copy)]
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
    as_type: u32,
    flags: VkFlags,
    mode: u32,
    src_acceleration_structure: VkAccelerationStructureKHR,
    dst_acceleration_structure: VkAccelerationStructureKHR,
    geometry_count: u32,
    p_geometries: *const VkAccelerationStructureGeometryKHR,
    pp_geometries: *const *const VkAccelerationStructureGeometryKHR,
    scratch_data: VkDeviceOrHostAddressKHR,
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
    p_next: *const c_void,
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
    as_type: u32,
    device_address: VkDeviceAddress,
}

#[repr(C)]
struct VkAccelerationStructureDeviceAddressInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    acceleration_structure: VkAccelerationStructureKHR,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkRayTracingShaderGroupCreateInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    group_type: u32,
    general_shader: u32,
    closest_hit_shader: u32,
    any_hit_shader: u32,
    intersection_shader: u32,
    p_shader_group_capture_replay_handle: *const c_void,
}

#[repr(C)]
struct VkRayTracingPipelineCreateInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage_count: u32,
    p_stages: *const VkPipelineShaderStageCreateInfo,
    group_count: u32,
    p_groups: *const VkRayTracingShaderGroupCreateInfoKHR,
    max_pipeline_ray_recursion_depth: u32,
    p_library_info: *const c_void,
    p_library_interface: *const c_void,
    p_dynamic_state: *const c_void,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VkStridedDeviceAddressRegionKHR {
    pub device_address: VkDeviceAddress,
    pub stride: VkDeviceSize,
    pub size: VkDeviceSize,
}

/// GPU-resident dispatch dimensions read by `vkCmdTraceRaysIndirectKHR`.
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkTraceRaysIndirectCommandKHR.html
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VkTraceRaysIndirectCommandKHR {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

type FnGetBufferDeviceAddress =
    unsafe extern "system" fn(VkDevice, *const VkBufferDeviceAddressInfo) -> VkDeviceAddress;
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
type FnGetAccelerationStructureDeviceAddressKHR = unsafe extern "system" fn(
    VkDevice,
    *const VkAccelerationStructureDeviceAddressInfoKHR,
) -> VkDeviceAddress;
type FnCmdBuildAccelerationStructuresKHR = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    *const VkAccelerationStructureBuildGeometryInfoKHR,
    *const *const VkAccelerationStructureBuildRangeInfoKHR,
);
type FnCreateRayTracingPipelinesKHR = unsafe extern "system" fn(
    VkDevice,
    u64,
    u64,
    u32,
    *const VkRayTracingPipelineCreateInfoKHR,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
type FnGetRayTracingShaderGroupHandlesKHR =
    unsafe extern "system" fn(VkDevice, VkPipeline, u32, u32, usize, *mut c_void) -> VkResult;
type FnCmdTraceRaysKHR = unsafe extern "system" fn(
    VkCommandBuffer,
    *const VkStridedDeviceAddressRegionKHR,
    *const VkStridedDeviceAddressRegionKHR,
    *const VkStridedDeviceAddressRegionKHR,
    *const VkStridedDeviceAddressRegionKHR,
    u32,
    u32,
    u32,
);
type FnCmdTraceRaysIndirectKHR = unsafe extern "system" fn(
    VkCommandBuffer,
    *const VkStridedDeviceAddressRegionKHR,
    *const VkStridedDeviceAddressRegionKHR,
    *const VkStridedDeviceAddressRegionKHR,
    *const VkStridedDeviceAddressRegionKHR,
    VkDeviceAddress,
);

pub(super) struct D3d12RtFns {
    get_buffer_device_address: Option<FnGetBufferDeviceAddress>,
    get_as_build_sizes: Option<FnGetAccelerationStructureBuildSizesKHR>,
    create_as: Option<FnCreateAccelerationStructureKHR>,
    pub(super) destroy_as: Option<FnDestroyAccelerationStructureKHR>,
    get_as_device_address: Option<FnGetAccelerationStructureDeviceAddressKHR>,
    cmd_build_as: Option<FnCmdBuildAccelerationStructuresKHR>,
    create_rt_pipelines: Option<FnCreateRayTracingPipelinesKHR>,
    get_rt_shader_group_handles: Option<FnGetRayTracingShaderGroupHandlesKHR>,
    cmd_trace_rays: Option<FnCmdTraceRaysKHR>,
    pub(super) cmd_trace_rays_indirect: Option<FnCmdTraceRaysIndirectKHR>,
}

impl D3d12RtFns {
    pub(super) unsafe fn load(vk_dev: &VulkanDevice) -> Self {
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;
        let dev = vk_dev.vk_device();
        let info = vk_dev.adapter_info();
        let get_buffer_device_address = if info.capabilities.buffer_device_address {
            unsafe {
                device_proc(gdpa, dev, b"vkGetBufferDeviceAddress\0")
                    .or_else(|_| device_proc(gdpa, dev, b"vkGetBufferDeviceAddressKHR\0"))
                    .ok()
            }
        } else {
            None
        };
        if !info.ray_tracing_supported {
            return Self {
                get_buffer_device_address,
                get_as_build_sizes: None,
                create_as: None,
                destroy_as: None,
                get_as_device_address: None,
                cmd_build_as: None,
                create_rt_pipelines: None,
                get_rt_shader_group_handles: None,
                cmd_trace_rays: None,
                cmd_trace_rays_indirect: None,
            };
        }
        Self {
            get_buffer_device_address,
            get_as_build_sizes: unsafe {
                device_proc(gdpa, dev, b"vkGetAccelerationStructureBuildSizesKHR\0").ok()
            },
            create_as: unsafe {
                device_proc(gdpa, dev, b"vkCreateAccelerationStructureKHR\0").ok()
            },
            destroy_as: unsafe {
                device_proc(gdpa, dev, b"vkDestroyAccelerationStructureKHR\0").ok()
            },
            get_as_device_address: unsafe {
                device_proc(gdpa, dev, b"vkGetAccelerationStructureDeviceAddressKHR\0").ok()
            },
            cmd_build_as: unsafe {
                device_proc(gdpa, dev, b"vkCmdBuildAccelerationStructuresKHR\0").ok()
            },
            create_rt_pipelines: if info.capabilities.ray_tracing_pipeline {
                unsafe { device_proc(gdpa, dev, b"vkCreateRayTracingPipelinesKHR\0").ok() }
            } else {
                None
            },
            get_rt_shader_group_handles: if info.capabilities.ray_tracing_pipeline {
                unsafe { device_proc(gdpa, dev, b"vkGetRayTracingShaderGroupHandlesKHR\0").ok() }
            } else {
                None
            },
            cmd_trace_rays: if info.capabilities.ray_tracing_pipeline {
                unsafe { device_proc(gdpa, dev, b"vkCmdTraceRaysKHR\0").ok() }
            } else {
                None
            },
            cmd_trace_rays_indirect: if info.ray_tracing_pipeline_trace_rays_indirect
                && info.capabilities.buffer_device_address
            {
                unsafe { device_proc(gdpa, dev, b"vkCmdTraceRaysIndirectKHR\0").ok() }
            } else {
                None
            },
        }
    }
}

pub(super) struct GpuAccelStructRes {
    pub handle: VkAccelerationStructureKHR,
    pub device_address: VkDeviceAddress,
    pub size_bytes: u64,
    pub build_flags: VkFlags,
}

pub(super) struct CachedRtPipe {
    pub pipeline: VkPipeline,
    pub layout: CompiledPsoSetLayout,
    pub export_handles: BTreeMap<String, Vec<u8>>,
}

fn rt_stage_to_vk(stage: D3d12ExecRtShaderStage) -> VkFlags {
    match stage {
        D3d12ExecRtShaderStage::RayGeneration => VK_SHADER_STAGE_RAYGEN_BIT_KHR,
        D3d12ExecRtShaderStage::AnyHit => VK_SHADER_STAGE_ANY_HIT_BIT_KHR,
        D3d12ExecRtShaderStage::ClosestHit => VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
        D3d12ExecRtShaderStage::Miss => VK_SHADER_STAGE_MISS_BIT_KHR,
        D3d12ExecRtShaderStage::Intersection => VK_SHADER_STAGE_INTERSECTION_BIT_KHR,
        D3d12ExecRtShaderStage::Callable => VK_SHADER_STAGE_CALLABLE_BIT_KHR,
    }
}

fn rt_stage_to_spv_exec_model(stage: D3d12ExecRtShaderStage) -> u32 {
    match stage {
        D3d12ExecRtShaderStage::RayGeneration => 5313,
        D3d12ExecRtShaderStage::Intersection => 5314,
        D3d12ExecRtShaderStage::AnyHit => 5315,
        D3d12ExecRtShaderStage::ClosestHit => 5316,
        D3d12ExecRtShaderStage::Miss => 5317,
        D3d12ExecRtShaderStage::Callable => 5318,
    }
}

fn dxgi_to_vk_rt_vertex_format(dxgi_format: u32) -> u32 {
    match dxgi_format {
        2 => VK_FORMAT_R32G32B32A32_SFLOAT,
        16 => VK_FORMAT_R32G32_SFLOAT,
        _ => VK_FORMAT_R32G32B32_SFLOAT,
    }
}

fn dxgi_to_vk_rt_index_type(dxgi_format: u32) -> u32 {
    match dxgi_format {
        57 => VK_INDEX_TYPE_UINT16,
        42 => VK_INDEX_TYPE_UINT32,
        _ => VK_INDEX_TYPE_NONE_KHR,
    }
}

/// Rounds `value` up to the next multiple of `alignment` (treating `0` as `1`).
#[inline]
#[must_use]
pub const fn align_up_u64(value: u64, alignment: u64) -> u64 {
    let a = if alignment == 0 { 1 } else { alignment };
    let rem = value % a;
    if rem == 0 {
        value
    } else {
        value.saturating_add(a - rem)
    }
}

/// Hardware Shader Binding Table (SBT) alignment rules sourced from
/// `VkPhysicalDeviceRayTracingPipelinePropertiesKHR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SbtAlignment {
    pub handle_size: u32,
    pub handle_alignment: u32,
    pub base_alignment: u32,
}

impl SbtAlignment {
    /// Builds normalized SBT alignment rules from physical device properties.
    ///
    /// Zero values fall back safely to spec defaults (`32` for handle size,
    /// `handle_size` for handle alignment, `handle_alignment` for base alignment).
    #[must_use]
    pub const fn from_adapter_props(
        handle_size: u32,
        handle_alignment: u32,
        base_alignment: u32,
    ) -> Self {
        let hs = if handle_size == 0 { 32 } else { handle_size };
        let ha = if handle_alignment == 0 {
            hs
        } else {
            handle_alignment
        };
        let ba = if base_alignment == 0 {
            ha
        } else {
            base_alignment
        };
        Self {
            handle_size: hs,
            handle_alignment: ha,
            base_alignment: ba,
        }
    }

    #[must_use]
    pub const fn effective_handle_size(self) -> u64 {
        if self.handle_size == 0 {
            32
        } else {
            self.handle_size as u64
        }
    }

    #[must_use]
    pub const fn effective_handle_alignment(self) -> u64 {
        if self.handle_alignment == 0 {
            self.effective_handle_size()
        } else {
            self.handle_alignment as u64
        }
    }

    #[must_use]
    pub const fn effective_base_alignment(self) -> u64 {
        if self.base_alignment == 0 {
            self.effective_handle_alignment()
        } else {
            self.base_alignment as u64
        }
    }

    /// Computes the aligned byte stride for an SBT record carrying `payload_bytes`
    /// immediately after the opaque shader group handle.
    #[must_use]
    pub const fn aligned_record_stride(self, payload_bytes: u64) -> u64 {
        align_up_u64(
            self.effective_handle_size().saturating_add(payload_bytes),
            self.effective_handle_alignment(),
        )
    }
}

/// One SBT record: an opaque driver shader group handle plus optional inline record data.
#[derive(Debug, Clone, Copy)]
pub struct SbtRecord<'a> {
    pub handle: &'a [u8],
    pub data: &'a [u8],
}

impl<'a> SbtRecord<'a> {
    #[must_use]
    pub const fn handle_only(handle: &'a [u8]) -> Self {
        Self { handle, data: &[] }
    }
}

/// Byte layout of a single SBT table section (raygen, miss, hit group, or callable).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SbtRegionLayout {
    pub offset: u64,
    pub stride: u64,
    pub size: u64,
    pub count: usize,
}

impl SbtRegionLayout {
    /// Converts this section layout into a `VkStridedDeviceAddressRegionKHR` rooted at
    /// `buffer_base_bda` (which must already be aligned to `shaderGroupBaseAlignment`).
    /// Returns a zeroed region if the address range would overflow `u64`.
    #[must_use]
    pub const fn to_vk_region(self, buffer_base_bda: u64) -> VkStridedDeviceAddressRegionKHR {
        if self.count == 0 || self.size == 0 || buffer_base_bda == 0 {
            return VkStridedDeviceAddressRegionKHR {
                device_address: 0,
                stride: 0,
                size: 0,
            };
        }
        let Some(device_address) = buffer_base_bda.checked_add(self.offset) else {
            return VkStridedDeviceAddressRegionKHR {
                device_address: 0,
                stride: 0,
                size: 0,
            };
        };
        if device_address.checked_add(self.size).is_none() {
            return VkStridedDeviceAddressRegionKHR {
                device_address: 0,
                stride: 0,
                size: 0,
            };
        }
        VkStridedDeviceAddressRegionKHR {
            device_address,
            stride: self.stride,
            size: self.size,
        }
    }

    /// Converts this section layout into a `D3d12ExecRtDispatchTableRegion` referencing `res_id`.
    #[must_use]
    pub const fn to_dispatch_region(self, res_id: u64) -> D3d12ExecRtDispatchTableRegion {
        if self.count == 0 || self.size == 0 || res_id == 0 {
            return D3d12ExecRtDispatchTableRegion {
                res_id: 0,
                offset: 0,
                size: 0,
                stride: 0,
            };
        }
        D3d12ExecRtDispatchTableRegion {
            res_id,
            offset: self.offset,
            size: self.size,
            stride: self.stride,
        }
    }
}

/// Contiguous single-buffer SBT layout honoring `shaderGroupHandleSize`,
/// `shaderGroupHandleAlignment`, and `shaderGroupBaseAlignment`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SbtBufferLayout {
    pub alignment: SbtAlignment,
    pub raygen: SbtRegionLayout,
    pub miss: SbtRegionLayout,
    pub hit_group: SbtRegionLayout,
    pub callable: SbtRegionLayout,
    pub total_bytes: u64,
}

fn validate_sbt_records(
    label: &str,
    records: &[SbtRecord<'_>],
    handle_size: usize,
) -> Result<u64, AlError> {
    let mut max_payload: u64 = 0;
    for (idx, rec) in records.iter().enumerate() {
        if rec.handle.len() != handle_size {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "SBT {label}[{idx}] handle length {} != expected {handle_size}",
                    rec.handle.len()
                ),
            ));
        }
        max_payload = max_payload.max(rec.data.len() as u64);
    }
    Ok(max_payload)
}

fn pack_region(
    out: &mut [u8],
    layout: SbtRegionLayout,
    records: &[SbtRecord<'_>],
) -> Result<(), AlError> {
    if layout.count == 0 {
        return Ok(());
    }
    for (idx, rec) in records.iter().enumerate() {
        let entry_off = (idx as u64)
            .checked_mul(layout.stride)
            .and_then(|d| layout.offset.checked_add(d))
            .ok_or_else(|| {
                AlError::invalid_input("rhi::d3d12_vk_exec", "SBT region offset overflow")
            })?;
        let base = usize::try_from(entry_off).map_err(|_| {
            AlError::invalid_input("rhi::d3d12_vk_exec", "SBT offset exceeds usize")
        })?;
        let handle_end = base.checked_add(rec.handle.len()).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", "SBT handle range overflow")
        })?;
        let data_end = handle_end.checked_add(rec.data.len()).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", "SBT payload range overflow")
        })?;
        if data_end > out.len() {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "SBT record write [{base}..{data_end}] exceeds buffer length {}",
                    out.len()
                ),
            ));
        }
        out[base..handle_end].copy_from_slice(rec.handle);
        if !rec.data.is_empty() {
            out[handle_end..data_end].copy_from_slice(rec.data);
        }
    }
    Ok(())
}

/// Upper bound on a single packed SBT allocation to reject corrupted alignments or record sizes.
const MAX_SBT_BUFFER_BYTES: u64 = 256 * 1024 * 1024;

fn checked_align_up_u64(value: u64, alignment: u64) -> Result<u64, AlError> {
    let a = if alignment == 0 { 1 } else { alignment };
    let rem = value % a;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(a - rem)
            .ok_or_else(|| AlError::invalid_input("rhi::d3d12_vk_exec", "SBT alignment overflow"))
    }
}

/// Packs raygen, miss, hit-group, and callable shader group handles (plus optional inline
/// SBT payloads) into a single spec-compliant, zero-padded byte buffer aligned to the
/// physical device's `VkPhysicalDeviceRayTracingPipelinePropertiesKHR`.
pub fn pack_sbt_buffer(
    alignment: SbtAlignment,
    raygen: SbtRecord<'_>,
    miss: &[SbtRecord<'_>],
    hit_groups: &[SbtRecord<'_>],
    callable: &[SbtRecord<'_>],
) -> Result<(Vec<u8>, SbtBufferLayout), AlError> {
    let handle_size = alignment.effective_handle_size() as usize;
    let handle_align = alignment.effective_handle_alignment();
    let base_align = alignment.effective_base_alignment();

    let rg_payload = validate_sbt_records("raygen", &[raygen], handle_size)?;
    let ms_payload = validate_sbt_records("miss", miss, handle_size)?;
    let hg_payload = validate_sbt_records("hit_group", hit_groups, handle_size)?;
    let cb_payload = validate_sbt_records("callable", callable, handle_size)?;

    let aligned_stride = |payload: u64| -> Result<u64, AlError> {
        let raw = alignment
            .effective_handle_size()
            .checked_add(payload)
            .ok_or_else(|| {
                AlError::invalid_input("rhi::d3d12_vk_exec", "SBT record size overflow")
            })?;
        checked_align_up_u64(raw, handle_align)
    };

    let mut cursor: u64 = 0;

    // Vulkan spec VUID-vkCmdTraceRaysKHR-size-04023: raygen size must equal stride.
    let rg_stride = aligned_stride(rg_payload)?;
    let raygen_layout = SbtRegionLayout {
        offset: cursor,
        stride: rg_stride,
        size: rg_stride,
        count: 1,
    };
    cursor = cursor
        .checked_add(raygen_layout.size)
        .ok_or_else(|| AlError::invalid_input("rhi::d3d12_vk_exec", "SBT raygen size overflow"))?;

    let place_region =
        |cursor: &mut u64, count: usize, max_payload: u64| -> Result<SbtRegionLayout, AlError> {
            if count == 0 {
                return Ok(SbtRegionLayout::default());
            }
            *cursor = checked_align_up_u64(*cursor, base_align)?;
            let stride = aligned_stride(max_payload)?;
            let size = stride.checked_mul(count as u64).ok_or_else(|| {
                AlError::invalid_input("rhi::d3d12_vk_exec", "SBT region size overflow")
            })?;
            let reg = SbtRegionLayout {
                offset: *cursor,
                stride,
                size,
                count,
            };
            *cursor = cursor.checked_add(size).ok_or_else(|| {
                AlError::invalid_input("rhi::d3d12_vk_exec", "SBT buffer size overflow")
            })?;
            Ok(reg)
        };

    let miss_layout = place_region(&mut cursor, miss.len(), ms_payload)?;
    let hit_group_layout = place_region(&mut cursor, hit_groups.len(), hg_payload)?;
    let callable_layout = place_region(&mut cursor, callable.len(), cb_payload)?;
    let total_bytes = checked_align_up_u64(cursor, base_align)?;
    if total_bytes > MAX_SBT_BUFFER_BYTES {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec",
            format!("SBT buffer size {total_bytes} exceeds safety cap {MAX_SBT_BUFFER_BYTES}"),
        ));
    }
    let alloc_len = usize::try_from(total_bytes).map_err(|_| {
        AlError::invalid_input("rhi::d3d12_vk_exec", "SBT buffer size exceeds usize")
    })?;

    let mut out = vec![0u8; alloc_len];
    pack_region(&mut out, raygen_layout, &[raygen])?;
    pack_region(&mut out, miss_layout, miss)?;
    pack_region(&mut out, hit_group_layout, hit_groups)?;
    pack_region(&mut out, callable_layout, callable)?;

    let layout = SbtBufferLayout {
        alignment,
        raygen: raygen_layout,
        miss: miss_layout,
        hit_group: hit_group_layout,
        callable: callable_layout,
        total_bytes,
    };
    Ok((out, layout))
}

/// Validates and maps an SBT buffer slice to `VkStridedDeviceAddressRegionKHR` using the
/// device's exact `shaderGroupHandleSize`, `shaderGroupHandleAlignment`, and
/// `shaderGroupBaseAlignment`.
pub fn map_sbt_region_to_vk_aligned(
    buffer_base_bda: u64,
    offset: u64,
    size: u64,
    stride: u64,
    alignment: SbtAlignment,
    is_raygen: bool,
) -> Result<VkStridedDeviceAddressRegionKHR, AlError> {
    if buffer_base_bda == 0 || size == 0 {
        return Ok(VkStridedDeviceAddressRegionKHR::default());
    }
    let handle_size = alignment.effective_handle_size();
    let handle_align = alignment.effective_handle_alignment();
    let base_align = alignment.effective_base_alignment();
    let device_address = buffer_base_bda.checked_add(offset).ok_or_else(|| {
        AlError::invalid_input(
            "rhi::d3d12_vk_exec",
            format!("SBT device address overflow ({buffer_base_bda:#x} + {offset:#x})"),
        )
    })?;
    if device_address % base_align != 0 {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec",
            format!(
                "SBT device address {device_address:#x} is not aligned to shaderGroupBaseAlignment ({base_align})"
            ),
        ));
    }
    let min_stride = checked_align_up_u64(handle_size, handle_align)?;
    if is_raygen {
        let aligned_sz = checked_align_up_u64(size.max(min_stride), handle_align)?;
        if device_address.checked_add(aligned_sz).is_none() {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "SBT raygen address range overflows u64 ({device_address:#x} + {aligned_sz:#x})"
                ),
            ));
        }
        return Ok(VkStridedDeviceAddressRegionKHR {
            device_address,
            stride: aligned_sz,
            size: aligned_sz,
        });
    }
    let eff_stride = if stride == 0 {
        min_stride
    } else {
        if stride < handle_size {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "SBT stride {stride} is smaller than shaderGroupHandleSize ({handle_size})"
                ),
            ));
        }
        if stride % handle_align != 0 {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "SBT stride {stride} is not aligned to shaderGroupHandleAlignment ({handle_align})"
                ),
            ));
        }
        stride
    };
    let final_size = size.max(eff_stride);
    if device_address.checked_add(final_size).is_none() {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec",
            format!("SBT address range overflows u64 ({device_address:#x} + {final_size:#x})"),
        ));
    }
    Ok(VkStridedDeviceAddressRegionKHR {
        device_address,
        stride: eff_stride,
        size: final_size,
    })
}

/// Maps a D3D12 `D3D12_GPU_VIRTUAL_ADDRESS_RANGE(_AND_STRIDE)` to a Vulkan
/// `VkStridedDeviceAddressRegionKHR` using exact driver alignment rules.
/// Returns a zeroed region if the address range would overflow `u64`.
#[must_use]
pub fn map_sbt_region_to_vk(
    buffer_base_bda: u64,
    offset: u64,
    size: u64,
    stride: u64,
    handle_size: u32,
    is_raygen: bool,
) -> VkStridedDeviceAddressRegionKHR {
    if buffer_base_bda == 0 || size == 0 {
        return VkStridedDeviceAddressRegionKHR::default();
    }
    let Some(device_address) = buffer_base_bda.checked_add(offset) else {
        return VkStridedDeviceAddressRegionKHR::default();
    };
    let min_stride = u64::from(handle_size.max(32));
    if is_raygen {
        let aligned_sz = size.max(min_stride);
        if device_address.checked_add(aligned_sz).is_none() {
            return VkStridedDeviceAddressRegionKHR::default();
        }
        VkStridedDeviceAddressRegionKHR {
            device_address,
            stride: aligned_sz,
            size: aligned_sz,
        }
    } else {
        let eff_stride = stride.max(min_stride);
        let final_size = size.max(eff_stride);
        if device_address.checked_add(final_size).is_none() {
            return VkStridedDeviceAddressRegionKHR::default();
        }
        VkStridedDeviceAddressRegionKHR {
            device_address,
            stride: eff_stride,
            size: final_size,
        }
    }
}

/// Pure-Rust validated descriptor corresponding to `VkRayTracingShaderGroupCreateInfoKHR`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RtShaderGroupDesc {
    pub name: String,
    pub group_type: u32,
    pub general_shader: u32,
    pub closest_hit_shader: u32,
    pub any_hit_shader: u32,
    pub intersection_shader: u32,
}

/// Maximum shader stages permitted in a single RT PSO spec.
pub const MAX_RT_SHADER_STAGES: usize = 65_536;
/// Maximum hit groups permitted in a single RT PSO spec.
pub const MAX_RT_HIT_GROUPS: usize = 65_536;
/// Maximum TLAS instances allowed in a single host-patched instance upload (`256 MiB / 64 B`).
const MAX_TLAS_INSTANCES: u32 = (MAX_SBT_BUFFER_BYTES / 64) as u32;

/// Validates and builds Vulkan raytracing shader group descriptors from a `D3d12ExecRtPsoSpec`.
pub fn build_rt_shader_group_descs(
    spec: &D3d12ExecRtPsoSpec,
) -> Result<Vec<RtShaderGroupDesc>, AlError> {
    if spec.shaders.is_empty() {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec",
            "RT PSO spec contains no shader stages",
        ));
    }
    if spec.shaders.len() > MAX_RT_SHADER_STAGES {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec",
            format!(
                "RT PSO spec shader stage count {} exceeds safety cap {MAX_RT_SHADER_STAGES}",
                spec.shaders.len()
            ),
        ));
    }
    if spec.hit_groups.len() > MAX_RT_HIT_GROUPS {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec",
            format!(
                "RT PSO spec hit group count {} exceeds safety cap {MAX_RT_HIT_GROUPS}",
                spec.hit_groups.len()
            ),
        ));
    }
    let mut export_stage_map: BTreeMap<&str, (u32, D3d12ExecRtShaderStage)> = BTreeMap::new();
    for (idx, s) in spec.shaders.iter().enumerate() {
        if s.export_name.trim().is_empty() {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("RT PSO shader stage[{idx}] has empty export_name"),
            ));
        }
        let stage_idx = u32::try_from(idx).map_err(|_| {
            AlError::invalid_input("rhi::d3d12_vk_exec", "RT shader stage index exceeds u32")
        })?;
        if export_stage_map
            .insert(s.export_name.as_str(), (stage_idx, s.stage))
            .is_some()
        {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("duplicate RT PSO shader export `{}`", s.export_name),
            ));
        }
    }

    let mut groups: Vec<RtShaderGroupDesc> = Vec::new();
    for (idx, s) in spec.shaders.iter().enumerate() {
        if matches!(
            s.stage,
            D3d12ExecRtShaderStage::RayGeneration
                | D3d12ExecRtShaderStage::Miss
                | D3d12ExecRtShaderStage::Callable
        ) {
            groups.push(RtShaderGroupDesc {
                name: s.export_name.clone(),
                group_type: VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
                general_shader: idx as u32,
                closest_hit_shader: VK_SHADER_UNUSED_KHR,
                any_hit_shader: VK_SHADER_UNUSED_KHR,
                intersection_shader: VK_SHADER_UNUSED_KHR,
            });
        }
    }

    let resolve_stage = |hg_name: &str,
                         role: &str,
                         export_opt: &Option<String>,
                         expected: D3d12ExecRtShaderStage|
     -> Result<u32, AlError> {
        let Some(name) = export_opt.as_deref() else {
            return Ok(VK_SHADER_UNUSED_KHR);
        };
        let Some(&(idx, actual)) = export_stage_map.get(name) else {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("RT hit group `{hg_name}` references unknown {role} export `{name}`"),
            ));
        };
        if actual != expected {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "RT hit group `{hg_name}` {role} export `{name}` has stage {actual:?}, expected {expected:?}"
                ),
            ));
        }
        Ok(idx)
    };

    for hg in &spec.hit_groups {
        let vk_group_type = match hg.group_type {
            0 => VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
            1 => VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR,
            other => {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("RT hit group `{}` has invalid group_type {other}", hg.name),
                ));
            }
        };
        if vk_group_type == VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR
            && hg.intersection_export.is_some()
        {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "RT triangles hit group `{}` must not specify an intersection shader",
                    hg.name
                ),
            ));
        }
        if vk_group_type == VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR
            && hg.intersection_export.is_none()
        {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "RT procedural hit group `{}` requires an intersection shader",
                    hg.name
                ),
            ));
        }
        let closest_hit_shader = resolve_stage(
            &hg.name,
            "closest_hit",
            &hg.closest_hit_export,
            D3d12ExecRtShaderStage::ClosestHit,
        )?;
        let any_hit_shader = resolve_stage(
            &hg.name,
            "any_hit",
            &hg.any_hit_export,
            D3d12ExecRtShaderStage::AnyHit,
        )?;
        let intersection_shader = resolve_stage(
            &hg.name,
            "intersection",
            &hg.intersection_export,
            D3d12ExecRtShaderStage::Intersection,
        )?;
        groups.push(RtShaderGroupDesc {
            name: hg.name.clone(),
            group_type: vk_group_type,
            general_shader: VK_SHADER_UNUSED_KHR,
            closest_hit_shader,
            any_hit_shader,
            intersection_shader,
        });
    }

    if groups.is_empty() {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec",
            "RT PSO spec produced zero shader groups",
        ));
    }
    Ok(groups)
}

impl D3d12VkExecutor {
    pub(super) fn buffer_device_address(&self, buf: VkBuffer) -> Result<VkDeviceAddress, AlError> {
        let f = self.rt_fns.get_buffer_device_address.ok_or_else(|| {
            AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12_vk_exec",
                "vkGetBufferDeviceAddress unavailable on adapter",
            )
        })?;
        let info = VkBufferDeviceAddressInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            p_next: ptr::null(),
            buffer: buf,
        };
        Ok(unsafe { f(self.vk_dev.vk_device(), &info) })
    }

    fn vk_geom_for_spec(
        &self,
        spec: &D3d12ExecRtGeomSpec,
        resolve_bda: bool,
    ) -> Result<(VkAccelerationStructureGeometryKHR, u32), AlError> {
        match spec {
            D3d12ExecRtGeomSpec::Triangles(t) => {
                let (v_bda, idx_ty, idx_bda, prims) = if resolve_bda {
                    let vbuf = self.buffers.get(&t.vertex_res_id).ok_or_else(|| {
                        AlError::invalid_input(
                            "rhi::d3d12_vk_exec",
                            format!("missing BLAS vertex buffer {}", t.vertex_res_id),
                        )
                    })?;
                    if t.vertex_offset > vbuf.size_bytes {
                        return Err(AlError::invalid_input(
                            "rhi::d3d12_vk_exec",
                            format!(
                                "BLAS vertex_offset {} exceeds buffer {} size {}",
                                t.vertex_offset, t.vertex_res_id, vbuf.size_bytes
                            ),
                        ));
                    }
                    let v_bda = self
                        .buffer_device_address(vbuf.buffer)?
                        .checked_add(t.vertex_offset)
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "rhi::d3d12_vk_exec",
                                "BLAS vertex device address overflow",
                            )
                        })?;
                    if let Some(ib_id) = t.index_res_id {
                        let ibuf = self.buffers.get(&ib_id).ok_or_else(|| {
                            AlError::invalid_input(
                                "rhi::d3d12_vk_exec",
                                format!("missing BLAS index buffer {ib_id}"),
                            )
                        })?;
                        if t.index_offset > ibuf.size_bytes {
                            return Err(AlError::invalid_input(
                                "rhi::d3d12_vk_exec",
                                format!(
                                    "BLAS index_offset {} exceeds buffer {ib_id} size {}",
                                    t.index_offset, ibuf.size_bytes
                                ),
                            ));
                        }
                        let ibda = self
                            .buffer_device_address(ibuf.buffer)?
                            .checked_add(t.index_offset)
                            .ok_or_else(|| {
                                AlError::invalid_input(
                                    "rhi::d3d12_vk_exec",
                                    "BLAS index device address overflow",
                                )
                            })?;
                        (
                            v_bda,
                            dxgi_to_vk_rt_index_type(t.index_format),
                            ibda,
                            (t.index_count / 3).max(1),
                        )
                    } else {
                        (
                            v_bda,
                            VK_INDEX_TYPE_NONE_KHR,
                            0,
                            (t.vertex_count / 3).max(1),
                        )
                    }
                } else {
                    let prims = if t.index_count > 0 {
                        t.index_count / 3
                    } else {
                        t.vertex_count / 3
                    }
                    .max(1);
                    let idx_ty = if t.index_res_id.is_some() {
                        dxgi_to_vk_rt_index_type(t.index_format)
                    } else {
                        VK_INDEX_TYPE_NONE_KHR
                    };
                    (0, idx_ty, 0, prims)
                };
                Ok((
                    VkAccelerationStructureGeometryKHR {
                        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                        p_next: ptr::null(),
                        geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                        geometry: VkAccelerationStructureGeometryDataKHR {
                            triangles: VkAccelerationStructureGeometryTrianglesDataKHR {
                                s_type:
                                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                                p_next: ptr::null(),
                                vertex_format: dxgi_to_vk_rt_vertex_format(t.vertex_format),
                                vertex_data: VkDeviceOrHostAddressConstKHR {
                                    device_address: v_bda,
                                },
                                vertex_stride: u64::from(t.vertex_stride.max(12)),
                                max_vertex: t.vertex_count.saturating_sub(1),
                                index_type: idx_ty,
                                index_data: VkDeviceOrHostAddressConstKHR {
                                    device_address: idx_bda,
                                },
                                transform_data: VkDeviceOrHostAddressConstKHR { device_address: 0 },
                            },
                        },
                        flags: if t.opaque {
                            VK_GEOMETRY_OPAQUE_BIT_KHR
                        } else {
                            0
                        },
                    },
                    prims,
                ))
            }
            D3d12ExecRtGeomSpec::Aabbs(a) => {
                let a_bda = if resolve_bda {
                    let abuf = self.buffers.get(&a.aabb_res_id).ok_or_else(|| {
                        AlError::invalid_input(
                            "rhi::d3d12_vk_exec",
                            format!("missing BLAS AABB buffer {}", a.aabb_res_id),
                        )
                    })?;
                    if a.aabb_offset > abuf.size_bytes {
                        return Err(AlError::invalid_input(
                            "rhi::d3d12_vk_exec",
                            format!(
                                "BLAS aabb_offset {} exceeds buffer {} size {}",
                                a.aabb_offset, a.aabb_res_id, abuf.size_bytes
                            ),
                        ));
                    }
                    self.buffer_device_address(abuf.buffer)?
                        .checked_add(a.aabb_offset)
                        .ok_or_else(|| {
                            AlError::invalid_input(
                                "rhi::d3d12_vk_exec",
                                "BLAS AABB device address overflow",
                            )
                        })?
                } else {
                    0
                };
                let prims = a.aabb_count.max(1);
                Ok((
                    VkAccelerationStructureGeometryKHR {
                        s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                        p_next: ptr::null(),
                        geometry_type: VK_GEOMETRY_TYPE_AABBS_KHR,
                        geometry: VkAccelerationStructureGeometryDataKHR {
                            aabbs: VkAccelerationStructureGeometryAabbsDataKHR {
                                s_type:
                                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
                                p_next: ptr::null(),
                                data: VkDeviceOrHostAddressConstKHR {
                                    device_address: a_bda,
                                },
                                stride: u64::from(a.aabb_stride.max(24)),
                            },
                        },
                        flags: if a.opaque {
                            VK_GEOMETRY_OPAQUE_BIT_KHR
                        } else {
                            0
                        },
                    },
                    prims,
                ))
            }
        }
    }

    /// Queries real Vulkan acceleration structure storage & scratch sizes (`vkGetAccelerationStructureBuildSizesKHR`).
    pub fn query_rt_as_prebuild_info(
        &self,
        is_tlas: bool,
        tri_specs: &[D3d12ExecRtTriangleGeomSpec],
        instance_count: u32,
    ) -> Result<D3d12ExecRtPrebuildInfo, AlError> {
        let geom_specs: Vec<D3d12ExecRtGeomSpec> = tri_specs
            .iter()
            .cloned()
            .map(D3d12ExecRtGeomSpec::Triangles)
            .collect();
        self.query_rt_as_prebuild_info_geoms(is_tlas, &geom_specs, instance_count)
    }

    /// Queries real Vulkan acceleration structure storage & scratch sizes across triangle & AABB BLAS geometries.
    pub fn query_rt_as_prebuild_info_geoms(
        &self,
        is_tlas: bool,
        geom_specs: &[D3d12ExecRtGeomSpec],
        instance_count: u32,
    ) -> Result<D3d12ExecRtPrebuildInfo, AlError> {
        self.query_rt_as_prebuild_info_geoms_with_flags(
            is_tlas,
            geom_specs,
            instance_count,
            D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
        )
    }

    /// Queries real Vulkan acceleration structure storage & scratch sizes with explicit D3D12 build flags.
    pub fn query_rt_as_prebuild_info_geoms_with_flags(
        &self,
        is_tlas: bool,
        geom_specs: &[D3d12ExecRtGeomSpec],
        instance_count: u32,
        d3d12_build_flags: u32,
    ) -> Result<D3d12ExecRtPrebuildInfo, AlError> {
        let Some(get_sizes) = self.rt_fns.get_as_build_sizes else {
            let count = if is_tlas {
                u64::from(instance_count.max(1))
            } else {
                geom_specs
                    .iter()
                    .map(|g| match g {
                        D3d12ExecRtGeomSpec::Triangles(t) => u64::from(if t.index_count > 0 {
                            t.index_count / 3
                        } else {
                            t.vertex_count / 3
                        }),
                        D3d12ExecRtGeomSpec::Aabbs(a) => u64::from(a.aabb_count.max(1)),
                    })
                    .fold(0u64, u64::saturating_add)
                    .max(1)
            };
            return Ok(D3d12ExecRtPrebuildInfo {
                result_data_max_size_bytes: count.saturating_mul(256).max(4096),
                scratch_data_size_bytes: count.saturating_mul(256).max(4096),
                update_scratch_data_size_bytes: count.saturating_mul(128).max(2048),
            });
        };

        let mut geoms: Vec<VkAccelerationStructureGeometryKHR> = Vec::new();
        let mut prim_counts: Vec<u32> = Vec::new();
        if is_tlas {
            geoms.push(VkAccelerationStructureGeometryKHR {
                s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                p_next: ptr::null(),
                geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
                geometry: VkAccelerationStructureGeometryDataKHR {
                    instances: VkAccelerationStructureGeometryInstancesDataKHR {
                        s_type:
                            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                        p_next: ptr::null(),
                        array_of_pointers: 0,
                        data: VkDeviceOrHostAddressConstKHR { device_address: 0 },
                    },
                },
                flags: 0,
            });
            prim_counts.push(instance_count.max(1));
        } else {
            for spec in geom_specs {
                let (geom, prims) = self.vk_geom_for_spec(spec, false)?;
                geoms.push(geom);
                prim_counts.push(prims);
            }
        }
        if geoms.is_empty() {
            return Ok(D3d12ExecRtPrebuildInfo {
                result_data_max_size_bytes: 4096,
                scratch_data_size_bytes: 4096,
                update_scratch_data_size_bytes: 2048,
            });
        }

        let (vk_build_flags, _) = d3d12_rt_as_build_flags_to_vk(d3d12_build_flags);
        let build_info = VkAccelerationStructureBuildGeometryInfoKHR {
            s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            p_next: ptr::null(),
            as_type: if is_tlas {
                VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
            } else {
                VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR
            },
            flags: vk_build_flags,
            mode: VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
            src_acceleration_structure: 0,
            dst_acceleration_structure: 0,
            geometry_count: geoms.len() as u32,
            p_geometries: geoms.as_ptr(),
            pp_geometries: ptr::null(),
            scratch_data: VkDeviceOrHostAddressKHR { device_address: 0 },
        };
        let mut sizes: VkAccelerationStructureBuildSizesInfoKHR = unsafe { zeroed() };
        sizes.s_type = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        unsafe {
            get_sizes(
                self.vk_dev.vk_device(),
                VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                &build_info,
                prim_counts.as_ptr(),
                &mut sizes,
            );
        }
        Ok(D3d12ExecRtPrebuildInfo {
            result_data_max_size_bytes: align_up_u64(
                sizes.acceleration_structure_size.max(256),
                256,
            ),
            scratch_data_size_bytes: align_up_u64(sizes.build_scratch_size.max(256), 256),
            update_scratch_data_size_bytes: align_up_u64(sizes.update_scratch_size.max(256), 256),
        })
    }

    /// Compiles a Vulkan `VK_KHR_ray_tracing_pipeline` PSO and extracts its 32-byte shader group handles.
    pub fn ensure_rt_pso(
        &mut self,
        spec: &D3d12ExecRtPsoSpec,
    ) -> Result<BTreeMap<String, Vec<u8>>, AlError> {
        if let Some(existing) = self.rt_pipelines.get(&spec.id) {
            return Ok(existing.export_handles.clone());
        }
        let create_rt = self.rt_fns.create_rt_pipelines.ok_or_else(|| {
            AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12_vk_exec",
                "VK_KHR_ray_tracing_pipeline unavailable on adapter",
            )
        })?;
        let get_handles = self.rt_fns.get_rt_shader_group_handles.ok_or_else(|| {
            AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12_vk_exec",
                "vkGetRayTracingShaderGroupHandlesKHR unavailable on adapter",
            )
        })?;

        let group_descs = build_rt_shader_group_descs(spec)?;
        let mut merged_bindings: Vec<D3d12ExecShaderBindingSpec> = Vec::new();
        for s in &spec.shaders {
            merged_bindings.extend_from_slice(&s.bindings);
        }
        let mut array_counts: BTreeMap<u32, DescriptorArrayLen> = BTreeMap::new();
        let mut texel_bindings: BTreeMap<u32, bool> = BTreeMap::new();
        for s in &spec.shaders {
            extract_descriptor_array_counts_into(&s.spirv, &mut array_counts);
            extract_texel_buffer_bindings_into(&s.spirv, &mut texel_bindings);
        }
        let mut layout = self.build_layout_for_bindings_with_arrays(
            &merged_bindings,
            VK_SHADER_STAGE_ALL_RT_KHR,
            false,
            &array_counts,
            &texel_bindings,
        )?;
        let mut storage_kinds = BTreeMap::new();
        for s in &spec.shaders {
            extract_storage_image_kinds_into(&s.spirv, &mut storage_kinds);
        }
        layout.storage_image_kinds = Arc::new(storage_kinds);

        let mut stage_entry_names: Vec<std::ffi::CString> = Vec::with_capacity(spec.shaders.len());
        let mut stages: Vec<VkPipelineShaderStageCreateInfo> =
            Vec::with_capacity(spec.shaders.len());

        for s in &spec.shaders {
            let remapped = layout.remap_spirv(&s.spirv);
            let entry_name = extract_spirv_entry_point_name(
                &remapped,
                Some(rt_stage_to_spv_exec_model(s.stage)),
            );
            let sm = match self.create_shader_module(&remapped) {
                Ok(m) => m,
                Err(err) => {
                    let dfns = self.vk_dev.device_fns();
                    let dev = self.vk_dev.vk_device();
                    unsafe {
                        (dfns.destroy_pipeline_layout)(dev, layout.pipe_layout, ptr::null());
                        (self.fns.destroy_descriptor_set_layout)(
                            dev,
                            layout.set_layout,
                            ptr::null(),
                        );
                    }
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12_vk_exec",
                        format!(
                            "vkCreateShaderModule(rt `{}`) failed: {}",
                            s.export_name, err
                        ),
                    ));
                }
            };
            let p_name = entry_name.as_ptr().cast();
            stage_entry_names.push(entry_name);
            stages.push(VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: rt_stage_to_vk(s.stage),
                module: sm,
                p_name,
                p_specialization_info: ptr::null(),
            });
        }
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let _keep_entry_names = &stage_entry_names;

        let mut groups: Vec<VkRayTracingShaderGroupCreateInfoKHR> =
            Vec::with_capacity(group_descs.len());
        let mut group_names: Vec<String> = Vec::with_capacity(group_descs.len());
        for g in group_descs {
            groups.push(VkRayTracingShaderGroupCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
                p_next: ptr::null(),
                group_type: g.group_type,
                general_shader: g.general_shader,
                closest_hit_shader: g.closest_hit_shader,
                any_hit_shader: g.any_hit_shader,
                intersection_shader: g.intersection_shader,
                p_shader_group_capture_replay_handle: ptr::null(),
            });
            group_names.push(g.name);
        }

        let max_depth = self.vk_dev.adapter_info().rt_max_ray_recursion_depth.max(1);
        let rt_ci = VkRayTracingPipelineCreateInfoKHR {
            s_type: VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
            p_next: ptr::null(),
            flags: 0,
            stage_count: stages.len() as u32,
            p_stages: stages.as_ptr(),
            group_count: groups.len() as u32,
            p_groups: groups.as_ptr(),
            max_pipeline_ray_recursion_depth: spec.max_recursion_depth.clamp(1, max_depth),
            p_library_info: ptr::null(),
            p_library_interface: ptr::null(),
            p_dynamic_state: ptr::null(),
            layout: layout.pipe_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipe: VkPipeline = 0;
        let res = unsafe {
            create_rt(
                dev,
                0,
                self.pipeline_cache,
                1,
                &rt_ci,
                ptr::null(),
                &mut pipe,
            )
        };
        if res != VK_SUCCESS {
            unsafe {
                (dfns.destroy_pipeline_layout)(dev, layout.pipe_layout, ptr::null());
                (self.fns.destroy_descriptor_set_layout)(dev, layout.set_layout, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkCreateRayTracingPipelinesKHR failed: {res}"),
            ));
        }

        let handle_size = SbtAlignment::from_adapter_props(
            self.vk_dev.adapter_info().rt_shader_group_handle_size,
            self.vk_dev.adapter_info().rt_shader_group_handle_alignment,
            self.vk_dev.adapter_info().rt_shader_group_base_alignment,
        )
        .effective_handle_size() as usize;
        let total_bytes = group_names.len() * handle_size;
        let mut raw_handles = vec![0u8; total_bytes];
        if !group_names.is_empty() {
            let h_res = unsafe {
                get_handles(
                    dev,
                    pipe,
                    0,
                    group_names.len() as u32,
                    total_bytes,
                    raw_handles.as_mut_ptr().cast(),
                )
            };
            if h_res != VK_SUCCESS {
                unsafe {
                    (dfns.destroy_pipeline)(dev, pipe, ptr::null());
                    (dfns.destroy_pipeline_layout)(dev, layout.pipe_layout, ptr::null());
                    (self.fns.destroy_descriptor_set_layout)(dev, layout.set_layout, ptr::null());
                }
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12_vk_exec",
                    format!("vkGetRayTracingShaderGroupHandlesKHR failed: {h_res}"),
                ));
            }
        }

        let mut export_handles = BTreeMap::new();
        for (idx, name) in group_names.into_iter().enumerate() {
            let start = idx * handle_size;
            export_handles.insert(name, raw_handles[start..start + handle_size].to_vec());
        }
        self.pipelines_compiled_since_flush += 1;
        self.rt_pipelines.insert(
            spec.id,
            CachedRtPipe {
                pipeline: pipe,
                layout,
                export_handles: export_handles.clone(),
            },
        );
        Ok(export_handles)
    }

    fn alloc_transient_bda_instance_buffer(&mut self, bytes: &[u8]) -> Result<VkBuffer, AlError> {
        let size = (bytes.len() as u64).max(256);
        let usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
            | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
            | VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size,
            usage,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut buf: VkBuffer = 0;
        let res = unsafe { (dfns.create_buffer)(dev, &ci, ptr::null(), &mut buf) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkCreateBuffer(rt_staging) failed: {res}"),
            ));
        }
        let mut reqs: VkMemoryRequirements = unsafe { zeroed() };
        unsafe { (dfns.get_buffer_memory_requirements)(dev, buf, &mut reqs) };
        let props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let Some(mem_idx) = self
            .vk_dev
            .find_memory_type(reqs.memory_type_bits, props, props)
        else {
            unsafe { (dfns.destroy_buffer)(dev, buf, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12_vk_exec",
                "no memory type for RT instance buffer",
            ));
        };
        let flags_info = VkMemoryAllocateFlagsInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: ptr::null(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };
        let ai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: (&raw const flags_info).cast(),
            allocation_size: reqs.size.max(size),
            memory_type_index: mem_idx,
        };
        let mut mem: VkDeviceMemory = 0;
        if unsafe { (dfns.allocate_memory)(dev, &ai, ptr::null(), &mut mem) } != VK_SUCCESS {
            unsafe { (dfns.destroy_buffer)(dev, buf, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkAllocateMemory(rt_staging) failed",
            ));
        }
        if unsafe { (dfns.bind_buffer_memory)(dev, buf, mem, 0) } != VK_SUCCESS {
            unsafe {
                (dfns.destroy_buffer)(dev, buf, ptr::null());
                (dfns.free_memory)(dev, mem, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkBindBufferMemory(rt_staging) failed",
            ));
        }
        let mut mapped: *mut c_void = ptr::null_mut();
        if unsafe { (dfns.map_memory)(dev, mem, 0, size, 0, &mut mapped) } == VK_SUCCESS {
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.cast::<u8>(), bytes.len());
                (dfns.unmap_memory)(dev, mem);
            }
        }
        self.inline_ubo_bufs.push(GpuBufferRes {
            buffer: buf,
            memory: mem,
            memory_offset: 0,
            memory_size: size,
            owns_memory: true,
            size_bytes: size,
            host_visible: true,
            mapped_addr: 0,
            pending_write_stage2: 0,
            pending_write_access2: 0,
            pending_read_stage2: 0,
            visible_read_stage2: 0,
            visible_read_access2: 0,
        });
        Ok(buf)
    }

    #[allow(dead_code)]
    pub(super) fn record_build_raytracing_as(
        &mut self,
        vk_cmd: VkCommandBuffer,
        dst: (u64, u64),
        scratch: (u64, u64),
        inputs: &D3d12ExecRtAsInputs,
        vk_barriers: &mut usize,
    ) -> Result<(), AlError> {
        self.record_build_raytracing_as_ex(
            vk_cmd,
            dst,
            scratch,
            None,
            D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
            inputs,
            vk_barriers,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_build_raytracing_as_ex(
        &mut self,
        vk_cmd: VkCommandBuffer,
        (dst_res_id, dst_offset): (u64, u64),
        (scratch_res_id, scratch_offset): (u64, u64),
        src_as: Option<(u64, u64)>,
        d3d12_build_flags: u32,
        inputs: &D3d12ExecRtAsInputs,
        vk_barriers: &mut usize,
    ) -> Result<(), AlError> {
        let create_as = self.rt_fns.create_as.ok_or_else(|| {
            AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12_vk_exec",
                "VK_KHR_acceleration_structure unavailable on adapter",
            )
        })?;
        let get_sizes = self.rt_fns.get_as_build_sizes.unwrap();
        let get_as_addr = self.rt_fns.get_as_device_address.unwrap();
        let cmd_build = self.rt_fns.cmd_build_as.unwrap();

        let (requested_vk_flags, vk_mode) = d3d12_rt_as_build_flags_to_vk(d3d12_build_flags);
        let is_update = vk_mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        let (src_as_handle, effective_vk_flags) = if is_update {
            let src_key = src_as.unwrap_or((dst_res_id, dst_offset));
            let Some(src_entry) = self.accel_structs.get(&src_key) else {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!(
                        "PERFORM_UPDATE requires an existing source AS at ({}, {})",
                        src_key.0, src_key.1
                    ),
                ));
            };
            if (src_entry.build_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) == 0 {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!(
                        "PERFORM_UPDATE source AS at ({}, {}) was not built with ALLOW_UPDATE",
                        src_key.0, src_key.1
                    ),
                ));
            }
            // Per Vulkan VUID-vkCmdBuildAccelerationStructuresKHR-mode-04628,
            // UPDATE must reuse the exact build flags of the source AS.
            (src_entry.handle, src_entry.build_flags)
        } else {
            (0, requested_vk_flags)
        };

        // Ensure any prior GPU writes (e.g. transfer or compute writes updating
        // vertex/index/AABB/instance buffers before a BLAS refit or TLAS update)
        // are visible to the acceleration structure build stage.
        let mut input_buf_ids: Vec<u64> = vec![scratch_res_id];
        match inputs {
            D3d12ExecRtAsInputs::BottomLevelTriangles(tris) => {
                for t in tris {
                    input_buf_ids.push(t.vertex_res_id);
                    if let Some(ib_id) = t.index_res_id {
                        input_buf_ids.push(ib_id);
                    }
                }
            }
            D3d12ExecRtAsInputs::BottomLevelGeometries(geoms) => {
                for g in geoms {
                    match g {
                        D3d12ExecRtGeomSpec::Triangles(t) => {
                            input_buf_ids.push(t.vertex_res_id);
                            if let Some(ib_id) = t.index_res_id {
                                input_buf_ids.push(ib_id);
                            }
                        }
                        D3d12ExecRtGeomSpec::Aabbs(a) => {
                            input_buf_ids.push(a.aabb_res_id);
                        }
                    }
                }
            }
            D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id, ..
            } => {
                input_buf_ids.push(*instance_buf_id);
            }
        }
        let mut has_pending_input_write = false;
        for id in &input_buf_ids {
            if let Some(b) = self.buffers.get(id) {
                if b.pending_write_stage2 != 0 {
                    has_pending_input_write = true;
                    break;
                }
            }
        }
        if has_pending_input_write {
            let pre_mb = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_MEMORY_WRITE_BIT,
                dst_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR
                    | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
                    | VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_MEMORY_READ_BIT,
            };
            unsafe {
                (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                    vk_cmd,
                    crate::vulkan::VK_PIPELINE_STAGE_TRANSFER_BIT
                        | crate::vulkan::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                        | VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    0,
                    1,
                    (&raw const pre_mb).cast(),
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                );
            }
            for id in &input_buf_ids {
                if let Some(b) = self.buffers.get_mut(id) {
                    b.pending_write_stage2 = 0;
                    b.pending_write_access2 = 0;
                    b.pending_read_stage2 = 0;
                    b.visible_read_stage2 = 0;
                    b.visible_read_access2 = 0;
                }
            }
            *vk_barriers += 1;
        }

        let (dst_buf, dst_size_total) = self
            .buffers
            .get(&dst_res_id)
            .map(|b| (b.buffer, b.size_bytes))
            .ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("missing AS storage buffer {dst_res_id}"),
                )
            })?;
        let scratch_buf = self
            .buffers
            .get(&scratch_res_id)
            .map(|b| b.buffer)
            .ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("missing AS scratch buffer {scratch_res_id}"),
                )
            })?;
        let scratch_bda = self
            .buffer_device_address(scratch_buf)?
            .wrapping_add(scratch_offset);

        let (is_tlas, geoms, range_infos, prim_counts): (
            bool,
            Vec<VkAccelerationStructureGeometryKHR>,
            Vec<VkAccelerationStructureBuildRangeInfoKHR>,
            Vec<u32>,
        ) = match inputs {
            D3d12ExecRtAsInputs::BottomLevelTriangles(tris) => {
                let mut g_vec = Vec::with_capacity(tris.len());
                let mut r_vec = Vec::with_capacity(tris.len());
                let mut c_vec = Vec::with_capacity(tris.len());
                for t in tris {
                    let (geom, prims) =
                        self.vk_geom_for_spec(&D3d12ExecRtGeomSpec::Triangles(t.clone()), true)?;
                    g_vec.push(geom);
                    r_vec.push(VkAccelerationStructureBuildRangeInfoKHR {
                        primitive_count: prims,
                        primitive_offset: 0,
                        first_vertex: 0,
                        transform_offset: 0,
                    });
                    c_vec.push(prims);
                }
                (false, g_vec, r_vec, c_vec)
            }
            D3d12ExecRtAsInputs::BottomLevelGeometries(geoms) => {
                let mut g_vec = Vec::with_capacity(geoms.len());
                let mut r_vec = Vec::with_capacity(geoms.len());
                let mut c_vec = Vec::with_capacity(geoms.len());
                for spec in geoms {
                    let (geom, prims) = self.vk_geom_for_spec(spec, true)?;
                    g_vec.push(geom);
                    r_vec.push(VkAccelerationStructureBuildRangeInfoKHR {
                        primitive_count: prims,
                        primitive_offset: 0,
                        first_vertex: 0,
                        transform_offset: 0,
                    });
                    c_vec.push(prims);
                }
                (false, g_vec, r_vec, c_vec)
            }
            D3d12ExecRtAsInputs::TopLevelInstances {
                instance_buf_id,
                instance_buf_offset,
                instance_count,
                instance_blas_targets,
            } => {
                let n = (*instance_count).max(1);
                if n > MAX_TLAS_INSTANCES {
                    return Err(AlError::invalid_input(
                        "rhi::d3d12_vk_exec",
                        format!("TLAS instance_count {n} exceeds safety cap {MAX_TLAS_INSTANCES}"),
                    ));
                }
                let byte_len = (n as usize).checked_mul(64).ok_or_else(|| {
                    AlError::invalid_input(
                        "rhi::d3d12_vk_exec",
                        "TLAS instance buffer size overflow",
                    )
                })?;
                let (inst_host, inst_buf, inst_buf_size) = self
                    .buffers
                    .get(instance_buf_id)
                    .map(|b| (b.host_visible, b.buffer, b.size_bytes))
                    .ok_or_else(|| {
                        AlError::invalid_input(
                            "rhi::d3d12_vk_exec",
                            format!("missing TLAS instance buffer {instance_buf_id}"),
                        )
                    })?;

                let inst_bda = if inst_host && !instance_blas_targets.is_empty() {
                    let mut raw_bytes = vec![0u8; byte_len];
                    let avail = inst_buf_size.saturating_sub(*instance_buf_offset) as usize;
                    let copy_len = avail.min(byte_len);
                    if copy_len > 0 {
                        // Read through `readback_buffer_slice_nowait` so persistently mapped
                        // slab/heap/committed buffers use `mapped_addr` directly instead of
                        // calling `vkMapMemory`/`vkUnmapMemory` on shared slab memory (which
                        // unmaps sibling buffers in the same slab on AMD RADV and triggers
                        // SIGSEGV on subsequent `mapped_addr` reads).
                        let src_bytes = self.readback_buffer_slice_nowait(
                            *instance_buf_id,
                            *instance_buf_offset,
                            copy_len,
                        )?;
                        let n_copy = src_bytes.len().min(copy_len);
                        raw_bytes[..n_copy].copy_from_slice(&src_bytes[..n_copy]);
                    }
                    for (idx, &(blas_res_id, blas_off)) in
                        instance_blas_targets.iter().take(n as usize).enumerate()
                    {
                        if let Some(blas) = self.accel_structs.get(&(blas_res_id, blas_off)) {
                            let off = idx * 64 + 56;
                            raw_bytes[off..off + 8]
                                .copy_from_slice(&blas.device_address.to_le_bytes());
                        }
                    }
                    let patched_buf = self.alloc_transient_bda_instance_buffer(&raw_bytes)?;
                    self.buffer_device_address(patched_buf)?
                } else {
                    self.buffer_device_address(inst_buf)?
                        .wrapping_add(*instance_buf_offset)
                };

                let g = VkAccelerationStructureGeometryKHR {
                    s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                    p_next: ptr::null(),
                    geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
                    geometry: VkAccelerationStructureGeometryDataKHR {
                        instances: VkAccelerationStructureGeometryInstancesDataKHR {
                            s_type:
                                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                            p_next: ptr::null(),
                            array_of_pointers: 0,
                            data: VkDeviceOrHostAddressConstKHR {
                                device_address: inst_bda,
                            },
                        },
                    },
                    flags: 0,
                };
                let r = VkAccelerationStructureBuildRangeInfoKHR {
                    primitive_count: n,
                    primitive_offset: 0,
                    first_vertex: 0,
                    transform_offset: 0,
                };
                (true, vec![g], vec![r], vec![n])
            }
        };

        let mut size_query = VkAccelerationStructureBuildGeometryInfoKHR {
            s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            p_next: ptr::null(),
            as_type: if is_tlas {
                VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
            } else {
                VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR
            },
            flags: effective_vk_flags,
            mode: VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
            src_acceleration_structure: 0,
            dst_acceleration_structure: 0,
            geometry_count: geoms.len() as u32,
            p_geometries: geoms.as_ptr(),
            pp_geometries: ptr::null(),
            scratch_data: VkDeviceOrHostAddressKHR {
                device_address: scratch_bda,
            },
        };
        let mut build_sizes: VkAccelerationStructureBuildSizesInfoKHR = unsafe { zeroed() };
        build_sizes.s_type = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        let dev = self.vk_dev.vk_device();
        unsafe {
            get_sizes(
                dev,
                VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                &size_query,
                prim_counts.as_ptr(),
                &mut build_sizes,
            );
        }

        let needed_as_bytes = build_sizes.acceleration_structure_size.max(256);
        let max_avail = dst_size_total.saturating_sub(dst_offset);
        if needed_as_bytes > max_avail {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("AS destination buffer ({max_avail} B) smaller than required {needed_as_bytes} B"),
            ));
        }

        let as_handle = match self.accel_structs.get_mut(&(dst_res_id, dst_offset)) {
            Some(existing) if existing.size_bytes >= needed_as_bytes => {
                existing.build_flags = effective_vk_flags;
                existing.handle
            }
            _ if is_update
                && src_as.unwrap_or((dst_res_id, dst_offset)) == (dst_res_id, dst_offset) =>
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12_vk_exec",
                    format!(
                        "in-place PERFORM_UPDATE destination AS ({dst_res_id}, {dst_offset}) is smaller than required {needed_as_bytes} B"
                    ),
                ));
            }
            _ => {
                if let Some(old) = self.accel_structs.remove(&(dst_res_id, dst_offset)) {
                    if let Some(destroy_as) = self.rt_fns.destroy_as {
                        unsafe { destroy_as(dev, old.handle, ptr::null()) };
                    }
                }
                let ci = VkAccelerationStructureCreateInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                    p_next: ptr::null(),
                    create_flags: 0,
                    buffer: dst_buf,
                    offset: dst_offset,
                    size: needed_as_bytes,
                    as_type: size_query.as_type,
                    device_address: 0,
                };
                let mut h: VkAccelerationStructureKHR = 0;
                let res = unsafe { create_as(dev, &ci, ptr::null(), &mut h) };
                if res != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12_vk_exec",
                        format!("vkCreateAccelerationStructureKHR failed: {res}"),
                    ));
                }
                let addr_info = VkAccelerationStructureDeviceAddressInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
                    p_next: ptr::null(),
                    acceleration_structure: h,
                };
                let dev_addr = unsafe { get_as_addr(dev, &addr_info) };
                self.accel_structs.insert(
                    (dst_res_id, dst_offset),
                    GpuAccelStructRes {
                        handle: h,
                        device_address: dev_addr,
                        size_bytes: needed_as_bytes,
                        build_flags: effective_vk_flags,
                    },
                );
                h
            }
        };

        size_query.mode = vk_mode;
        size_query.src_acceleration_structure = src_as_handle;
        size_query.dst_acceleration_structure = as_handle;
        let p_ranges: Vec<*const VkAccelerationStructureBuildRangeInfoKHR> =
            vec![range_infos.as_ptr()];
        unsafe {
            cmd_build(vk_cmd, 1, &size_query, p_ranges.as_ptr());
        }

        let mb = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            dst_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR
                | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
                | VK_ACCESS_SHADER_READ_BIT,
        };
        let dst_stage = if self.rt_fns.cmd_trace_rays.is_some() {
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
                | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR
                | crate::vulkan::VK_PIPELINE_STAGE_VERTEX_SHADER_BIT
                | crate::vulkan::VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                | crate::vulkan::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
        } else {
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
                | crate::vulkan::VK_PIPELINE_STAGE_VERTEX_SHADER_BIT
                | crate::vulkan::VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                | crate::vulkan::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
        };
        unsafe {
            (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                vk_cmd,
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                dst_stage,
                0,
                1,
                (&raw const mb).cast(),
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        *vk_barriers += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_trace_rays(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: &mut super::descriptors::BatchDescPoolState,
        pso_id: u64,
        bindings: &[D3d12ExecBoundSlot],
        raygen: &D3d12ExecRtDispatchTableRegion,
        miss: &D3d12ExecRtDispatchTableRegion,
        hit_group: &D3d12ExecRtDispatchTableRegion,
        callable: &D3d12ExecRtDispatchTableRegion,
        width: u32,
        height: u32,
        depth: u32,
        vk_barriers: &mut usize,
    ) -> Result<(), AlError> {
        let cmd_trace = self.rt_fns.cmd_trace_rays.ok_or_else(|| {
            AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12_vk_exec",
                "vkCmdTraceRaysKHR unavailable on adapter",
            )
        })?;
        if width == 0 || height == 0 || depth == 0 {
            return Ok(());
        }
        self.record_trace_rays_inner(
            vk_cmd,
            queue_kind,
            batch_pool,
            pso_id,
            bindings,
            raygen,
            miss,
            hit_group,
            callable,
            None,
            Some((cmd_trace, width, height, depth)),
            vk_barriers,
        )
    }

    /// Validates `DispatchRaysIndirect` argument buffer existence, 4-byte offset alignment,
    /// and 12-byte (`VkTraceRaysIndirectCommandKHR`) bounds before touching Vulkan.
    pub(super) fn validate_trace_rays_indirect_args(
        &self,
        arg_buf_id: u64,
        arg_offset: u64,
    ) -> Result<(VkBuffer, u64), AlError> {
        // Vulkan spec VUID-vkCmdTraceRaysIndirectKHR-indirectDeviceAddress-03634: 4-byte aligned.
        if (arg_offset & 3) != 0 {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("DispatchRaysIndirect arg_offset ({arg_offset}) must be 4-byte aligned"),
            ));
        }
        let (arg_buf, arg_size) = self
            .buffers
            .get(&arg_buf_id)
            .map(|b| (b.buffer, b.size_bytes))
            .ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("missing DispatchRaysIndirect argument buffer {arg_buf_id}"),
                )
            })?;
        let needed = std::mem::size_of::<VkTraceRaysIndirectCommandKHR>() as u64;
        if !arg_offset
            .checked_add(needed)
            .is_some_and(|end| end <= arg_size)
        {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "DispatchRaysIndirect region [{arg_offset}..{}) exceeds buffer {arg_buf_id} size ({arg_size} B)",
                    arg_offset.saturating_add(needed)
                ),
            ));
        }
        Ok((arg_buf, arg_size))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_trace_rays_indirect(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: &mut super::descriptors::BatchDescPoolState,
        pso_id: u64,
        bindings: &[D3d12ExecBoundSlot],
        raygen: &D3d12ExecRtDispatchTableRegion,
        miss: &D3d12ExecRtDispatchTableRegion,
        hit_group: &D3d12ExecRtDispatchTableRegion,
        callable: &D3d12ExecRtDispatchTableRegion,
        arg_buf_id: u64,
        arg_offset: u64,
        vk_barriers: &mut usize,
    ) -> Result<(), AlError> {
        let _ = self.rt_fns.cmd_trace_rays_indirect.ok_or_else(|| {
            AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12_vk_exec",
                "vkCmdTraceRaysIndirectKHR unavailable on adapter",
            )
        })?;
        let (arg_buf, _arg_size) =
            self.validate_trace_rays_indirect_args(arg_buf_id, arg_offset)?;
        let indirect_bda = self
            .buffer_device_address(arg_buf)?
            .wrapping_add(arg_offset);
        if (indirect_bda & 3) != 0 {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "DispatchRaysIndirect device address {indirect_bda:#x} must be 4-byte aligned"
                ),
            ));
        }
        self.record_trace_rays_indirect_bda(
            vk_cmd,
            queue_kind,
            batch_pool,
            pso_id,
            bindings,
            raygen,
            miss,
            hit_group,
            callable,
            indirect_bda,
            vk_barriers,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_trace_rays_indirect_bda(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: &mut super::descriptors::BatchDescPoolState,
        pso_id: u64,
        bindings: &[D3d12ExecBoundSlot],
        raygen: &D3d12ExecRtDispatchTableRegion,
        miss: &D3d12ExecRtDispatchTableRegion,
        hit_group: &D3d12ExecRtDispatchTableRegion,
        callable: &D3d12ExecRtDispatchTableRegion,
        indirect_bda: VkDeviceAddress,
        vk_barriers: &mut usize,
    ) -> Result<(), AlError> {
        let cmd_trace_indirect = self.rt_fns.cmd_trace_rays_indirect.ok_or_else(|| {
            AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12_vk_exec",
                "vkCmdTraceRaysIndirectKHR unavailable on adapter",
            )
        })?;
        self.record_trace_rays_inner(
            vk_cmd,
            queue_kind,
            batch_pool,
            pso_id,
            bindings,
            raygen,
            miss,
            hit_group,
            callable,
            Some((cmd_trace_indirect, indirect_bda)),
            None,
            vk_barriers,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_trace_rays_inner(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: &mut super::descriptors::BatchDescPoolState,
        pso_id: u64,
        bindings: &[D3d12ExecBoundSlot],
        raygen: &D3d12ExecRtDispatchTableRegion,
        miss: &D3d12ExecRtDispatchTableRegion,
        hit_group: &D3d12ExecRtDispatchTableRegion,
        callable: &D3d12ExecRtDispatchTableRegion,
        indirect: Option<(FnCmdTraceRaysIndirectKHR, VkDeviceAddress)>,
        direct: Option<(FnCmdTraceRaysKHR, u32, u32, u32)>,
        vk_barriers: &mut usize,
    ) -> Result<(), AlError> {
        if raygen.res_id == 0 || raygen.size == 0 {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                "TraceRays requires a non-empty raygen SBT region",
            ));
        }

        let mut uav_img_ids = Vec::new();
        for_each_storage_image_id(bindings, |id| uav_img_ids.push(id));
        for &rid in &uav_img_ids {
            if let Some(img) = self.images.get_mut(&rid) {
                transition_image_layout_for_queue(
                    &self.vk_dev,
                    vk_cmd,
                    img,
                    VK_IMAGE_LAYOUT_GENERAL,
                    queue_kind,
                    vk_barriers,
                );
            }
        }
        // Order prior AS builds, transfers, compute dispatches, and graphics writes before
        // VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR reads/writes (TLAS, SBT, storage views),
        // and include DRAW_INDIRECT_BIT / INDIRECT_COMMAND_READ_BIT for indirect dispatch args.
        let (prior_stage, prior_access, follow_stage) = match queue_kind {
            D3d12ExecQueueKind::Compute => (
                crate::vulkan::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    | crate::vulkan::VK_PIPELINE_STAGE_TRANSFER_BIT
                    | crate::vulkan::VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT
                    | VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
                    | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_MEMORY_WRITE_BIT
                    | VK_ACCESS_SHADER_WRITE_BIT
                    | crate::vulkan::VK_ACCESS_TRANSFER_WRITE_BIT
                    | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                crate::vulkan::VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    | crate::vulkan::VK_PIPELINE_STAGE_TRANSFER_BIT
                    | crate::vulkan::VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT
                    | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
            ),
            D3d12ExecQueueKind::Direct | D3d12ExecQueueKind::Copy => (
                direct_global_rw_stage_mask()
                    | VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
                    | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_MEMORY_WRITE_BIT
                    | VK_ACCESS_SHADER_WRITE_BIT
                    | crate::vulkan::VK_ACCESS_TRANSFER_WRITE_BIT
                    | crate::vulkan::VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                    | crate::vulkan::VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
                    | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                direct_global_rw_stage_mask() | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
            ),
        };
        let (pre_dst_stage, pre_dst_access) = if indirect.is_some() {
            (
                VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR
                    | crate::vulkan::VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_SHADER_WRITE_BIT
                    | VK_ACCESS_UNIFORM_READ_BIT
                    | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR
                    | crate::vulkan::VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
            )
        } else {
            (
                VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_SHADER_WRITE_BIT
                    | VK_ACCESS_UNIFORM_READ_BIT
                    | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
            )
        };
        let pre_mb = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: prior_access,
            dst_access_mask: pre_dst_access,
        };
        unsafe {
            (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                vk_cmd,
                prior_stage,
                pre_dst_stage,
                0,
                1,
                (&raw const pre_mb).cast(),
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        *vk_barriers += 1;

        let (pipe, pipe_layout, set_layout, binding_defs, storage_image_kinds, binding_counts) = {
            let rp = self.rt_pipelines.get(&pso_id).ok_or_else(|| {
                AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown RT PSO {pso_id}"))
            })?;
            (
                rp.pipeline,
                rp.layout.pipe_layout,
                rp.layout.set_layout,
                rp.layout.binding_defs.clone(),
                rp.layout.storage_image_kinds.clone(),
                rp.layout.binding_counts.clone(),
            )
        };
        let mut desc_scratch = DescriptorWriteScratch::default();
        let dset = self.allocate_and_write_descriptor_set_cached(
            batch_pool,
            set_layout,
            &binding_defs,
            bindings,
            Some(&storage_image_kinds),
            Some(&binding_counts),
            &mut desc_scratch,
            None,
        )?;

        let info = self.vk_dev.adapter_info();
        let sbt_align = SbtAlignment::from_adapter_props(
            info.rt_shader_group_handle_size,
            info.rt_shader_group_handle_alignment,
            info.rt_shader_group_base_alignment,
        );
        let resolve_region = |label: &str,
                              reg: &D3d12ExecRtDispatchTableRegion,
                              is_rg: bool|
         -> Result<VkStridedDeviceAddressRegionKHR, AlError> {
            if reg.res_id == 0 || reg.size == 0 {
                return Ok(VkStridedDeviceAddressRegionKHR::default());
            }
            let (buf, buf_size) = self
                .buffers
                .get(&reg.res_id)
                .map(|b| (b.buffer, b.size_bytes))
                .ok_or_else(|| {
                    AlError::invalid_input(
                        "rhi::d3d12_vk_exec",
                        format!("missing SBT buffer {}", reg.res_id),
                    )
                })?;
            let base_bda = self.buffer_device_address(buf)?;
            let vk_reg = map_sbt_region_to_vk_aligned(
                base_bda, reg.offset, reg.size, reg.stride, sbt_align, is_rg,
            )?;
            let end = reg.offset.checked_add(vk_reg.size).ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("SBT {label} region overflows u64"),
                )
            })?;
            if end > buf_size {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!(
                        "SBT {label} region [{}..{end}) exceeds buffer {} size ({buf_size} B)",
                        reg.offset, reg.res_id
                    ),
                ));
            }
            Ok(vk_reg)
        };

        let rg_tbl = resolve_region("raygen", raygen, true)?;
        let ms_tbl = resolve_region("miss", miss, false)?;
        let hg_tbl = resolve_region("hit_group", hit_group, false)?;
        let cb_tbl = resolve_region("callable", callable, false)?;

        unsafe {
            (self.vk_dev.device_fns().cmd_bind_pipeline)(
                vk_cmd,
                VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                pipe,
            );
            if dset != VK_NULL_HANDLE {
                (self.fns.cmd_bind_descriptor_sets)(
                    vk_cmd,
                    VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                    pipe_layout,
                    0,
                    1,
                    &dset,
                    0,
                    ptr::null(),
                );
            }
            if let Some((cmd_indirect, bda)) = indirect {
                cmd_indirect(vk_cmd, &rg_tbl, &ms_tbl, &hg_tbl, &cb_tbl, bda);
            } else if let Some((cmd_trace, width, height, depth)) = direct {
                cmd_trace(
                    vk_cmd, &rg_tbl, &ms_tbl, &hg_tbl, &cb_tbl, width, height, depth,
                );
            }
        }
        // Make RT shader writes to storage images and output buffers visible to downstream
        // transfers, compute shaders, graphics stages, subsequent TraceRays calls, and
        // direct CPU host readback on discrete GPUs (e.g. AMD RADV / NVIDIA).
        let post_mb = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_MEMORY_READ_BIT
                | VK_ACCESS_MEMORY_WRITE_BIT
                | VK_ACCESS_SHADER_READ_BIT
                | VK_ACCESS_SHADER_WRITE_BIT
                | VK_ACCESS_UNIFORM_READ_BIT
                | crate::vulkan::VK_ACCESS_TRANSFER_READ_BIT
                | crate::vulkan::VK_ACCESS_TRANSFER_WRITE_BIT
                | crate::vulkan::VK_ACCESS_HOST_READ_BIT,
        };
        unsafe {
            (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                vk_cmd,
                VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                follow_stage | crate::vulkan::VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                (&raw const post_mb).cast(),
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        *vk_barriers += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::types::*;
    use super::*;

    #[test]
    fn map_sbt_region_to_vk_handles_raygen_and_strided_tables() {
        let rg = map_sbt_region_to_vk(0x1000_0000, 0x40, 32, 32, 32, true);
        assert_eq!(rg.device_address, 0x1000_0040);
        assert_eq!(rg.stride, 32);
        assert_eq!(rg.size, 32);

        let rg_zero_stride = map_sbt_region_to_vk(0x1000_0000, 0, 32, 0, 32, true);
        assert_eq!(rg_zero_stride.stride, 32);
        assert_eq!(rg_zero_stride.size, 32);

        let hg = map_sbt_region_to_vk(0x2000_0000, 0x80, 128, 64, 32, false);
        assert_eq!(hg.device_address, 0x2000_0080);
        assert_eq!(hg.stride, 64);
        assert_eq!(hg.size, 128);

        let empty = map_sbt_region_to_vk(0x2000_0000, 0, 0, 32, 32, false);
        assert_eq!(empty.device_address, 0);
        assert_eq!(empty.stride, 0);
        assert_eq!(empty.size, 0);
    }

    #[test]
    fn sbt_alignment_and_packing_honors_driver_properties_and_payloads() {
        // Lavapipe-like properties: handleSize=32, handleAlign=16, baseAlign=32.
        let lvp = SbtAlignment::from_adapter_props(32, 16, 32);
        let h_rg = [0x11u8; 32];
        let h_m0 = [0x22u8; 32];
        let h_m1 = [0x33u8; 32];
        let h_hg = [0x44u8; 32];
        let h_cb = [0x55u8; 32];
        let payload_rg = [0xAAu8; 8];
        let payload_hg = [0xBBu8; 20];

        let (bytes, layout) = pack_sbt_buffer(
            lvp,
            SbtRecord {
                handle: &h_rg,
                data: &payload_rg,
            },
            &[SbtRecord::handle_only(&h_m0), SbtRecord::handle_only(&h_m1)],
            &[SbtRecord {
                handle: &h_hg,
                data: &payload_hg,
            }],
            &[SbtRecord::handle_only(&h_cb)],
        )
        .expect("pack lavapipe SBT");

        assert_eq!(layout.raygen.offset, 0);
        assert_eq!(layout.raygen.stride, 48); // align_up(32 + 8, 16)
        assert_eq!(layout.raygen.size, 48);
        assert_eq!(layout.miss.offset, 64); // align_up(48, 32)
        assert_eq!(layout.miss.stride, 32);
        assert_eq!(layout.miss.size, 64);
        assert_eq!(layout.hit_group.offset, 128); // align_up(128, 32)
        assert_eq!(layout.hit_group.stride, 64); // align_up(32 + 20, 16)
        assert_eq!(layout.hit_group.size, 64);
        assert_eq!(layout.callable.offset, 192);
        assert_eq!(layout.callable.stride, 32);
        assert_eq!(layout.callable.size, 32);
        assert_eq!(layout.total_bytes, 224);
        assert_eq!(bytes.len(), 224);

        assert_eq!(&bytes[0..32], &h_rg);
        assert_eq!(&bytes[32..40], &payload_rg);
        assert_eq!(&bytes[40..48], &[0u8; 8]);
        assert_eq!(&bytes[64..96], &h_m0);
        assert_eq!(&bytes[96..128], &h_m1);
        assert_eq!(&bytes[128..160], &h_hg);
        assert_eq!(&bytes[160..180], &payload_hg);
        assert_eq!(&bytes[180..192], &[0u8; 12]);
        assert_eq!(&bytes[192..224], &h_cb);

        // Discrete GPU-like properties: handleSize=32, handleAlign=32, baseAlign=64.
        let dgpu = SbtAlignment::from_adapter_props(32, 32, 64);
        let (_, dlayout) = pack_sbt_buffer(
            dgpu,
            SbtRecord::handle_only(&h_rg),
            &[SbtRecord::handle_only(&h_m0)],
            &[SbtRecord {
                handle: &h_hg,
                data: &payload_hg,
            }],
            &[],
        )
        .expect("pack dGPU SBT");
        assert_eq!(dlayout.raygen.offset % 64, 0);
        assert_eq!(dlayout.miss.offset, 64);
        assert_eq!(dlayout.miss.stride, 32);
        assert_eq!(dlayout.hit_group.offset, 128);
        assert_eq!(dlayout.hit_group.stride, 64);
        assert_eq!(dlayout.callable.count, 0);
        assert_eq!(dlayout.callable.size, 0);
        assert_eq!(dlayout.total_bytes % 64, 0);

        let base_bda = 0x1000_0000u64;
        let vk_rg = dlayout.raygen.to_vk_region(base_bda);
        assert_eq!(vk_rg.device_address, base_bda);
        assert_eq!(vk_rg.stride, 32);
        assert_eq!(vk_rg.size, 32);
        assert_eq!(dlayout.callable.to_vk_region(base_bda).device_address, 0);
    }

    #[test]
    fn sbt_packing_and_mapping_reject_invalid_alignment_and_handles() {
        let align = SbtAlignment::from_adapter_props(32, 32, 64);
        let bad_handle = [0u8; 16];
        let err = pack_sbt_buffer(align, SbtRecord::handle_only(&bad_handle), &[], &[], &[])
            .expect_err("must reject 16-byte handle when handleSize is 32");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);

        // Unaligned base address.
        let err = map_sbt_region_to_vk_aligned(0x1000_0020, 0, 32, 32, align, true)
            .expect_err("must reject 32-byte aligned raygen address when baseAlign=64");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);

        // Unaligned stride.
        let err = map_sbt_region_to_vk_aligned(0x1000_0000, 0, 96, 48, align, false)
            .expect_err("must reject 48-byte stride when handleAlign=32");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);

        // Stride smaller than handleSize.
        let err = map_sbt_region_to_vk_aligned(0x1000_0000, 0, 64, 16, align, false)
            .expect_err("must reject stride smaller than handleSize");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);

        // Valid raygen with size equal to handle size succeeds with size == stride.
        let ok_rg = map_sbt_region_to_vk_aligned(0x1000_0000, 0x40, 32, 0, align, true)
            .expect("valid aligned raygen");
        assert_eq!(ok_rg.device_address, 0x1000_0040);
        assert_eq!(ok_rg.stride, 32);
        assert_eq!(ok_rg.size, 32);

        // Valid zero-stride miss table defaults to align_up(handle_size, handle_align).
        let ok_ms = map_sbt_region_to_vk_aligned(0x1000_0000, 0x80, 32, 0, align, false)
            .expect("valid aligned miss");
        assert_eq!(ok_ms.stride, 32);
        assert_eq!(ok_ms.size, 32);
    }

    #[test]
    fn rt_shader_group_builder_validates_all_stages_and_rejects_mismatches() {
        let dummy = |name: &str, stage: D3d12ExecRtShaderStage| D3d12ExecRtShaderSpec {
            export_name: name.to_owned(),
            stage,
            spirv: Vec::new(),
            bindings: Vec::new(),
        };
        let spec = D3d12ExecRtPsoSpec {
            id: 1,
            shaders: vec![
                dummy("rg", D3d12ExecRtShaderStage::RayGeneration),
                dummy("ms", D3d12ExecRtShaderStage::Miss),
                dummy("cb", D3d12ExecRtShaderStage::Callable),
                dummy("ch", D3d12ExecRtShaderStage::ClosestHit),
                dummy("ah", D3d12ExecRtShaderStage::AnyHit),
                dummy("is", D3d12ExecRtShaderStage::Intersection),
            ],
            hit_groups: vec![
                D3d12ExecRtHitGroupSpec {
                    name: "tri_hg".to_owned(),
                    group_type: 0,
                    closest_hit_export: Some("ch".to_owned()),
                    any_hit_export: Some("ah".to_owned()),
                    intersection_export: None,
                },
                D3d12ExecRtHitGroupSpec {
                    name: "proc_hg".to_owned(),
                    group_type: 1,
                    closest_hit_export: Some("ch".to_owned()),
                    any_hit_export: None,
                    intersection_export: Some("is".to_owned()),
                },
            ],
            max_recursion_depth: 2,
        };
        let groups = build_rt_shader_group_descs(&spec).expect("valid RT groups");
        assert_eq!(groups.len(), 5);
        assert_eq!(
            groups[0].group_type,
            VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR
        );
        assert_eq!(groups[0].general_shader, 0);
        assert_eq!(groups[1].name, "ms");
        assert_eq!(groups[2].name, "cb");
        assert_eq!(
            groups[3].group_type,
            VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR
        );
        assert_eq!(groups[3].closest_hit_shader, 3);
        assert_eq!(groups[3].any_hit_shader, 4);
        assert_eq!(groups[3].intersection_shader, VK_SHADER_UNUSED_KHR);
        assert_eq!(
            groups[4].group_type,
            VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR
        );
        assert_eq!(groups[4].intersection_shader, 5);
        assert_eq!(groups[4].closest_hit_shader, 3);

        // Empty shaders rejected.
        let empty_spec = D3d12ExecRtPsoSpec {
            id: 2,
            shaders: vec![],
            hit_groups: vec![],
            max_recursion_depth: 1,
        };
        assert_eq!(
            build_rt_shader_group_descs(&empty_spec).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );

        // Triangles hit group with intersection shader rejected.
        let bad_tri = D3d12ExecRtPsoSpec {
            id: 3,
            shaders: spec.shaders.clone(),
            hit_groups: vec![D3d12ExecRtHitGroupSpec {
                name: "bad_tri".to_owned(),
                group_type: 0,
                closest_hit_export: Some("ch".to_owned()),
                any_hit_export: None,
                intersection_export: Some("is".to_owned()),
            }],
            max_recursion_depth: 1,
        };
        assert_eq!(
            build_rt_shader_group_descs(&bad_tri).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );

        // Procedural hit group missing intersection shader rejected.
        let bad_proc = D3d12ExecRtPsoSpec {
            id: 4,
            shaders: spec.shaders.clone(),
            hit_groups: vec![D3d12ExecRtHitGroupSpec {
                name: "bad_proc".to_owned(),
                group_type: 1,
                closest_hit_export: Some("ch".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            }],
            max_recursion_depth: 1,
        };
        assert_eq!(
            build_rt_shader_group_descs(&bad_proc).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );

        // Stage mismatch (Miss assigned as ClosestHit) rejected.
        let bad_stage = D3d12ExecRtPsoSpec {
            id: 5,
            shaders: spec.shaders.clone(),
            hit_groups: vec![D3d12ExecRtHitGroupSpec {
                name: "bad_stage".to_owned(),
                group_type: 0,
                closest_hit_export: Some("ms".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            }],
            max_recursion_depth: 1,
        };
        assert_eq!(
            build_rt_shader_group_descs(&bad_stage).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn prebuild_fallback_or_hardware_returns_nonzero_aligned_sizes() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let exec = D3d12VkExecutor::new(dev).expect("executor init");
        let tri = [D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: 1,
            vertex_offset: 0,
            vertex_count: 3,
            vertex_stride: 12,
            vertex_format: 6,
            index_res_id: None,
            index_offset: 0,
            index_count: 0,
            index_format: 0,
            opaque: true,
        }];
        let blas_info = exec
            .query_rt_as_prebuild_info(false, &tri, 0)
            .expect("blas prebuild");
        assert!(blas_info.result_data_max_size_bytes >= 256);
        assert_eq!(blas_info.result_data_max_size_bytes % 256, 0);
        assert!(blas_info.scratch_data_size_bytes >= 256);

        let tlas_info = exec
            .query_rt_as_prebuild_info(true, &[], 1)
            .expect("tlas prebuild");
        assert!(tlas_info.result_data_max_size_bytes >= 256);
        assert_eq!(tlas_info.result_data_max_size_bytes % 256, 0);
    }

    #[test]
    fn live_vk_raytracing_pipeline_and_as_dispatch_executes_when_supported() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        if !dev.adapter_info().capabilities.ray_tracing_pipeline {
            return;
        }
        let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

        let dxbc = al_shader::build_m10_dxil_raytracing_lib_dxbc();
        let entries = al_shader::inspect_dxil_library_entries(&dxbc).expect("inspect RT lib");
        assert_eq!(entries.len(), 3);

        let local_cbvs = BTreeMap::new();
        let compile_entry = |name: &str, stage: D3d12ExecRtShaderStage| {
            let (c, _) = al_shader::compile_dxil_library_entry_to_spirv(
                &dxbc,
                name,
                &local_cbvs,
                al_shader::WaveTarget::Wave32,
                None,
                (0x10DE, 0x2803, 1),
                None,
            )
            .expect("compile RT entry");
            D3d12ExecRtShaderSpec {
                export_name: name.to_owned(),
                stage,
                spirv: c.spirv.words,
                bindings: c
                    .bindings
                    .iter()
                    .map(|b| D3d12ExecShaderBindingSpec {
                        kind: super::super::types::binding_kind_to_exec_code(b.kind),
                        register: b.register,
                        space: b.space,
                        spirv_binding: b.spirv_binding,
                    })
                    .collect(),
            }
        };

        let rg_spec = compile_entry("MyRaygenShader", D3d12ExecRtShaderStage::RayGeneration);
        let ch_spec = compile_entry("MyClosestHitShader", D3d12ExecRtShaderStage::ClosestHit);
        let ms_spec = compile_entry("MyMissShader", D3d12ExecRtShaderStage::Miss);
        let rg_bindings = rg_spec.bindings.clone();

        let pso_spec = D3d12ExecRtPsoSpec {
            id: 9501,
            shaders: vec![rg_spec, ch_spec, ms_spec],
            hit_groups: vec![D3d12ExecRtHitGroupSpec {
                name: "MyHitGroup".to_owned(),
                group_type: 0,
                closest_hit_export: Some("MyClosestHitShader".to_owned()),
                any_hit_export: None,
                intersection_export: None,
            }],
            max_recursion_depth: 1,
        };
        let handles = exec.ensure_rt_pso(&pso_spec).expect("create Vulkan RT PSO");
        let h_rg = &handles["MyRaygenShader"];
        let h_ms = &handles["MyMissShader"];
        let h_hg = &handles["MyHitGroup"];
        assert_eq!(h_rg.len(), 32);
        assert_eq!(h_ms.len(), 32);
        assert_eq!(h_hg.len(), 32);

        let verts: [f32; 9] = [-0.5, -0.5, 0.0, 0.0, 0.5, 0.0, 0.5, -0.5, 0.0];
        let mut vb_bytes = Vec::with_capacity(36);
        for v in verts {
            vb_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let tri_spec = [D3d12ExecRtTriangleGeomSpec {
            vertex_res_id: 1,
            vertex_offset: 0,
            vertex_count: 3,
            vertex_stride: 12,
            vertex_format: 6,
            index_res_id: None,
            index_offset: 0,
            index_count: 0,
            index_format: 0,
            opaque: true,
        }];
        let blas_info = exec
            .query_rt_as_prebuild_info(false, &tri_spec, 0)
            .expect("blas prebuild");
        let tlas_info = exec
            .query_rt_as_prebuild_info(true, &[], 1)
            .expect("tlas prebuild");

        let mut inst_bytes = [0u8; 64];
        for (i, val) in [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ]
        .iter()
        .enumerate()
        {
            inst_bytes[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
        inst_bytes[48..52].copy_from_slice(&(0xFFu32 << 24).to_le_bytes());

        let mut sbt_rg = [0u8; 64];
        sbt_rg[..32].copy_from_slice(h_rg);
        let mut sbt_ms = [0u8; 64];
        sbt_ms[..32].copy_from_slice(h_ms);
        let mut sbt_hg = [0u8; 64];
        sbt_hg[..32].copy_from_slice(h_hg);

        let resources = vec![
            D3d12ExecResourceSpec {
                id: 1,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 2,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: blas_info.result_data_max_size_bytes.max(4096),
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 3,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: tlas_info.result_data_max_size_bytes.max(4096),
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 4,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: blas_info
                        .scratch_data_size_bytes
                        .max(tlas_info.scratch_data_size_bytes)
                        .max(65536),
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 5,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 6,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 8,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 9,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 16,
                    height: 16,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 10,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 16,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];

        let mut bound_slots = Vec::new();
        for b in &rg_bindings {
            let payload = match b.kind {
                10 => super::super::types::D3d12ExecResolvedBinding::StorageImage {
                    resource_id: 9,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    view_dimension: 4,
                },
                11 => super::super::types::D3d12ExecResolvedBinding::AccelerationStructure {
                    resource_id: 3,
                    offset: 0,
                },
                _ => continue,
            };
            bound_slots.push(D3d12ExecBoundSlot {
                spirv_binding: b.spirv_binding,
                kind: b.kind,
                stages: VK_SHADER_STAGE_ALL_RT_KHR,
                payload,
            });
        }

        let cmds = vec![
            D3d12ExecCommand::BuildRaytracingAs {
                dst_res_id: 2,
                dst_offset: 0,
                scratch_res_id: 4,
                scratch_offset: 0,
                inputs: D3d12ExecRtAsInputs::BottomLevelTriangles(tri_spec.to_vec()),
            },
            D3d12ExecCommand::BuildRaytracingAs {
                dst_res_id: 3,
                dst_offset: 0,
                scratch_res_id: 4,
                scratch_offset: 0,
                inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                    instance_buf_id: 5,
                    instance_buf_offset: 0,
                    instance_count: 1,
                    instance_blas_targets: vec![(2, 0)],
                },
            },
            D3d12ExecCommand::TraceRays {
                pso_id: 9501,
                bindings: bound_slots,
                raygen: D3d12ExecRtDispatchTableRegion {
                    res_id: 6,
                    offset: 0,
                    size: 32,
                    stride: 32,
                },
                miss: D3d12ExecRtDispatchTableRegion {
                    res_id: 7,
                    offset: 0,
                    size: 32,
                    stride: 32,
                },
                hit_group: D3d12ExecRtDispatchTableRegion {
                    res_id: 8,
                    offset: 0,
                    size: 32,
                    stride: 32,
                },
                callable: D3d12ExecRtDispatchTableRegion::default(),
                width: 16,
                height: 16,
                depth: 1,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 10,
                dst_offset: 0,
                row_pitch: 256,
                width: 16,
                height: 16,
                src_tex_id: 9,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let out = exec
            .execute_batch(
                &resources,
                &[
                    (1, &vb_bytes),
                    (5, &inst_bytes),
                    (6, &sbt_rg),
                    (7, &sbt_ms),
                    (8, &sbt_hg),
                ],
                &[(10, 256 * 16)],
                &[],
                &[],
                &cmds,
                None,
            )
            .expect("execute live Vulkan RT dispatch");
        let img = &out.readback_buffers[0].1;
        let corner = &img[0..4];
        assert!(
            corner[2] > 160 && corner[0] < 20,
            "corner pixel (0,0) must miss into blue sky, got {corner:?}"
        );
        let center_off = 9 * 256 + 8 * 4;
        let center = &img[center_off..center_off + 4];
        assert!(
            center[0] > 200 && center[2] < 20,
            "center pixel (8,9) must hit triangle orange-red, got {center:?}"
        );
    }

    #[test]
    fn live_vk_aabb_blas_prebuild_and_procedural_build() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        if !dev.adapter_info().capabilities.ray_tracing_pipeline {
            return;
        }
        let mut exec = D3d12VkExecutor::new(dev).expect("executor init");

        let aabb_geom = [D3d12ExecRtGeomSpec::Aabbs(D3d12ExecRtAabbGeomSpec {
            aabb_res_id: 9601,
            aabb_offset: 0,
            aabb_count: 1,
            aabb_stride: 24,
            opaque: true,
        })];
        let blas_info = exec
            .query_rt_as_prebuild_info_geoms(false, &aabb_geom, 0)
            .expect("aabb blas prebuild");
        let tlas_info = exec
            .query_rt_as_prebuild_info_geoms(true, &[], 1)
            .expect("tlas prebuild");
        assert!(blas_info.result_data_max_size_bytes >= 256);
        assert!(tlas_info.result_data_max_size_bytes >= 256);

        let aabbs: [f32; 6] = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        let aabb_bytes: Vec<u8> = aabbs.iter().flat_map(|f| f.to_le_bytes()).collect();
        let mut inst_bytes = vec![0u8; 64];
        inst_bytes[0..4].copy_from_slice(&1.0f32.to_le_bytes());
        inst_bytes[20..24].copy_from_slice(&1.0f32.to_le_bytes());
        inst_bytes[40..44].copy_from_slice(&1.0f32.to_le_bytes());
        inst_bytes[48..52].copy_from_slice(&(0xFFu32 << 24).to_le_bytes());

        let resources = vec![
            D3d12ExecResourceSpec {
                id: 9601,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 9602,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: blas_info.result_data_max_size_bytes.max(4096),
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 9603,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: tlas_info.result_data_max_size_bytes.max(4096),
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 9604,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: blas_info
                        .scratch_data_size_bytes
                        .max(tlas_info.scratch_data_size_bytes)
                        .max(65536),
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 9605,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
        ];

        let cmds = vec![
            D3d12ExecCommand::BuildRaytracingAs {
                dst_res_id: 9602,
                dst_offset: 0,
                scratch_res_id: 9604,
                scratch_offset: 0,
                inputs: D3d12ExecRtAsInputs::BottomLevelGeometries(aabb_geom.to_vec()),
            },
            D3d12ExecCommand::BuildRaytracingAs {
                dst_res_id: 9603,
                dst_offset: 0,
                scratch_res_id: 9604,
                scratch_offset: 0,
                inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                    instance_buf_id: 9605,
                    instance_buf_offset: 0,
                    instance_count: 1,
                    instance_blas_targets: vec![(9602, 0)],
                },
            },
        ];
        exec.execute_batch(
            &resources,
            &[(9601, &aabb_bytes), (9605, &inst_bytes)],
            &[],
            &[],
            &[],
            &cmds,
            None,
        )
        .expect("AABB BLAS + TLAS build succeeds on live Vulkan");
    }
}
