//! From-scratch dynamic Vulkan 1.3/1.4 hardware backend (`vulkan-1.dll` / `libvulkan.so.1`).
//!
//! - Zero external crate dependencies and zero MSVC runtime linkage required
//!   (compiles cleanly on `x86_64-pc-windows-gnu` and `x86_64-unknown-linux-gnu`).
//! - Gracefully returns `ErrorKind::Unsupported` on headless CI runners without a Vulkan ICD.
//! - Implements `GraphicsDevice`, live `VK_EXT_memory_budget` probing, real timeline
//!   semaphores, and real GPU execution + `HOST_CACHED` readback of the M2 visual oracles.

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/html/vkspec.html
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html

mod oracle_draw;
mod oracle_texture;

use crate::allocator::GpuResourceAllocator;
use crate::async_compute::{
    select_async_compute_queue, AsyncComputeTopology, QueueFamilyProps, QueueSelection,
};
use crate::oracle::{fnv1a_64, sha256_hex, OracleFrameOutput, ORACLE_TARGET_SIZE};
use crate::{
    BackendKind, CommandQueueDesc, CommandQueueHandle, CommandQueueKind, FenceHandle,
    GraphicsDevice, MemoryBudgetSnapshot, RhiCapabilities, VulkanCapabilities,
};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use oracle_draw::{geometry, GpuVertex, OracleDraw};
use std::collections::BTreeMap;
use std::ffi::{c_void, CStr, CString};
use std::mem::{size_of, zeroed};
use std::ptr;
use std::sync::OnceLock;
use std::time::Instant;

/// Returns a strictly monotonic non-zero nanosecond timestamp for memory-budget snapshots.
fn monotonic_budget_timestamp_ns() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let origin = ORIGIN.get_or_init(Instant::now);
    let elapsed = origin.elapsed().as_nanos();
    let clamped = elapsed.min(u128::from(u64::MAX - 1)) as u64;
    clamped.saturating_add(1)
}

/// Aggregates `(heap_budget, heap_usage)` pairs from `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT` heaps.
/// Skips heaps with `budget == 0` so malformed driver entries never corrupt total usage, and
/// uses saturating arithmetic so extreme values never overflow.
#[must_use]
fn aggregate_device_local_heaps(heaps: &[(u64, u64)]) -> (u64, u64) {
    let mut budget_bytes = 0u64;
    let mut used_bytes = 0u64;
    for &(budget, usage) in heaps {
        if budget == 0 {
            continue;
        }
        budget_bytes = budget_bytes.saturating_add(budget);
        used_bytes = used_bytes.saturating_add(usage);
    }
    (budget_bytes, used_bytes)
}

pub(crate) type VkBool32 = u32;
pub(crate) type VkFlags = u32;
pub(crate) type VkDeviceSize = u64;
pub(crate) type VkResult = i32;

pub(crate) type VkInstance = *mut c_void;
pub(crate) type VkPhysicalDevice = *mut c_void;
pub(crate) type VkDevice = *mut c_void;
pub(crate) type VkQueue = *mut c_void;
pub(crate) type VkCommandBuffer = *mut c_void;

pub(crate) type VkSemaphore = u64;
pub(crate) type VkFence = u64;
pub(crate) type VkDeviceMemory = u64;
pub(crate) type VkBuffer = u64;
pub(crate) type VkImage = u64;
pub(crate) type VkImageView = u64;
pub(crate) type VkShaderModule = u64;
pub(crate) type VkPipelineLayout = u64;
pub(crate) type VkPipeline = u64;
pub(crate) type VkCommandPool = u64;

pub(crate) const VK_SUCCESS: VkResult = 0;
pub(crate) const VK_FALSE: VkBool32 = 0;
pub(crate) const VK_TRUE: VkBool32 = 1;
pub(crate) const VK_NULL_HANDLE: u64 = 0;
pub(crate) const VK_WHOLE_SIZE: u64 = u64::MAX;
const VK_MAX_PHYSICAL_DEVICE_NAME_SIZE: usize = 256;
const VK_UUID_SIZE: usize = 16;
const VK_LUID_SIZE: usize = 8;
const VK_MAX_MEMORY_TYPES: usize = 32;
const VK_MAX_MEMORY_HEAPS: usize = 16;
pub(crate) const VK_QUEUE_FAMILY_IGNORED: u32 = u32::MAX;

const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

const fn vk_version_major(version: u32) -> u16 {
    ((version >> 22) & 0x7f) as u16
}

const fn vk_version_minor(version: u32) -> u16 {
    ((version >> 12) & 0x3ff) as u16
}

const fn vk_version_patch(version: u32) -> u16 {
    (version & 0xfff) as u16
}

const VK_API_VERSION_1_3: u32 = vk_make_api_version(0, 1, 3, 0);

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkStructureType.html
const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub(crate) const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub(crate) const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub(crate) const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub(crate) const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub(crate) const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub(crate) const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO: u32 = 9;
pub(crate) const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub(crate) const VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO: u32 = 14;
pub(crate) const VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO: u32 = 15;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO: u32 = 19;
const VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO: u32 = 20;
const VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO: u32 = 22;
const VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO: u32 = 23;
const VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO: u32 = 24;
const VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO: u32 = 25;
const VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO: u32 = 26;
const VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO: u32 = 27;
const VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO: u32 = 28;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub(crate) const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub(crate) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub(crate) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO: u32 = 41;
pub(crate) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub(crate) const VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER: u32 = 44;
pub(crate) const VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER: u32 = 45;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: u32 = 49;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: u32 = 51;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: u32 = 53;
const VK_STRUCTURE_TYPE_RENDERING_INFO: u32 = 1_000_044_000;
const VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO: u32 = 1_000_044_001;
const VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO: u32 = 1_000_044_002;
pub(crate) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO: u32 = 1_000_044_004;
pub(crate) const VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT: VkFlags = 0x0000_0001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1_000_059_001;
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2: u32 = 1_000_059_006;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: u32 = 1_000_071_004;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct VkFormatProperties {
    pub(crate) linear_tiling_features: VkFlags,
    pub(crate) optimal_tiling_features: VkFlags,
    pub(crate) buffer_features: VkFlags,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceSubgroupProperties.html
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1_000_094_000;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkSubgroupFeatureFlagBits.html
pub const VK_SUBGROUP_FEATURE_BASIC_BIT: u32 = 0x0000_0001;
pub const VK_SUBGROUP_FEATURE_VOTE_BIT: u32 = 0x0000_0002;
pub const VK_SUBGROUP_FEATURE_ARITHMETIC_BIT: u32 = 0x0000_0004;
pub const VK_SUBGROUP_FEATURE_BALLOT_BIT: u32 = 0x0000_0008;
pub const VK_SUBGROUP_FEATURE_SHUFFLE_BIT: u32 = 0x0000_0010;
pub const VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT: u32 = 0x0000_0020;
pub const VK_SUBGROUP_FEATURE_CLUSTERED_BIT: u32 = 0x0000_0040;
pub const VK_SUBGROUP_FEATURE_QUAD_BIT: u32 = 0x0000_0080;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceSubgroupSizeControlProperties.html
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: u32 = 1_000_225_000;
pub(crate) const VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO: u32 = 1_000_207_002;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkTimelineSemaphoreSubmitInfo.html
pub(crate) const VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO: u32 = 1_000_207_003;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkSemaphoreWaitInfo.html
pub(crate) const VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO: u32 = 1_000_207_004;
const VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO: u32 = 1_000_207_005;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT: u32 = 1_000_237_000;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceMemoryPriorityFeaturesEXT.html
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT: u32 = 1_000_238_000;
pub(crate) const VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT: u32 = 1_000_238_001;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceAccelerationStructureFeaturesKHR.html
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR: u32 = 1_000_150_013;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceRayQueryFeaturesKHR.html
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR: u32 = 1_000_348_013;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceRayTracingPipelineFeaturesKHR.html
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR: u32 = 1_000_347_000;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceRayTracingPipelinePropertiesKHR.html
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR: u32 = 1_000_347_001;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceConditionalRenderingFeaturesEXT.html
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT: u32 = 1_000_081_001;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceMeshShaderFeaturesEXT.html
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT: u32 = 1_000_328_000;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceFragmentShadingRateFeaturesKHR.html
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR: u32 =
    1_000_226_003;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR: u32 = 1_000_226_002;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceCustomBorderColorFeaturesEXT.html
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT: u32 = 1_000_287_001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT: u32 = 1_000_287_002;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR.html
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR: u32 =
    1_000_201_000;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR.html
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR: u32 =
    1_000_511_000;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPipelineTessellationStateCreateInfo.html
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO: u32 = 21;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceConservativeRasterizationPropertiesEXT.html
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT: u32 =
    1_000_101_000;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPipelineRasterizationConservativeStateCreateInfoEXT.html
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT: u32 =
    1_000_101_001;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT: u32 = 0;
pub(crate) const VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT: u32 = 1;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const VK_CONSERVATIVE_RASTERIZATION_MODE_UNDERESTIMATE_EXT: u32 = 2;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceDepthClipEnableFeaturesEXT.html
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT: u32 =
    1_000_102_000;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPipelineVertexInputDivisorStateCreateInfoEXT.html
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT: u32 =
    1_000_190_001;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT.html
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT: u32 =
    1_000_190_002;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR.html
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR: u32 =
    1_000_203_000;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPipelineRasterizationDepthClipStateCreateInfoEXT.html
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT: u32 =
    1_000_102_001;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceDepthStencilResolveProperties.html
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES: u32 =
    1_000_199_000;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT.html
pub(crate) const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT: u32 =
    1_000_234_000;
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkResolveModeFlagBits.html
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const VK_RESOLVE_MODE_NONE: u32 = 0;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const VK_RESOLVE_MODE_SAMPLE_ZERO_BIT: u32 = 0x0000_0001;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const VK_RESOLVE_MODE_AVERAGE_BIT: u32 = 0x0000_0002;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const VK_RESOLVE_MODE_MIN_BIT: u32 = 0x0000_0004;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const VK_RESOLVE_MODE_MAX_BIT: u32 = 0x0000_0008;

// Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceType.html
const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;

pub(crate) const VK_QUEUE_GRAPHICS_BIT: VkFlags = 0x1;
pub(crate) const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x2;
const VK_QUEUE_TRANSFER_BIT: VkFlags = 0x4;
pub(crate) const VK_QUEUE_SPARSE_BINDING_BIT: VkFlags = 0x8;

pub(crate) const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x1;
pub(crate) const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x2;
pub(crate) const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x4;
pub(crate) const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x8;
const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: VkFlags = 0x1;

pub(crate) const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
pub(crate) const VK_FORMAT_R16G16B16A16_SFLOAT: u32 = 97;
pub(crate) const VK_FORMAT_R32G32_SFLOAT: u32 = 103;
pub(crate) const VK_FORMAT_R32G32B32A32_SFLOAT: u32 = 109;
pub(crate) const VK_FORMAT_R64_UINT: u32 = 110;
pub(crate) const VK_FORMAT_R64_SINT: u32 = 111;
pub(crate) const VK_FORMAT_D32_SFLOAT: u32 = 126;

pub(crate) const VK_IMAGE_TYPE_1D: u32 = 0;
pub(crate) const VK_IMAGE_TYPE_2D: u32 = 1;
pub(crate) const VK_IMAGE_TYPE_3D: u32 = 2;
pub(crate) const VK_IMAGE_TILING_OPTIMAL: u32 = 0;
pub(crate) const VK_IMAGE_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
pub(crate) const VK_IMAGE_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
pub(crate) const VK_IMAGE_USAGE_SAMPLED_BIT: VkFlags = 0x0000_0004;
pub(crate) const VK_IMAGE_USAGE_STORAGE_BIT: VkFlags = 0x0000_0008;
pub(crate) const VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT: VkFlags = 0x0000_0010;
pub(crate) const VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT: VkFlags = 0x0000_0020;
pub(crate) const VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR: VkFlags = 0x0000_0100;
pub(crate) const VK_FORMAT_FEATURE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR: VkFlags = 0x4000_0000;
pub(crate) const VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR: u32 = 1_000_164_003;
pub(crate) const VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR: u32 =
    1_000_044_006;
pub(crate) const VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR: VkFlags =
    0x0020_0000;
pub(crate) const VK_IMAGE_LAYOUT_UNDEFINED: u32 = 0;
pub(crate) const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: u32 = 2;
pub(crate) const VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: u32 = 3;
pub(crate) const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: u32 = 6;
pub(crate) const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: u32 = 7;
pub(crate) const VK_IMAGE_VIEW_TYPE_2D: u32 = 1;
pub(crate) const VK_IMAGE_ASPECT_COLOR_BIT: VkFlags = 0x1;
pub(crate) const VK_IMAGE_ASPECT_DEPTH_BIT: VkFlags = 0x2;

pub(crate) const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
pub(crate) const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
pub(crate) const VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT: VkFlags = 0x0000_0010;
pub(crate) const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;
pub(crate) const VK_BUFFER_USAGE_INDEX_BUFFER_BIT: VkFlags = 0x0000_0040;
pub(crate) const VK_BUFFER_USAGE_VERTEX_BUFFER_BIT: VkFlags = 0x0000_0080;

pub(crate) const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
pub(crate) const VK_SHARING_MODE_CONCURRENT: u32 = 1;
pub(crate) const VK_SAMPLE_COUNT_1_BIT: VkFlags = 0x1;
pub(crate) const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x2;
pub(crate) const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub(crate) const VK_COMMAND_BUFFER_LEVEL_SECONDARY: u32 = 1;
pub(crate) const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x1;
pub(crate) const VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT: VkFlags = 0x2;
#[allow(dead_code)]
pub(crate) const VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT: VkFlags = 0x4;

pub(crate) const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkFlags = 0x0000_0001;
pub(crate) const VK_PIPELINE_STAGE_VERTEX_INPUT_BIT: VkFlags = 0x0000_0004;
pub(crate) const VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT: VkFlags = 0x0000_0080;
pub(crate) const VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT: VkFlags = 0x0000_0100;
pub(crate) const VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT: VkFlags = 0x0000_0200;
pub(crate) const VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT: VkFlags = 0x0000_0400;
pub(crate) const VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT: VkFlags = 0x0000_0002;
pub(crate) const VK_PIPELINE_STAGE_VERTEX_SHADER_BIT: VkFlags = 0x0000_0008;
pub(crate) const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
pub(crate) const VK_ACCESS_INDIRECT_COMMAND_READ_BIT: VkFlags = 0x0000_0001;
pub(crate) const VK_PIPELINE_STAGE_TRANSFER_BIT: VkFlags = 0x0000_1000;
pub(crate) const VK_PIPELINE_STAGE_HOST_BIT: VkFlags = 0x0000_4000;

pub(crate) const VK_ACCESS_INDEX_READ_BIT: VkFlags = 0x0000_0002;
pub(crate) const VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT: VkFlags = 0x0000_0004;
pub(crate) const VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT: VkFlags = 0x0000_0100;
pub(crate) const VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT: VkFlags = 0x0000_0200;
pub(crate) const VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT: VkFlags = 0x0000_0400;
pub(crate) const VK_ACCESS_TRANSFER_READ_BIT: VkFlags = 0x0000_0800;
pub(crate) const VK_ACCESS_TRANSFER_WRITE_BIT: VkFlags = 0x0000_1000;
pub(crate) const VK_ACCESS_HOST_READ_BIT: VkFlags = 0x0000_2000;

pub(crate) const VK_SHADER_STAGE_VERTEX_BIT: VkFlags = 0x1;
pub(crate) const VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT: VkFlags = 0x2;
pub(crate) const VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT: VkFlags = 0x4;
pub(crate) const VK_SHADER_STAGE_FRAGMENT_BIT: VkFlags = 0x10;
pub(crate) const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x20;
pub(crate) const VK_VERTEX_INPUT_RATE_VERTEX: u32 = 0;
pub(crate) const VK_VERTEX_INPUT_RATE_INSTANCE: u32 = 1;
pub(crate) const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: u32 = 3;
pub(crate) const VK_PRIMITIVE_TOPOLOGY_PATCH_LIST: u32 = 10;
pub(crate) const VK_POLYGON_MODE_FILL: u32 = 0;
// Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkCullModeFlagBits.html
const VK_CULL_MODE_NONE: VkFlags = 0;
pub(crate) const VK_CULL_MODE_BACK_BIT: VkFlags = 0x2;
pub(crate) const VK_FRONT_FACE_COUNTER_CLOCKWISE: u32 = 0;
pub(crate) const VK_COMPARE_OP_LESS: u32 = 1;
pub(crate) const VK_DYNAMIC_STATE_VIEWPORT: u32 = 0;
pub(crate) const VK_DYNAMIC_STATE_SCISSOR: u32 = 1;
pub(crate) const VK_DYNAMIC_STATE_LINE_WIDTH: u32 = 2;
pub(crate) const VK_DYNAMIC_STATE_DEPTH_BIAS: u32 = 3;
pub(crate) const VK_DYNAMIC_STATE_BLEND_CONSTANTS: u32 = 4;
pub(crate) const VK_DYNAMIC_STATE_DEPTH_BOUNDS: u32 = 5;
pub(crate) const VK_DYNAMIC_STATE_STENCIL_REFERENCE: u32 = 8;
pub(crate) const VK_STENCIL_FACE_FRONT_AND_BACK: u32 = 0x0000_0003;
pub(crate) const VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR: u32 = 1_000_226_000;
// Vulkan 1.3 / VK_EXT_extended_dynamic_state (ext 268):
// 1000267000 = CULL_MODE, 1000267001 = FRONT_FACE, 1000267002 = PRIMITIVE_TOPOLOGY,
// 1000267003 = VIEWPORT_WITH_COUNT, 1000267004 = SCISSOR_WITH_COUNT.
pub(crate) const VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT: u32 = 1_000_267_003;
pub(crate) const VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT: u32 = 1_000_267_004;
pub(crate) const VK_STRUCTURE_TYPE_BIND_SPARSE_INFO: u32 = 7;
pub(crate) const VK_BUFFER_CREATE_SPARSE_BINDING_BIT: VkFlags = 0x0000_0001;
pub(crate) const VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT: VkFlags = 0x0000_0002;
pub(crate) const VK_IMAGE_CREATE_SPARSE_BINDING_BIT: VkFlags = 0x0000_0001;
pub(crate) const VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT: VkFlags = 0x0000_0002;
pub(crate) const VK_IMAGE_CREATE_ALIAS_BIT: VkFlags = 0x0000_0400;
pub(crate) const VK_ATTACHMENT_LOAD_OP_CLEAR: u32 = 1;
pub(crate) const VK_ATTACHMENT_STORE_OP_STORE: u32 = 0;
pub(crate) const VK_INDEX_TYPE_UINT16: u32 = 0;
pub(crate) const VK_SEMAPHORE_TYPE_TIMELINE: u32 = 1;
pub(crate) const VK_PIPELINE_BIND_POINT_GRAPHICS: u32 = 0;
pub(crate) const VK_COLOR_COMPONENT_ALL: VkFlags = 0xF;
pub(crate) const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
pub(crate) const VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL: u32 =
    VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
pub(crate) const VK_STRUCTURE_TYPE_RENDERING_INFO_VAL: u32 = VK_STRUCTURE_TYPE_RENDERING_INFO;

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const u8,
    application_version: u32,
    p_engine_name: *const u8,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const u8,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const u8,
}

#[repr(C)]
pub(crate) struct VkPhysicalDevicePropertiesHeader {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [u8; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE],
    pipeline_cache_uuid: [u8; VK_UUID_SIZE],
    // First 11 u32 limits from VkPhysicalDeviceLimits (aligned to 8 bytes after 292-byte header).
    _align_pad: u32,
    max_image_dimension_1d: u32,
    max_image_dimension_2d: u32,
    max_image_dimension_3d: u32,
    max_image_dimension_cube: u32,
    max_image_array_layers: u32,
    max_texel_buffer_elements: u32,
    max_uniform_buffer_range: u32,
    max_storage_buffer_range: u32,
    max_push_constants_size: u32,
    max_memory_allocation_count: u32,
    max_sampler_allocation_count: u32,
    // Offset 44..216 inside VkPhysicalDeviceLimits:
    // 4-byte align pad + 2x VkDeviceSize (16 B) + 22x u32 (88 B) = 27 u32s before maxTessellationPatchSize.
    _limits_mid_before_tess: [u32; 27],
    max_tessellation_patch_size: u32,
    // Offset 156..216 inside VkPhysicalDeviceLimits: 15x u32 = 60 B.
    _limits_mid_after_tess: [u32; 15],
    max_compute_shared_memory_size: u32,
    max_compute_work_group_count: [u32; 3],
    max_compute_work_group_invocations: u32,
    max_compute_work_group_size: [u32; 3],
    // Offset 248..268 inside VkPhysicalDeviceLimits: 5x u32 (20 B).
    _limits_after_wg_before_sampler: [u32; 5],
    max_sampler_lod_bias: f32,
    max_sampler_anisotropy: f32,
    max_viewports: u32,
    // Offset 280..304 inside VkPhysicalDeviceLimits: 5x u32/f32 + 4-byte align pad (24 B).
    _limits_after_viewports: [u32; 6],
    min_memory_map_alignment: usize,
    min_texel_buffer_offset_alignment: u64,
    min_uniform_buffer_offset_alignment: u64,
    min_storage_buffer_offset_alignment: u64,
    // Offset 336..420 inside VkPhysicalDeviceLimits: 10 u32s + color/depth sample counts + 9 u32s.
    _limits_before_fb_samples: [u32; 10],
    framebuffer_color_sample_counts: u32,
    framebuffer_depth_sample_counts: u32,
    _limits_after_fb_samples: [u32; 9],
    timestamp_compute_and_graphics: VkBool32,
    timestamp_period: f32,
    // Remaining VkPhysicalDeviceLimits + VkPhysicalDeviceSparseProperties bytes (824 total).
    _rest: [u8; 824 - 724],
}

const _: () = assert!(size_of::<VkPhysicalDevicePropertiesHeader>() == 824);
const _: () = assert!(
    std::mem::offset_of!(
        VkPhysicalDevicePropertiesHeader,
        max_tessellation_patch_size
    ) == 448
);
const _: () = assert!(
    std::mem::offset_of!(
        VkPhysicalDevicePropertiesHeader,
        max_compute_shared_memory_size
    ) == 512
);
const _: () = assert!(
    std::mem::offset_of!(
        VkPhysicalDevicePropertiesHeader,
        max_compute_work_group_count
    ) == 516
);
const _: () =
    assert!(std::mem::offset_of!(VkPhysicalDevicePropertiesHeader, max_sampler_lod_bias) == 564);
const _: () =
    assert!(std::mem::offset_of!(VkPhysicalDevicePropertiesHeader, max_sampler_anisotropy) == 568);
const _: () = assert!(std::mem::offset_of!(VkPhysicalDevicePropertiesHeader, max_viewports) == 572);
const _: () = assert!(
    std::mem::offset_of!(
        VkPhysicalDevicePropertiesHeader,
        min_uniform_buffer_offset_alignment
    ) == 616
);
const _: () = assert!(
    std::mem::offset_of!(
        VkPhysicalDevicePropertiesHeader,
        min_storage_buffer_offset_alignment
    ) == 624
);
const _: () = assert!(
    std::mem::offset_of!(
        VkPhysicalDevicePropertiesHeader,
        framebuffer_color_sample_counts
    ) == 672
);
const _: () = assert!(
    std::mem::offset_of!(
        VkPhysicalDevicePropertiesHeader,
        framebuffer_depth_sample_counts
    ) == 676
);
const _: () = assert!(
    std::mem::offset_of!(
        VkPhysicalDevicePropertiesHeader,
        timestamp_compute_and_graphics
    ) == 716
);

#[repr(C)]
pub(crate) struct VkPhysicalDeviceProperties2 {
    s_type: u32,
    p_next: *mut c_void,
    properties: VkPhysicalDevicePropertiesHeader,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceSubgroupProperties.html
#[repr(C)]
struct VkPhysicalDeviceSubgroupProperties {
    s_type: u32,
    p_next: *mut c_void,
    subgroup_size: u32,
    supported_stages: u32,
    supported_operations: u32,
    quad_operations_in_all_stages: VkBool32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceSubgroupSizeControlProperties.html
#[repr(C)]
struct VkPhysicalDeviceSubgroupSizeControlProperties {
    s_type: u32,
    p_next: *mut c_void,
    min_subgroup_size: u32,
    max_subgroup_size: u32,
    max_compute_workgroup_subgroups: u32,
    required_subgroup_size_stages: u32,
}

// Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceIDProperties.html
#[repr(C)]
struct VkPhysicalDeviceIDProperties {
    s_type: u32,
    p_next: *mut c_void,
    device_uuid: [u8; VK_UUID_SIZE],
    driver_uuid: [u8; VK_UUID_SIZE],
    device_luid: [u8; VK_LUID_SIZE],
    device_node_mask: u32,
    device_luid_valid: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkPhysicalDeviceFeatures {
    features: [VkBool32; 55],
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceFeatures2 {
    s_type: u32,
    p_next: *mut c_void,
    features: VkPhysicalDeviceFeatures,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceVulkan11Features.html
#[repr(C)]
pub(crate) struct VkPhysicalDeviceVulkan11Features {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    storage_buffer_16bit_access: VkBool32,
    uniform_and_storage_buffer_16bit_access: VkBool32,
    storage_push_constant_16: VkBool32,
    storage_input_output_16: VkBool32,
    multiview: VkBool32,
    multiview_geometry_shader: VkBool32,
    multiview_tessellation_shader: VkBool32,
    variable_pointers_storage_buffer: VkBool32,
    variable_pointers: VkBool32,
    protected_memory: VkBool32,
    sampler_ycbcr_conversion: VkBool32,
    shader_draw_parameters: VkBool32,
}

// Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceVulkan12Features.html
#[repr(C)]
pub(crate) struct VkPhysicalDeviceVulkan12Features {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    sampler_mirror_clamp_to_edge: VkBool32,
    draw_indirect_count: VkBool32,
    storage_buffer_8bit_access: VkBool32,
    uniform_and_storage_buffer_8bit_access: VkBool32,
    storage_push_constant_8: VkBool32,
    shader_buffer_int64_atomics: VkBool32,
    shader_shared_int64_atomics: VkBool32,
    shader_float16: VkBool32,
    shader_int8: VkBool32,
    descriptor_indexing: VkBool32,
    shader_input_attachment_array_dynamic_indexing: VkBool32,
    shader_uniform_texel_buffer_array_dynamic_indexing: VkBool32,
    shader_storage_texel_buffer_array_dynamic_indexing: VkBool32,
    shader_uniform_buffer_array_non_uniform_indexing: VkBool32,
    shader_sampled_image_array_non_uniform_indexing: VkBool32,
    shader_storage_buffer_array_non_uniform_indexing: VkBool32,
    shader_storage_image_array_non_uniform_indexing: VkBool32,
    shader_input_attachment_array_non_uniform_indexing: VkBool32,
    shader_uniform_texel_buffer_array_non_uniform_indexing: VkBool32,
    shader_storage_texel_buffer_array_non_uniform_indexing: VkBool32,
    descriptor_binding_uniform_buffer_update_after_bind: VkBool32,
    descriptor_binding_sampled_image_update_after_bind: VkBool32,
    descriptor_binding_storage_image_update_after_bind: VkBool32,
    descriptor_binding_storage_buffer_update_after_bind: VkBool32,
    descriptor_binding_uniform_texel_buffer_update_after_bind: VkBool32,
    descriptor_binding_storage_texel_buffer_update_after_bind: VkBool32,
    descriptor_binding_update_unused_while_pending: VkBool32,
    descriptor_binding_partially_bound: VkBool32,
    descriptor_binding_variable_descriptor_count: VkBool32,
    runtime_descriptor_array: VkBool32,
    sampler_filter_minmax: VkBool32,
    scalar_block_layout: VkBool32,
    imageless_framebuffer: VkBool32,
    uniform_buffer_standard_layout: VkBool32,
    shader_subgroup_extended_types: VkBool32,
    separate_depth_stencil_layouts: VkBool32,
    pub(crate) host_query_reset: VkBool32,
    pub(crate) timeline_semaphore: VkBool32,
    buffer_device_address: VkBool32,
    buffer_device_address_capture_replay: VkBool32,
    buffer_device_address_multi_device: VkBool32,
    vulkan_memory_model: VkBool32,
    vulkan_memory_model_device_scope: VkBool32,
    vulkan_memory_model_availability_visibility_chains: VkBool32,
    shader_output_viewport_index: VkBool32,
    shader_output_layer: VkBool32,
    subgroup_broadcast_dynamic_id: VkBool32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceVulkan13Features.html
#[repr(C)]
pub(crate) struct VkPhysicalDeviceVulkan13Features {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    robust_image_access: VkBool32,
    inline_uniform_block: VkBool32,
    descriptor_binding_inline_uniform_block_update_after_bind: VkBool32,
    pipeline_creation_cache_control: VkBool32,
    private_data: VkBool32,
    shader_demote_to_helper_invocation: VkBool32,
    shader_terminate_invocation: VkBool32,
    subgroup_size_control: VkBool32,
    compute_full_subgroups: VkBool32,
    synchronization2: VkBool32,
    texture_compression_astc_hdr: VkBool32,
    shader_zero_initialize_workgroup_memory: VkBool32,
    dynamic_rendering: VkBool32,
    shader_integer_dot_product: VkBool32,
    maintenance4: VkBool32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceMemoryPriorityFeaturesEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) memory_priority: VkBool32,
}

#[repr(C)]
pub(crate) struct VkMemoryPriorityAllocateInfoEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) priority: f32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceAccelerationStructureFeaturesKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) acceleration_structure: VkBool32,
    pub(crate) acceleration_structure_capture_replay: VkBool32,
    pub(crate) acceleration_structure_indirect_build: VkBool32,
    pub(crate) acceleration_structure_host_commands: VkBool32,
    pub(crate) descriptor_binding_acceleration_structure_update_after_bind: VkBool32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceRayQueryFeaturesKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) ray_query: VkBool32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceRayTracingPipelineFeaturesKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) ray_tracing_pipeline: VkBool32,
    pub(crate) ray_tracing_pipeline_shader_group_handle_capture_replay: VkBool32,
    pub(crate) ray_tracing_pipeline_shader_group_handle_capture_replay_mixed: VkBool32,
    pub(crate) ray_tracing_pipeline_trace_rays_indirect: VkBool32,
    pub(crate) ray_traversal_primitive_culling: VkBool32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceRayTracingPipelinePropertiesKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) shader_group_handle_size: u32,
    pub(crate) max_ray_recursion_depth: u32,
    pub(crate) max_shader_group_stride: u32,
    pub(crate) shader_group_base_alignment: u32,
    pub(crate) shader_group_handle_capture_replay_size: u32,
    pub(crate) max_ray_dispatch_invocation_count: u32,
    pub(crate) shader_group_handle_alignment: u32,
    pub(crate) max_ray_hit_attribute_size: u32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceConditionalRenderingFeaturesEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) conditional_rendering: VkBool32,
    pub(crate) inherited_conditional_rendering: VkBool32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceMeshShaderFeaturesEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) task_shader: VkBool32,
    pub(crate) mesh_shader: VkBool32,
    pub(crate) multiview_mesh_shader: VkBool32,
    pub(crate) primitive_fragment_shading_rate_mesh_shader: VkBool32,
    pub(crate) mesh_shader_queries: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkExtent2D {
    pub(crate) width: u32,
    pub(crate) height: u32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceFragmentShadingRateFeaturesKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) pipeline_fragment_shading_rate: VkBool32,
    pub(crate) primitive_fragment_shading_rate: VkBool32,
    pub(crate) attachment_fragment_shading_rate: VkBool32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceCustomBorderColorFeaturesEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) custom_border_colors: VkBool32,
    pub(crate) custom_border_color_without_format: VkBool32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR.html
#[repr(C)]
pub(crate) struct VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) compute_derivative_group_quads: VkBool32,
    pub(crate) compute_derivative_group_linear: VkBool32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR.html
#[repr(C)]
pub(crate) struct VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) mesh_and_task_shader_derivatives: VkBool32,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceCustomBorderColorPropertiesEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) max_custom_border_color_samplers: u32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceConservativeRasterizationPropertiesEXT.html
#[repr(C)]
pub(crate) struct VkPhysicalDeviceConservativeRasterizationPropertiesEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) primitive_overestimation_size: f32,
    pub(crate) max_extra_primitive_overestimation_size: f32,
    pub(crate) extra_primitive_overestimation_size_granularity: f32,
    pub(crate) primitive_underestimation: VkBool32,
    pub(crate) conservative_point_and_line_rasterization: VkBool32,
    pub(crate) degenerate_triangles_rasterized: VkBool32,
    pub(crate) degenerate_lines_rasterized: VkBool32,
    pub(crate) fully_covered_fragment_shader_input_variable: VkBool32,
    pub(crate) conservative_rasterization_post_depth_coverage: VkBool32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPipelineTessellationStateCreateInfo.html
#[repr(C)]
pub(crate) struct VkPipelineTessellationStateCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) patch_control_points: u32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPipelineRasterizationConservativeStateCreateInfoEXT.html
#[repr(C)]
pub(crate) struct VkPipelineRasterizationConservativeStateCreateInfoEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) conservative_rasterization_mode: u32,
    pub(crate) extra_primitive_overestimation_size: f32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceDepthClipEnableFeaturesEXT.html
#[repr(C)]
pub(crate) struct VkPhysicalDeviceDepthClipEnableFeaturesEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) depth_clip_enable: VkBool32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT.html
#[repr(C)]
pub(crate) struct VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) shader_image_int64_atomics: VkBool32,
    pub(crate) sparse_image_int64_atomics: VkBool32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPipelineRasterizationDepthClipStateCreateInfoEXT.html
#[repr(C)]
pub(crate) struct VkPipelineRasterizationDepthClipStateCreateInfoEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) depth_clip_enable: VkBool32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceDepthStencilResolveProperties.html
#[repr(C)]
pub(crate) struct VkPhysicalDeviceDepthStencilResolveProperties {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) supported_depth_resolve_modes: u32,
    pub(crate) supported_stencil_resolve_modes: u32,
    pub(crate) independent_resolve_none: VkBool32,
    pub(crate) independent_resolve: VkBool32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR.html
#[repr(C)]
pub(crate) struct VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) fragment_shader_barycentric: VkBool32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT.html
#[repr(C)]
pub(crate) struct VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) vertex_attribute_instance_rate_divisor: VkBool32,
    pub(crate) vertex_attribute_instance_rate_zero_divisor: VkBool32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkVertexInputBindingDivisorDescriptionEXT.html
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VkVertexInputBindingDivisorDescriptionEXT {
    pub(crate) binding: u32,
    pub(crate) divisor: u32,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPipelineVertexInputDivisorStateCreateInfoEXT.html
#[repr(C)]
pub(crate) struct VkPipelineVertexInputDivisorStateCreateInfoEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) vertex_binding_divisor_count: u32,
    pub(crate) p_vertex_binding_divisors: *const VkVertexInputBindingDivisorDescriptionEXT,
}

const _: () = assert!(size_of::<VkPipelineTessellationStateCreateInfo>() == 24);
const _: () = assert!(size_of::<VkPipelineRasterizationConservativeStateCreateInfoEXT>() == 32);
const _: () = assert!(size_of::<VkPhysicalDeviceConservativeRasterizationPropertiesEXT>() == 56);
const _: () = assert!(size_of::<VkPhysicalDeviceDepthClipEnableFeaturesEXT>() == 24);
const _: () = assert!(size_of::<VkPipelineRasterizationDepthClipStateCreateInfoEXT>() == 24);
const _: () = assert!(size_of::<VkPhysicalDeviceDepthStencilResolveProperties>() == 32);
const _: () = assert!(size_of::<VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR>() == 24);
const _: () = assert!(size_of::<VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT>() == 24);
const _: () = assert!(size_of::<VkVertexInputBindingDivisorDescriptionEXT>() == 8);
const _: () = assert!(size_of::<VkPipelineVertexInputDivisorStateCreateInfoEXT>() == 32);

#[repr(C)]
pub(crate) struct VkPhysicalDeviceFragmentShadingRatePropertiesKHR {
    pub(crate) s_type: u32,
    pub(crate) p_next: *mut c_void,
    pub(crate) min_fragment_shading_rate_attachment_texel_size: [u32; 2],
    pub(crate) max_fragment_shading_rate_attachment_texel_size: [u32; 2],
    pub(crate) max_fragment_shading_rate_attachment_texel_size_aspect_ratio: u32,
    pub(crate) primitive_fragment_shading_rate_with_multiple_viewports: VkBool32,
    pub(crate) layered_shading_rate_attachments: VkBool32,
    pub(crate) fragment_shading_rate_non_trivial_combiner_ops: VkBool32,
    pub(crate) max_fragment_size: [u32; 2],
    pub(crate) max_fragment_size_aspect_ratio: u32,
    pub(crate) max_fragment_shading_rate_coverage_samples: u32,
    pub(crate) max_fragment_shading_rate_rasterization_samples: u32,
    pub(crate) fragment_shading_rate_with_shader_depth_stencil_writes: VkBool32,
    pub(crate) fragment_shading_rate_with_sample_mask: VkBool32,
    pub(crate) fragment_shading_rate_with_shader_sample_mask: VkBool32,
    pub(crate) fragment_shading_rate_with_conservative_rasterization: VkBool32,
    pub(crate) fragment_shading_rate_with_fragment_shader_interlock: VkBool32,
    pub(crate) fragment_shading_rate_with_custom_sample_locations: VkBool32,
    pub(crate) fragment_shading_rate_strict_multiply_combiner: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkExtensionProperties {
    extension_name: [u8; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE],
    spec_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkQueueFamilyProperties {
    queue_flags: VkFlags,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkMemoryType {
    pub property_flags: VkFlags,
    pub heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkMemoryHeap {
    pub size: VkDeviceSize,
    pub flags: VkFlags,
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [VkMemoryType; VK_MAX_MEMORY_TYPES],
    pub memory_heap_count: u32,
    pub memory_heaps: [VkMemoryHeap; VK_MAX_MEMORY_HEAPS],
}

#[repr(C)]
pub(crate) struct VkPhysicalDeviceMemoryProperties2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub memory_properties: VkPhysicalDeviceMemoryProperties,
}

#[repr(C)]
struct VkPhysicalDeviceMemoryBudgetPropertiesEXT {
    s_type: u32,
    p_next: *mut c_void,
    heap_budget: [VkDeviceSize; VK_MAX_MEMORY_HEAPS],
    heap_usage: [VkDeviceSize; VK_MAX_MEMORY_HEAPS],
}

#[repr(C)]
pub(crate) struct VkDeviceQueueCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub p_queue_priorities: *const f32,
}

#[repr(C)]
pub(crate) struct VkDeviceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub queue_create_info_count: u32,
    pub p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const u8,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const u8,
    pub p_enabled_features: *const VkPhysicalDeviceFeatures,
}

#[repr(C)]
pub(crate) struct VkSemaphoreTypeCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub semaphore_type: u32,
    pub initial_value: u64,
}

#[repr(C)]
pub(crate) struct VkSemaphoreCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkTimelineSemaphoreSubmitInfo.html
#[repr(C)]
pub(crate) struct VkTimelineSemaphoreSubmitInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub wait_semaphore_value_count: u32,
    pub p_wait_semaphore_values: *const u64,
    pub signal_semaphore_value_count: u32,
    pub p_signal_semaphore_values: *const u64,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkSemaphoreWaitInfo.html
#[repr(C)]
pub(crate) struct VkSemaphoreWaitInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub semaphore_count: u32,
    pub p_semaphores: *const VkSemaphore,
    pub p_values: *const u64,
}

#[repr(C)]
pub(crate) struct VkSemaphoreSignalInfo {
    s_type: u32,
    p_next: *const c_void,
    semaphore: VkSemaphore,
    value: u64,
}

#[repr(C)]
pub(crate) struct VkFenceCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
}

#[repr(C)]
pub(crate) struct VkCommandPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub queue_family_index: u32,
}

#[repr(C)]
pub(crate) struct VkCommandBufferAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub command_pool: VkCommandPool,
    pub level: u32,
    pub command_buffer_count: u32,
}

#[repr(C)]
pub(crate) struct VkCommandBufferInheritanceInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub render_pass: u64,
    pub subpass: u32,
    pub framebuffer: u64,
    pub occlusion_query_enable: VkBool32,
    pub query_flags: VkFlags,
    pub pipeline_statistics: VkFlags,
}

#[repr(C)]
pub(crate) struct VkCommandBufferInheritanceRenderingInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub view_mask: u32,
    pub color_attachment_count: u32,
    pub p_color_attachment_formats: *const u32,
    pub depth_attachment_format: u32,
    pub stencil_attachment_format: u32,
    pub rasterization_samples: VkFlags,
}

#[repr(C)]
pub(crate) struct VkCommandBufferBeginInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub p_inheritance_info: *const c_void,
}

#[repr(C)]
pub(crate) struct VkSubmitInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub wait_semaphore_count: u32,
    pub p_wait_semaphores: *const VkSemaphore,
    pub p_wait_dst_stage_mask: *const VkFlags,
    pub command_buffer_count: u32,
    pub p_command_buffers: *const VkCommandBuffer,
    pub signal_semaphore_count: u32,
    pub p_signal_semaphores: *const VkSemaphore,
}

#[repr(C)]
pub(crate) struct VkMemoryRequirements {
    pub size: VkDeviceSize,
    pub alignment: VkDeviceSize,
    pub memory_type_bits: u32,
}

#[repr(C)]
pub(crate) struct VkMemoryAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub allocation_size: VkDeviceSize,
    pub memory_type_index: u32,
}

#[repr(C)]
pub(crate) struct VkBufferCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub size: VkDeviceSize,
    pub usage: VkFlags,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub p_queue_family_indices: *const u32,
}

#[repr(C)]
pub(crate) struct VkImageCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub image_type: u32,
    pub format: u32,
    pub extent: [u32; 3],
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: VkFlags,
    pub tiling: u32,
    pub usage: VkFlags,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub p_queue_family_indices: *const u32,
    pub initial_layout: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkImageSubresourceRange {
    pub aspect_mask: VkFlags,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[repr(C)]
pub(crate) struct VkImageViewCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) image: VkImage,
    pub(crate) view_type: u32,
    pub(crate) format: u32,
    pub(crate) components: [u32; 4],
    pub(crate) subresource_range: VkImageSubresourceRange,
}

#[repr(C)]
pub(crate) struct VkImageMemoryBarrier {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_access_mask: VkFlags,
    pub dst_access_mask: VkFlags,
    pub old_layout: u32,
    pub new_layout: u32,
    pub src_queue_family_index: u32,
    pub dst_queue_family_index: u32,
    pub image: VkImage,
    pub subresource_range: VkImageSubresourceRange,
}

#[repr(C)]
pub(crate) struct VkBufferMemoryBarrier {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_access_mask: VkFlags,
    pub dst_access_mask: VkFlags,
    pub src_queue_family_index: u32,
    pub dst_queue_family_index: u32,
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
}

#[repr(C)]
pub(crate) struct VkBufferImageCopy {
    pub buffer_offset: VkDeviceSize,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub image_subresource: VkImageSubresourceLayers,
    pub image_offset: [i32; 3],
    pub image_extent: [u32; 3],
}

#[repr(C)]
pub(crate) struct VkImageSubresourceLayers {
    pub aspect_mask: VkFlags,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[repr(C)]
pub(crate) struct VkShaderModuleCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) code_size: usize,
    pub(crate) p_code: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VkSpecializationMapEntry {
    pub(crate) constant_id: u32,
    pub(crate) offset: u32,
    pub(crate) size: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct VkSpecializationInfo {
    pub(crate) map_entry_count: u32,
    pub(crate) p_map_entries: *const VkSpecializationMapEntry,
    pub(crate) data_size: usize,
    pub(crate) p_data: *const c_void,
}

#[repr(C)]
pub(crate) struct VkPipelineShaderStageCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) stage: VkFlags,
    pub(crate) module: VkShaderModule,
    pub(crate) p_name: *const u8,
    pub(crate) p_specialization_info: *const c_void,
}

#[repr(C)]
pub(crate) struct VkVertexInputBindingDescription {
    pub(crate) binding: u32,
    pub(crate) stride: u32,
    pub(crate) input_rate: u32,
}

#[repr(C)]
pub(crate) struct VkVertexInputAttributeDescription {
    pub(crate) location: u32,
    pub(crate) binding: u32,
    pub(crate) format: u32,
    pub(crate) offset: u32,
}

#[repr(C)]
pub(crate) struct VkPipelineVertexInputStateCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) vertex_binding_description_count: u32,
    pub(crate) p_vertex_binding_descriptions: *const VkVertexInputBindingDescription,
    pub(crate) vertex_attribute_description_count: u32,
    pub(crate) p_vertex_attribute_descriptions: *const VkVertexInputAttributeDescription,
}

#[repr(C)]
pub(crate) struct VkPipelineInputAssemblyStateCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) topology: u32,
    pub(crate) primitive_restart_enable: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkViewport {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) min_depth: f32,
    pub(crate) max_depth: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkRect2D {
    pub(crate) offset: [i32; 2],
    pub(crate) extent: [u32; 2],
}

#[repr(C)]
pub(crate) struct VkPipelineViewportStateCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) viewport_count: u32,
    pub(crate) p_viewports: *const VkViewport,
    pub(crate) scissor_count: u32,
    pub(crate) p_scissors: *const VkRect2D,
}

#[repr(C)]
pub(crate) struct VkPipelineRasterizationStateCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) depth_clamp_enable: VkBool32,
    pub(crate) rasterizer_discard_enable: VkBool32,
    pub(crate) polygon_mode: u32,
    pub(crate) cull_mode: VkFlags,
    pub(crate) front_face: u32,
    pub(crate) depth_bias_enable: VkBool32,
    pub(crate) depth_bias_constant_factor: f32,
    pub(crate) depth_bias_clamp: f32,
    pub(crate) depth_bias_slope_factor: f32,
    pub(crate) line_width: f32,
}

#[repr(C)]
pub(crate) struct VkPipelineMultisampleStateCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) rasterization_samples: VkFlags,
    pub(crate) sample_shading_enable: VkBool32,
    pub(crate) min_sample_shading: f32,
    pub(crate) p_sample_mask: *const u32,
    pub(crate) alpha_to_coverage_enable: VkBool32,
    pub(crate) alpha_to_one_enable: VkBool32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct VkStencilOpState {
    pub(crate) fail_op: u32,
    pub(crate) pass_op: u32,
    pub(crate) depth_fail_op: u32,
    pub(crate) compare_op: u32,
    pub(crate) compare_mask: u32,
    pub(crate) write_mask: u32,
    pub(crate) reference: u32,
}

#[repr(C)]
pub(crate) struct VkPipelineDepthStencilStateCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) depth_test_enable: VkBool32,
    pub(crate) depth_write_enable: VkBool32,
    pub(crate) depth_compare_op: u32,
    pub(crate) depth_bounds_test_enable: VkBool32,
    pub(crate) stencil_test_enable: VkBool32,
    pub(crate) front: VkStencilOpState,
    pub(crate) back: VkStencilOpState,
    pub(crate) min_depth_bounds: f32,
    pub(crate) max_depth_bounds: f32,
}

#[repr(C)]
pub(crate) struct VkPipelineColorBlendAttachmentState {
    pub(crate) blend_enable: VkBool32,
    pub(crate) src_color_blend_factor: u32,
    pub(crate) dst_color_blend_factor: u32,
    pub(crate) color_blend_op: u32,
    pub(crate) src_alpha_blend_factor: u32,
    pub(crate) dst_alpha_blend_factor: u32,
    pub(crate) alpha_blend_op: u32,
    pub(crate) color_write_mask: VkFlags,
}

#[repr(C)]
pub(crate) struct VkPipelineColorBlendStateCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) logic_op_enable: VkBool32,
    pub(crate) logic_op: u32,
    pub(crate) attachment_count: u32,
    pub(crate) p_attachments: *const VkPipelineColorBlendAttachmentState,
    pub(crate) blend_constants: [f32; 4],
}

#[repr(C)]
pub(crate) struct VkPipelineDynamicStateCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) dynamic_state_count: u32,
    pub(crate) p_dynamic_states: *const u32,
}

#[repr(C)]
pub(crate) struct VkPipelineRenderingCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) view_mask: u32,
    pub(crate) color_attachment_count: u32,
    pub(crate) p_color_attachment_formats: *const u32,
    pub(crate) depth_attachment_format: u32,
    pub(crate) stencil_attachment_format: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkPushConstantRange {
    pub(crate) stage_flags: VkFlags,
    pub(crate) offset: u32,
    pub(crate) size: u32,
}

#[repr(C)]
pub(crate) struct VkPipelineLayoutCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) set_layout_count: u32,
    pub(crate) p_set_layouts: *const u64,
    pub(crate) push_constant_range_count: u32,
    pub(crate) p_push_constant_ranges: *const c_void,
}

#[repr(C)]
pub(crate) struct VkGraphicsPipelineCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) stage_count: u32,
    pub(crate) p_stages: *const VkPipelineShaderStageCreateInfo,
    pub(crate) p_vertex_input_state: *const VkPipelineVertexInputStateCreateInfo,
    pub(crate) p_input_assembly_state: *const VkPipelineInputAssemblyStateCreateInfo,
    pub(crate) p_tessellation_state: *const c_void,
    pub(crate) p_viewport_state: *const VkPipelineViewportStateCreateInfo,
    pub(crate) p_rasterization_state: *const VkPipelineRasterizationStateCreateInfo,
    pub(crate) p_multisample_state: *const VkPipelineMultisampleStateCreateInfo,
    pub(crate) p_depth_stencil_state: *const c_void,
    pub(crate) p_color_blend_state: *const VkPipelineColorBlendStateCreateInfo,
    pub(crate) p_dynamic_state: *const VkPipelineDynamicStateCreateInfo,
    pub(crate) layout: VkPipelineLayout,
    pub(crate) render_pass: u64,
    pub(crate) subpass: u32,
    pub(crate) base_pipeline_handle: VkPipeline,
    pub(crate) base_pipeline_index: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union VkClearColorValue {
    pub(crate) float32: [f32; 4],
    pub(crate) int32: [i32; 4],
    pub(crate) uint32: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union VkClearValue {
    pub(crate) color: VkClearColorValue,
    pub(crate) depth_stencil: [u32; 2],
}

#[repr(C)]
pub(crate) struct VkRenderingAttachmentInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) image_view: VkImageView,
    pub(crate) image_layout: u32,
    pub(crate) resolve_mode: u32,
    pub(crate) resolve_image_view: VkImageView,
    pub(crate) resolve_image_layout: u32,
    pub(crate) load_op: u32,
    pub(crate) store_op: u32,
    pub(crate) clear_value: VkClearValue,
}

#[repr(C)]
pub(crate) struct VkRenderingInfo {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: VkFlags,
    pub(crate) render_area: VkRect2D,
    pub(crate) layer_count: u32,
    pub(crate) view_mask: u32,
    pub(crate) color_attachment_count: u32,
    pub(crate) p_color_attachments: *const VkRenderingAttachmentInfo,
    pub(crate) p_depth_attachment: *const c_void,
    pub(crate) p_stencil_attachment: *const c_void,
}

pub(crate) type FnGetInstanceProcAddr =
    unsafe extern "system" fn(VkInstance, *const u8) -> *const c_void;
type FnEnumerateInstanceVersion = unsafe extern "system" fn(*mut u32) -> VkResult;
type FnEnumerateInstanceExtensionProperties =
    unsafe extern "system" fn(*const u8, *mut u32, *mut VkExtensionProperties) -> VkResult;
type FnCreateInstance = unsafe extern "system" fn(
    *const VkInstanceCreateInfo,
    *const c_void,
    *mut VkInstance,
) -> VkResult;
type FnDestroyInstance = unsafe extern "system" fn(VkInstance, *const c_void);
type FnEnumeratePhysicalDevices =
    unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
type FnGetPhysicalDeviceProperties2 =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2);
type FnGetPhysicalDeviceFeatures2 =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
type FnGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type FnEnumerateDeviceExtensionProperties = unsafe extern "system" fn(
    VkPhysicalDevice,
    *const u8,
    *mut u32,
    *mut VkExtensionProperties,
) -> VkResult;
type FnGetPhysicalDeviceMemoryProperties2 =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties2);
type FnGetPhysicalDeviceFormatProperties =
    unsafe extern "system" fn(VkPhysicalDevice, u32, *mut VkFormatProperties);
type FnCreateDevice = unsafe extern "system" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> VkResult;
pub(crate) type FnGetDeviceProcAddr =
    unsafe extern "system" fn(VkDevice, *const u8) -> *const c_void;
type FnDestroyDevice = unsafe extern "system" fn(VkDevice, *const c_void);
type FnGetDeviceQueue = unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue);
type FnDeviceWaitIdle = unsafe extern "system" fn(VkDevice) -> VkResult;
type FnCreateSemaphore = unsafe extern "system" fn(
    VkDevice,
    *const VkSemaphoreCreateInfo,
    *const c_void,
    *mut VkSemaphore,
) -> VkResult;
type FnDestroySemaphore = unsafe extern "system" fn(VkDevice, VkSemaphore, *const c_void);
type FnSignalSemaphore =
    unsafe extern "system" fn(VkDevice, *const VkSemaphoreSignalInfo) -> VkResult;
type FnGetSemaphoreCounterValue =
    unsafe extern "system" fn(VkDevice, VkSemaphore, *mut u64) -> VkResult;
pub(crate) type FnWaitSemaphores =
    unsafe extern "system" fn(VkDevice, *const VkSemaphoreWaitInfo, u64) -> VkResult;
type FnCreateFence = unsafe extern "system" fn(
    VkDevice,
    *const VkFenceCreateInfo,
    *const c_void,
    *mut VkFence,
) -> VkResult;
type FnDestroyFence = unsafe extern "system" fn(VkDevice, VkFence, *const c_void);
type FnWaitForFences =
    unsafe extern "system" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;
type FnResetFences = unsafe extern "system" fn(VkDevice, u32, *const VkFence) -> VkResult;
type FnCreateCommandPool = unsafe extern "system" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
type FnDestroyCommandPool = unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void);
type FnAllocateCommandBuffers = unsafe extern "system" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
type FnFreeCommandBuffers =
    unsafe extern "system" fn(VkDevice, VkCommandPool, u32, *const VkCommandBuffer);
type FnResetCommandBuffer = unsafe extern "system" fn(VkCommandBuffer, VkFlags) -> VkResult;
type FnBeginCommandBuffer =
    unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
type FnEndCommandBuffer = unsafe extern "system" fn(VkCommandBuffer) -> VkResult;
pub(crate) type FnCmdExecuteCommands =
    unsafe extern "system" fn(VkCommandBuffer, u32, *const VkCommandBuffer);
type FnQueueSubmit =
    unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
type FnQueueWaitIdle = unsafe extern "system" fn(VkQueue) -> VkResult;
type FnCreateBuffer = unsafe extern "system" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const c_void,
    *mut VkBuffer,
) -> VkResult;
type FnDestroyBuffer = unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void);
type FnGetBufferMemoryRequirements =
    unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type FnBindBufferMemory =
    unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
type FnCreateImage = unsafe extern "system" fn(
    VkDevice,
    *const VkImageCreateInfo,
    *const c_void,
    *mut VkImage,
) -> VkResult;
type FnDestroyImage = unsafe extern "system" fn(VkDevice, VkImage, *const c_void);
type FnGetImageMemoryRequirements =
    unsafe extern "system" fn(VkDevice, VkImage, *mut VkMemoryRequirements);
type FnBindImageMemory =
    unsafe extern "system" fn(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) -> VkResult;
type FnCreateImageView = unsafe extern "system" fn(
    VkDevice,
    *const VkImageViewCreateInfo,
    *const c_void,
    *mut VkImageView,
) -> VkResult;
type FnDestroyImageView = unsafe extern "system" fn(VkDevice, VkImageView, *const c_void);
type FnAllocateMemory = unsafe extern "system" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> VkResult;
type FnFreeMemory = unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void);
type FnMapMemory = unsafe extern "system" fn(
    VkDevice,
    VkDeviceMemory,
    VkDeviceSize,
    VkDeviceSize,
    VkFlags,
    *mut *mut c_void,
) -> VkResult;
type FnUnmapMemory = unsafe extern "system" fn(VkDevice, VkDeviceMemory);
type FnCmdPipelineBarrier = unsafe extern "system" fn(
    VkCommandBuffer,
    VkFlags,
    VkFlags,
    VkFlags,
    u32,
    *const c_void,
    u32,
    *const VkBufferMemoryBarrier,
    u32,
    *const VkImageMemoryBarrier,
);
pub(crate) type FnCmdPipelineBarrier2 =
    unsafe extern "system" fn(VkCommandBuffer, *const crate::enhanced_barriers::VkDependencyInfo);
type FnCmdClearColorImage = unsafe extern "system" fn(
    VkCommandBuffer,
    VkImage,
    u32,
    *const VkClearColorValue,
    u32,
    *const VkImageSubresourceRange,
);
type FnCmdCopyBuffer =
    unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const [u64; 3]);
type FnCmdCopyBufferToImage = unsafe extern "system" fn(
    VkCommandBuffer,
    VkBuffer,
    VkImage,
    u32,
    u32,
    *const VkBufferImageCopy,
);
type FnCmdCopyImageToBuffer = unsafe extern "system" fn(
    VkCommandBuffer,
    VkImage,
    u32,
    VkBuffer,
    u32,
    *const VkBufferImageCopy,
);
type FnCreateShaderModule = unsafe extern "system" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
type FnDestroyShaderModule = unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void);
type FnCreatePipelineLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
type FnDestroyPipelineLayout = unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void);
pub(crate) type FnCreateGraphicsPipelines = unsafe extern "system" fn(
    VkDevice,
    u64,
    u32,
    *const VkGraphicsPipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
type FnDestroyPipeline = unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void);
type FnCmdBeginRendering = unsafe extern "system" fn(VkCommandBuffer, *const VkRenderingInfo);
type FnCmdEndRendering = unsafe extern "system" fn(VkCommandBuffer);
type FnCmdBindPipeline = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline);
type FnCmdSetViewport = unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkViewport);
type FnCmdSetScissor = unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkRect2D);
type FnCmdBindVertexBuffers =
    unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkBuffer, *const VkDeviceSize);
type FnCmdBindIndexBuffer = unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32);
type FnCmdDraw = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, u32);
type FnCmdDrawIndexed = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, i32, u32);
pub(crate) type FnCmdPushConstants =
    unsafe extern "system" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);

#[cfg(windows)]
mod dynlib {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    pub unsafe fn open_vulkan() -> Option<*mut c_void> {
        let h = LoadLibraryA(c"vulkan-1.dll".as_ptr().cast());
        if h.is_null() {
            None
        } else {
            Some(h)
        }
    }

    pub unsafe fn symbol(handle: *mut c_void, name: &[u8]) -> *const c_void {
        GetProcAddress(handle, name.as_ptr()).cast_const()
    }

    pub unsafe fn close(handle: *mut c_void) {
        if !handle.is_null() {
            let _ = FreeLibrary(handle);
        }
    }
}

#[cfg(not(windows))]
mod dynlib {
    use std::ffi::c_void;

    const RTLD_NOW_LOCAL: i32 = 2;

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }

    pub unsafe fn open_vulkan() -> Option<*mut c_void> {
        let h = dlopen(c"libvulkan.so.1".as_ptr().cast(), RTLD_NOW_LOCAL);
        if !h.is_null() {
            return Some(h);
        }
        let h2 = dlopen(c"libvulkan.so".as_ptr().cast(), RTLD_NOW_LOCAL);
        if h2.is_null() {
            None
        } else {
            Some(h2)
        }
    }

    pub unsafe fn symbol(handle: *mut c_void, name: &[u8]) -> *const c_void {
        dlsym(handle, name.as_ptr()).cast_const()
    }

    pub unsafe fn close(handle: *mut c_void) {
        if !handle.is_null() {
            let _ = dlclose(handle);
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct VulkanLoader {
    _handle: *mut c_void,
    vk_get_instance_proc_addr: FnGetInstanceProcAddr,
}

// SAFETY: Once initialized via `OnceLock`, `vkGetInstanceProcAddr` is process-global,
// thread-safe per Vulkan specification, and the underlying OS loader handle is kept
// resident for the process lifetime (never `dlclose`d / `FreeLibrary`ed mid-flight).
unsafe impl Send for VulkanLoader {}
unsafe impl Sync for VulkanLoader {}

static VULKAN_LOADER: OnceLock<Result<VulkanLoader, AlError>> = OnceLock::new();

impl VulkanLoader {
    fn open() -> Result<Self, AlError> {
        VULKAN_LOADER
            .get_or_init(|| {
                let handle = unsafe { dynlib::open_vulkan() }.ok_or_else(|| {
                    AlError::new(
                        ErrorKind::Unsupported,
                        "rhi::vulkan",
                        "Vulkan ICD loader library unavailable on host",
                    )
                })?;
                let sym =
                    unsafe { dynlib::symbol(handle, c"vkGetInstanceProcAddr".to_bytes_with_nul()) };
                if sym.is_null() {
                    unsafe { dynlib::close(handle) };
                    return Err(AlError::new(
                        ErrorKind::Unsupported,
                        "rhi::vulkan",
                        "vkGetInstanceProcAddr missing from Vulkan loader",
                    ));
                }
                let vk_get_instance_proc_addr: FnGetInstanceProcAddr =
                    unsafe { std::mem::transmute::<*const c_void, FnGetInstanceProcAddr>(sym) };
                Ok(Self {
                    _handle: handle,
                    vk_get_instance_proc_addr,
                })
            })
            .clone()
    }

    unsafe fn global_proc<T: Copy>(&self, name: &'static [u8]) -> Result<T, AlError> {
        let p = (self.vk_get_instance_proc_addr)(ptr::null_mut(), name.as_ptr());
        if p.is_null() {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan",
                format!(
                    "missing global Vulkan function {}",
                    CStr::from_bytes_with_nul(name)
                        .map(|c| c.to_string_lossy().into_owned())
                        .unwrap_or_default()
                ),
            ));
        }
        Ok(std::mem::transmute_copy(&p))
    }

    pub(crate) unsafe fn instance_proc<T: Copy>(
        &self,
        instance: VkInstance,
        name: &'static [u8],
    ) -> Result<T, AlError> {
        let p = (self.vk_get_instance_proc_addr)(instance, name.as_ptr());
        if p.is_null() {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan",
                format!(
                    "missing Vulkan instance function {}",
                    CStr::from_bytes_with_nul(name)
                        .map(|c| c.to_string_lossy().into_owned())
                        .unwrap_or_default()
                ),
            ));
        }
        Ok(std::mem::transmute_copy(&p))
    }
}

/// Discovered hardware/software Vulkan physical device metadata and capability flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanAdapterInfo {
    pub index: usize,
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub is_discrete: bool,
    pub api_version_major: u16,
    pub api_version_minor: u16,
    pub api_version_patch: u16,
    pub driver_version: u32,
    pub adapter_luid: [u8; 8],
    pub luid_valid: bool,
    /// Single-node mask within the DXGI adapter, zero when the LUID is invalid.
    pub device_node_mask: u32,
    /// True only for drivers reporting a discrete or integrated GPU.
    pub is_hardware_gpu: bool,
    pub graphics_queue_family: u32,
    pub async_transfer_queue_family: Option<u32>,
    pub async_compute_queue_family: Option<u32>,
    pub async_compute_topology: AsyncComputeTopology,
    pub async_compute_selection: QueueSelection,
    pub device_local_heap_bytes: u64,
    pub max_image_dimension_2d: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub min_uniform_buffer_offset_alignment: u64,
    pub min_storage_buffer_offset_alignment: u64,
    pub min_texel_buffer_offset_alignment: u64,
    pub timestamp_compute_and_graphics: bool,
    pub timestamp_period_ns_bits: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub graphics_timestamp_valid_bits: u32,
    pub compute_timestamp_valid_bits: u32,
    pub transfer_timestamp_valid_bits: u32,
    pub ray_tracing_supported: bool,
    pub ray_tracing_pipeline_trace_rays_indirect: bool,
    pub rt_shader_group_handle_size: u32,
    pub rt_shader_group_base_alignment: u32,
    pub rt_shader_group_handle_alignment: u32,
    pub rt_max_ray_recursion_depth: u32,
    pub vk_khr_swapchain: bool,
    pub vk_ext_hdr_metadata: bool,
    pub draw_indirect_count: bool,
    pub conditional_rendering: bool,
    pub tessellation_shader: bool,
    pub max_tessellation_patch_size: u32,
    pub max_viewports: u32,
    pub max_sampler_anisotropy_bits: u32,
    pub max_sampler_lod_bias_bits: u32,
    pub shader_float16: bool,
    pub shader_int16: bool,
    pub storage_buffer_16bit_access: bool,
    pub uniform_and_storage_buffer_16bit_access: bool,
    pub shader_subgroup_extended_types: bool,
    pub subgroup_supported_stages: u32,
    pub subgroup_supported_operations: u32,
    pub subgroup_quad_operations_in_all_stages: bool,
    pub fragment_shading_rate_primitive: bool,
    pub fragment_shading_rate_attachment: bool,
    pub fragment_shading_rate_non_trivial_combiner_ops: bool,
    pub fragment_shading_rate_additional_rates: bool,
    pub fragment_shading_rate_max_size: [u32; 2],
    pub fragment_shading_rate_attachment_texel_size_min: [u32; 2],
    pub fragment_shading_rate_attachment_texel_size_max: [u32; 2],
    pub fragment_shading_rate_attachment_texel_size_aspect_ratio: u32,
    pub conservative_rasterization: bool,
    pub conservative_raster_primitive_underestimation: bool,
    pub conservative_raster_max_extra_overestimation_bits: u32,
    pub depth_clamp: bool,
    pub depth_clip_enable: bool,
    pub shader_image_int64_atomics: bool,
    pub sparse_image_int64_atomics: bool,
    pub sparse_residency_image_3d: bool,
    pub fill_mode_non_solid: bool,
    pub sample_rate_shading: bool,
    pub framebuffer_color_sample_counts: u32,
    pub framebuffer_depth_sample_counts: u32,
    pub logic_op: bool,
    pub shader_storage_image_multisample: bool,
    pub fragment_shader_barycentric: bool,
    pub shader_stencil_export: bool,
    pub vertex_attribute_divisor_khr: bool,
    pub vertex_attribute_divisor_ext: bool,
    pub vertex_attribute_instance_rate_divisor: bool,
    pub vertex_attribute_instance_rate_zero_divisor: bool,
    pub supported_depth_resolve_modes: u32,
    pub supported_stencil_resolve_modes: u32,
    pub depth_stencil_independent_resolve_none: bool,
    pub depth_stencil_independent_resolve: bool,
    pub custom_border_color: bool,
    pub max_custom_border_color_samplers: u32,
    pub compute_shader_derivatives_quads: bool,
    pub compute_shader_derivatives_linear: bool,
    pub mesh_and_task_shader_derivatives: bool,
    pub capabilities: VulkanCapabilities,
}

impl VulkanAdapterInfo {
    #[must_use]
    pub fn api_version_string(&self) -> String {
        format!(
            "{}.{}.{}",
            self.api_version_major, self.api_version_minor, self.api_version_patch
        )
    }

    #[must_use]
    pub fn timestamp_period_ns(&self) -> f32 {
        f32::from_bits(self.timestamp_period_ns_bits)
    }
}

pub(crate) struct InstanceFns {
    pub(crate) destroy_instance: FnDestroyInstance,
    destroy_device: FnDestroyDevice,
    pub(crate) enumerate_physical_devices: FnEnumeratePhysicalDevices,
    pub(crate) get_physical_device_properties2: FnGetPhysicalDeviceProperties2,
    pub(crate) get_physical_device_features2: FnGetPhysicalDeviceFeatures2,
    pub(crate) get_physical_device_queue_family_properties:
        FnGetPhysicalDeviceQueueFamilyProperties,
    pub(crate) enumerate_device_extension_properties: FnEnumerateDeviceExtensionProperties,
    pub(crate) get_physical_device_memory_properties2: FnGetPhysicalDeviceMemoryProperties2,
    pub(crate) get_physical_device_format_properties: FnGetPhysicalDeviceFormatProperties,
    pub(crate) create_device: FnCreateDevice,
    pub(crate) get_device_proc_addr: FnGetDeviceProcAddr,
}

pub(crate) struct DeviceFns {
    pub(crate) destroy_device: FnDestroyDevice,
    pub(crate) get_device_queue: FnGetDeviceQueue,
    pub(crate) device_wait_idle: FnDeviceWaitIdle,
    pub(crate) create_semaphore: FnCreateSemaphore,
    pub(crate) destroy_semaphore: FnDestroySemaphore,
    pub(crate) signal_semaphore: FnSignalSemaphore,
    pub(crate) get_semaphore_counter_value: FnGetSemaphoreCounterValue,
    pub(crate) wait_semaphores: FnWaitSemaphores,
    pub(crate) create_fence: FnCreateFence,
    pub(crate) destroy_fence: FnDestroyFence,
    pub(crate) wait_for_fences: FnWaitForFences,
    pub(crate) reset_fences: FnResetFences,
    pub(crate) create_command_pool: FnCreateCommandPool,
    pub(crate) destroy_command_pool: FnDestroyCommandPool,
    pub(crate) allocate_command_buffers: FnAllocateCommandBuffers,
    pub(crate) free_command_buffers: FnFreeCommandBuffers,
    pub(crate) reset_command_buffer: FnResetCommandBuffer,
    pub(crate) begin_command_buffer: FnBeginCommandBuffer,
    pub(crate) end_command_buffer: FnEndCommandBuffer,
    pub(crate) queue_submit: FnQueueSubmit,
    pub(crate) queue_wait_idle: FnQueueWaitIdle,
    pub(crate) create_buffer: FnCreateBuffer,
    pub(crate) destroy_buffer: FnDestroyBuffer,
    pub(crate) get_buffer_memory_requirements: FnGetBufferMemoryRequirements,
    pub(crate) bind_buffer_memory: FnBindBufferMemory,
    pub(crate) create_image: FnCreateImage,
    pub(crate) destroy_image: FnDestroyImage,
    pub(crate) get_image_memory_requirements: FnGetImageMemoryRequirements,
    pub(crate) bind_image_memory: FnBindImageMemory,
    pub(crate) create_image_view: FnCreateImageView,
    pub(crate) destroy_image_view: FnDestroyImageView,
    pub(crate) allocate_memory: FnAllocateMemory,
    pub(crate) free_memory: FnFreeMemory,
    pub(crate) map_memory: FnMapMemory,
    pub(crate) unmap_memory: FnUnmapMemory,
    pub(crate) cmd_pipeline_barrier: FnCmdPipelineBarrier,
    pub(crate) cmd_pipeline_barrier2: Option<FnCmdPipelineBarrier2>,
    pub(crate) cmd_clear_color_image: FnCmdClearColorImage,
    pub(crate) cmd_copy_buffer: FnCmdCopyBuffer,
    pub(crate) cmd_copy_buffer_to_image: FnCmdCopyBufferToImage,
    pub(crate) cmd_copy_image_to_buffer: FnCmdCopyImageToBuffer,
    pub(crate) create_shader_module: FnCreateShaderModule,
    pub(crate) destroy_shader_module: FnDestroyShaderModule,
    pub(crate) create_pipeline_layout: FnCreatePipelineLayout,
    pub(crate) destroy_pipeline_layout: FnDestroyPipelineLayout,
    pub(crate) create_graphics_pipelines: FnCreateGraphicsPipelines,
    pub(crate) destroy_pipeline: FnDestroyPipeline,
    pub(crate) cmd_begin_rendering: FnCmdBeginRendering,
    pub(crate) cmd_end_rendering: FnCmdEndRendering,
    pub(crate) cmd_bind_pipeline: FnCmdBindPipeline,
    pub(crate) cmd_set_viewport: FnCmdSetViewport,
    pub(crate) cmd_set_scissor: FnCmdSetScissor,
    pub(crate) cmd_bind_vertex_buffers: FnCmdBindVertexBuffers,
    pub(crate) cmd_bind_index_buffer: FnCmdBindIndexBuffer,
    pub(crate) cmd_draw: FnCmdDraw,
    pub(crate) cmd_draw_indexed: FnCmdDrawIndexed,
    pub(crate) cmd_push_constants: FnCmdPushConstants,
    pub(crate) cmd_execute_commands: FnCmdExecuteCommands,
}

pub(crate) unsafe fn device_proc<T: Copy>(
    get_device_proc_addr: FnGetDeviceProcAddr,
    device: VkDevice,
    name: &'static [u8],
) -> Result<T, AlError> {
    let p = get_device_proc_addr(device, name.as_ptr());
    if p.is_null() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::vulkan",
            format!(
                "missing Vulkan device function {}",
                CStr::from_bytes_with_nul(name)
                    .map(|c| c.to_string_lossy().into_owned())
                    .unwrap_or_default()
            ),
        ));
    }
    Ok(std::mem::transmute_copy(&p))
}

pub(crate) fn create_instance_and_fns(
) -> Result<(VulkanLoader, VkInstance, InstanceFns, u32), AlError> {
    let (loader, instance, fns, api, _) = create_instance_and_fns_with_extensions(&[])?;
    Ok((loader, instance, fns, api))
}

pub(crate) fn create_instance_and_fns_with_extensions(
    requested_exts: &[&str],
) -> Result<(VulkanLoader, VkInstance, InstanceFns, u32, Vec<String>), AlError> {
    let loader = VulkanLoader::open()?;
    let create_instance: FnCreateInstance = unsafe { loader.global_proc(b"vkCreateInstance\0") }?;

    let mut instance_api = VK_API_VERSION_1_3;
    if let Ok(enum_ver) =
        unsafe { loader.global_proc::<FnEnumerateInstanceVersion>(b"vkEnumerateInstanceVersion\0") }
    {
        let mut reported = 0u32;
        if unsafe { enum_ver(&mut reported) } == VK_SUCCESS && reported >= VK_API_VERSION_1_3 {
            instance_api = reported;
        }
    }

    let mut enabled_ext_names: Vec<String> = Vec::new();
    let mut enabled_ext_cstrs: Vec<CString> = Vec::new();
    if !requested_exts.is_empty() {
        let available = enumerate_vulkan_instance_extensions().unwrap_or_default();
        for &req in requested_exts {
            if available.iter().any(|e| e == req) && !enabled_ext_names.iter().any(|e| e == req) {
                if let Ok(cs) = CString::new(req) {
                    enabled_ext_names.push(req.to_owned());
                    enabled_ext_cstrs.push(cs);
                }
            }
        }
    }
    let ext_ptrs: Vec<*const u8> = enabled_ext_cstrs
        .iter()
        .map(|c| c.as_ptr().cast::<u8>())
        .collect();

    let app_name = b"AnotherLayer\0";
    let engine_name = b"al-rhi\0";
    let app_info = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: ptr::null(),
        p_application_name: app_name.as_ptr(),
        application_version: 1,
        p_engine_name: engine_name.as_ptr(),
        engine_version: 1,
        api_version: instance_api.min(vk_make_api_version(0, 1, 4, 0)),
    };
    let inst_info = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        p_application_info: &app_info,
        enabled_layer_count: 0,
        pp_enabled_layer_names: ptr::null(),
        enabled_extension_count: ext_ptrs.len() as u32,
        pp_enabled_extension_names: if ext_ptrs.is_empty() {
            ptr::null()
        } else {
            ext_ptrs.as_ptr()
        },
    };

    // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/vkDestroyInstance.html
    // Resolve the loader export before creation. A null instance cannot query this command.
    // SAFETY: the loader stays resident and the symbol name is NUL-terminated.
    let destroy = unsafe { dynlib::symbol(loader._handle, b"vkDestroyInstance\0") };
    if destroy.is_null() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::vulkan",
            "vkDestroyInstance missing from Vulkan loader",
        ));
    }
    // SAFETY: this non-null core export has the vkDestroyInstance signature.
    let destroy_instance =
        unsafe { std::mem::transmute::<*const c_void, FnDestroyInstance>(destroy) };

    let mut instance: VkInstance = ptr::null_mut();
    let res = unsafe { create_instance(&inst_info, ptr::null(), &mut instance) };
    if res != VK_SUCCESS || instance.is_null() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::vulkan",
            format!("vkCreateInstance failed with VkResult({res})"),
        ));
    }

    // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/vkGetInstanceProcAddr.html
    // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/vkDestroyDevice.html
    // SAFETY: these core commands match the field signatures and may dispatch
    // on this live instance or its children, including a future logical device.
    let fns = (|| unsafe {
        Ok(InstanceFns {
            destroy_instance,
            destroy_device: loader.instance_proc(instance, b"vkDestroyDevice\0")?,
            enumerate_physical_devices: loader
                .instance_proc(instance, b"vkEnumeratePhysicalDevices\0")?,
            get_physical_device_properties2: loader
                .instance_proc(instance, b"vkGetPhysicalDeviceProperties2\0")?,
            get_physical_device_features2: loader
                .instance_proc(instance, b"vkGetPhysicalDeviceFeatures2\0")?,
            get_physical_device_queue_family_properties: loader
                .instance_proc(instance, b"vkGetPhysicalDeviceQueueFamilyProperties\0")?,
            enumerate_device_extension_properties: loader
                .instance_proc(instance, b"vkEnumerateDeviceExtensionProperties\0")?,
            get_physical_device_memory_properties2: loader
                .instance_proc(instance, b"vkGetPhysicalDeviceMemoryProperties2\0")?,
            get_physical_device_format_properties: loader
                .instance_proc(instance, b"vkGetPhysicalDeviceFormatProperties\0")?,
            create_device: loader.instance_proc(instance, b"vkCreateDevice\0")?,
            get_device_proc_addr: loader.instance_proc(instance, b"vkGetDeviceProcAddr\0")?,
        })
    })()
    .inspect_err(|_: &AlError| {
        // SAFETY: no children exist yet and creation used the default allocator.
        unsafe { destroy_instance(instance, ptr::null()) };
    })?;

    Ok((loader, instance, fns, instance_api, enabled_ext_names))
}

fn cstr_from_fixed(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

pub(crate) fn inspect_physical_device(
    fns: &InstanceFns,
    phys: VkPhysicalDevice,
    index: usize,
) -> Result<(VulkanAdapterInfo, bool, bool), AlError> {
    let mut id_props: VkPhysicalDeviceIDProperties = unsafe { zeroed() };
    id_props.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;

    // Subgroup size properties are only filled in when the driver supports them; zero means
    // "not reported" (e.g. no VK_EXT_subgroup_size_control).
    let mut deriv_props: VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR =
        unsafe { zeroed() };
    deriv_props.s_type =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR;
    let mut ds_resolve_props: VkPhysicalDeviceDepthStencilResolveProperties = unsafe { zeroed() };
    ds_resolve_props.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES;
    ds_resolve_props.p_next = (&raw mut deriv_props).cast();
    let mut cons_props: VkPhysicalDeviceConservativeRasterizationPropertiesEXT =
        unsafe { zeroed() };
    cons_props.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT;
    cons_props.p_next = (&raw mut ds_resolve_props).cast();
    let mut border_props: VkPhysicalDeviceCustomBorderColorPropertiesEXT = unsafe { zeroed() };
    border_props.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT;
    border_props.p_next = (&raw mut cons_props).cast();
    let mut fsr_props: VkPhysicalDeviceFragmentShadingRatePropertiesKHR = unsafe { zeroed() };
    fsr_props.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR;
    fsr_props.p_next = (&raw mut border_props).cast();
    let mut rt_pipe_props: VkPhysicalDeviceRayTracingPipelinePropertiesKHR = unsafe { zeroed() };
    rt_pipe_props.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
    rt_pipe_props.p_next = (&raw mut fsr_props).cast();
    let mut sg_ctrl_props: VkPhysicalDeviceSubgroupSizeControlProperties = unsafe { zeroed() };
    sg_ctrl_props.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    sg_ctrl_props.p_next = (&raw mut rt_pipe_props).cast();
    let mut sg_props: VkPhysicalDeviceSubgroupProperties = unsafe { zeroed() };
    sg_props.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg_props.p_next = (&raw mut sg_ctrl_props).cast();
    id_props.p_next = (&raw mut sg_props).cast();

    let mut props2: VkPhysicalDeviceProperties2 = unsafe { zeroed() };
    props2.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.p_next = (&raw mut id_props).cast();
    unsafe { (fns.get_physical_device_properties2)(phys, &mut props2) };

    let mut img_atomic_i64_feats: VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT =
        unsafe { zeroed() };
    img_atomic_i64_feats.s_type =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT;

    let mut div_feats: VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT = unsafe { zeroed() };
    div_feats.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT;
    div_feats.p_next = (&raw mut img_atomic_i64_feats).cast();

    let mut bary_feats: VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR = unsafe { zeroed() };
    bary_feats.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR;
    bary_feats.p_next = (&raw mut div_feats).cast();

    let mut depth_clip_feats: VkPhysicalDeviceDepthClipEnableFeaturesEXT = unsafe { zeroed() };
    depth_clip_feats.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
    depth_clip_feats.p_next = (&raw mut bary_feats).cast();

    let mut deriv_feats: VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR = unsafe { zeroed() };
    deriv_feats.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
    deriv_feats.p_next = (&raw mut depth_clip_feats).cast();

    let mut border_feats: VkPhysicalDeviceCustomBorderColorFeaturesEXT = unsafe { zeroed() };
    border_feats.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT;
    border_feats.p_next = (&raw mut deriv_feats).cast();

    let mut fsr_feats: VkPhysicalDeviceFragmentShadingRateFeaturesKHR = unsafe { zeroed() };
    fsr_feats.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR;
    fsr_feats.p_next = (&raw mut border_feats).cast();

    let mut mesh_feats: VkPhysicalDeviceMeshShaderFeaturesEXT = unsafe { zeroed() };
    mesh_feats.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
    mesh_feats.p_next = (&raw mut fsr_feats).cast();

    let mut cond_feats: VkPhysicalDeviceConditionalRenderingFeaturesEXT = unsafe { zeroed() };
    cond_feats.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
    cond_feats.p_next = (&raw mut mesh_feats).cast();

    let mut rt_pipe_feats: VkPhysicalDeviceRayTracingPipelineFeaturesKHR = unsafe { zeroed() };
    rt_pipe_feats.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
    rt_pipe_feats.p_next = (&raw mut cond_feats).cast();

    let mut rq_feats: VkPhysicalDeviceRayQueryFeaturesKHR = unsafe { zeroed() };
    rq_feats.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    rq_feats.p_next = (&raw mut rt_pipe_feats).cast();

    let mut accel_feats: VkPhysicalDeviceAccelerationStructureFeaturesKHR = unsafe { zeroed() };
    accel_feats.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    accel_feats.p_next = (&raw mut rq_feats).cast();

    let mut vk13: VkPhysicalDeviceVulkan13Features = unsafe { zeroed() };
    vk13.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk13.p_next = (&raw mut accel_feats).cast();

    let mut vk12: VkPhysicalDeviceVulkan12Features = unsafe { zeroed() };
    vk12.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vk12.p_next = (&raw mut vk13).cast();

    let mut vk11: VkPhysicalDeviceVulkan11Features = unsafe { zeroed() };
    vk11.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    vk11.p_next = (&raw mut vk12).cast();

    let mut feats2: VkPhysicalDeviceFeatures2 = unsafe { zeroed() };
    feats2.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feats2.p_next = (&raw mut vk11).cast();
    unsafe { (fns.get_physical_device_features2)(phys, &mut feats2) };

    let mut ext_count = 0u32;
    let _ = unsafe {
        (fns.enumerate_device_extension_properties)(
            phys,
            ptr::null(),
            &mut ext_count,
            ptr::null_mut(),
        )
    };
    let mut exts = vec![unsafe { zeroed::<VkExtensionProperties>() }; ext_count as usize];
    if ext_count > 0 {
        let _ = unsafe {
            (fns.enumerate_device_extension_properties)(
                phys,
                ptr::null(),
                &mut ext_count,
                exts.as_mut_ptr(),
            )
        };
    }

    let has_ext = |target: &str| -> bool {
        exts.iter()
            .any(|e| cstr_from_fixed(&e.extension_name) == target)
    };

    let api_ver = props2.properties.api_version;
    let major = vk_version_major(api_ver);
    let minor = vk_version_minor(api_ver);
    let patch = vk_version_patch(api_ver);
    let is_vk14_or_newer = major > 1 || (major == 1 && minor >= 4);

    // Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_EXT_memory_budget.html
    let memory_budget = has_ext("VK_EXT_memory_budget");
    let push_descriptor = has_ext("VK_KHR_push_descriptor") || is_vk14_or_newer;
    let memory_priority = has_ext("VK_EXT_memory_priority");
    let pageable_device_local_memory = has_ext("VK_EXT_pageable_device_local_memory");
    let ray_query = has_ext("VK_KHR_ray_query");
    let vk_khr_swapchain = has_ext("VK_KHR_swapchain");
    let vk_ext_hdr_metadata = has_ext("VK_EXT_hdr_metadata");
    let ray_tracing_supported = has_ext("VK_KHR_acceleration_structure")
        && ray_query
        && has_ext("VK_KHR_deferred_host_operations")
        && accel_feats.acceleration_structure == VK_TRUE
        && rq_feats.ray_query == VK_TRUE;
    let ray_tracing_pipeline = ray_tracing_supported
        && has_ext("VK_KHR_ray_tracing_pipeline")
        && has_ext("VK_KHR_pipeline_library")
        && rt_pipe_feats.ray_tracing_pipeline == VK_TRUE;
    let ray_tracing_pipeline_trace_rays_indirect =
        ray_tracing_pipeline && rt_pipe_feats.ray_tracing_pipeline_trace_rays_indirect == VK_TRUE;
    let subgroup_size_control =
        vk13.subgroup_size_control == VK_TRUE || has_ext("VK_EXT_subgroup_size_control");
    let conditional_rendering =
        has_ext("VK_EXT_conditional_rendering") && cond_feats.conditional_rendering == VK_TRUE;
    let mesh_shader = has_ext("VK_EXT_mesh_shader") && mesh_feats.mesh_shader == VK_TRUE;
    let task_shader = mesh_shader && mesh_feats.task_shader == VK_TRUE;
    let tessellation_shader = feats2.features.features[5] == VK_TRUE;
    let max_tessellation_patch_size = if tessellation_shader {
        props2.properties.max_tessellation_patch_size
    } else {
        0
    };
    let max_viewports = props2.properties.max_viewports.max(1);
    let max_sampler_anisotropy_bits = props2.properties.max_sampler_anisotropy.to_bits();
    let max_sampler_lod_bias_bits = props2.properties.max_sampler_lod_bias.to_bits();
    let fragment_shading_rate = has_ext("VK_KHR_fragment_shading_rate")
        && fsr_feats.pipeline_fragment_shading_rate == VK_TRUE;
    let fragment_shading_rate_primitive =
        fragment_shading_rate && fsr_feats.primitive_fragment_shading_rate == VK_TRUE;
    let fragment_shading_rate_attachment =
        fragment_shading_rate && fsr_feats.attachment_fragment_shading_rate == VK_TRUE;
    let fragment_shading_rate_non_trivial_combiner_ops = fragment_shading_rate
        && fsr_props.fragment_shading_rate_non_trivial_combiner_ops == VK_TRUE;
    let fragment_shading_rate_max_size = if fragment_shading_rate {
        fsr_props.max_fragment_size
    } else {
        [1, 1]
    };
    let fragment_shading_rate_additional_rates = fragment_shading_rate
        && fragment_shading_rate_max_size[0] >= 4
        && fragment_shading_rate_max_size[1] >= 4;
    let fragment_shading_rate_attachment_texel_size_min = if fragment_shading_rate_attachment {
        fsr_props.min_fragment_shading_rate_attachment_texel_size
    } else {
        [0, 0]
    };
    let fragment_shading_rate_attachment_texel_size_max = if fragment_shading_rate_attachment {
        fsr_props.max_fragment_shading_rate_attachment_texel_size
    } else {
        [0, 0]
    };
    let fragment_shading_rate_attachment_texel_size_aspect_ratio =
        if fragment_shading_rate_attachment {
            fsr_props.max_fragment_shading_rate_attachment_texel_size_aspect_ratio
        } else {
            0
        };
    let conservative_rasterization = has_ext("VK_EXT_conservative_rasterization");
    let conservative_raster_primitive_underestimation =
        conservative_rasterization && cons_props.primitive_underestimation == VK_TRUE;
    let conservative_raster_max_extra_overestimation_bits = if conservative_rasterization {
        cons_props.max_extra_primitive_overestimation_size.to_bits()
    } else {
        0.0f32.to_bits()
    };
    let custom_border_color = has_ext("VK_EXT_custom_border_color")
        && border_feats.custom_border_colors == VK_TRUE
        && border_feats.custom_border_color_without_format == VK_TRUE;
    let max_custom_border_color_samplers = if custom_border_color {
        border_props.max_custom_border_color_samplers
    } else {
        0
    };
    let has_compute_deriv_ext = has_ext("VK_KHR_compute_shader_derivatives");
    let compute_shader_derivatives_quads =
        has_compute_deriv_ext && deriv_feats.compute_derivative_group_quads == VK_TRUE;
    let compute_shader_derivatives_linear =
        has_compute_deriv_ext && deriv_feats.compute_derivative_group_linear == VK_TRUE;
    let mesh_and_task_shader_derivatives =
        has_compute_deriv_ext && deriv_props.mesh_and_task_shader_derivatives == VK_TRUE;

    let depth_clamp = feats2.features.features[11] == VK_TRUE;
    let depth_clip_enable =
        has_ext("VK_EXT_depth_clip_enable") && depth_clip_feats.depth_clip_enable == VK_TRUE;
    let has_img_atomic_i64_ext = has_ext("VK_EXT_shader_image_atomic_int64");
    let shader_image_int64_atomics =
        has_img_atomic_i64_ext && img_atomic_i64_feats.shader_image_int64_atomics == VK_TRUE;
    let sparse_image_int64_atomics =
        has_img_atomic_i64_ext && img_atomic_i64_feats.sparse_image_int64_atomics == VK_TRUE;
    let fill_mode_non_solid = feats2.features.features[13] == VK_TRUE;
    let sample_rate_shading = feats2.features.features[6] == VK_TRUE;
    let logic_op = feats2.features.features[8] == VK_TRUE;
    let shader_storage_image_multisample = feats2.features.features[30] == VK_TRUE;
    let fragment_shader_barycentric = has_ext("VK_KHR_fragment_shader_barycentric")
        && bary_feats.fragment_shader_barycentric == VK_TRUE;
    let shader_stencil_export = has_ext("VK_EXT_shader_stencil_export");
    let vertex_attribute_divisor_khr = has_ext("VK_KHR_vertex_attribute_divisor");
    let vertex_attribute_divisor_ext = has_ext("VK_EXT_vertex_attribute_divisor");
    let has_vertex_divisor_support =
        vertex_attribute_divisor_khr || vertex_attribute_divisor_ext || is_vk14_or_newer;
    let vertex_attribute_instance_rate_divisor =
        has_vertex_divisor_support && div_feats.vertex_attribute_instance_rate_divisor == VK_TRUE;
    let vertex_attribute_instance_rate_zero_divisor = has_vertex_divisor_support
        && div_feats.vertex_attribute_instance_rate_zero_divisor == VK_TRUE;
    let depth_bounds = feats2.features.features[14] == VK_TRUE;
    let sparse_binding = feats2.features.features[44] == VK_TRUE;
    let sparse_residency_buffer = sparse_binding && feats2.features.features[45] == VK_TRUE;
    let sparse_residency_image_2d = sparse_binding && feats2.features.features[46] == VK_TRUE;
    let mut sparse_residency_image_3d = sparse_binding && feats2.features.features[47] == VK_TRUE;

    let mut caps = VulkanCapabilities {
        api_version_major: major,
        api_version_minor: minor,
        descriptor_indexing: vk12.descriptor_indexing == VK_TRUE,
        update_after_bind: vk12.descriptor_binding_sampled_image_update_after_bind == VK_TRUE,
        partially_bound: vk12.descriptor_binding_partially_bound == VK_TRUE,
        runtime_descriptor_array: vk12.runtime_descriptor_array == VK_TRUE,
        buffer_device_address: vk12.buffer_device_address == VK_TRUE,
        push_descriptor,
        timeline_semaphore: vk12.timeline_semaphore == VK_TRUE,
        memory_budget,
        memory_priority,
        pageable_device_local_memory,
        ray_query,
        ray_tracing_pipeline,
        mesh_shader,
        task_shader,
        fragment_shading_rate,
        depth_bounds,
        sparse_binding,
        sparse_residency_buffer,
        sparse_residency_image_2d,
        subgroup_size_control,
        subgroup_size: sg_props.subgroup_size,
        min_subgroup_size: sg_ctrl_props.min_subgroup_size,
        max_subgroup_size: sg_ctrl_props.max_subgroup_size,
        push_constant_limit_bytes: props2.properties.max_push_constants_size,
    };

    let mut qf_count = 0u32;
    unsafe {
        (fns.get_physical_device_queue_family_properties)(phys, &mut qf_count, ptr::null_mut())
    };
    let mut qfs = vec![unsafe { zeroed::<VkQueueFamilyProperties>() }; qf_count as usize];
    if qf_count > 0 {
        unsafe {
            (fns.get_physical_device_queue_family_properties)(
                phys,
                &mut qf_count,
                qfs.as_mut_ptr(),
            );
        }
    }

    let graphics_queue_family = qfs
        .iter()
        .position(|q| (q.queue_flags & VK_QUEUE_GRAPHICS_BIT) != 0)
        .ok_or_else(|| {
            AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan",
                "physical device has no graphics queue family",
            )
        })? as u32;

    if (qfs[graphics_queue_family as usize].queue_flags & VK_QUEUE_SPARSE_BINDING_BIT) == 0 {
        caps.sparse_binding = false;
        caps.sparse_residency_buffer = false;
        caps.sparse_residency_image_2d = false;
        sparse_residency_image_3d = false;
    }

    // Prefer dedicated DMA transfer family (TRANSFER without GRAPHICS/COMPUTE, or TRANSFER without GRAPHICS).
    let async_transfer_queue_family = qfs
        .iter()
        .position(|q| {
            (q.queue_flags & VK_QUEUE_TRANSFER_BIT) != 0
                && (q.queue_flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == 0
        })
        .or_else(|| {
            qfs.iter().position(|q| {
                (q.queue_flags & VK_QUEUE_TRANSFER_BIT) != 0
                    && (q.queue_flags & VK_QUEUE_GRAPHICS_BIT) == 0
            })
        })
        .map(|idx| idx as u32);

    let qf_props: Vec<QueueFamilyProps> = qfs
        .iter()
        .enumerate()
        .map(|(idx, q)| QueueFamilyProps {
            index: idx as u32,
            queue_flags: q.queue_flags,
            queue_count: q.queue_count,
        })
        .collect();
    let async_compute_selection = select_async_compute_queue(&qf_props, graphics_queue_family);
    let async_compute_queue_family = (async_compute_selection.topology
        == AsyncComputeTopology::DedicatedFamily)
        .then_some(async_compute_selection.compute_family);

    let graphics_timestamp_valid_bits = qfs
        .get(graphics_queue_family as usize)
        .map_or(0, |q| q.timestamp_valid_bits);
    let compute_timestamp_valid_bits = qfs
        .get(async_compute_selection.compute_family as usize)
        .map_or(0, |q| q.timestamp_valid_bits);
    let transfer_timestamp_valid_bits = async_transfer_queue_family
        .and_then(|idx| qfs.get(idx as usize))
        .map_or(graphics_timestamp_valid_bits, |q| q.timestamp_valid_bits);

    let mut mem_props2: VkPhysicalDeviceMemoryProperties2 = unsafe { zeroed() };
    mem_props2.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    unsafe { (fns.get_physical_device_memory_properties2)(phys, &mut mem_props2) };

    let heap_count =
        (mem_props2.memory_properties.memory_heap_count as usize).min(VK_MAX_MEMORY_HEAPS);
    let mut device_local_heap_bytes = 0u64;
    for heap in &mem_props2.memory_properties.memory_heaps[..heap_count] {
        if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 {
            device_local_heap_bytes = device_local_heap_bytes.saturating_add(heap.size);
        }
    }

    // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceIDProperties.html
    // Invalid LUID and node mask fields are poison. Never use them as identifiers.
    let luid_valid = id_props.device_luid_valid == VK_TRUE;
    let (adapter_luid, device_node_mask) = if luid_valid {
        (id_props.device_luid, id_props.device_node_mask)
    } else {
        ([0; VK_LUID_SIZE], 0)
    };
    let info = VulkanAdapterInfo {
        index,
        device_name: cstr_from_fixed(&props2.properties.device_name),
        vendor_id: props2.properties.vendor_id,
        device_id: props2.properties.device_id,
        is_discrete: props2.properties.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
        api_version_major: major,
        api_version_minor: minor,
        api_version_patch: patch,
        driver_version: props2.properties.driver_version,
        adapter_luid,
        luid_valid,
        device_node_mask,
        is_hardware_gpu: matches!(
            props2.properties.device_type,
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU | VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
        ),
        graphics_queue_family,
        async_transfer_queue_family,
        async_compute_queue_family,
        async_compute_topology: async_compute_selection.topology,
        async_compute_selection,
        device_local_heap_bytes,
        max_image_dimension_2d: props2.properties.max_image_dimension_2d,
        max_compute_shared_memory_size: props2.properties.max_compute_shared_memory_size,
        max_compute_work_group_count: props2.properties.max_compute_work_group_count,
        max_compute_work_group_invocations: props2.properties.max_compute_work_group_invocations,
        max_compute_work_group_size: props2.properties.max_compute_work_group_size,
        min_uniform_buffer_offset_alignment: props2.properties.min_uniform_buffer_offset_alignment,
        min_storage_buffer_offset_alignment: props2.properties.min_storage_buffer_offset_alignment,
        min_texel_buffer_offset_alignment: props2.properties.min_texel_buffer_offset_alignment,
        timestamp_compute_and_graphics: props2.properties.timestamp_compute_and_graphics == VK_TRUE,
        timestamp_period_ns_bits: props2.properties.timestamp_period.to_bits(),
        pipeline_cache_uuid: props2.properties.pipeline_cache_uuid,
        graphics_timestamp_valid_bits,
        compute_timestamp_valid_bits,
        transfer_timestamp_valid_bits,
        ray_tracing_supported,
        ray_tracing_pipeline_trace_rays_indirect,
        rt_shader_group_handle_size: if ray_tracing_pipeline {
            rt_pipe_props.shader_group_handle_size
        } else {
            0
        },
        rt_shader_group_base_alignment: if ray_tracing_pipeline {
            rt_pipe_props.shader_group_base_alignment
        } else {
            0
        },
        rt_shader_group_handle_alignment: if ray_tracing_pipeline {
            rt_pipe_props.shader_group_handle_alignment
        } else {
            0
        },
        rt_max_ray_recursion_depth: if ray_tracing_pipeline {
            rt_pipe_props.max_ray_recursion_depth
        } else {
            0
        },
        vk_khr_swapchain,
        vk_ext_hdr_metadata,
        draw_indirect_count: vk12.draw_indirect_count == VK_TRUE,
        conditional_rendering,
        tessellation_shader,
        max_tessellation_patch_size,
        max_viewports,
        max_sampler_anisotropy_bits,
        max_sampler_lod_bias_bits,
        shader_float16: vk12.shader_float16 == VK_TRUE,
        shader_int16: feats2.features.features[41] == VK_TRUE,
        storage_buffer_16bit_access: vk11.storage_buffer_16bit_access == VK_TRUE,
        uniform_and_storage_buffer_16bit_access: vk11.uniform_and_storage_buffer_16bit_access
            == VK_TRUE,
        shader_subgroup_extended_types: vk12.shader_subgroup_extended_types == VK_TRUE,
        subgroup_supported_stages: sg_props.supported_stages,
        subgroup_supported_operations: sg_props.supported_operations,
        subgroup_quad_operations_in_all_stages: sg_props.quad_operations_in_all_stages == VK_TRUE,
        fragment_shading_rate_primitive,
        fragment_shading_rate_attachment,
        fragment_shading_rate_non_trivial_combiner_ops,
        fragment_shading_rate_additional_rates,
        fragment_shading_rate_max_size,
        fragment_shading_rate_attachment_texel_size_min,
        fragment_shading_rate_attachment_texel_size_max,
        fragment_shading_rate_attachment_texel_size_aspect_ratio,
        conservative_rasterization,
        conservative_raster_primitive_underestimation,
        conservative_raster_max_extra_overestimation_bits,
        depth_clamp,
        depth_clip_enable,
        shader_image_int64_atomics,
        sparse_image_int64_atomics,
        sparse_residency_image_3d,
        fill_mode_non_solid,
        sample_rate_shading,
        framebuffer_color_sample_counts: props2.properties.framebuffer_color_sample_counts,
        framebuffer_depth_sample_counts: props2.properties.framebuffer_depth_sample_counts,
        logic_op,
        shader_storage_image_multisample,
        fragment_shader_barycentric,
        shader_stencil_export,
        vertex_attribute_divisor_khr,
        vertex_attribute_divisor_ext,
        vertex_attribute_instance_rate_divisor,
        vertex_attribute_instance_rate_zero_divisor,
        supported_depth_resolve_modes: ds_resolve_props.supported_depth_resolve_modes,
        supported_stencil_resolve_modes: ds_resolve_props.supported_stencil_resolve_modes,
        depth_stencil_independent_resolve_none: ds_resolve_props.independent_resolve_none
            == VK_TRUE,
        depth_stencil_independent_resolve: ds_resolve_props.independent_resolve == VK_TRUE,
        custom_border_color,
        max_custom_border_color_samplers,
        compute_shader_derivatives_quads,
        compute_shader_derivatives_linear,
        mesh_and_task_shader_derivatives,
        capabilities: caps,
    };
    let dynamic_rendering = vk13.dynamic_rendering == VK_TRUE;
    let has_push_desc_ext = has_ext("VK_KHR_push_descriptor");
    Ok((info, dynamic_rendering, has_push_desc_ext))
}

/// Enumerates all Vulkan instance extensions advertised by the local ICD loader.
pub fn enumerate_vulkan_instance_extensions() -> Result<Vec<String>, AlError> {
    let loader = VulkanLoader::open()?;
    let enum_exts: FnEnumerateInstanceExtensionProperties =
        unsafe { loader.global_proc(b"vkEnumerateInstanceExtensionProperties\0") }?;
    let mut count = 0u32;
    let res = unsafe { enum_exts(ptr::null(), &mut count, ptr::null_mut()) };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan",
            format!("vkEnumerateInstanceExtensionProperties failed: {res}"),
        ));
    }
    let mut exts = vec![unsafe { zeroed::<VkExtensionProperties>() }; count as usize];
    if count > 0 {
        let res = unsafe { enum_exts(ptr::null(), &mut count, exts.as_mut_ptr()) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkEnumerateInstanceExtensionProperties failed: {res}"),
            ));
        }
    }
    Ok(exts[..count as usize]
        .iter()
        .map(|e| cstr_from_fixed(&e.extension_name))
        .collect())
}

/// Enumerates all Vulkan physical devices visible on the host.
pub fn enumerate_vulkan_adapters() -> Result<Vec<VulkanAdapterInfo>, AlError> {
    let (_loader, instance, fns, _api) = create_instance_and_fns()?;

    let result = (|| {
        let mut count = 0u32;
        let res =
            unsafe { (fns.enumerate_physical_devices)(instance, &mut count, ptr::null_mut()) };
        if res != VK_SUCCESS || count == 0 {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan",
                "no Vulkan physical devices found",
            ));
        }
        let mut phys_devs = vec![ptr::null_mut(); count as usize];
        let res = unsafe {
            (fns.enumerate_physical_devices)(instance, &mut count, phys_devs.as_mut_ptr())
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkEnumeratePhysicalDevices failed: {res}"),
            ));
        }

        let mut adapters = Vec::new();
        for (idx, &phys) in phys_devs[..count as usize].iter().enumerate() {
            if let Ok((info, _, _)) = inspect_physical_device(&fns, phys, idx) {
                adapters.push(info);
            }
        }
        if adapters.is_empty() {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan",
                "no usable Vulkan graphics adapter found",
            ));
        }
        Ok(adapters)
    })();

    unsafe { (fns.destroy_instance)(instance, ptr::null()) };
    result
}

impl DeviceFns {
    /// On failure releases both handles. Call only for a newly created device
    /// that is the instance's sole explicitly owned child, with default allocators.
    pub(crate) unsafe fn load(
        instance: VkInstance,
        fns: &InstanceFns,
        device: VkDevice,
    ) -> Result<Self, AlError> {
        // SAFETY: the caller owns both handles. No child survives a load error.
        unsafe { Self::load_device(fns, device) }.inspect_err(|_| unsafe {
            (fns.destroy_instance)(instance, ptr::null());
        })
    }

    /// The caller retains the instance for other physical devices.
    unsafe fn load_device(fns: &InstanceFns, device: VkDevice) -> Result<Self, AlError> {
        // SAFETY: dispatch lookup creates no resources. The fresh logical device
        // has no children and can be destroyed on failure.
        unsafe { Self::resolve(fns, device) }.inspect_err(|_| unsafe {
            (fns.destroy_device)(device, ptr::null());
        })
    }

    unsafe fn resolve(fns: &InstanceFns, device: VkDevice) -> Result<Self, AlError> {
        let gdpa = fns.get_device_proc_addr;
        Ok(Self {
            destroy_device: fns.destroy_device,
            get_device_queue: device_proc(gdpa, device, b"vkGetDeviceQueue\0")?,
            device_wait_idle: device_proc(gdpa, device, b"vkDeviceWaitIdle\0")?,
            create_semaphore: device_proc(gdpa, device, b"vkCreateSemaphore\0")?,
            destroy_semaphore: device_proc(gdpa, device, b"vkDestroySemaphore\0")?,
            signal_semaphore: device_proc(gdpa, device, b"vkSignalSemaphore\0")?,
            get_semaphore_counter_value: device_proc(
                gdpa,
                device,
                b"vkGetSemaphoreCounterValue\0",
            )?,
            wait_semaphores: device_proc(gdpa, device, b"vkWaitSemaphores\0")?,
            create_fence: device_proc(gdpa, device, b"vkCreateFence\0")?,
            destroy_fence: device_proc(gdpa, device, b"vkDestroyFence\0")?,
            wait_for_fences: device_proc(gdpa, device, b"vkWaitForFences\0")?,
            reset_fences: device_proc(gdpa, device, b"vkResetFences\0")?,
            create_command_pool: device_proc(gdpa, device, b"vkCreateCommandPool\0")?,
            destroy_command_pool: device_proc(gdpa, device, b"vkDestroyCommandPool\0")?,
            allocate_command_buffers: device_proc(gdpa, device, b"vkAllocateCommandBuffers\0")?,
            free_command_buffers: device_proc(gdpa, device, b"vkFreeCommandBuffers\0")?,
            reset_command_buffer: device_proc(gdpa, device, b"vkResetCommandBuffer\0")?,
            begin_command_buffer: device_proc(gdpa, device, b"vkBeginCommandBuffer\0")?,
            end_command_buffer: device_proc(gdpa, device, b"vkEndCommandBuffer\0")?,
            queue_submit: device_proc(gdpa, device, b"vkQueueSubmit\0")?,
            queue_wait_idle: device_proc(gdpa, device, b"vkQueueWaitIdle\0")?,
            create_buffer: device_proc(gdpa, device, b"vkCreateBuffer\0")?,
            destroy_buffer: device_proc(gdpa, device, b"vkDestroyBuffer\0")?,
            get_buffer_memory_requirements: device_proc(
                gdpa,
                device,
                b"vkGetBufferMemoryRequirements\0",
            )?,
            bind_buffer_memory: device_proc(gdpa, device, b"vkBindBufferMemory\0")?,
            create_image: device_proc(gdpa, device, b"vkCreateImage\0")?,
            destroy_image: device_proc(gdpa, device, b"vkDestroyImage\0")?,
            get_image_memory_requirements: device_proc(
                gdpa,
                device,
                b"vkGetImageMemoryRequirements\0",
            )?,
            bind_image_memory: device_proc(gdpa, device, b"vkBindImageMemory\0")?,
            create_image_view: device_proc(gdpa, device, b"vkCreateImageView\0")?,
            destroy_image_view: device_proc(gdpa, device, b"vkDestroyImageView\0")?,
            allocate_memory: device_proc(gdpa, device, b"vkAllocateMemory\0")?,
            free_memory: device_proc(gdpa, device, b"vkFreeMemory\0")?,
            map_memory: device_proc(gdpa, device, b"vkMapMemory\0")?,
            unmap_memory: device_proc(gdpa, device, b"vkUnmapMemory\0")?,
            cmd_pipeline_barrier: device_proc(gdpa, device, b"vkCmdPipelineBarrier\0")?,
            cmd_pipeline_barrier2: device_proc(gdpa, device, b"vkCmdPipelineBarrier2\0")
                .or_else(|_| device_proc(gdpa, device, b"vkCmdPipelineBarrier2KHR\0"))
                .ok(),
            cmd_clear_color_image: device_proc(gdpa, device, b"vkCmdClearColorImage\0")?,
            cmd_copy_buffer: device_proc(gdpa, device, b"vkCmdCopyBuffer\0")?,
            cmd_copy_buffer_to_image: device_proc(gdpa, device, b"vkCmdCopyBufferToImage\0")?,
            cmd_copy_image_to_buffer: device_proc(gdpa, device, b"vkCmdCopyImageToBuffer\0")?,
            create_shader_module: device_proc(gdpa, device, b"vkCreateShaderModule\0")?,
            destroy_shader_module: device_proc(gdpa, device, b"vkDestroyShaderModule\0")?,
            create_pipeline_layout: device_proc(gdpa, device, b"vkCreatePipelineLayout\0")?,
            destroy_pipeline_layout: device_proc(gdpa, device, b"vkDestroyPipelineLayout\0")?,
            create_graphics_pipelines: device_proc(gdpa, device, b"vkCreateGraphicsPipelines\0")?,
            destroy_pipeline: device_proc(gdpa, device, b"vkDestroyPipeline\0")?,
            cmd_begin_rendering: device_proc(gdpa, device, b"vkCmdBeginRendering\0")?,
            cmd_end_rendering: device_proc(gdpa, device, b"vkCmdEndRendering\0")?,
            cmd_bind_pipeline: device_proc(gdpa, device, b"vkCmdBindPipeline\0")?,
            cmd_set_viewport: device_proc(gdpa, device, b"vkCmdSetViewport\0")?,
            cmd_set_scissor: device_proc(gdpa, device, b"vkCmdSetScissor\0")?,
            cmd_bind_vertex_buffers: device_proc(gdpa, device, b"vkCmdBindVertexBuffers\0")?,
            cmd_bind_index_buffer: device_proc(gdpa, device, b"vkCmdBindIndexBuffer\0")?,
            cmd_draw: device_proc(gdpa, device, b"vkCmdDraw\0")?,
            cmd_draw_indexed: device_proc(gdpa, device, b"vkCmdDrawIndexed\0")?,
            cmd_push_constants: device_proc(gdpa, device, b"vkCmdPushConstants\0")?,
            cmd_execute_commands: device_proc(gdpa, device, b"vkCmdExecuteCommands\0")?,
        })
    }
}

/// Live Vulkan 1.3/1.4 hardware device implementing `GraphicsDevice` and real GPU oracle draws.
pub struct VulkanDevice {
    instance: VkInstance,
    physical_device: VkPhysicalDevice,
    device: VkDevice,
    graphics_queue: VkQueue,
    async_transfer_queue: VkQueue,
    async_compute_queue: VkQueue,
    command_pool: VkCommandPool,
    compute_command_pool: VkCommandPool,
    adapter_info: VulkanAdapterInfo,
    caps: RhiCapabilities,
    dynamic_rendering_enabled: bool,
    independent_blend_enabled: bool,
    texture_compression_bc_enabled: bool,
    geometry_shader_enabled: bool,
    dual_src_blend_enabled: bool,
    multi_viewport_enabled: bool,
    shader_output_viewport_index_enabled: bool,
    shader_output_layer_enabled: bool,
    multiview_enabled: bool,
    multiview_geometry_shader_enabled: bool,
    multiview_tessellation_shader_enabled: bool,
    multiview_mesh_shader_enabled: bool,
    sampler_anisotropy_enabled: bool,
    depth_clamp_enabled: bool,
    depth_clip_enable_enabled: bool,
    fill_mode_non_solid_enabled: bool,
    sample_rate_shading_enabled: bool,
    logic_op_enabled: bool,
    shader_storage_image_multisample_enabled: bool,
    shader_clip_distance_enabled: bool,
    shader_cull_distance_enabled: bool,
    fragment_shader_barycentric_enabled: bool,
    shader_stencil_export_enabled: bool,
    vertex_attribute_divisor_enabled: bool,
    vertex_attribute_zero_divisor_enabled: bool,
    shader_draw_parameters_enabled: bool,
    depth_bias_clamp_enabled: bool,
    wide_lines_enabled: bool,
    shader_float16_enabled: bool,
    shader_float64_enabled: bool,
    shader_int16_enabled: bool,
    shader_int64_enabled: bool,
    shader_buffer_int64_atomics_enabled: bool,
    shader_shared_int64_atomics_enabled: bool,
    shader_image_int64_atomics_enabled: bool,
    sparse_image_int64_atomics_enabled: bool,
    sparse_residency_image_3d_enabled: bool,
    shader_resource_residency_enabled: bool,
    shader_resource_min_lod_enabled: bool,
    shader_demote_to_helper_invocation_enabled: bool,
    storage_buffer_16bit_access_enabled: bool,
    uniform_and_storage_buffer_16bit_access_enabled: bool,
    shader_subgroup_extended_types_enabled: bool,
    occlusion_query_precise_enabled: bool,
    pipeline_statistics_query_enabled: bool,
    uniform_buffer_update_after_bind_enabled: bool,
    storage_buffer_update_after_bind_enabled: bool,
    storage_image_update_after_bind_enabled: bool,
    uniform_texel_buffer_update_after_bind_enabled: bool,
    storage_texel_buffer_update_after_bind_enabled: bool,
    memory_priority_enabled: bool,
    compute_shader_derivatives_quads_enabled: bool,
    compute_shader_derivatives_linear_enabled: bool,
    enabled_instance_extensions: Vec<String>,
    swapchain_extension_enabled: bool,
    queues: BTreeMap<u64, CommandQueueDesc>,
    next_queue_id: u64,
    fences: BTreeMap<u64, VkSemaphore>,
    next_fence_id: u64,
    instance_fns: InstanceFns,
    device_fns: DeviceFns,
    pending_draw: Option<OracleDraw>,
    // Keep loader last so Drop destroys VkDevice & VkInstance before unloading the DLL/SO.
    _loader: VulkanLoader,
}

#[derive(Clone, Copy)]
enum AdapterTarget {
    Best,
    Luid([u8; 8]),
    M2,
}

#[derive(Clone, Copy)]
struct AdapterFeatures {
    hardware: bool,
    baseline: bool,
    dynamic_rendering: bool,
    memory_budget: bool,
    discrete: bool,
    api_version_minor: u16,
    local_bytes: u64,
}

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_EXT_memory_budget.html
fn initialize_adapter<T>(
    target: AdapterTarget,
    adapters: impl Iterator<Item = AdapterFeatures>,
    mut initialize: impl FnMut(usize) -> Result<T, AlError>,
) -> Result<T, AlError> {
    let mut ranked: Vec<_> = adapters
        .enumerate()
        .filter(|(_, a)| {
            !matches!(target, AdapterTarget::M2)
                || (a.hardware && a.baseline && a.dynamic_rendering && a.memory_budget)
        })
        .collect();
    if ranked.is_empty() {
        let reason = match target {
            AdapterTarget::M2 => {
                "M2 requires a physical Vulkan GPU with baseline capabilities, dynamic rendering and VK_EXT_memory_budget"
            }
            _ => "no compatible Vulkan graphics device found",
        };
        return Err(AlError::new(ErrorKind::Unsupported, "rhi::vulkan", reason));
    }
    // A stable sort followed by reverse iteration preserves max_by_key's last tie.
    ranked.sort_by_key(|(_, a)| {
        (
            a.baseline && a.dynamic_rendering,
            a.discrete,
            a.api_version_minor >= 3,
            a.local_bytes,
        )
    });
    let mut errors = Vec::new();
    for (index, _) in ranked.into_iter().rev() {
        match initialize(index) {
            Err(err) if matches!(target, AdapterTarget::M2) => {
                errors.push(err.message().to_owned());
            }
            result => return result,
        }
    }
    Err(AlError::new(
        ErrorKind::BackendFailure,
        "rhi::vulkan",
        errors.join("\n"),
    ))
}

struct InitializedDevice {
    device: VkDevice,
    device_fns: DeviceFns,
    graphics_queue: VkQueue,
    async_transfer_queue: VkQueue,
    async_compute_queue: VkQueue,
    command_pool: VkCommandPool,
    compute_command_pool: VkCommandPool,
    swapchain_extension_enabled: bool,
    independent_blend_enabled: bool,
    texture_compression_bc_enabled: bool,
    geometry_shader_enabled: bool,
    dual_src_blend_enabled: bool,
    multi_viewport_enabled: bool,
    shader_output_viewport_index_enabled: bool,
    shader_output_layer_enabled: bool,
    multiview_enabled: bool,
    multiview_geometry_shader_enabled: bool,
    multiview_tessellation_shader_enabled: bool,
    multiview_mesh_shader_enabled: bool,
    sampler_anisotropy_enabled: bool,
    depth_clamp_enabled: bool,
    depth_clip_enable_enabled: bool,
    fill_mode_non_solid_enabled: bool,
    sample_rate_shading_enabled: bool,
    logic_op_enabled: bool,
    shader_storage_image_multisample_enabled: bool,
    shader_clip_distance_enabled: bool,
    shader_cull_distance_enabled: bool,
    fragment_shader_barycentric_enabled: bool,
    shader_stencil_export_enabled: bool,
    vertex_attribute_divisor_enabled: bool,
    vertex_attribute_zero_divisor_enabled: bool,
    shader_draw_parameters_enabled: bool,
    depth_bias_clamp_enabled: bool,
    wide_lines_enabled: bool,
    shader_float16_enabled: bool,
    shader_float64_enabled: bool,
    shader_int16_enabled: bool,
    shader_int64_enabled: bool,
    shader_buffer_int64_atomics_enabled: bool,
    shader_shared_int64_atomics_enabled: bool,
    shader_image_int64_atomics_enabled: bool,
    sparse_image_int64_atomics_enabled: bool,
    sparse_residency_image_3d_enabled: bool,
    shader_resource_residency_enabled: bool,
    shader_resource_min_lod_enabled: bool,
    shader_demote_to_helper_invocation_enabled: bool,
    storage_buffer_16bit_access_enabled: bool,
    uniform_and_storage_buffer_16bit_access_enabled: bool,
    shader_subgroup_extended_types_enabled: bool,
    occlusion_query_precise_enabled: bool,
    pipeline_statistics_query_enabled: bool,
    uniform_buffer_update_after_bind_enabled: bool,
    storage_buffer_update_after_bind_enabled: bool,
    storage_image_update_after_bind_enabled: bool,
    uniform_texel_buffer_update_after_bind_enabled: bool,
    storage_texel_buffer_update_after_bind_enabled: bool,
    memory_priority_enabled: bool,
    compute_shader_derivatives_quads_enabled: bool,
    compute_shader_derivatives_linear_enabled: bool,
}

impl VulkanDevice {
    /// Opens the best available Vulkan 1.3/1.4 hardware adapter (preferring discrete GPU
    /// meeting `VulkanCapabilities::meets_baseline()`).
    pub fn new_best_hardware(recorder: Option<&FlightRecorder>) -> Result<Self, AlError> {
        Self::open(AdapterTarget::Best, false, recorder)
    }

    /// Require all Vulkan-only M2 capabilities before preferring discrete hardware.
    pub fn new_for_m2(recorder: Option<&FlightRecorder>) -> Result<Self, AlError> {
        Self::open(AdapterTarget::M2, false, recorder)
    }

    /// Require a physical, dynamically renderable GPU on the first node of this adapter.
    pub fn new_for_luid(luid: [u8; 8], recorder: Option<&FlightRecorder>) -> Result<Self, AlError> {
        Self::open(AdapterTarget::Luid(luid), false, recorder)
    }

    /// Opens the best available Vulkan 1.3/1.4 hardware adapter with WSI surface and
    /// `VK_KHR_swapchain` extensions enabled whenever supported by the host ICD/driver.
    pub fn new_best_hardware_wsi(recorder: Option<&FlightRecorder>) -> Result<Self, AlError> {
        Self::open(AdapterTarget::Best, true, recorder)
    }

    fn open(
        target: AdapterTarget,
        enable_wsi: bool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Self, AlError> {
        let requested_inst_exts: &[&str] = if enable_wsi {
            &[
                "VK_KHR_surface",
                "VK_KHR_win32_surface",
                "VK_KHR_xcb_surface",
                "VK_KHR_wayland_surface",
                "VK_EXT_swapchain_colorspace",
            ]
        } else {
            &[]
        };
        let (loader, instance, instance_fns, instance_api, enabled_instance_extensions) =
            create_instance_and_fns_with_extensions(requested_inst_exts)?;

        let mut count = 0u32;
        let res = unsafe {
            (instance_fns.enumerate_physical_devices)(instance, &mut count, ptr::null_mut())
        };
        if res != VK_SUCCESS || count == 0 {
            unsafe { (instance_fns.destroy_instance)(instance, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan",
                "no Vulkan physical devices available",
            ));
        }

        let mut phys_devs = vec![ptr::null_mut(); count as usize];
        let res = unsafe {
            (instance_fns.enumerate_physical_devices)(instance, &mut count, phys_devs.as_mut_ptr())
        };
        if res != VK_SUCCESS {
            unsafe { (instance_fns.destroy_instance)(instance, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkEnumeratePhysicalDevices failed: {res}"),
            ));
        }

        let mut candidates = Vec::new();
        for (idx, &phys) in phys_devs[..count as usize].iter().enumerate() {
            if let Ok((info, dyn_ren, has_push_desc_ext)) =
                inspect_physical_device(&instance_fns, phys, idx)
            {
                // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceIDProperties.html
                // Recheck identity on the new instance, independent of enumeration order.
                if let AdapterTarget::Luid(id) = target {
                    if id == [0; 8]
                        || !info.is_hardware_gpu
                        || !info.luid_valid
                        || info.adapter_luid != id
                        || info.device_node_mask != 1
                        || !dyn_ren
                        || !info.capabilities.meets_baseline()
                    {
                        continue;
                    }
                }
                candidates.push((phys, info, dyn_ren, has_push_desc_ext));
            }
        }
        let features = candidates
            .iter()
            .map(|(_, info, dyn_ren, _)| AdapterFeatures {
                hardware: info.is_hardware_gpu,
                baseline: info.capabilities.meets_baseline(),
                dynamic_rendering: *dyn_ren,
                memory_budget: info.capabilities.memory_budget,
                discrete: info.is_discrete,
                api_version_minor: info.capabilities.api_version_minor,
                local_bytes: info.device_local_heap_bytes,
            });
        let surface_enabled = enable_wsi
            && enabled_instance_extensions
                .iter()
                .any(|e| e == "VK_KHR_surface");
        let (best_idx, initialized) = initialize_adapter(target, features, |index| {
            let (phys, info, dynamic, push_desc) = &candidates[index];
            let device = Self::create_logical_device(
                &instance_fns,
                *phys,
                info,
                *dynamic,
                *push_desc,
                surface_enabled,
            )
            .map_err(|err| {
                if matches!(target, AdapterTarget::M2) {
                    AlError::new(
                        err.kind(),
                        "rhi::vulkan",
                        format!(
                            "adapter #{} `{}`: {}",
                            info.index,
                            info.device_name,
                            err.message()
                        ),
                    )
                } else {
                    err
                }
            })?;
            Ok((index, device))
        })
        .inspect_err(|_| {
            // SAFETY: failed attempts release all child objects. The instance is
            // shared by candidates and belongs to the first successful device.
            unsafe { (instance_fns.destroy_instance)(instance, ptr::null()) };
        })?;
        let (physical_device, adapter_info, dynamic_rendering, _) =
            candidates.swap_remove(best_idx);
        let InitializedDevice {
            device,
            device_fns,
            graphics_queue,
            async_transfer_queue,
            async_compute_queue,
            command_pool,
            compute_command_pool,
            swapchain_extension_enabled,
            independent_blend_enabled,
            texture_compression_bc_enabled,
            geometry_shader_enabled,
            dual_src_blend_enabled,
            multi_viewport_enabled,
            shader_output_viewport_index_enabled,
            shader_output_layer_enabled,
            multiview_enabled,
            multiview_geometry_shader_enabled,
            multiview_tessellation_shader_enabled,
            multiview_mesh_shader_enabled,
            sampler_anisotropy_enabled,
            depth_clamp_enabled,
            depth_clip_enable_enabled,
            fill_mode_non_solid_enabled,
            sample_rate_shading_enabled,
            logic_op_enabled,
            shader_storage_image_multisample_enabled,
            shader_clip_distance_enabled,
            shader_cull_distance_enabled,
            fragment_shader_barycentric_enabled,
            shader_stencil_export_enabled,
            vertex_attribute_divisor_enabled,
            vertex_attribute_zero_divisor_enabled,
            shader_draw_parameters_enabled,
            depth_bias_clamp_enabled,
            wide_lines_enabled,
            shader_float16_enabled,
            shader_float64_enabled,
            shader_int16_enabled,
            shader_int64_enabled,
            shader_buffer_int64_atomics_enabled,
            shader_shared_int64_atomics_enabled,
            shader_image_int64_atomics_enabled,
            sparse_image_int64_atomics_enabled,
            sparse_residency_image_3d_enabled,
            shader_resource_residency_enabled,
            shader_resource_min_lod_enabled,
            shader_demote_to_helper_invocation_enabled,
            storage_buffer_16bit_access_enabled,
            uniform_and_storage_buffer_16bit_access_enabled,
            shader_subgroup_extended_types_enabled,
            occlusion_query_precise_enabled,
            pipeline_statistics_query_enabled,
            uniform_buffer_update_after_bind_enabled,
            storage_buffer_update_after_bind_enabled,
            storage_image_update_after_bind_enabled,
            uniform_texel_buffer_update_after_bind_enabled,
            storage_texel_buffer_update_after_bind_enabled,
            memory_priority_enabled,
            compute_shader_derivatives_quads_enabled,
            compute_shader_derivatives_linear_enabled,
        } = initialized;

        let caps = RhiCapabilities {
            backend: BackendKind::Vulkan,
            device_name: adapter_info.device_name.clone(),
            adapter_luid: adapter_info.adapter_luid,
            vulkan: Some(adapter_info.capabilities),
            d3d12: None,
        };

        if let Some(rec) = recorder {
            let mut fields = BTreeMap::new();
            fields.insert(
                "device_name".to_owned(),
                TelemetryValue::Str(adapter_info.device_name.clone()),
            );
            fields.insert(
                "api_version".to_owned(),
                TelemetryValue::Str(adapter_info.api_version_string()),
            );
            fields.insert(
                "instance_api".to_owned(),
                TelemetryValue::Str(format!(
                    "{}.{}.{}",
                    vk_version_major(instance_api),
                    vk_version_minor(instance_api),
                    vk_version_patch(instance_api)
                )),
            );
            fields.insert(
                "vendor_id".to_owned(),
                TelemetryValue::U64(u64::from(adapter_info.vendor_id)),
            );
            fields.insert(
                "device_id".to_owned(),
                TelemetryValue::U64(u64::from(adapter_info.device_id)),
            );
            fields.insert(
                "baseline_bindless".to_owned(),
                TelemetryValue::Bool(caps.supports_baseline_bindless()),
            );
            fields.insert(
                "async_transfer_queue".to_owned(),
                TelemetryValue::Bool(adapter_info.async_transfer_queue_family.is_some()),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "vulkan.device_init",
                None,
                format!(
                    "Vulkan {} initialized on `{}` (baseline={}, memory_budget={})",
                    adapter_info.api_version_string(),
                    adapter_info.device_name,
                    caps.supports_baseline_bindless(),
                    adapter_info.capabilities.memory_budget
                ),
                fields,
            );
        }

        Ok(Self {
            instance,
            physical_device,
            device,
            graphics_queue,
            async_transfer_queue,
            async_compute_queue,
            command_pool,
            compute_command_pool,
            adapter_info,
            caps,
            dynamic_rendering_enabled: dynamic_rendering,
            independent_blend_enabled,
            texture_compression_bc_enabled,
            geometry_shader_enabled,
            dual_src_blend_enabled,
            multi_viewport_enabled,
            shader_output_viewport_index_enabled,
            shader_output_layer_enabled,
            multiview_enabled,
            multiview_geometry_shader_enabled,
            multiview_tessellation_shader_enabled,
            multiview_mesh_shader_enabled,
            sampler_anisotropy_enabled,
            depth_clamp_enabled,
            depth_clip_enable_enabled,
            fill_mode_non_solid_enabled,
            sample_rate_shading_enabled,
            logic_op_enabled,
            shader_storage_image_multisample_enabled,
            shader_clip_distance_enabled,
            shader_cull_distance_enabled,
            fragment_shader_barycentric_enabled,
            shader_stencil_export_enabled,
            vertex_attribute_divisor_enabled,
            vertex_attribute_zero_divisor_enabled,
            shader_draw_parameters_enabled,
            depth_bias_clamp_enabled,
            wide_lines_enabled,
            shader_float16_enabled,
            shader_float64_enabled,
            shader_int16_enabled,
            shader_int64_enabled,
            shader_buffer_int64_atomics_enabled,
            shader_shared_int64_atomics_enabled,
            shader_image_int64_atomics_enabled,
            sparse_image_int64_atomics_enabled,
            sparse_residency_image_3d_enabled,
            shader_resource_residency_enabled,
            shader_resource_min_lod_enabled,
            shader_demote_to_helper_invocation_enabled,
            storage_buffer_16bit_access_enabled,
            uniform_and_storage_buffer_16bit_access_enabled,
            shader_subgroup_extended_types_enabled,
            occlusion_query_precise_enabled,
            pipeline_statistics_query_enabled,
            uniform_buffer_update_after_bind_enabled,
            storage_buffer_update_after_bind_enabled,
            storage_image_update_after_bind_enabled,
            uniform_texel_buffer_update_after_bind_enabled,
            storage_texel_buffer_update_after_bind_enabled,
            memory_priority_enabled,
            compute_shader_derivatives_quads_enabled,
            compute_shader_derivatives_linear_enabled,
            enabled_instance_extensions,
            swapchain_extension_enabled,
            queues: BTreeMap::new(),
            next_queue_id: 1,
            fences: BTreeMap::new(),
            next_fence_id: 1,
            instance_fns,
            device_fns,
            pending_draw: None,
            _loader: loader,
        })
    }

    fn create_logical_device(
        instance_fns: &InstanceFns,
        physical_device: VkPhysicalDevice,
        adapter_info: &VulkanAdapterInfo,
        dynamic_rendering: bool,
        has_push_desc_ext: bool,
        surface_enabled: bool,
    ) -> Result<InitializedDevice, AlError> {
        let priorities_two = [1.0f32, 1.0f32];
        let gfx_queue_count = if adapter_info.async_compute_topology
            == AsyncComputeTopology::SecondaryInGraphicsFamily
        {
            2
        } else {
            1
        };
        let mut queue_infos = vec![VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: adapter_info.graphics_queue_family,
            queue_count: gfx_queue_count,
            p_queue_priorities: priorities_two.as_ptr(),
        }];
        if let Some(xfer_qf) = adapter_info.async_transfer_queue_family {
            if xfer_qf != adapter_info.graphics_queue_family {
                queue_infos.push(VkDeviceQueueCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    queue_family_index: xfer_qf,
                    queue_count: 1,
                    p_queue_priorities: priorities_two.as_ptr(),
                });
            }
        }
        if let Some(cmp_qf) = adapter_info.async_compute_queue_family {
            if queue_infos.iter().all(|q| q.queue_family_index != cmp_qf) {
                queue_infos.push(VkDeviceQueueCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    queue_family_index: cmp_qf,
                    queue_count: 1,
                    p_queue_priorities: priorities_two.as_ptr(),
                });
            }
        }

        let mut ext_names: Vec<*const u8> = Vec::new();
        // Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_EXT_memory_budget.html
        if adapter_info.capabilities.memory_budget {
            ext_names.push(c"VK_EXT_memory_budget".as_ptr().cast());
        }
        if has_push_desc_ext {
            ext_names.push(c"VK_KHR_push_descriptor".as_ptr().cast());
        }
        if adapter_info.capabilities.memory_priority {
            ext_names.push(c"VK_EXT_memory_priority".as_ptr().cast());
        }
        if adapter_info.capabilities.pageable_device_local_memory {
            ext_names.push(c"VK_EXT_pageable_device_local_memory".as_ptr().cast());
        }
        let swapchain_extension_enabled = surface_enabled && adapter_info.vk_khr_swapchain;
        if swapchain_extension_enabled {
            ext_names.push(c"VK_KHR_swapchain".as_ptr().cast());
        }

        let mut mesh_enable: VkPhysicalDeviceMeshShaderFeaturesEXT = unsafe { zeroed() };
        mesh_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
        let mesh_shader_enabled = adapter_info.capabilities.mesh_shader;
        if mesh_shader_enabled {
            mesh_enable.mesh_shader = VK_TRUE;
            mesh_enable.task_shader = VkBool32::from(adapter_info.capabilities.task_shader);
            ext_names.push(c"VK_EXT_mesh_shader".as_ptr().cast());
        }

        let mut fsr_enable: VkPhysicalDeviceFragmentShadingRateFeaturesKHR = unsafe { zeroed() };
        fsr_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR;
        let fsr_enabled = adapter_info.capabilities.fragment_shading_rate;
        if fsr_enabled {
            fsr_enable.pipeline_fragment_shading_rate = VK_TRUE;
            fsr_enable.primitive_fragment_shading_rate =
                VkBool32::from(adapter_info.fragment_shading_rate_primitive);
            fsr_enable.attachment_fragment_shading_rate =
                VkBool32::from(adapter_info.fragment_shading_rate_attachment);
            ext_names.push(c"VK_KHR_fragment_shading_rate".as_ptr().cast());
        }

        let mut border_enable: VkPhysicalDeviceCustomBorderColorFeaturesEXT = unsafe { zeroed() };
        border_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT;
        if adapter_info.custom_border_color {
            border_enable.custom_border_colors = VK_TRUE;
            border_enable.custom_border_color_without_format = VK_TRUE;
            ext_names.push(c"VK_EXT_custom_border_color".as_ptr().cast());
        }
        let mut deriv_enable: VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR =
            unsafe { zeroed() };
        deriv_enable.s_type =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
        let compute_shader_derivatives_quads_enabled =
            adapter_info.compute_shader_derivatives_quads;
        let compute_shader_derivatives_linear_enabled =
            adapter_info.compute_shader_derivatives_linear;
        let compute_deriv_enabled =
            compute_shader_derivatives_quads_enabled || compute_shader_derivatives_linear_enabled;
        if compute_deriv_enabled {
            deriv_enable.compute_derivative_group_quads =
                VkBool32::from(compute_shader_derivatives_quads_enabled);
            deriv_enable.compute_derivative_group_linear =
                VkBool32::from(compute_shader_derivatives_linear_enabled);
            ext_names.push(c"VK_KHR_compute_shader_derivatives".as_ptr().cast());
        }
        if adapter_info.conservative_rasterization {
            ext_names.push(c"VK_EXT_conservative_rasterization".as_ptr().cast());
        }
        let mut img_atomic_i64_enable: VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT =
            unsafe { zeroed() };
        img_atomic_i64_enable.s_type =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT;
        let shader_image_int64_atomics_enabled = adapter_info.shader_image_int64_atomics;
        let sparse_image_int64_atomics_enabled = adapter_info.sparse_image_int64_atomics;
        let img_atomic_i64_ext_needed =
            shader_image_int64_atomics_enabled || sparse_image_int64_atomics_enabled;
        if img_atomic_i64_ext_needed {
            img_atomic_i64_enable.shader_image_int64_atomics =
                VkBool32::from(shader_image_int64_atomics_enabled);
            img_atomic_i64_enable.sparse_image_int64_atomics =
                VkBool32::from(sparse_image_int64_atomics_enabled);
            ext_names.push(c"VK_EXT_shader_image_atomic_int64".as_ptr().cast());
        }
        let mut depth_clip_enable_chain: VkPhysicalDeviceDepthClipEnableFeaturesEXT =
            unsafe { zeroed() };
        depth_clip_enable_chain.s_type =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT;
        let depth_clip_enable_enabled = adapter_info.depth_clip_enable;
        if depth_clip_enable_enabled {
            depth_clip_enable_chain.depth_clip_enable = VK_TRUE;
            ext_names.push(c"VK_EXT_depth_clip_enable".as_ptr().cast());
        }
        let mut bary_enable: VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR =
            unsafe { zeroed() };
        bary_enable.s_type =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR;
        let fragment_shader_barycentric_enabled = adapter_info.fragment_shader_barycentric;
        if fragment_shader_barycentric_enabled {
            bary_enable.fragment_shader_barycentric = VK_TRUE;
            ext_names.push(c"VK_KHR_fragment_shader_barycentric".as_ptr().cast());
        }
        let shader_stencil_export_enabled = adapter_info.shader_stencil_export;
        if shader_stencil_export_enabled {
            ext_names.push(c"VK_EXT_shader_stencil_export".as_ptr().cast());
        }
        let mut div_enable: VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT = unsafe { zeroed() };
        div_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT;
        let vertex_attribute_divisor_enabled = adapter_info.vertex_attribute_instance_rate_divisor;
        let vertex_attribute_zero_divisor_enabled =
            adapter_info.vertex_attribute_instance_rate_zero_divisor;
        if vertex_attribute_divisor_enabled {
            div_enable.vertex_attribute_instance_rate_divisor = VK_TRUE;
            div_enable.vertex_attribute_instance_rate_zero_divisor =
                VkBool32::from(vertex_attribute_zero_divisor_enabled);
            if adapter_info.vertex_attribute_divisor_khr {
                ext_names.push(c"VK_KHR_vertex_attribute_divisor".as_ptr().cast());
            } else if adapter_info.vertex_attribute_divisor_ext {
                ext_names.push(c"VK_EXT_vertex_attribute_divisor".as_ptr().cast());
            }
        }

        let mut cond_enable: VkPhysicalDeviceConditionalRenderingFeaturesEXT = unsafe { zeroed() };
        cond_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT;
        cond_enable.conditional_rendering = VkBool32::from(adapter_info.conditional_rendering);
        if adapter_info.conditional_rendering {
            ext_names.push(c"VK_EXT_conditional_rendering".as_ptr().cast());
        }

        let ray_tracing_enabled = adapter_info.ray_tracing_supported;
        let rt_pipeline_enabled = adapter_info.capabilities.ray_tracing_pipeline;
        if ray_tracing_enabled {
            ext_names.push(c"VK_KHR_acceleration_structure".as_ptr().cast());
            ext_names.push(c"VK_KHR_ray_query".as_ptr().cast());
            ext_names.push(c"VK_KHR_deferred_host_operations".as_ptr().cast());
            if rt_pipeline_enabled {
                ext_names.push(c"VK_KHR_ray_tracing_pipeline".as_ptr().cast());
                ext_names.push(c"VK_KHR_pipeline_library".as_ptr().cast());
            }
            let mut ext_count = 0u32;
            let _ = unsafe {
                (instance_fns.enumerate_device_extension_properties)(
                    physical_device,
                    ptr::null(),
                    &mut ext_count,
                    ptr::null_mut(),
                )
            };
            let mut exts = vec![unsafe { zeroed::<VkExtensionProperties>() }; ext_count as usize];
            if ext_count > 0 {
                let _ = unsafe {
                    (instance_fns.enumerate_device_extension_properties)(
                        physical_device,
                        ptr::null(),
                        &mut ext_count,
                        exts.as_mut_ptr(),
                    )
                };
            }
            if exts
                .iter()
                .any(|e| cstr_from_fixed(&e.extension_name) == "VK_KHR_spirv_1_4")
            {
                ext_names.push(c"VK_KHR_spirv_1_4".as_ptr().cast());
            }
            if exts
                .iter()
                .any(|e| cstr_from_fixed(&e.extension_name) == "VK_KHR_buffer_device_address")
            {
                ext_names.push(c"VK_KHR_buffer_device_address".as_ptr().cast());
            }
        }

        let mut rt_pipe_enable: VkPhysicalDeviceRayTracingPipelineFeaturesKHR = unsafe { zeroed() };
        rt_pipe_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
        rt_pipe_enable.ray_tracing_pipeline = VkBool32::from(rt_pipeline_enabled);
        rt_pipe_enable.ray_tracing_pipeline_trace_rays_indirect =
            VkBool32::from(adapter_info.ray_tracing_pipeline_trace_rays_indirect);

        let mut rq_enable: VkPhysicalDeviceRayQueryFeaturesKHR = unsafe { zeroed() };
        rq_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        rq_enable.ray_query = VkBool32::from(ray_tracing_enabled);

        let mut accel_enable: VkPhysicalDeviceAccelerationStructureFeaturesKHR =
            unsafe { zeroed() };
        accel_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        accel_enable.p_next = (&raw mut rq_enable).cast();
        accel_enable.acceleration_structure = VkBool32::from(ray_tracing_enabled);

        let mut vk13_enable: VkPhysicalDeviceVulkan13Features = unsafe { zeroed() };
        vk13_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        let mut vk13_next: *mut c_void = ptr::null_mut();
        if img_atomic_i64_ext_needed {
            img_atomic_i64_enable.p_next = vk13_next;
            vk13_next = (&raw mut img_atomic_i64_enable).cast();
        }
        if depth_clip_enable_enabled {
            depth_clip_enable_chain.p_next = vk13_next;
            vk13_next = (&raw mut depth_clip_enable_chain).cast();
        }
        if vertex_attribute_divisor_enabled {
            div_enable.p_next = vk13_next;
            vk13_next = (&raw mut div_enable).cast();
        }
        if fragment_shader_barycentric_enabled {
            bary_enable.p_next = vk13_next;
            vk13_next = (&raw mut bary_enable).cast();
        }
        if compute_deriv_enabled {
            deriv_enable.p_next = vk13_next;
            vk13_next = (&raw mut deriv_enable).cast();
        }
        if adapter_info.custom_border_color {
            border_enable.p_next = vk13_next;
            vk13_next = (&raw mut border_enable).cast();
        }
        if fsr_enabled {
            fsr_enable.p_next = vk13_next;
            vk13_next = (&raw mut fsr_enable).cast();
        }
        if mesh_shader_enabled {
            mesh_enable.p_next = vk13_next;
            vk13_next = (&raw mut mesh_enable).cast();
        }
        if adapter_info.conditional_rendering {
            cond_enable.p_next = vk13_next;
            vk13_next = (&raw mut cond_enable).cast();
        }
        if rt_pipeline_enabled {
            rt_pipe_enable.p_next = vk13_next;
            vk13_next = (&raw mut rt_pipe_enable).cast();
        }
        if ray_tracing_enabled {
            rq_enable.p_next = vk13_next;
            accel_enable.p_next = (&raw mut rq_enable).cast();
            vk13_next = (&raw mut accel_enable).cast();
        }
        vk13_enable.p_next = vk13_next;
        vk13_enable.dynamic_rendering = if dynamic_rendering { VK_TRUE } else { VK_FALSE };
        vk13_enable.synchronization2 = VK_TRUE;

        let mut mesh_avail: VkPhysicalDeviceMeshShaderFeaturesEXT = unsafe { zeroed() };
        mesh_avail.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;

        let mut mem_prio_avail: VkPhysicalDeviceMemoryPriorityFeaturesEXT = unsafe { zeroed() };
        mem_prio_avail.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
        if mesh_shader_enabled {
            mem_prio_avail.p_next = (&raw mut mesh_avail).cast();
        }

        let mut vk13_avail: VkPhysicalDeviceVulkan13Features = unsafe { zeroed() };
        vk13_avail.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        if adapter_info.capabilities.memory_priority {
            vk13_avail.p_next = (&raw mut mem_prio_avail).cast();
        } else if mesh_shader_enabled {
            vk13_avail.p_next = (&raw mut mesh_avail).cast();
        }
        let mut vk12_avail: VkPhysicalDeviceVulkan12Features = unsafe { zeroed() };
        vk12_avail.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vk12_avail.p_next = (&raw mut vk13_avail).cast();
        let mut vk11_avail: VkPhysicalDeviceVulkan11Features = unsafe { zeroed() };
        vk11_avail.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        vk11_avail.p_next = (&raw mut vk12_avail).cast();
        let mut feats2_avail: VkPhysicalDeviceFeatures2 = unsafe { zeroed() };
        feats2_avail.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feats2_avail.p_next = (&raw mut vk11_avail).cast();
        unsafe { (instance_fns.get_physical_device_features2)(physical_device, &mut feats2_avail) };

        let shader_demote_to_helper_invocation_enabled =
            vk13_avail.shader_demote_to_helper_invocation != 0;
        vk13_enable.shader_demote_to_helper_invocation =
            vk13_avail.shader_demote_to_helper_invocation;
        if shader_demote_to_helper_invocation_enabled {
            let mut ext_count = 0u32;
            let _ = unsafe {
                (instance_fns.enumerate_device_extension_properties)(
                    physical_device,
                    ptr::null(),
                    &mut ext_count,
                    ptr::null_mut(),
                )
            };
            let mut exts = vec![unsafe { zeroed::<VkExtensionProperties>() }; ext_count as usize];
            if ext_count > 0 {
                let _ = unsafe {
                    (instance_fns.enumerate_device_extension_properties)(
                        physical_device,
                        ptr::null(),
                        &mut ext_count,
                        exts.as_mut_ptr(),
                    )
                };
            }
            if exts.iter().any(|e| {
                cstr_from_fixed(&e.extension_name) == "VK_EXT_shader_demote_to_helper_invocation"
            }) {
                ext_names.push(c"VK_EXT_shader_demote_to_helper_invocation".as_ptr().cast());
            }
        }
        let memory_priority_enabled =
            adapter_info.capabilities.memory_priority && mem_prio_avail.memory_priority != 0;
        let mut mem_prio_enable: VkPhysicalDeviceMemoryPriorityFeaturesEXT = unsafe { zeroed() };
        mem_prio_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
        if memory_priority_enabled {
            mem_prio_enable.memory_priority = VK_TRUE;
            mem_prio_enable.p_next = vk13_enable.p_next;
            vk13_enable.p_next = (&raw mut mem_prio_enable).cast();
        }

        let mut vk12_enable: VkPhysicalDeviceVulkan12Features = unsafe { zeroed() };
        vk12_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vk12_enable.p_next = (&raw mut vk13_enable).cast();
        vk12_enable.descriptor_indexing =
            VkBool32::from(adapter_info.capabilities.descriptor_indexing);
        vk12_enable.shader_uniform_texel_buffer_array_dynamic_indexing =
            vk12_avail.shader_uniform_texel_buffer_array_dynamic_indexing;
        vk12_enable.shader_storage_texel_buffer_array_dynamic_indexing =
            vk12_avail.shader_storage_texel_buffer_array_dynamic_indexing;
        vk12_enable.shader_uniform_buffer_array_non_uniform_indexing =
            vk12_avail.shader_uniform_buffer_array_non_uniform_indexing;
        vk12_enable.shader_sampled_image_array_non_uniform_indexing =
            vk12_avail.shader_sampled_image_array_non_uniform_indexing;
        vk12_enable.shader_storage_buffer_array_non_uniform_indexing =
            vk12_avail.shader_storage_buffer_array_non_uniform_indexing;
        vk12_enable.shader_storage_image_array_non_uniform_indexing =
            vk12_avail.shader_storage_image_array_non_uniform_indexing;
        vk12_enable.shader_uniform_texel_buffer_array_non_uniform_indexing =
            vk12_avail.shader_uniform_texel_buffer_array_non_uniform_indexing;
        vk12_enable.shader_storage_texel_buffer_array_non_uniform_indexing =
            vk12_avail.shader_storage_texel_buffer_array_non_uniform_indexing;
        vk12_enable.descriptor_binding_uniform_buffer_update_after_bind =
            vk12_avail.descriptor_binding_uniform_buffer_update_after_bind;
        vk12_enable.descriptor_binding_sampled_image_update_after_bind =
            VkBool32::from(adapter_info.capabilities.update_after_bind);
        vk12_enable.descriptor_binding_storage_image_update_after_bind =
            vk12_avail.descriptor_binding_storage_image_update_after_bind;
        vk12_enable.descriptor_binding_storage_buffer_update_after_bind =
            vk12_avail.descriptor_binding_storage_buffer_update_after_bind;
        vk12_enable.descriptor_binding_uniform_texel_buffer_update_after_bind =
            vk12_avail.descriptor_binding_uniform_texel_buffer_update_after_bind;
        vk12_enable.descriptor_binding_storage_texel_buffer_update_after_bind =
            vk12_avail.descriptor_binding_storage_texel_buffer_update_after_bind;
        vk12_enable.scalar_block_layout = vk12_avail.scalar_block_layout;
        vk12_enable.descriptor_binding_partially_bound =
            VkBool32::from(adapter_info.capabilities.partially_bound);
        vk12_enable.descriptor_binding_variable_descriptor_count =
            vk12_avail.descriptor_binding_variable_descriptor_count;
        vk12_enable.runtime_descriptor_array =
            VkBool32::from(adapter_info.capabilities.runtime_descriptor_array);
        vk12_enable.timeline_semaphore =
            VkBool32::from(adapter_info.capabilities.timeline_semaphore);
        vk12_enable.buffer_device_address =
            VkBool32::from(adapter_info.capabilities.buffer_device_address);
        vk12_enable.draw_indirect_count = VkBool32::from(adapter_info.draw_indirect_count);
        vk12_enable.shader_buffer_int64_atomics = vk12_avail.shader_buffer_int64_atomics;
        vk12_enable.shader_shared_int64_atomics = vk12_avail.shader_shared_int64_atomics;
        vk12_enable.shader_float16 = vk12_avail.shader_float16;
        vk12_enable.shader_subgroup_extended_types = vk12_avail.shader_subgroup_extended_types;
        // Spec: VUID-VkSamplerCreateInfo-addressModeU-01079 requires samplerMirrorClampToEdge.
        vk12_enable.sampler_mirror_clamp_to_edge = vk12_avail.sampler_mirror_clamp_to_edge;
        vk12_enable.shader_output_viewport_index = vk12_avail.shader_output_viewport_index;
        vk12_enable.shader_output_layer = vk12_avail.shader_output_layer;

        let mut vk11_enable: VkPhysicalDeviceVulkan11Features = unsafe { zeroed() };
        vk11_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        vk11_enable.p_next = (&raw mut vk12_enable).cast();
        vk11_enable.storage_buffer_16bit_access = vk11_avail.storage_buffer_16bit_access;
        vk11_enable.uniform_and_storage_buffer_16bit_access =
            vk11_avail.uniform_and_storage_buffer_16bit_access;
        vk11_enable.multiview = vk11_avail.multiview;
        vk11_enable.shader_draw_parameters = vk11_avail.shader_draw_parameters;
        if vk11_enable.multiview != 0 {
            vk11_enable.multiview_geometry_shader = vk11_avail.multiview_geometry_shader;
            vk11_enable.multiview_tessellation_shader = vk11_avail.multiview_tessellation_shader;
            if mesh_shader_enabled {
                mesh_enable.multiview_mesh_shader = mesh_avail.multiview_mesh_shader;
            }
        }

        // Enable core D3D12-baseline physical device features (notably robustBufferAccess so
        // speculative out-of-bounds buffer reads hoisted by HLSL/DXBC compilers return zero rather
        // than faulting the GPU).
        // Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceFeatures.html
        const CORE_D3D12_FEATURE_INDICES: &[usize] = &[
            0,  // robustBufferAccess
            1,  // fullDrawIndexUint32
            2,  // imageCubeArray
            3,  // independentBlend
            4,  // geometryShader
            5,  // tessellationShader
            6,  // sampleRateShading
            7,  // dualSrcBlend
            8,  // logicOp
            9,  // multiDrawIndirect
            10, // drawIndirectFirstInstance
            11, // depthClamp
            12, // depthBiasClamp
            13, // fillModeNonSolid
            14, // depthBounds
            15, // wideLines
            18, // multiViewport
            19, // samplerAnisotropy
            22, // textureCompressionBC
            23, // occlusionQueryPrecise (VUID-vkCmdBeginQuery-queryType-00800)
            24, // pipelineStatisticsQuery
            25, // vertexPipelineStoresAndAtomics
            26, // fragmentStoresAndAtomics
            28, // shaderImageGatherExtended
            29, // shaderStorageImageExtendedFormats
            30, // shaderStorageImageMultisample
            31, // shaderStorageImageReadWithoutFormat
            32, // shaderStorageImageWriteWithoutFormat
            33, // shaderUniformBufferArrayDynamicIndexing
            34, // shaderSampledImageArrayDynamicIndexing
            35, // shaderStorageBufferArrayDynamicIndexing
            36, // shaderStorageImageArrayDynamicIndexing
            37, // shaderClipDistance
            38, // shaderCullDistance
            39, // shaderFloat64 (required for OpCapability Float64 / DXIL double)
            40, // shaderInt64 (required for OpCapability Int64 / Int64Atomics)
            41, // shaderInt16
            42, // shaderResourceResidency
            43, // shaderResourceMinLod (55-field core struct; index 51 is sparseResidency16Samples)
            44, // sparseBinding
            45, // sparseResidencyBuffer
            46, // sparseResidencyImage2D
            47, // sparseResidencyImage3D
        ];
        let mut feats2_enable: VkPhysicalDeviceFeatures2 = unsafe { zeroed() };
        feats2_enable.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feats2_enable.p_next = (&raw mut vk11_enable).cast();
        for &idx in CORE_D3D12_FEATURE_INDICES {
            feats2_enable.features.features[idx] = feats2_avail.features.features[idx];
        }
        let independent_blend_enabled = feats2_enable.features.features[3] != 0;
        let texture_compression_bc_enabled = feats2_enable.features.features[22] != 0;
        let geometry_shader_enabled = feats2_enable.features.features[4] != 0;
        let dual_src_blend_enabled = feats2_enable.features.features[7] != 0;
        let multi_viewport_enabled = feats2_enable.features.features[18] != 0;
        let shader_output_viewport_index_enabled = vk12_enable.shader_output_viewport_index != 0;
        let shader_output_layer_enabled = vk12_enable.shader_output_layer != 0;
        let multiview_enabled = vk11_enable.multiview != 0;
        let shader_draw_parameters_enabled = vk11_enable.shader_draw_parameters != 0;
        let multiview_geometry_shader_enabled = vk11_enable.multiview_geometry_shader != 0;
        let multiview_tessellation_shader_enabled = vk11_enable.multiview_tessellation_shader != 0;
        let multiview_mesh_shader_enabled = mesh_enable.multiview_mesh_shader != 0;
        let sampler_anisotropy_enabled = feats2_enable.features.features[19] != 0;
        let depth_clamp_enabled = feats2_enable.features.features[11] != 0;
        let depth_bias_clamp_enabled = feats2_enable.features.features[12] != 0;
        let fill_mode_non_solid_enabled = feats2_enable.features.features[13] != 0;
        let sample_rate_shading_enabled = feats2_enable.features.features[6] != 0;
        let logic_op_enabled = feats2_enable.features.features[8] != 0;
        let shader_storage_image_multisample_enabled = feats2_enable.features.features[30] != 0;
        let shader_clip_distance_enabled = feats2_enable.features.features[37] != 0;
        let shader_cull_distance_enabled = feats2_enable.features.features[38] != 0;
        let wide_lines_enabled = feats2_enable.features.features[15] != 0;
        let shader_float16_enabled = vk12_enable.shader_float16 != 0;
        let shader_float64_enabled = feats2_enable.features.features[39] != 0;
        let shader_int16_enabled = feats2_enable.features.features[41] != 0;
        let shader_int64_enabled = feats2_enable.features.features[40] != 0;
        let shader_buffer_int64_atomics_enabled = vk12_enable.shader_buffer_int64_atomics != 0;
        let shader_shared_int64_atomics_enabled = vk12_enable.shader_shared_int64_atomics != 0;
        let sparse_residency_image_3d_enabled = feats2_enable.features.features[47] != 0;
        let shader_resource_residency_enabled = feats2_enable.features.features[42] != 0;
        let shader_resource_min_lod_enabled = feats2_enable.features.features[43] != 0;
        let storage_buffer_16bit_access_enabled = vk11_enable.storage_buffer_16bit_access != 0;
        let uniform_and_storage_buffer_16bit_access_enabled =
            vk11_enable.uniform_and_storage_buffer_16bit_access != 0;
        let shader_subgroup_extended_types_enabled =
            vk12_enable.shader_subgroup_extended_types != 0;
        let occlusion_query_precise_enabled = feats2_enable.features.features[23] != 0;
        let pipeline_statistics_query_enabled = feats2_enable.features.features[24] != 0;
        let uniform_buffer_update_after_bind_enabled =
            vk12_enable.descriptor_binding_uniform_buffer_update_after_bind != 0;
        let storage_buffer_update_after_bind_enabled =
            vk12_enable.descriptor_binding_storage_buffer_update_after_bind != 0;
        let storage_image_update_after_bind_enabled =
            vk12_enable.descriptor_binding_storage_image_update_after_bind != 0;
        let uniform_texel_buffer_update_after_bind_enabled =
            vk12_enable.descriptor_binding_uniform_texel_buffer_update_after_bind != 0;
        let storage_texel_buffer_update_after_bind_enabled =
            vk12_enable.descriptor_binding_storage_texel_buffer_update_after_bind != 0;

        let dev_info = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: (&raw const feats2_enable).cast(),
            flags: 0,
            queue_create_info_count: queue_infos.len() as u32,
            p_queue_create_infos: queue_infos.as_ptr(),
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: ext_names.len() as u32,
            pp_enabled_extension_names: if ext_names.is_empty() {
                ptr::null()
            } else {
                ext_names.as_ptr()
            },
            p_enabled_features: ptr::null(),
        };

        let mut device: VkDevice = ptr::null_mut();
        let res = unsafe {
            (instance_fns.create_device)(physical_device, &dev_info, ptr::null(), &mut device)
        };
        if res != VK_SUCCESS || device.is_null() {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkCreateDevice failed with VkResult({res})"),
            ));
        }

        // SAFETY: this logical device has no children or custom allocator.
        let device_fns = unsafe { DeviceFns::load_device(instance_fns, device) }?;

        let mut graphics_queue: VkQueue = ptr::null_mut();
        unsafe {
            (device_fns.get_device_queue)(
                device,
                adapter_info.graphics_queue_family,
                0,
                &mut graphics_queue,
            );
        }
        let mut async_transfer_queue = graphics_queue;
        if let Some(xfer_qf) = adapter_info.async_transfer_queue_family {
            if xfer_qf != adapter_info.graphics_queue_family {
                unsafe {
                    (device_fns.get_device_queue)(device, xfer_qf, 0, &mut async_transfer_queue);
                }
            }
        }
        let cmp_sel = adapter_info.async_compute_selection;
        let mut async_compute_queue = graphics_queue;
        if cmp_sel.compute_family != adapter_info.graphics_queue_family
            || cmp_sel.compute_queue_index != 0
        {
            unsafe {
                (device_fns.get_device_queue)(
                    device,
                    cmp_sel.compute_family,
                    cmp_sel.compute_queue_index,
                    &mut async_compute_queue,
                );
            }
        }

        let pool_info = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: adapter_info.graphics_queue_family,
        };
        let mut command_pool: VkCommandPool = VK_NULL_HANDLE;
        let res = unsafe {
            (device_fns.create_command_pool)(device, &pool_info, ptr::null(), &mut command_pool)
        };
        if res != VK_SUCCESS {
            unsafe {
                (device_fns.destroy_device)(device, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkCreateCommandPool failed: {res}"),
            ));
        }

        let compute_pool_info = VkCommandPoolCreateInfo {
            queue_family_index: cmp_sel.compute_family,
            ..pool_info
        };
        let mut compute_command_pool: VkCommandPool = VK_NULL_HANDLE;
        let cmp_pool_res = unsafe {
            (device_fns.create_command_pool)(
                device,
                &compute_pool_info,
                ptr::null(),
                &mut compute_command_pool,
            )
        };
        if cmp_pool_res != VK_SUCCESS {
            unsafe {
                (device_fns.destroy_command_pool)(device, command_pool, ptr::null());
                (device_fns.destroy_device)(device, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkCreateCommandPool(compute) failed: {cmp_pool_res}"),
            ));
        }

        Ok(InitializedDevice {
            device,
            device_fns,
            graphics_queue,
            async_transfer_queue,
            async_compute_queue,
            command_pool,
            compute_command_pool,
            swapchain_extension_enabled,
            independent_blend_enabled,
            texture_compression_bc_enabled,
            geometry_shader_enabled,
            dual_src_blend_enabled,
            multi_viewport_enabled,
            shader_output_viewport_index_enabled,
            shader_output_layer_enabled,
            multiview_enabled,
            multiview_geometry_shader_enabled,
            multiview_tessellation_shader_enabled,
            multiview_mesh_shader_enabled,
            sampler_anisotropy_enabled,
            depth_clamp_enabled,
            depth_clip_enable_enabled,
            fill_mode_non_solid_enabled,
            sample_rate_shading_enabled,
            logic_op_enabled,
            shader_storage_image_multisample_enabled,
            shader_clip_distance_enabled,
            shader_cull_distance_enabled,
            fragment_shader_barycentric_enabled,
            shader_stencil_export_enabled,
            vertex_attribute_divisor_enabled,
            vertex_attribute_zero_divisor_enabled,
            shader_draw_parameters_enabled,
            depth_bias_clamp_enabled,
            wide_lines_enabled,
            shader_float16_enabled,
            shader_float64_enabled,
            shader_int16_enabled,
            shader_int64_enabled,
            shader_buffer_int64_atomics_enabled,
            shader_shared_int64_atomics_enabled,
            shader_image_int64_atomics_enabled,
            sparse_image_int64_atomics_enabled,
            sparse_residency_image_3d_enabled,
            shader_resource_residency_enabled,
            shader_resource_min_lod_enabled,
            shader_demote_to_helper_invocation_enabled,
            storage_buffer_16bit_access_enabled,
            uniform_and_storage_buffer_16bit_access_enabled,
            shader_subgroup_extended_types_enabled,
            occlusion_query_precise_enabled,
            pipeline_statistics_query_enabled,
            uniform_buffer_update_after_bind_enabled,
            storage_buffer_update_after_bind_enabled,
            storage_image_update_after_bind_enabled,
            uniform_texel_buffer_update_after_bind_enabled,
            storage_texel_buffer_update_after_bind_enabled,
            memory_priority_enabled,
            compute_shader_derivatives_quads_enabled,
            compute_shader_derivatives_linear_enabled,
        })
    }

    #[must_use]
    pub const fn adapter_info(&self) -> &VulkanAdapterInfo {
        &self.adapter_info
    }

    #[must_use]
    pub const fn has_distinct_async_transfer_queue(&self) -> bool {
        self.adapter_info.async_transfer_queue_family.is_some()
    }

    #[must_use]
    pub const fn has_dedicated_async_compute_queue(&self) -> bool {
        self.adapter_info.async_compute_queue_family.is_some()
    }

    #[must_use]
    pub const fn async_compute_topology(&self) -> AsyncComputeTopology {
        self.adapter_info.async_compute_topology
    }

    #[must_use]
    pub const fn async_compute_queue_family(&self) -> u32 {
        self.adapter_info.async_compute_selection.compute_family
    }

    #[must_use]
    pub const fn graphics_queue_family(&self) -> u32 {
        self.adapter_info.graphics_queue_family
    }

    #[must_use]
    pub const fn supports_hardware_ray_query(&self) -> bool {
        self.adapter_info.ray_tracing_supported
    }

    #[must_use]
    pub const fn supports_trace_rays_indirect(&self) -> bool {
        self.adapter_info.ray_tracing_pipeline_trace_rays_indirect
    }

    #[must_use]
    pub const fn supports_swapchain(&self) -> bool {
        self.adapter_info.vk_khr_swapchain
    }

    #[must_use]
    pub const fn supports_hdr_metadata(&self) -> bool {
        self.adapter_info.vk_ext_hdr_metadata
    }

    #[must_use]
    pub const fn supports_draw_indirect_count(&self) -> bool {
        self.adapter_info.draw_indirect_count
    }

    #[must_use]
    pub const fn supports_conditional_rendering(&self) -> bool {
        self.adapter_info.conditional_rendering
    }

    #[must_use]
    pub const fn supports_mesh_shader(&self) -> bool {
        self.adapter_info.capabilities.mesh_shader
    }

    #[must_use]
    pub const fn supports_task_shader(&self) -> bool {
        self.adapter_info.capabilities.task_shader
    }

    #[must_use]
    pub const fn supports_tessellation_shader(&self) -> bool {
        self.adapter_info.tessellation_shader
    }

    #[must_use]
    pub const fn max_tessellation_patch_size(&self) -> u32 {
        self.adapter_info.max_tessellation_patch_size
    }

    #[must_use]
    pub const fn supports_fragment_shading_rate(&self) -> bool {
        self.adapter_info.capabilities.fragment_shading_rate
    }

    #[must_use]
    pub const fn supports_fragment_shading_rate_primitive(&self) -> bool {
        self.adapter_info.fragment_shading_rate_primitive
    }

    #[must_use]
    pub const fn supports_fragment_shading_rate_attachment(&self) -> bool {
        self.adapter_info.fragment_shading_rate_attachment
    }

    #[must_use]
    pub const fn supports_fragment_shading_rate_non_trivial_combiners(&self) -> bool {
        self.adapter_info
            .fragment_shading_rate_non_trivial_combiner_ops
    }

    #[must_use]
    pub const fn supports_additional_fragment_shading_rates(&self) -> bool {
        self.adapter_info.fragment_shading_rate_additional_rates
    }

    #[must_use]
    pub const fn fragment_shading_rate_attachment_texel_size_limits(
        &self,
    ) -> ([u32; 2], [u32; 2], u32) {
        (
            self.adapter_info
                .fragment_shading_rate_attachment_texel_size_min,
            self.adapter_info
                .fragment_shading_rate_attachment_texel_size_max,
            self.adapter_info
                .fragment_shading_rate_attachment_texel_size_aspect_ratio,
        )
    }

    #[must_use]
    pub fn supports_fsr_attachment_format(&self, vk_format: u32) -> bool {
        self.supports_fragment_shading_rate_attachment()
            && (self.optimal_tiling_features(vk_format)
                & VK_FORMAT_FEATURE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR)
                != 0
    }

    #[must_use]
    pub const fn supports_conservative_rasterization(&self) -> bool {
        self.adapter_info.conservative_rasterization
    }

    #[must_use]
    pub const fn supports_conservative_raster_underestimation(&self) -> bool {
        self.adapter_info
            .conservative_raster_primitive_underestimation
    }

    #[must_use]
    pub const fn supports_depth_clamp(&self) -> bool {
        self.depth_clamp_enabled
    }

    #[must_use]
    pub const fn supports_depth_clip_enable(&self) -> bool {
        self.depth_clip_enable_enabled
    }

    #[must_use]
    pub const fn supports_fill_mode_non_solid(&self) -> bool {
        self.fill_mode_non_solid_enabled
    }

    #[must_use]
    pub const fn supports_vertex_attribute_divisor(&self) -> bool {
        self.vertex_attribute_divisor_enabled
    }

    #[must_use]
    pub const fn supports_vertex_attribute_zero_divisor(&self) -> bool {
        self.vertex_attribute_zero_divisor_enabled
    }

    #[must_use]
    pub const fn supports_shader_draw_parameters(&self) -> bool {
        self.shader_draw_parameters_enabled
    }

    #[must_use]
    pub const fn supports_sample_rate_shading(&self) -> bool {
        self.sample_rate_shading_enabled
    }

    #[must_use]
    pub const fn supports_logic_op(&self) -> bool {
        self.logic_op_enabled
    }

    #[must_use]
    pub const fn supports_shader_storage_image_multisample(&self) -> bool {
        self.shader_storage_image_multisample_enabled
    }

    #[must_use]
    pub const fn supports_fragment_shader_barycentric(&self) -> bool {
        self.fragment_shader_barycentric_enabled
    }

    #[must_use]
    pub const fn supports_shader_stencil_export(&self) -> bool {
        self.shader_stencil_export_enabled
    }

    #[must_use]
    pub const fn supported_depth_resolve_modes(&self) -> u32 {
        self.adapter_info.supported_depth_resolve_modes
    }

    #[must_use]
    pub const fn supported_stencil_resolve_modes(&self) -> u32 {
        self.adapter_info.supported_stencil_resolve_modes
    }

    #[must_use]
    pub const fn supports_depth_stencil_independent_resolve_none(&self) -> bool {
        self.adapter_info.depth_stencil_independent_resolve_none
    }

    #[must_use]
    pub const fn supports_depth_stencil_independent_resolve(&self) -> bool {
        self.adapter_info.depth_stencil_independent_resolve
    }

    #[must_use]
    pub const fn supports_depth_bounds(&self) -> bool {
        self.adapter_info.capabilities.depth_bounds
    }

    #[must_use]
    pub const fn supports_sparse_binding(&self) -> bool {
        self.adapter_info.capabilities.sparse_binding
    }

    #[must_use]
    pub const fn supports_sparse_residency_buffer(&self) -> bool {
        self.adapter_info.capabilities.sparse_residency_buffer
    }

    #[must_use]
    pub const fn supports_sparse_residency_image_2d(&self) -> bool {
        self.adapter_info.capabilities.sparse_residency_image_2d
    }

    #[must_use]
    pub const fn supports_sparse_residency_image_3d(&self) -> bool {
        self.sparse_residency_image_3d_enabled
    }

    #[must_use]
    pub const fn supports_compute_shader_derivatives_quads(&self) -> bool {
        self.compute_shader_derivatives_quads_enabled
    }

    #[must_use]
    pub const fn supports_compute_shader_derivatives_linear(&self) -> bool {
        self.compute_shader_derivatives_linear_enabled
    }

    #[must_use]
    pub const fn supports_mesh_and_task_shader_derivatives(&self) -> bool {
        (self.compute_shader_derivatives_quads_enabled
            || self.compute_shader_derivatives_linear_enabled)
            && self.adapter_info.mesh_and_task_shader_derivatives
    }

    #[must_use]
    pub(crate) const fn dynamic_rendering_enabled(&self) -> bool {
        self.dynamic_rendering_enabled
    }

    #[must_use]
    pub(crate) const fn vk_device(&self) -> VkDevice {
        self.device
    }

    #[must_use]
    pub(crate) const fn vk_instance(&self) -> VkInstance {
        self.instance
    }

    #[must_use]
    pub(crate) const fn vk_physical_device(&self) -> VkPhysicalDevice {
        self.physical_device
    }

    #[must_use]
    pub(crate) const fn vk_loader(&self) -> &VulkanLoader {
        &self._loader
    }

    #[must_use]
    pub fn enabled_instance_extensions(&self) -> &[String] {
        &self.enabled_instance_extensions
    }

    #[must_use]
    pub const fn swapchain_extension_enabled(&self) -> bool {
        self.swapchain_extension_enabled
    }

    #[must_use]
    pub(crate) const fn instance_fns(&self) -> &InstanceFns {
        &self.instance_fns
    }

    #[must_use]
    pub(crate) const fn device_fns(&self) -> &DeviceFns {
        &self.device_fns
    }

    #[must_use]
    pub(crate) fn optimal_tiling_features(&self, vk_format: u32) -> VkFlags {
        let mut props = VkFormatProperties::default();
        unsafe {
            (self.instance_fns.get_physical_device_format_properties)(
                self.physical_device,
                vk_format,
                &mut props,
            );
        }
        props.optimal_tiling_features
    }

    #[must_use]
    pub(crate) const fn command_pool(&self) -> VkCommandPool {
        self.command_pool
    }

    #[must_use]
    pub(crate) const fn compute_command_pool(&self) -> VkCommandPool {
        self.compute_command_pool
    }

    #[must_use]
    pub(crate) const fn graphics_queue(&self) -> VkQueue {
        self.graphics_queue
    }

    #[must_use]
    pub(crate) const fn async_compute_queue(&self) -> VkQueue {
        self.async_compute_queue
    }

    #[must_use]
    pub(crate) const fn async_transfer_queue(&self) -> VkQueue {
        self.async_transfer_queue
    }

    #[must_use]
    pub(crate) fn transfer_queue_family(&self) -> u32 {
        self.adapter_info
            .async_transfer_queue_family
            .unwrap_or(self.adapter_info.graphics_queue_family)
    }

    #[must_use]
    pub const fn supports_independent_blend(&self) -> bool {
        self.independent_blend_enabled
    }

    #[must_use]
    pub const fn supports_texture_compression_bc(&self) -> bool {
        self.texture_compression_bc_enabled
    }

    #[must_use]
    pub const fn supports_geometry_shader(&self) -> bool {
        self.geometry_shader_enabled
    }

    #[must_use]
    pub const fn supports_dual_src_blend(&self) -> bool {
        self.dual_src_blend_enabled
    }

    #[must_use]
    pub const fn supports_multi_viewport(&self) -> bool {
        self.multi_viewport_enabled
    }

    #[must_use]
    pub const fn supports_shader_output_viewport_index(&self) -> bool {
        self.shader_output_viewport_index_enabled
    }

    #[must_use]
    pub const fn supports_shader_output_layer(&self) -> bool {
        self.shader_output_layer_enabled
    }

    #[must_use]
    pub const fn supports_multiview(&self) -> bool {
        self.multiview_enabled
    }

    #[must_use]
    pub const fn supports_multiview_geometry_shader(&self) -> bool {
        self.multiview_geometry_shader_enabled
    }

    #[must_use]
    pub const fn supports_multiview_tessellation_shader(&self) -> bool {
        self.multiview_tessellation_shader_enabled
    }

    #[must_use]
    pub const fn supports_multiview_mesh_shader(&self) -> bool {
        self.multiview_mesh_shader_enabled
    }

    #[must_use]
    pub const fn supports_sampler_anisotropy(&self) -> bool {
        self.sampler_anisotropy_enabled
    }

    #[must_use]
    pub const fn supports_depth_bias_clamp(&self) -> bool {
        self.depth_bias_clamp_enabled
    }

    #[must_use]
    pub const fn supports_wide_lines(&self) -> bool {
        self.wide_lines_enabled
    }

    #[must_use]
    pub const fn supports_shader_float16(&self) -> bool {
        self.shader_float16_enabled
    }

    #[must_use]
    pub const fn supports_shader_float64(&self) -> bool {
        self.shader_float64_enabled
    }

    #[must_use]
    pub const fn supports_shader_clip_distance(&self) -> bool {
        self.shader_clip_distance_enabled
    }

    #[must_use]
    pub const fn supports_shader_cull_distance(&self) -> bool {
        self.shader_cull_distance_enabled
    }

    #[must_use]
    pub const fn supports_shader_int16(&self) -> bool {
        self.shader_int16_enabled
    }

    #[must_use]
    pub const fn supports_shader_int64(&self) -> bool {
        self.shader_int64_enabled
    }

    #[must_use]
    pub const fn supports_shader_buffer_int64_atomics(&self) -> bool {
        self.shader_buffer_int64_atomics_enabled
    }

    #[must_use]
    pub const fn supports_shader_shared_int64_atomics(&self) -> bool {
        self.shader_shared_int64_atomics_enabled
    }

    #[must_use]
    pub const fn supports_shader_image_int64_atomics(&self) -> bool {
        self.shader_image_int64_atomics_enabled
    }

    #[must_use]
    pub const fn supports_sparse_image_int64_atomics(&self) -> bool {
        self.sparse_image_int64_atomics_enabled
    }

    #[must_use]
    pub const fn supports_shader_resource_residency(&self) -> bool {
        self.shader_resource_residency_enabled
    }

    #[must_use]
    pub const fn supports_shader_resource_min_lod(&self) -> bool {
        self.shader_resource_min_lod_enabled
    }

    #[must_use]
    pub const fn supports_shader_demote_to_helper_invocation(&self) -> bool {
        self.shader_demote_to_helper_invocation_enabled
    }

    #[must_use]
    pub const fn supports_storage_buffer_16bit_access(&self) -> bool {
        self.storage_buffer_16bit_access_enabled
    }

    #[must_use]
    pub const fn supports_uniform_and_storage_buffer_16bit_access(&self) -> bool {
        self.uniform_and_storage_buffer_16bit_access_enabled
    }

    #[must_use]
    pub const fn supports_shader_subgroup_extended_types(&self) -> bool {
        self.shader_subgroup_extended_types_enabled
    }

    #[must_use]
    pub const fn subgroup_size(&self) -> u32 {
        self.adapter_info.capabilities.subgroup_size
    }

    #[must_use]
    pub const fn subgroup_supported_stages(&self) -> u32 {
        self.adapter_info.subgroup_supported_stages
    }

    #[must_use]
    pub const fn subgroup_supported_operations(&self) -> u32 {
        self.adapter_info.subgroup_supported_operations
    }

    #[must_use]
    pub const fn supports_subgroup_arithmetic(&self) -> bool {
        (self.adapter_info.subgroup_supported_operations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0
    }

    #[must_use]
    pub const fn supports_subgroup_quad(&self) -> bool {
        (self.adapter_info.subgroup_supported_operations & VK_SUBGROUP_FEATURE_QUAD_BIT) != 0
    }

    #[must_use]
    pub const fn subgroup_quad_operations_in_all_stages(&self) -> bool {
        self.adapter_info.subgroup_quad_operations_in_all_stages
    }

    #[must_use]
    pub const fn max_viewports(&self) -> u32 {
        self.adapter_info.max_viewports
    }

    #[must_use]
    pub fn max_sampler_anisotropy(&self) -> f32 {
        f32::from_bits(self.adapter_info.max_sampler_anisotropy_bits)
    }

    #[must_use]
    pub fn max_sampler_lod_bias(&self) -> f32 {
        f32::from_bits(self.adapter_info.max_sampler_lod_bias_bits)
    }

    #[must_use]
    pub const fn supports_pipeline_statistics_query(&self) -> bool {
        self.pipeline_statistics_query_enabled
    }

    pub const fn supports_occlusion_query_precise(&self) -> bool {
        self.occlusion_query_precise_enabled
    }

    pub(crate) const fn supports_uniform_buffer_update_after_bind(&self) -> bool {
        self.uniform_buffer_update_after_bind_enabled
    }

    pub(crate) const fn supports_storage_buffer_update_after_bind(&self) -> bool {
        self.storage_buffer_update_after_bind_enabled
    }

    pub(crate) const fn supports_storage_image_update_after_bind(&self) -> bool {
        self.storage_image_update_after_bind_enabled
    }

    pub(crate) const fn supports_uniform_texel_buffer_update_after_bind(&self) -> bool {
        self.uniform_texel_buffer_update_after_bind_enabled
    }

    pub(crate) const fn supports_storage_texel_buffer_update_after_bind(&self) -> bool {
        self.storage_texel_buffer_update_after_bind_enabled
    }

    pub(crate) const fn memory_priority_enabled(&self) -> bool {
        self.memory_priority_enabled
    }

    pub(crate) fn find_memory_type_with_flags(
        &self,
        type_filter: u32,
        preferred: VkFlags,
        required: VkFlags,
    ) -> Option<(u32, VkFlags)> {
        let mut mem_props2: VkPhysicalDeviceMemoryProperties2 = unsafe { zeroed() };
        mem_props2.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        unsafe {
            (self.instance_fns.get_physical_device_memory_properties2)(
                self.physical_device,
                &mut mem_props2,
            );
        }
        let count =
            (mem_props2.memory_properties.memory_type_count as usize).min(VK_MAX_MEMORY_TYPES);
        Self::select_memory_type(
            &mem_props2.memory_properties.memory_types[..count],
            type_filter,
            preferred,
            required,
        )
    }

    fn select_memory_type(
        types: &[VkMemoryType],
        type_filter: u32,
        preferred: VkFlags,
        required: VkFlags,
    ) -> Option<(u32, VkFlags)> {
        let find = |mask| {
            types
                .iter()
                .enumerate()
                .find(|(i, mt)| type_filter & (1u32 << i) != 0 && mt.property_flags & mask == mask)
                .map(|(i, mt)| (i as u32, mt.property_flags))
        };
        // Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceMemoryProperties.html
        // Every returned memory type must satisfy all `required` property flags, even on the
        // preferred pass (e.g. when `preferred == 0` or omits `required` bits).
        find(preferred | required).or_else(|| find(required))
    }

    pub(crate) fn find_memory_type(
        &self,
        type_filter: u32,
        preferred: VkFlags,
        required: VkFlags,
    ) -> Option<u32> {
        self.find_memory_type_with_flags(type_filter, preferred, required)
            .map(|(idx, _)| idx)
    }

    pub(crate) fn create_buffer_with_memory(
        &self,
        size: u64,
        usage: VkFlags,
        preferred_mem: VkFlags,
        required_mem: VkFlags,
    ) -> Result<(VkBuffer, VkDeviceMemory), AlError> {
        self.create_buffer_with_sharing(size, usage, preferred_mem, required_mem, &[])
    }

    pub(crate) fn create_buffer_with_sharing(
        &self,
        size: u64,
        usage: VkFlags,
        preferred_mem: VkFlags,
        required_mem: VkFlags,
        queue_families: &[u32],
    ) -> Result<(VkBuffer, VkDeviceMemory), AlError> {
        let concurrent = queue_families.len() > 1;
        let buf_info = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size,
            usage,
            sharing_mode: if concurrent {
                VK_SHARING_MODE_CONCURRENT
            } else {
                VK_SHARING_MODE_EXCLUSIVE
            },
            queue_family_index_count: if concurrent {
                queue_families.len() as u32
            } else {
                0
            },
            p_queue_family_indices: if concurrent {
                queue_families.as_ptr()
            } else {
                ptr::null()
            },
        };
        let mut buffer: VkBuffer = VK_NULL_HANDLE;
        let res = unsafe {
            (self.device_fns.create_buffer)(self.device, &buf_info, ptr::null(), &mut buffer)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkCreateBuffer failed: {res}"),
            ));
        }

        let mut req: VkMemoryRequirements = unsafe { zeroed() };
        unsafe { (self.device_fns.get_buffer_memory_requirements)(self.device, buffer, &mut req) };
        let Some(mem_type) =
            self.find_memory_type(req.memory_type_bits, preferred_mem, required_mem)
        else {
            unsafe { (self.device_fns.destroy_buffer)(self.device, buffer, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan",
                "no suitable Vulkan memory type for buffer",
            ));
        };

        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: req.size,
            memory_type_index: mem_type,
        };
        let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
        let res = unsafe {
            (self.device_fns.allocate_memory)(self.device, &alloc_info, ptr::null(), &mut memory)
        };
        if res != VK_SUCCESS {
            unsafe { (self.device_fns.destroy_buffer)(self.device, buffer, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkAllocateMemory for buffer failed: {res}"),
            ));
        }

        let res = unsafe { (self.device_fns.bind_buffer_memory)(self.device, buffer, memory, 0) };
        if res != VK_SUCCESS {
            unsafe {
                (self.device_fns.free_memory)(self.device, memory, ptr::null());
                (self.device_fns.destroy_buffer)(self.device, buffer, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkBindBufferMemory failed: {res}"),
            ));
        }
        Ok((buffer, memory))
    }

    fn create_image_2d_with_memory(
        &self,
        width: u32,
        height: u32,
        usage: VkFlags,
    ) -> Result<(VkImage, VkDeviceMemory), AlError> {
        self.create_image_2d_with_format(width, height, VK_FORMAT_R8G8B8A8_UNORM, usage)
    }

    pub(crate) fn create_image_2d_with_format(
        &self,
        width: u32,
        height: u32,
        format: u32,
        usage: VkFlags,
    ) -> Result<(VkImage, VkDeviceMemory), AlError> {
        self.create_image_2d_with_mips_and_format(width, height, 1, format, usage)
    }

    pub(crate) fn create_image_2d_with_mips_and_format(
        &self,
        width: u32,
        height: u32,
        mip_levels: u32,
        format: u32,
        usage: VkFlags,
    ) -> Result<(VkImage, VkDeviceMemory), AlError> {
        let img_info = VkImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image_type: VK_IMAGE_TYPE_2D,
            format,
            extent: [width, height, 1],
            mip_levels: mip_levels.max(1),
            array_layers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut image: VkImage = VK_NULL_HANDLE;
        let res = unsafe {
            (self.device_fns.create_image)(self.device, &img_info, ptr::null(), &mut image)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkCreateImage failed: {res}"),
            ));
        }

        let mut req: VkMemoryRequirements = unsafe { zeroed() };
        unsafe { (self.device_fns.get_image_memory_requirements)(self.device, image, &mut req) };
        let Some(mem_type) = self.find_memory_type(
            req.memory_type_bits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        ) else {
            unsafe { (self.device_fns.destroy_image)(self.device, image, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan",
                "no DEVICE_LOCAL memory type for image",
            ));
        };

        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: req.size,
            memory_type_index: mem_type,
        };
        let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
        let res = unsafe {
            (self.device_fns.allocate_memory)(self.device, &alloc_info, ptr::null(), &mut memory)
        };
        if res != VK_SUCCESS {
            unsafe { (self.device_fns.destroy_image)(self.device, image, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkAllocateMemory for image failed: {res}"),
            ));
        }

        let res = unsafe { (self.device_fns.bind_image_memory)(self.device, image, memory, 0) };
        if res != VK_SUCCESS {
            unsafe {
                (self.device_fns.free_memory)(self.device, memory, ptr::null());
                (self.device_fns.destroy_image)(self.device, image, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkBindImageMemory failed: {res}"),
            ));
        }
        Ok((image, memory))
    }

    pub(crate) fn alloc_and_begin_cmd(&self) -> Result<VkCommandBuffer, AlError> {
        self.alloc_and_begin_cmd_in_pool(self.command_pool)
    }

    pub(crate) fn alloc_and_begin_cmd_in_pool(
        &self,
        pool: VkCommandPool,
    ) -> Result<VkCommandBuffer, AlError> {
        let alloc_info = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        let mut cmd: VkCommandBuffer = ptr::null_mut();
        let res = unsafe {
            (self.device_fns.allocate_command_buffers)(self.device, &alloc_info, &mut cmd)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkAllocateCommandBuffers failed: {res}"),
            ));
        }
        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        let res = unsafe { (self.device_fns.begin_command_buffer)(cmd, &begin_info) };
        if res != VK_SUCCESS {
            unsafe {
                (self.device_fns.free_command_buffers)(self.device, pool, 1, &cmd);
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkBeginCommandBuffer failed: {res}"),
            ));
        }
        Ok(cmd)
    }

    pub(crate) fn free_cmd_in_pool(&self, pool: VkCommandPool, cmd: VkCommandBuffer) {
        unsafe {
            (self.device_fns.free_command_buffers)(self.device, pool, 1, &cmd);
        }
    }

    /// Validates `VkCommandBufferInheritanceRenderingInfo` parameters against Vulkan 1.3/1.4
    /// rules before beginning a dynamic-rendering secondary command buffer.
    pub(crate) fn validate_secondary_inheritance_rendering(
        color_formats: &[u32],
        depth_format: u32,
        stencil_format: u32,
        rasterization_samples: VkFlags,
    ) -> Result<(), AlError> {
        if !matches!(rasterization_samples, 1 | 2 | 4 | 8 | 16 | 32 | 64) {
            return Err(AlError::invalid_input(
                "rhi::vulkan",
                format!(
                    "invalid secondary command buffer rasterization_samples={rasterization_samples}"
                ),
            ));
        }
        if color_formats.len() > 8 {
            return Err(AlError::invalid_input(
                "rhi::vulkan",
                format!(
                    "secondary command buffer color_attachment_count {} exceeds limit 8",
                    color_formats.len()
                ),
            ));
        }
        if depth_format != 0 && stencil_format != 0 && depth_format != stencil_format {
            return Err(AlError::invalid_input(
                "rhi::vulkan",
                format!(
                    "mismatched depth ({depth_format}) and stencil ({stencil_format}) inheritance formats"
                ),
            ));
        }
        Ok(())
    }

    /// Allocates and begins a `VK_COMMAND_BUFFER_LEVEL_SECONDARY` command buffer configured for
    /// execution inside a primary dynamic rendering pass carrying
    /// `VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn alloc_and_begin_secondary_cmd_in_pool(
        &self,
        pool: VkCommandPool,
        color_formats: &[u32],
        depth_format: u32,
        stencil_format: u32,
        rasterization_samples: VkFlags,
        view_mask: u32,
        usage_flags: VkFlags,
    ) -> Result<VkCommandBuffer, AlError> {
        Self::validate_secondary_inheritance_rendering(
            color_formats,
            depth_format,
            stencil_format,
            rasterization_samples,
        )?;
        let alloc_info = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: pool,
            level: VK_COMMAND_BUFFER_LEVEL_SECONDARY,
            command_buffer_count: 1,
        };
        let mut cmd: VkCommandBuffer = ptr::null_mut();
        let res = unsafe {
            (self.device_fns.allocate_command_buffers)(self.device, &alloc_info, &mut cmd)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkAllocateCommandBuffers(secondary) failed: {res}"),
            ));
        }
        let inheritance_rendering = VkCommandBufferInheritanceRenderingInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
            p_next: ptr::null(),
            // Per VUID-VkCommandBufferInheritanceRenderingInfo-flags-06008, secondary flags
            // remain 0 for standard single-pass dynamic rendering inheritance.
            flags: 0,
            view_mask,
            color_attachment_count: color_formats.len() as u32,
            p_color_attachment_formats: if color_formats.is_empty() {
                ptr::null()
            } else {
                color_formats.as_ptr()
            },
            depth_attachment_format: depth_format,
            stencil_attachment_format: stencil_format,
            rasterization_samples,
        };
        let inheritance = VkCommandBufferInheritanceInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
            p_next: (&raw const inheritance_rendering).cast(),
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            framebuffer: VK_NULL_HANDLE,
            occlusion_query_enable: 0,
            query_flags: 0,
            pipeline_statistics: 0,
        };
        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT | usage_flags,
            p_inheritance_info: (&raw const inheritance).cast(),
        };
        let res = unsafe { (self.device_fns.begin_command_buffer)(cmd, &begin_info) };
        if res != VK_SUCCESS {
            unsafe {
                (self.device_fns.free_command_buffers)(self.device, pool, 1, &cmd);
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkBeginCommandBuffer(secondary) failed: {res}"),
            ));
        }
        Ok(cmd)
    }

    pub(crate) fn create_timeline_semaphore(
        &self,
        initial_value: u64,
    ) -> Result<VkSemaphore, AlError> {
        if !self.adapter_info.capabilities.timeline_semaphore {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan",
                "timeline_semaphore is not supported on this device",
            ));
        }
        let type_info = VkSemaphoreTypeCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            p_next: ptr::null(),
            semaphore_type: VK_SEMAPHORE_TYPE_TIMELINE,
            initial_value,
        };
        let sem_info = VkSemaphoreCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            p_next: (&raw const type_info).cast(),
            flags: 0,
        };
        let mut sem: VkSemaphore = VK_NULL_HANDLE;
        let res = unsafe {
            (self.device_fns.create_semaphore)(self.device, &sem_info, ptr::null(), &mut sem)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkCreateSemaphore(timeline) failed: {res}"),
            ));
        }
        Ok(sem)
    }

    pub(crate) fn destroy_semaphore_raw(&self, sem: VkSemaphore) {
        if sem != VK_NULL_HANDLE {
            unsafe {
                (self.device_fns.destroy_semaphore)(self.device, sem, ptr::null());
            }
        }
    }

    pub(crate) fn wait_timeline_semaphore(
        &self,
        sem: VkSemaphore,
        value: u64,
    ) -> Result<(), AlError> {
        let wait_info = VkSemaphoreWaitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            p_next: ptr::null(),
            flags: 0,
            semaphore_count: 1,
            p_semaphores: &sem,
            p_values: &value,
        };
        let res = unsafe { (self.device_fns.wait_semaphores)(self.device, &wait_info, u64::MAX) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkWaitSemaphores({value}) failed: {res}"),
            ));
        }
        Ok(())
    }

    pub(crate) fn signal_timeline_semaphore(
        &self,
        sem: VkSemaphore,
        value: u64,
    ) -> Result<(), AlError> {
        let info = VkSemaphoreSignalInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            p_next: ptr::null(),
            semaphore: sem,
            value,
        };
        let res = unsafe { (self.device_fns.signal_semaphore)(self.device, &info) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkSignalSemaphore({value}) failed: {res}"),
            ));
        }
        Ok(())
    }

    pub(crate) fn timeline_semaphore_value(&self, sem: VkSemaphore) -> Result<u64, AlError> {
        let mut val = 0u64;
        let res =
            unsafe { (self.device_fns.get_semaphore_counter_value)(self.device, sem, &mut val) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkGetSemaphoreCounterValue failed: {res}"),
            ));
        }
        Ok(val)
    }

    pub(crate) fn submit_queue_timeline(
        &self,
        queue: VkQueue,
        cmd: VkCommandBuffer,
        wait_sems: &[(VkSemaphore, u64, VkFlags)],
        signal_sems: &[(VkSemaphore, u64)],
    ) -> Result<(), AlError> {
        const INLINE_SEMS: usize = 8;
        let res = if wait_sems.len() <= INLINE_SEMS && signal_sems.len() <= INLINE_SEMS {
            let mut wait_handles = [VK_NULL_HANDLE; INLINE_SEMS];
            let mut wait_vals = [0u64; INLINE_SEMS];
            let mut wait_stages = [0 as VkFlags; INLINE_SEMS];
            for (i, &(s, v, st)) in wait_sems.iter().enumerate() {
                wait_handles[i] = s;
                wait_vals[i] = v;
                wait_stages[i] = st;
            }
            let mut sig_handles = [VK_NULL_HANDLE; INLINE_SEMS];
            let mut sig_vals = [0u64; INLINE_SEMS];
            for (i, &(s, v)) in signal_sems.iter().enumerate() {
                sig_handles[i] = s;
                sig_vals[i] = v;
            }
            let tl_info = VkTimelineSemaphoreSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                p_next: ptr::null(),
                wait_semaphore_value_count: wait_sems.len() as u32,
                p_wait_semaphore_values: if wait_sems.is_empty() {
                    ptr::null()
                } else {
                    wait_vals.as_ptr()
                },
                signal_semaphore_value_count: signal_sems.len() as u32,
                p_signal_semaphore_values: if signal_sems.is_empty() {
                    ptr::null()
                } else {
                    sig_vals.as_ptr()
                },
            };
            let submit = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: (&raw const tl_info).cast(),
                wait_semaphore_count: wait_sems.len() as u32,
                p_wait_semaphores: if wait_sems.is_empty() {
                    ptr::null()
                } else {
                    wait_handles.as_ptr()
                },
                p_wait_dst_stage_mask: if wait_sems.is_empty() {
                    ptr::null()
                } else {
                    wait_stages.as_ptr()
                },
                command_buffer_count: 1,
                p_command_buffers: &cmd,
                signal_semaphore_count: signal_sems.len() as u32,
                p_signal_semaphores: if signal_sems.is_empty() {
                    ptr::null()
                } else {
                    sig_handles.as_ptr()
                },
            };
            unsafe { (self.device_fns.queue_submit)(queue, 1, &submit, VK_NULL_HANDLE) }
        } else {
            let wait_handles: Vec<VkSemaphore> = wait_sems.iter().map(|&(s, _, _)| s).collect();
            let wait_vals: Vec<u64> = wait_sems.iter().map(|&(_, v, _)| v).collect();
            let wait_stages: Vec<VkFlags> = wait_sems.iter().map(|&(_, _, st)| st).collect();
            let sig_handles: Vec<VkSemaphore> = signal_sems.iter().map(|&(s, _)| s).collect();
            let sig_vals: Vec<u64> = signal_sems.iter().map(|&(_, v)| v).collect();

            let tl_info = VkTimelineSemaphoreSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                p_next: ptr::null(),
                wait_semaphore_value_count: wait_vals.len() as u32,
                p_wait_semaphore_values: if wait_vals.is_empty() {
                    ptr::null()
                } else {
                    wait_vals.as_ptr()
                },
                signal_semaphore_value_count: sig_vals.len() as u32,
                p_signal_semaphore_values: if sig_vals.is_empty() {
                    ptr::null()
                } else {
                    sig_vals.as_ptr()
                },
            };
            let submit = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: (&raw const tl_info).cast(),
                wait_semaphore_count: wait_handles.len() as u32,
                p_wait_semaphores: if wait_handles.is_empty() {
                    ptr::null()
                } else {
                    wait_handles.as_ptr()
                },
                p_wait_dst_stage_mask: if wait_stages.is_empty() {
                    ptr::null()
                } else {
                    wait_stages.as_ptr()
                },
                command_buffer_count: 1,
                p_command_buffers: &cmd,
                signal_semaphore_count: sig_handles.len() as u32,
                p_signal_semaphores: if sig_handles.is_empty() {
                    ptr::null()
                } else {
                    sig_handles.as_ptr()
                },
            };
            unsafe { (self.device_fns.queue_submit)(queue, 1, &submit, VK_NULL_HANDLE) }
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkQueueSubmit(timeline) failed: {res}"),
            ));
        }
        Ok(())
    }

    pub(crate) fn submit_and_wait(&self, cmd: VkCommandBuffer) -> Result<(), AlError> {
        let res = unsafe { (self.device_fns.end_command_buffer)(cmd) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkEndCommandBuffer failed: {res}"),
            ));
        }
        let fence_info = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = VK_NULL_HANDLE;
        let res = unsafe {
            (self.device_fns.create_fence)(self.device, &fence_info, ptr::null(), &mut fence)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkCreateFence failed: {res}"),
            ));
        }

        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        let sub_res =
            unsafe { (self.device_fns.queue_submit)(self.graphics_queue, 1, &submit, fence) };
        let wait_res = if sub_res == VK_SUCCESS {
            unsafe { (self.device_fns.wait_for_fences)(self.device, 1, &fence, VK_TRUE, u64::MAX) }
        } else {
            sub_res
        };
        unsafe { (self.device_fns.destroy_fence)(self.device, fence, ptr::null()) };
        if wait_res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("Vulkan queue submit/wait failed: {wait_res}"),
            ));
        }
        Ok(())
    }

    /// Executes `oracle_clear_color` genuinely on the physical GPU via `vkCmdClearColorImage`,
    /// copies back through a `HOST_CACHED` `Readback` staging buffer (enforcing the allocator's
    /// readback cap), and hashes the GPU-produced `64x64 RGBA8` framebuffer.
    pub fn execute_oracle_clear_color(
        &mut self,
        allocator: &mut GpuResourceAllocator,
        recorder: Option<&FlightRecorder>,
    ) -> Result<OracleFrameOutput, AlError> {
        let start = Instant::now();
        let w = ORACLE_TARGET_SIZE;
        let h = ORACLE_TARGET_SIZE;
        self.retire_pending_draw()?;
        let mut draw = OracleDraw::default();
        let exec_res = (|| -> Result<Vec<u8>, AlError> {
            let image = draw.image(
                self,
                w,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT
                    | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                    | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            )?;
            let cmd = draw.begin(self)?;
            let range = VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };

            let to_dst = VkImageMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: 0,
                dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: range,
            };
            // SAFETY: the new color image covers this single mip and layer.
            unsafe {
                (self.device_fns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    1,
                    &to_dst,
                );
            }

            let clear = VkClearColorValue {
                float32: [0.2, 0.4, 0.8, 1.0],
            };
            // SAFETY: the image now has the transfer destination layout and usage.
            unsafe {
                (self.device_fns.cmd_clear_color_image)(
                    cmd,
                    image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    &clear,
                    1,
                    &range,
                );
            }

            let to_src = VkImageMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            };
            // SAFETY: make the clear visible to the following transfer on this queue.
            unsafe {
                (self.device_fns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    1,
                    &to_src,
                );
            }

            draw.readback(self, image, allocator, recorder)
        })();
        let stats = draw.finish(self);
        let fb = exec_res?;
        let hash = fnv1a_64(&fb);
        let hash_hex = format!("0x{hash:016x}");
        let sha_hex = sha256_hex(&fb);

        if let Some(rec) = recorder {
            let wall_us = start.elapsed().as_micros().max(1) as u64;
            stats.record(rec, wall_us);
            rec.record_visual_hash("vulkan_oracle_clear_color", 0, &hash_hex);
            let mut fields = BTreeMap::new();
            fields.insert(
                "backend".to_owned(),
                TelemetryValue::Str("vulkan".to_owned()),
            );
            fields.insert(
                "fnv1a_64_hex".to_owned(),
                TelemetryValue::Str(hash_hex.clone()),
            );
            fields.insert(
                "sha256_hex".to_owned(),
                TelemetryValue::Str(sha_hex.clone()),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "vulkan.oracle_frame",
                Some(wall_us),
                format!(
                    "Live Vulkan GPU `oracle_clear_color` (64x64) hash={hash_hex} sha256={}",
                    &sha_hex[..16]
                ),
                fields,
            );
        }

        Ok(OracleFrameOutput {
            scene: "oracle_clear_color".to_owned(),
            frame_index: 0,
            width: w,
            height: h,
            framebuffer_rgba8: fb,
            fnv1a_64: hash,
            fnv1a_64_hex: hash_hex,
            sha256_hex: sha_hex,
            draw_calls: 0,
            barriers: 2,
        })
    }

    /// Executes `oracle_gradient_triangle` genuinely on the physical GPU using Vulkan 1.3
    /// dynamic rendering (`vkCmdBeginRendering`), a graphics pipeline with original SPIR-V 1.3
    /// shaders, hardware back-face culling, and scissor `(4,4,56,56)`, followed by `HOST_CACHED`
    /// readback.
    pub fn execute_oracle_gradient_triangle(
        &mut self,
        allocator: &mut GpuResourceAllocator,
        recorder: Option<&FlightRecorder>,
    ) -> Result<OracleFrameOutput, AlError> {
        self.execute_oracle_draw(false, allocator, recorder)
    }

    /// Upload and sample the canonical RGBA8 checkerboard in a live indexed draw.
    pub fn execute_oracle_textured_quad(
        &mut self,
        allocator: &mut GpuResourceAllocator,
        recorder: Option<&FlightRecorder>,
    ) -> Result<OracleFrameOutput, AlError> {
        self.execute_oracle_draw(true, allocator, recorder)
    }

    fn execute_oracle_draw(
        &mut self,
        textured: bool,
        allocator: &mut GpuResourceAllocator,
        recorder: Option<&FlightRecorder>,
    ) -> Result<OracleFrameOutput, AlError> {
        if !self.dynamic_rendering_enabled {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan",
                "dynamicRendering not supported on selected Vulkan device",
            ));
        }

        let start = Instant::now();
        let w = ORACLE_TARGET_SIZE;
        let h = ORACLE_TARGET_SIZE;
        self.retire_pending_draw()?;

        let (label, frame_index) = if textured {
            ("oracle_textured_quad", 2)
        } else {
            ("oracle_gradient_triangle", 1)
        };

        let vert_spv = build_oracle_triangle_vert_spv();
        let frag_spv = build_oracle_fragment_spv(textured);

        let mut draw = OracleDraw::default();
        let exec_res = (|| -> Result<Vec<u8>, AlError> {
            let image = draw.image(
                self,
                w,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            )?;
            let image_view = draw.view(self, image)?;
            if textured {
                draw.prepare_texture(self)?;
            }
            let scene = geometry(draw.texture.as_ref().map(|t| t.image))?;
            let packed = scene.packed();
            let bytes = packed.len() as VkDeviceSize;
            let staging = draw.upload(self, &packed)?;
            let (mesh, _) = draw.buffer(
                self,
                bytes,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT
                    | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
                    | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            )?;
            let vert_mod = draw.shader(self, &vert_spv)?;
            let frag_mod = draw.shader(self, &frag_spv)?;

            let mut pipe_layout = VK_NULL_HANDLE;
            let layout_info = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: u32::from(textured),
                p_set_layouts: draw.texture.as_ref().map_or(ptr::null(), |t| &t.layout),
                push_constant_range_count: 0,
                p_push_constant_ranges: ptr::null(),
            };
            // SAFETY: the optional set layout is live and stable through this call.
            if unsafe {
                (self.device_fns.create_pipeline_layout)(
                    self.device,
                    &layout_info,
                    ptr::null(),
                    &mut pipe_layout,
                )
            } != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::vulkan",
                    "vkCreatePipelineLayout failed",
                ));
            }

            draw.layout = pipe_layout;
            let entry = b"main\0";
            let stages = [
                VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_VERTEX_BIT,
                    module: vert_mod,
                    p_name: entry.as_ptr(),
                    p_specialization_info: ptr::null(),
                },
                VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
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
                stride: size_of::<GpuVertex>() as u32,
                input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
            };
            let attr_descs = [
                VkVertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: VK_FORMAT_R32G32_SFLOAT,
                    offset: 0,
                },
                VkVertexInputAttributeDescription {
                    location: 1,
                    binding: 0,
                    format: VK_FORMAT_R32G32B32A32_SFLOAT,
                    offset: 8,
                },
            ];
            let vertex_input = VkPipelineVertexInputStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                vertex_binding_description_count: 1,
                p_vertex_binding_descriptions: &binding_desc,
                vertex_attribute_description_count: 2,
                p_vertex_attribute_descriptions: attr_descs.as_ptr(),
            };
            let input_assembly = VkPipelineInputAssemblyStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                primitive_restart_enable: VK_FALSE,
            };
            let viewport_state = VkPipelineViewportStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                viewport_count: 1,
                p_viewports: ptr::null(),
                scissor_count: 1,
                p_scissors: ptr::null(),
            };
            let raster = VkPipelineRasterizationStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                depth_clamp_enable: VK_FALSE,
                rasterizer_discard_enable: VK_FALSE,
                polygon_mode: VK_POLYGON_MODE_FILL,
                cull_mode: if textured {
                    VK_CULL_MODE_NONE
                } else {
                    VK_CULL_MODE_BACK_BIT
                },
                front_face: VK_FRONT_FACE_COUNTER_CLOCKWISE,
                depth_bias_enable: VK_FALSE,
                depth_bias_constant_factor: 0.0,
                depth_bias_clamp: 0.0,
                depth_bias_slope_factor: 0.0,
                line_width: 1.0,
            };
            let multisample = VkPipelineMultisampleStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                rasterization_samples: VK_SAMPLE_COUNT_1_BIT,
                sample_shading_enable: VK_FALSE,
                min_sample_shading: 1.0,
                p_sample_mask: ptr::null(),
                alpha_to_coverage_enable: VK_FALSE,
                alpha_to_one_enable: VK_FALSE,
            };
            let blend_attach = VkPipelineColorBlendAttachmentState {
                blend_enable: VK_FALSE,
                src_color_blend_factor: 1,
                dst_color_blend_factor: 0,
                color_blend_op: 0,
                src_alpha_blend_factor: 1,
                dst_alpha_blend_factor: 0,
                alpha_blend_op: 0,
                color_write_mask: VK_COLOR_COMPONENT_ALL,
            };
            let blend_state = VkPipelineColorBlendStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                logic_op_enable: VK_FALSE,
                logic_op: 0,
                attachment_count: 1,
                p_attachments: &blend_attach,
                blend_constants: [0.0; 4],
            };
            let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
            let dyn_state_info = VkPipelineDynamicStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                dynamic_state_count: 2,
                p_dynamic_states: dyn_states.as_ptr(),
            };
            let color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
            let dyn_ren_info = VkPipelineRenderingCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                p_next: ptr::null(),
                view_mask: 0,
                color_attachment_count: 1,
                p_color_attachment_formats: &color_fmt,
                depth_attachment_format: 0,
                stencil_attachment_format: 0,
            };
            let pipe_info = VkGraphicsPipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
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
                p_depth_stencil_state: ptr::null(),
                p_color_blend_state: &blend_state,
                p_dynamic_state: &dyn_state_info,
                layout: pipe_layout,
                render_pass: VK_NULL_HANDLE,
                subpass: 0,
                base_pipeline_handle: VK_NULL_HANDLE,
                base_pipeline_index: -1,
            };
            let mut pipeline = VK_NULL_HANDLE;
            // SAFETY: shader modules, layout and all pointed-to state live through creation.
            let p_res = unsafe {
                (self.device_fns.create_graphics_pipelines)(
                    self.device,
                    VK_NULL_HANDLE,
                    1,
                    &pipe_info,
                    ptr::null(),
                    &mut pipeline,
                )
            };
            if p_res != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::vulkan",
                    format!("vkCreateGraphicsPipelines failed: {p_res}"),
                ));
            }

            draw.pipeline = pipeline;
            let cmd = draw.begin(self)?;

            if let Some(texture) = &draw.texture {
                texture.record(self, cmd, pipe_layout);
            }

            // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdCopyBuffer.html
            // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkBufferCopy.html
            // SAFETY: distinct live transfer buffers, both sized to the full packed range.
            unsafe {
                (self.device_fns.cmd_copy_buffer)(cmd, staging, mesh, 1, &[0, 0, bytes]);
            }
            // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkBufferMemoryBarrier.html
            let mesh_barrier = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: mesh,
                offset: 0,
                size: bytes,
            };
            let to_color = VkImageMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: 0,
                dst_access_mask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            };
            // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdPipelineBarrier.html
            // SAFETY: one buffer and one image on this queue. Vertex input covers both reads.
            unsafe {
                (self.device_fns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_VERTEX_INPUT_BIT
                        | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    0,
                    0,
                    ptr::null(),
                    1,
                    &mesh_barrier,
                    1,
                    &to_color,
                );
            }

            let color_attach = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                p_next: ptr::null(),
                image_view,
                image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                resolve_mode: 0,
                resolve_image_view: VK_NULL_HANDLE,
                resolve_image_layout: 0,
                load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                clear_value: VkClearValue {
                    color: VkClearColorValue {
                        float32: scene.clear,
                    },
                },
            };
            let ren_info = VkRenderingInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_INFO,
                p_next: ptr::null(),
                flags: 0,
                render_area: VkRect2D {
                    offset: [0, 0],
                    extent: [w, h],
                },
                layer_count: 1,
                view_mask: 0,
                color_attachment_count: 1,
                p_color_attachments: &color_attach,
                p_depth_attachment: ptr::null(),
                p_stencil_attachment: ptr::null(),
            };
            let vp = VkViewport {
                x: 0.0,
                y: 0.0,
                width: w as f32,
                height: h as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let scissor = scene.scissor;
            // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdBindVertexBuffers.html
            // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdBindIndexBuffer.html
            let ib_offset = oracle_draw::Geometry::INDEX_OFFSET as VkDeviceSize;

            // SAFETY: the bound pipeline matches the attachment and descriptors.
            // Both draw patterns stay within the six uploaded indices and vertices.
            unsafe {
                (self.device_fns.cmd_begin_rendering)(cmd, &ren_info);
                (self.device_fns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                (self.device_fns.cmd_set_viewport)(cmd, 0, 1, &vp);
                (self.device_fns.cmd_set_scissor)(cmd, 0, 1, &scissor);
                (self.device_fns.cmd_bind_vertex_buffers)(cmd, 0, 1, &mesh, &0);
                (self.device_fns.cmd_bind_index_buffer)(cmd, mesh, ib_offset, VK_INDEX_TYPE_UINT16);
                if textured {
                    (self.device_fns.cmd_draw_indexed)(cmd, 6, 1, 0, 0, 0);
                } else {
                    (self.device_fns.cmd_draw_indexed)(cmd, 3, 1, 0, 0, 0);
                    (self.device_fns.cmd_draw_indexed)(cmd, 3, 1, 3, 0, 0);
                }
                (self.device_fns.cmd_end_rendering)(cmd);
            }

            let to_src = VkImageMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                old_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            };
            // SAFETY: rendering ended and this barrier covers the full target.
            unsafe {
                (self.device_fns.cmd_pipeline_barrier)(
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
            }

            draw.readback(self, image, allocator, recorder)
        })();
        let stats = draw.finish(self);
        let fb = exec_res?;
        let hash = fnv1a_64(&fb);
        let hash_hex = format!("0x{hash:016x}");
        let sha_hex = sha256_hex(&fb);

        if let Some(rec) = recorder {
            let wall_us = start.elapsed().as_micros().max(1) as u64;
            stats.record(rec, wall_us);
            rec.record_pso_activity(1, 0, 1);
            rec.record_visual_hash(&format!("vulkan_{label}"), frame_index, &hash_hex);
            let mut fields = BTreeMap::new();
            fields.insert(
                "backend".to_owned(),
                TelemetryValue::Str("vulkan".to_owned()),
            );
            fields.insert(
                "fnv1a_64_hex".to_owned(),
                TelemetryValue::Str(hash_hex.clone()),
            );
            fields.insert(
                "sha256_hex".to_owned(),
                TelemetryValue::Str(sha_hex.clone()),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "vulkan.oracle_frame",
                Some(wall_us),
                format!(
                    "Live Vulkan GPU `{label}` (64x64) hash={hash_hex} sha256={}",
                    &sha_hex[..16]
                ),
                fields,
            );
        }

        Ok(OracleFrameOutput {
            scene: label.to_owned(),
            frame_index,
            width: w,
            height: h,
            framebuffer_rgba8: fb,
            fnv1a_64: hash,
            fnv1a_64_hex: hash_hex,
            sha256_hex: sha_hex,
            draw_calls: if textured { 1 } else { 2 },
            barriers: if textured { 4 } else { 2 },
        })
    }
}

impl GraphicsDevice for VulkanDevice {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn capabilities(&self) -> &RhiCapabilities {
        &self.caps
    }

    fn query_memory_budget(&self) -> Result<MemoryBudgetSnapshot, AlError> {
        if !self.adapter_info.capabilities.memory_budget {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan",
                "VK_EXT_memory_budget is not supported on this physical device",
            ));
        }

        let mut budget_props: VkPhysicalDeviceMemoryBudgetPropertiesEXT = unsafe { zeroed() };
        budget_props.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;

        let mut mem_props2: VkPhysicalDeviceMemoryProperties2 = unsafe { zeroed() };
        mem_props2.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        mem_props2.p_next = (&raw mut budget_props).cast();
        unsafe {
            (self.instance_fns.get_physical_device_memory_properties2)(
                self.physical_device,
                &mut mem_props2,
            );
        }

        let heap_count =
            (mem_props2.memory_properties.memory_heap_count as usize).min(VK_MAX_MEMORY_HEAPS);
        let mut device_local_heaps = [(0u64, 0u64); VK_MAX_MEMORY_HEAPS];
        let mut device_local_count = 0usize;
        for i in 0..heap_count {
            let heap = &mem_props2.memory_properties.memory_heaps[i];
            if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 {
                device_local_heaps[device_local_count] =
                    (budget_props.heap_budget[i], budget_props.heap_usage[i]);
                device_local_count += 1;
            }
        }
        let (budget_bytes, used_bytes) =
            aggregate_device_local_heaps(&device_local_heaps[..device_local_count]);

        let timestamp_ns = monotonic_budget_timestamp_ns();

        Ok(MemoryBudgetSnapshot {
            used_bytes,
            budget_bytes,
            external_process_bytes: 0,
            timestamp_ns,
        })
    }

    fn create_command_queue(
        &mut self,
        desc: CommandQueueDesc,
    ) -> Result<CommandQueueHandle, AlError> {
        let _backing_queue = match desc.kind {
            CommandQueueKind::Copy => self.async_transfer_queue,
            CommandQueueKind::Direct | CommandQueueKind::Compute => self.graphics_queue,
        };
        let id = self.next_queue_id;
        self.next_queue_id += 1;
        self.queues.insert(id, desc);
        Ok(CommandQueueHandle(id))
    }

    fn create_fence(&mut self, initial_value: u64) -> Result<FenceHandle, AlError> {
        if !self.adapter_info.capabilities.timeline_semaphore {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan",
                "timeline_semaphore is not supported on this device",
            ));
        }

        let type_info = VkSemaphoreTypeCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            p_next: ptr::null(),
            semaphore_type: VK_SEMAPHORE_TYPE_TIMELINE,
            initial_value,
        };
        let sem_info = VkSemaphoreCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            p_next: (&raw const type_info).cast(),
            flags: 0,
        };
        let mut sem: VkSemaphore = VK_NULL_HANDLE;
        let res = unsafe {
            (self.device_fns.create_semaphore)(self.device, &sem_info, ptr::null(), &mut sem)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkCreateSemaphore(timeline) failed: {res}"),
            ));
        }
        let id = self.next_fence_id;
        self.next_fence_id += 1;
        self.fences.insert(id, sem);
        Ok(FenceHandle(id))
    }

    fn signal_fence(&mut self, fence: FenceHandle, value: u64) -> Result<(), AlError> {
        let &sem = self.fences.get(&fence.0).ok_or_else(|| {
            AlError::invalid_input("rhi::vulkan", format!("unknown fence handle {}", fence.0))
        })?;
        let sig_info = VkSemaphoreSignalInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            p_next: ptr::null(),
            semaphore: sem,
            value,
        };
        let res = unsafe { (self.device_fns.signal_semaphore)(self.device, &sig_info) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkSignalSemaphore failed: {res}"),
            ));
        }
        Ok(())
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        // A timed-out driver may still be using the device. If a final poll
        // fails, leave it to process teardown rather than freeing live objects
        // or turning a bounded draw into an unbounded vkDeviceWaitIdle.
        // A lost device still requires destruction once the draw has retired.
        let _ = self.retire_pending_draw();
        if self.pending_draw.is_some() {
            return;
        }
        unsafe {
            let _ = (self.device_fns.device_wait_idle)(self.device);
            let _ = (self.device_fns.queue_wait_idle)(self.graphics_queue);
            let _ = (self.device_fns.queue_wait_idle)(self.async_compute_queue);
            for &sem in self.fences.values() {
                (self.device_fns.destroy_semaphore)(self.device, sem, ptr::null());
            }
            if self.compute_command_pool != VK_NULL_HANDLE {
                (self.device_fns.destroy_command_pool)(
                    self.device,
                    self.compute_command_pool,
                    ptr::null(),
                );
            }
            if self.command_pool != VK_NULL_HANDLE {
                (self.device_fns.destroy_command_pool)(self.device, self.command_pool, ptr::null());
            }
            (self.device_fns.destroy_device)(self.device, ptr::null());
            (self.instance_fns.destroy_instance)(self.instance, ptr::null());
        }
    }
}

// ============================================================================
// Original Minimal SPIR-V 1.3 Shader Modules (from Khronos SPIR-V Unified Spec)
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
// ============================================================================

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_3: u32 = 0x0001_0300;

struct SpirvEmitter {
    words: Vec<u32>,
    next_id: u32,
}

impl SpirvEmitter {
    fn new() -> Self {
        Self {
            // 5-word SPIR-V header: magic, version, generator, bound (patched in finish), schema.
            words: vec![SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let v = self.next_id;
        self.next_id += 1;
        v
    }

    fn emit(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Original SPIR-V 1.3 vertex shader passing `location 0` NDC `vec2` and `location 1` `vec4` color.
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
#[must_use]
pub fn build_oracle_triangle_vert_spv() -> Vec<u32> {
    let mut s = SpirvEmitter::new();
    let main_id = s.id();
    let gl_pv_var = s.id();
    let in_pos_var = s.id();
    let in_col_var = s.id();
    let out_col_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v2f32 = s.id();
    let t_v4f32 = s.id();
    let t_pv_struct = s.id();
    let t_ptr_out_pv = s.id();
    let t_ptr_out_v4 = s.id();
    let t_ptr_in_v2 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_i32 = s.id();

    let c_f32_0 = s.id();
    let c_f32_1 = s.id();
    let c_i32_0 = s.id();

    let label_id = s.id();
    let load_pos = s.id();
    let x_id = s.id();
    let y_id = s.id();
    let pos4_id = s.id();
    let pv_ptr = s.id();
    let load_col = s.id();

    // OpCapability Shader (17), OpMemoryModel Logical GLSL450 (14)
    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    // OpEntryPoint Vertex (0) %main "main" interface...
    s.emit(
        15,
        &[
            0,
            main_id,
            u32::from_le_bytes(*b"main"),
            0,
            gl_pv_var,
            in_pos_var,
            in_col_var,
            out_col_var,
        ],
    );

    // Decorations: Block(2), BuiltIn(11) Position(0), Location(30)
    s.emit(71, &[t_pv_struct, 2]);
    s.emit(72, &[t_pv_struct, 0, 11, 0]);
    s.emit(71, &[in_pos_var, 30, 0]);
    s.emit(71, &[in_col_var, 30, 1]);
    s.emit(71, &[out_col_var, 30, 0]);

    // Types
    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2f32, t_f32, 2]);
    s.emit(23, &[t_v4f32, t_f32, 4]);
    s.emit(30, &[t_pv_struct, t_v4f32]);
    s.emit(32, &[t_ptr_out_pv, 3, t_pv_struct]); // Output = 3
    s.emit(32, &[t_ptr_out_v4, 3, t_v4f32]);
    s.emit(32, &[t_ptr_in_v2, 1, t_v2f32]); // Input = 1
    s.emit(32, &[t_ptr_in_v4, 1, t_v4f32]);
    s.emit(21, &[t_i32, 32, 1]);

    // Constants
    s.emit(43, &[t_f32, c_f32_0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, c_f32_1, 1.0f32.to_bits()]);
    s.emit(43, &[t_i32, c_i32_0, 0]);

    // Interface variables
    s.emit(59, &[t_ptr_out_pv, gl_pv_var, 3]);
    s.emit(59, &[t_ptr_in_v2, in_pos_var, 1]);
    s.emit(59, &[t_ptr_in_v4, in_col_var, 1]);
    s.emit(59, &[t_ptr_out_v4, out_col_var, 3]);

    // Function body
    s.emit(54, &[t_void, main_id, 0, t_fn]);
    s.emit(248, &[label_id]);
    s.emit(61, &[t_v2f32, load_pos, in_pos_var]);
    s.emit(81, &[t_f32, x_id, load_pos, 0]);
    s.emit(81, &[t_f32, y_id, load_pos, 1]);
    s.emit(80, &[t_v4f32, pos4_id, x_id, y_id, c_f32_0, c_f32_1]);
    s.emit(65, &[t_ptr_out_v4, pv_ptr, gl_pv_var, c_i32_0]);
    s.emit(62, &[pv_ptr, pos4_id]);
    s.emit(61, &[t_v4f32, load_col, in_col_var]);
    s.emit(62, &[out_col_var, load_col]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Original SPIR-V 1.3 fragment shader forwarding `location 0` `vec4` color to `location 0`.
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
#[must_use]
pub fn build_oracle_triangle_frag_spv() -> Vec<u32> {
    build_oracle_fragment_spv(false)
}

// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
// With a texture, sample set 0 binding 0 at the interpolated location 0 xy.
fn build_oracle_fragment_spv(textured: bool) -> Vec<u32> {
    let mut s = SpirvEmitter::new();
    let main_id = s.id();
    let in_col_var = s.id();
    let out_col_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v4f32 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();

    let label_id = s.id();
    let load_col = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    // OpEntryPoint Fragment (4) %main "main"
    s.emit(
        15,
        &[
            4,
            main_id,
            u32::from_le_bytes(*b"main"),
            0,
            in_col_var,
            out_col_var,
        ],
    );
    // OpExecutionMode %main OriginUpperLeft (7)
    s.emit(16, &[main_id, 7]);

    s.emit(71, &[in_col_var, 30, 0]);
    s.emit(71, &[out_col_var, 30, 0]);

    let texture = textured.then(|| s.id());
    if let Some(var) = texture {
        s.emit(71, &[var, 34, 0]); // DescriptorSet 0
        s.emit(71, &[var, 33, 0]); // Binding 0
    }

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v4f32, t_f32, 4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4f32]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4f32]);

    let sample = texture.map(|var| {
        let vec2 = s.id();
        let image = s.id();
        let sampled = s.id();
        let uniform = s.id();
        s.emit(23, &[vec2, t_f32, 2]);
        s.emit(25, &[image, t_f32, 1, 0, 0, 0, 1, 0]); // OpTypeImage 2D
        s.emit(27, &[sampled, image]); // OpTypeSampledImage
        s.emit(32, &[uniform, 0, sampled]); // UniformConstant
        s.emit(59, &[uniform, var, 0]);
        (var, vec2, sampled)
    });
    s.emit(59, &[t_ptr_in_v4, in_col_var, 1]);
    s.emit(59, &[t_ptr_out_v4, out_col_var, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    s.emit(248, &[label_id]);
    s.emit(61, &[t_v4f32, load_col, in_col_var]);
    let value = if let Some((var, vec2, sampled)) = sample {
        let uv = s.id();
        let sampler = s.id();
        let color = s.id();
        s.emit(79, &[vec2, uv, load_col, load_col, 0, 1]); // OpVectorShuffle
        s.emit(61, &[sampled, sampler, var]);
        s.emit(87, &[t_v4f32, color, sampler, uv]); // OpImageSampleImplicitLod
        color
    } else {
        load_col
    };
    s.emit(62, &[out_col_var, value]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkPhysicalDeviceVulkan11Features.html
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn vulkan11_features_abi_64() {
        use std::mem::{offset_of, size_of};
        type Features = VkPhysicalDeviceVulkan11Features;

        // 16-byte header precedes 12 VkBool32 fields.
        assert_eq!(size_of::<Features>(), 64);
        assert_eq!(offset_of!(Features, storage_buffer_16bit_access), 16);
        assert_eq!(
            offset_of!(Features, uniform_and_storage_buffer_16bit_access),
            20
        );
        assert_eq!(offset_of!(Features, storage_push_constant_16), 24);
        assert_eq!(offset_of!(Features, storage_input_output_16), 28);
        assert_eq!(offset_of!(Features, multiview), 32);
        assert_eq!(offset_of!(Features, shader_draw_parameters), 60);
    }

    // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceVulkan12Features.html
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn vulkan12_features_abi_64() {
        use std::mem::{offset_of, size_of};
        type Features = VkPhysicalDeviceVulkan12Features;

        // The 16-byte header precedes 47 VkBool32 fields and 4 bytes of tail padding.
        assert_eq!(size_of::<Features>(), 208);
        assert_eq!(offset_of!(Features, shader_buffer_int64_atomics), 36);
        assert_eq!(offset_of!(Features, shader_shared_int64_atomics), 40);
        assert_eq!(offset_of!(Features, descriptor_indexing), 52);
        assert_eq!(
            offset_of!(
                Features,
                shader_uniform_texel_buffer_array_non_uniform_indexing
            ),
            88
        );
        assert_eq!(
            offset_of!(
                Features,
                shader_storage_texel_buffer_array_non_uniform_indexing
            ),
            92
        );
        assert_eq!(
            offset_of!(Features, descriptor_binding_sampled_image_update_after_bind),
            100
        );
        assert_eq!(
            offset_of!(Features, descriptor_binding_partially_bound),
            124
        );
        assert_eq!(offset_of!(Features, runtime_descriptor_array), 132);
        assert_eq!(offset_of!(Features, timeline_semaphore), 164);
        assert_eq!(offset_of!(Features, buffer_device_address), 168);
        assert_eq!(offset_of!(Features, subgroup_broadcast_dynamic_id), 200);
    }

    fn select_adapter(
        target: AdapterTarget,
        adapters: impl Iterator<Item = AdapterFeatures>,
    ) -> Option<usize> {
        initialize_adapter(target, adapters, Ok).ok()
    }

    const INTEGRATED: AdapterFeatures = AdapterFeatures {
        hardware: true,
        baseline: true,
        dynamic_rendering: true,
        memory_budget: true,
        discrete: false,
        api_version_minor: 3,
        local_bytes: 4096,
    };

    #[test]
    fn m2_retries_initialization_only_and_stops_at_first_success() {
        let discrete = AdapterFeatures {
            discrete: true,
            ..INTEGRATED
        };
        let second = AdapterFeatures {
            local_bytes: 8192,
            ..INTEGRATED
        };
        let unsuitable = AdapterFeatures {
            memory_budget: false,
            local_bytes: 16384,
            ..discrete
        };
        let adapters = [INTEGRATED, second, discrete, unsuitable];
        let mut tried = Vec::new();
        let chosen = initialize_adapter(AdapterTarget::M2, adapters.into_iter(), |i| {
            tried.push(i);
            if i == 2 {
                return Err(AlError::invalid_input("test", "device creation failed"));
            }
            Ok(i)
        })
        .unwrap();
        assert_eq!(chosen, 1);
        assert_eq!(tried, [2, 1]);
        tried.clear();
        let err = initialize_adapter(AdapterTarget::M2, adapters.into_iter(), |i| {
            tried.push(i);
            Err::<(), _>(AlError::invalid_input("test", format!("failure {i}")))
        })
        .unwrap_err()
        .to_string();
        assert_eq!(tried, [2, 1, 0]);
        for i in tried.drain(..) {
            assert!(err.contains(&format!("failure {i}")));
        }
        let result = initialize_adapter(AdapterTarget::Best, adapters.into_iter(), |i| {
            tried.push(i);
            Err::<(), _>(AlError::invalid_input("test", "unchanged non-M2 failure"))
        });
        assert!(result.is_err());
        assert_eq!(tried, [3]);
    }

    #[test]
    fn best_adapter_keeps_api_priority_before_heap_size() {
        let modern = AdapterFeatures {
            discrete: true,
            baseline: false,
            ..INTEGRATED
        };
        let legacy = AdapterFeatures {
            api_version_minor: 2,
            local_bytes: 8192,
            ..modern
        };
        assert_eq!(
            select_adapter(AdapterTarget::Best, [modern, legacy].into_iter()),
            Some(0)
        );
    }

    #[test]
    fn best_adapter_keeps_baseline_priority_outside_m2() {
        let incompatible = AdapterFeatures {
            discrete: true,
            dynamic_rendering: false,
            ..INTEGRATED
        };
        let compatible = AdapterFeatures {
            hardware: false,
            ..INTEGRATED
        };
        let adapters = [incompatible, compatible];
        assert_eq!(
            select_adapter(AdapterTarget::Best, adapters.into_iter()),
            Some(1)
        );
        assert_eq!(
            select_adapter(AdapterTarget::M2, adapters.into_iter()),
            None
        );
    }

    #[test]
    fn m2_selection_skips_discrete_without_budget_only_for_m2() {
        let discrete = AdapterFeatures {
            discrete: true,
            memory_budget: false,
            ..INTEGRATED
        };
        let adapters = [discrete, INTEGRATED];
        assert_eq!(
            select_adapter(AdapterTarget::M2, adapters.into_iter()),
            Some(1)
        );
        assert_eq!(
            select_adapter(AdapterTarget::Best, adapters.into_iter()),
            Some(0)
        );
    }

    #[test]
    fn m2_selection_rejects_missing_requirements() {
        let adapters = [
            AdapterFeatures {
                hardware: false,
                ..INTEGRATED
            },
            AdapterFeatures {
                baseline: false,
                ..INTEGRATED
            },
            AdapterFeatures {
                dynamic_rendering: false,
                ..INTEGRATED
            },
            AdapterFeatures {
                memory_budget: false,
                ..INTEGRATED
            },
        ];
        assert_eq!(
            select_adapter(AdapterTarget::M2, adapters.into_iter()),
            None
        );
        assert_eq!(select_adapter(AdapterTarget::M2, std::iter::empty()), None);
    }

    #[test]
    fn m2_selection_prefers_discrete_then_larger_heap() {
        let discrete = AdapterFeatures {
            discrete: true,
            local_bytes: 2048,
            ..INTEGRATED
        };
        let smaller = AdapterFeatures {
            local_bytes: 1024,
            ..discrete
        };
        let adapters = [discrete, smaller, INTEGRATED];
        assert_eq!(
            select_adapter(AdapterTarget::M2, adapters.into_iter()),
            Some(0)
        );
    }

    fn validate_spirv_stream(words: &[u32]) {
        assert!(words.len() > 5);
        assert_eq!(words[0], SPIRV_MAGIC);
        assert_eq!(words[1], SPIRV_VERSION_1_3);
        assert!(words[3] > 1);
        let mut idx = 5usize;
        while idx < words.len() {
            let wc = (words[idx] >> 16) as usize;
            assert!(wc >= 1, "zero word-count SPIR-V opcode at {idx}");
            assert!(idx + wc <= words.len(), "truncated SPIR-V instruction");
            idx += wc;
        }
        assert_eq!(idx, words.len());
    }

    #[test]
    fn original_spirv_oracle_modules_have_valid_framing() {
        validate_spirv_stream(&build_oracle_triangle_vert_spv());
        validate_spirv_stream(&build_oracle_triangle_frag_spv());
        let quad = build_oracle_fragment_spv(true);
        validate_spirv_stream(&quad);
        assert!(quad.contains(&((5 << 16) | 87))); // OpImageSampleImplicitLod
    }

    #[test]
    fn vulkan_probe_handles_gpu_present_or_headless_gracefully() {
        let _gpu_guard = crate::gpu_test_lock();
        match enumerate_vulkan_adapters() {
            Ok(adapters) => {
                assert!(!adapters.is_empty());
                assert!(!adapters[0].device_name.is_empty());
            }
            Err(err) => {
                assert!(matches!(
                    err.kind(),
                    ErrorKind::Unsupported | ErrorKind::BackendFailure
                ));
            }
        }
    }

    #[test]
    fn select_memory_type_always_enforces_required_flags_on_preferred_pass() {
        let types = [
            VkMemoryType {
                property_flags: 0, // System RAM (neither device-local nor host-visible)
                heap_index: 0,
            },
            VkMemoryType {
                property_flags: VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                heap_index: 1,
            },
            VkMemoryType {
                property_flags: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                heap_index: 0,
            },
            VkMemoryType {
                property_flags: VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                    | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                heap_index: 0,
            },
        ];
        // preferred == 0 with required == DEVICE_LOCAL must select VRAM (1), never type 0.
        let (idx, flags) = VulkanDevice::select_memory_type(
            &types,
            0b1111,
            0,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )
        .expect("device-local type");
        assert_eq!(idx, 1);
        assert_ne!(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);

        // preferred omitting required bits must still require `preferred | required`.
        let (idx2, _) = VulkanDevice::select_memory_type(
            &types,
            0b1111,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )
        .expect("host-cached visible type");
        assert_eq!(idx2, 3);

        // If preferred | required is unavailable, fall back to required only.
        let (idx3, _) = VulkanDevice::select_memory_type(
            &types,
            0b0111, // exclude type 3
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )
        .expect("host-visible fallback");
        assert_eq!(idx3, 2);

        // If no type satisfies required, return None.
        assert!(VulkanDevice::select_memory_type(
            &types,
            0b0001,
            0,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )
        .is_none());
    }

    #[test]
    fn secondary_inheritance_rendering_abi_and_validation() {
        assert_eq!(VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, 41);
        assert_eq!(
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
            1_000_044_004
        );
        assert_eq!(VK_COMMAND_BUFFER_LEVEL_SECONDARY, 1);
        assert_eq!(VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT, 0x2);
        assert_eq!(VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT, 0x1);

        assert_eq!(std::mem::size_of::<VkCommandBufferInheritanceInfo>(), 56);
        assert_eq!(
            std::mem::offset_of!(VkCommandBufferInheritanceInfo, s_type),
            0
        );
        assert_eq!(
            std::mem::offset_of!(VkCommandBufferInheritanceInfo, p_next),
            8
        );
        assert_eq!(
            std::mem::offset_of!(VkCommandBufferInheritanceInfo, render_pass),
            16
        );
        assert_eq!(
            std::mem::offset_of!(VkCommandBufferInheritanceInfo, subpass),
            24
        );
        assert_eq!(
            std::mem::offset_of!(VkCommandBufferInheritanceInfo, framebuffer),
            32
        );
        assert_eq!(
            std::mem::offset_of!(VkCommandBufferInheritanceInfo, occlusion_query_enable),
            40
        );
        assert_eq!(
            std::mem::offset_of!(VkCommandBufferInheritanceInfo, query_flags),
            44
        );
        assert_eq!(
            std::mem::offset_of!(VkCommandBufferInheritanceInfo, pipeline_statistics),
            48
        );

        assert_eq!(
            std::mem::size_of::<VkCommandBufferInheritanceRenderingInfo>(),
            56
        );
        assert_eq!(
            std::mem::offset_of!(VkCommandBufferInheritanceRenderingInfo, s_type),
            0
        );
        assert_eq!(
            std::mem::offset_of!(VkCommandBufferInheritanceRenderingInfo, p_next),
            8
        );
        assert_eq!(
            std::mem::offset_of!(VkCommandBufferInheritanceRenderingInfo, flags),
            16
        );
        assert_eq!(
            std::mem::offset_of!(VkCommandBufferInheritanceRenderingInfo, view_mask),
            20
        );
        assert_eq!(
            std::mem::offset_of!(
                VkCommandBufferInheritanceRenderingInfo,
                color_attachment_count
            ),
            24
        );
        assert_eq!(
            std::mem::offset_of!(
                VkCommandBufferInheritanceRenderingInfo,
                p_color_attachment_formats
            ),
            32
        );
        assert_eq!(
            std::mem::offset_of!(
                VkCommandBufferInheritanceRenderingInfo,
                depth_attachment_format
            ),
            40
        );
        assert_eq!(
            std::mem::offset_of!(
                VkCommandBufferInheritanceRenderingInfo,
                stencil_attachment_format
            ),
            44
        );
        assert_eq!(
            std::mem::offset_of!(
                VkCommandBufferInheritanceRenderingInfo,
                rasterization_samples
            ),
            48
        );

        assert!(VulkanDevice::validate_secondary_inheritance_rendering(&[37], 0, 0, 1).is_ok());
        assert!(VulkanDevice::validate_secondary_inheritance_rendering(&[37], 130, 130, 4).is_ok());
        assert!(VulkanDevice::validate_secondary_inheritance_rendering(&[], 126, 0, 1).is_ok());
        assert!(VulkanDevice::validate_secondary_inheritance_rendering(&[37], 0, 0, 0).is_err());
        assert!(VulkanDevice::validate_secondary_inheritance_rendering(&[37], 0, 0, 3).is_err());
        assert!(VulkanDevice::validate_secondary_inheritance_rendering(&[37; 9], 0, 0, 1).is_err());
        assert!(
            VulkanDevice::validate_secondary_inheritance_rendering(&[37], 126, 130, 1).is_err()
        );
    }

    #[test]
    fn entry311_compute_shader_derivatives_features_abi_layout() {
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR,
            1_000_201_000
        );
        assert_eq!(
            std::mem::size_of::<VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR>(),
            24
        );
        assert_eq!(
            std::mem::align_of::<VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR>(),
            8
        );
        assert_eq!(
            std::mem::offset_of!(VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR, s_type),
            0
        );
        assert_eq!(
            std::mem::offset_of!(VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR, p_next),
            8
        );
        assert_eq!(
            std::mem::offset_of!(
                VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR,
                compute_derivative_group_quads
            ),
            16
        );
        assert_eq!(
            std::mem::offset_of!(
                VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR,
                compute_derivative_group_linear
            ),
            20
        );
    }

    #[test]
    fn entry313_dynamic_viewport_scissor_with_count_enum_values() {
        // Core Vulkan 1.0 dynamic states.
        assert_eq!(VK_DYNAMIC_STATE_VIEWPORT, 0);
        assert_eq!(VK_DYNAMIC_STATE_SCISSOR, 1);
        assert_eq!(VK_DYNAMIC_STATE_LINE_WIDTH, 2);
        assert_eq!(VK_DYNAMIC_STATE_DEPTH_BIAS, 3);
        assert_eq!(VK_DYNAMIC_STATE_BLEND_CONSTANTS, 4);
        assert_eq!(VK_DYNAMIC_STATE_DEPTH_BOUNDS, 5);
        assert_eq!(VK_DYNAMIC_STATE_STENCIL_REFERENCE, 8);
        assert_eq!(VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR, 1_000_226_000);
        // Vulkan 1.3 / VK_EXT_extended_dynamic_state: must never collide with
        // VK_DYNAMIC_STATE_CULL_MODE (1000267000) or VK_DYNAMIC_STATE_FRONT_FACE (1000267001).
        const VK_DYNAMIC_STATE_CULL_MODE: u32 = 1_000_267_000;
        const VK_DYNAMIC_STATE_FRONT_FACE: u32 = 1_000_267_001;
        assert_ne!(
            VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
            VK_DYNAMIC_STATE_CULL_MODE
        );
        assert_ne!(
            VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
            VK_DYNAMIC_STATE_FRONT_FACE
        );
        assert_eq!(VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, 1_000_267_003);
        assert_eq!(VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT, 1_000_267_004);
    }
}

#[cfg(test)]
mod vk14_abi_audit_tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn vulkan_core_constants_match_vk14_header() {
        assert_eq!(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0x100);
        assert_eq!(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT, 0x200);
        assert_eq!(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, 0x400);
        assert_eq!(VK_ACCESS_HOST_READ_BIT, 0x2000);
        assert_eq!(VK_ACCESS_INDEX_READ_BIT, 0x2);
        assert_eq!(VK_ACCESS_INDIRECT_COMMAND_READ_BIT, 0x1);
        assert_eq!(VK_ACCESS_TRANSFER_READ_BIT, 0x800);
        assert_eq!(VK_ACCESS_TRANSFER_WRITE_BIT, 0x1000);
        assert_eq!(VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT, 0x4);
        assert_eq!(VK_ATTACHMENT_LOAD_OP_CLEAR, 1);
        assert_eq!(VK_ATTACHMENT_STORE_OP_STORE, 0);
        assert_eq!(VK_BUFFER_CREATE_SPARSE_BINDING_BIT, 0x1);
        assert_eq!(VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT, 0x2);
        assert_eq!(VK_BUFFER_USAGE_INDEX_BUFFER_BIT, 0x40);
        assert_eq!(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0x20);
        assert_eq!(VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0x2);
        assert_eq!(VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0x1);
        assert_eq!(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, 0x10);
        assert_eq!(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, 0x80);
        assert_eq!(VK_COMMAND_BUFFER_LEVEL_PRIMARY, 0);
        assert_eq!(VK_COMMAND_BUFFER_LEVEL_SECONDARY, 1);
        assert_eq!(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, 0x1);
        assert_eq!(VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT, 0x2);
        assert_eq!(VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT, 0x4);
        assert_eq!(VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0x2);
        assert_eq!(VK_COMPARE_OP_LESS, 1);
        assert_eq!(VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT, 0);
        assert_eq!(VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT, 1);
        assert_eq!(VK_CONSERVATIVE_RASTERIZATION_MODE_UNDERESTIMATE_EXT, 2);
        assert_eq!(VK_CULL_MODE_BACK_BIT, 0x2);
        assert_eq!(VK_CULL_MODE_NONE, 0);
        assert_eq!(VK_DYNAMIC_STATE_BLEND_CONSTANTS, 4);
        assert_eq!(VK_DYNAMIC_STATE_DEPTH_BIAS, 3);
        assert_eq!(VK_DYNAMIC_STATE_DEPTH_BOUNDS, 5);
        assert_eq!(VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR, 1000226000);
        assert_eq!(VK_DYNAMIC_STATE_LINE_WIDTH, 2);
        assert_eq!(VK_DYNAMIC_STATE_SCISSOR, 1);
        assert_eq!(VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT, 1000267004);
        assert_eq!(VK_DYNAMIC_STATE_STENCIL_REFERENCE, 8);
        assert_eq!(VK_DYNAMIC_STATE_VIEWPORT, 0);
        assert_eq!(VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, 1000267003);
        assert_eq!(VK_FORMAT_D32_SFLOAT, 126);
        assert_eq!(VK_FORMAT_R16G16B16A16_SFLOAT, 97);
        assert_eq!(VK_FORMAT_R32G32B32A32_SFLOAT, 109);
        assert_eq!(VK_FORMAT_R32G32_SFLOAT, 103);
        assert_eq!(VK_FORMAT_R8G8B8A8_UNORM, 37);
        assert_eq!(VK_FRONT_FACE_COUNTER_CLOCKWISE, 0);
        assert_eq!(VK_IMAGE_ASPECT_COLOR_BIT, 0x1);
        assert_eq!(VK_IMAGE_ASPECT_DEPTH_BIT, 0x2);
        assert_eq!(VK_IMAGE_CREATE_SPARSE_BINDING_BIT, 0x1);
        assert_eq!(VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT, 0x2);
        assert_eq!(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 2);
        assert_eq!(VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 3);
        assert_eq!(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 7);
        assert_eq!(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 6);
        assert_eq!(VK_IMAGE_LAYOUT_UNDEFINED, 0);
        assert_eq!(VK_IMAGE_TILING_OPTIMAL, 0);
        assert_eq!(VK_IMAGE_TYPE_1D, 0);
        assert_eq!(VK_IMAGE_TYPE_2D, 1);
        assert_eq!(VK_IMAGE_TYPE_3D, 2);
        assert_eq!(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0x10);
        assert_eq!(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0x20);
        assert_eq!(VK_IMAGE_USAGE_SAMPLED_BIT, 0x4);
        assert_eq!(VK_IMAGE_USAGE_STORAGE_BIT, 0x8);
        assert_eq!(VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0x2);
        assert_eq!(VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 0x1);
        assert_eq!(VK_IMAGE_VIEW_TYPE_2D, 1);
        assert_eq!(VK_INDEX_TYPE_UINT16, 0);
        assert_eq!(VK_MEMORY_HEAP_DEVICE_LOCAL_BIT, 0x1);
        assert_eq!(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0x1);
        assert_eq!(VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0x8);
        assert_eq!(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0x4);
        assert_eq!(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0x2);
        assert_eq!(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, 2);
        assert_eq!(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, 1);
        assert_eq!(VK_PIPELINE_BIND_POINT_GRAPHICS, 0);
        assert_eq!(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0x400);
        assert_eq!(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0x800);
        assert_eq!(VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0x2);
        assert_eq!(VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, 0x100);
        assert_eq!(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0x80);
        assert_eq!(VK_PIPELINE_STAGE_HOST_BIT, 0x4000);
        assert_eq!(VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, 0x200);
        assert_eq!(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0x1);
        assert_eq!(VK_PIPELINE_STAGE_TRANSFER_BIT, 0x1000);
        assert_eq!(VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0x4);
        assert_eq!(VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0x8);
        assert_eq!(VK_POLYGON_MODE_FILL, 0);
        assert_eq!(VK_PRIMITIVE_TOPOLOGY_PATCH_LIST, 10);
        assert_eq!(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 3);
        assert_eq!(VK_QUEUE_COMPUTE_BIT, 0x2);
        assert_eq!(VK_QUEUE_GRAPHICS_BIT, 0x1);
        assert_eq!(VK_QUEUE_SPARSE_BINDING_BIT, 0x8);
        assert_eq!(VK_QUEUE_TRANSFER_BIT, 0x4);
        assert_eq!(VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT, 0x1);
        assert_eq!(VK_SAMPLE_COUNT_1_BIT, 0x1);
        assert_eq!(VK_SEMAPHORE_TYPE_TIMELINE, 1);
        assert_eq!(VK_SHADER_STAGE_COMPUTE_BIT, 0x20);
        assert_eq!(VK_SHADER_STAGE_FRAGMENT_BIT, 0x10);
        assert_eq!(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, 0x2);
        assert_eq!(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, 0x4);
        assert_eq!(VK_SHADER_STAGE_VERTEX_BIT, 0x1);
        assert_eq!(VK_SHARING_MODE_CONCURRENT, 1);
        assert_eq!(VK_SHARING_MODE_EXCLUSIVE, 0);
        assert_eq!(VK_STENCIL_FACE_FRONT_AND_BACK, 3);
        assert_eq!(VK_STRUCTURE_TYPE_APPLICATION_INFO, 0);
        assert_eq!(VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, 7);
        assert_eq!(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 12);
        assert_eq!(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, 44);
        assert_eq!(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 40);
        assert_eq!(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, 42);
        assert_eq!(VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, 41);
        assert_eq!(
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
            1000044004
        );
        assert_eq!(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 39);
        assert_eq!(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, 3);
        assert_eq!(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 2);
        assert_eq!(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, 8);
        assert_eq!(VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, 28);
        assert_eq!(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, 14);
        assert_eq!(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, 45);
        assert_eq!(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, 15);
        assert_eq!(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 1);
        assert_eq!(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 5);
        assert_eq!(
            VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT,
            1000238001
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
            1000150013
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR,
            1000201000
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT,
            1000081001
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT,
            1000101000
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
            1000287002
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT,
            1000287001
        );
        assert_eq!(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, 1000059000);
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR,
            1000226003
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR,
            1000226002
        );
        assert_eq!(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, 1000071004);
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
            1000237000
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT,
            1000238000
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
            1000059006
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
            1000328000
        );
        assert_eq!(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, 1000059001);
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
            1000348013
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
            1000347000
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR,
            1000347001
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            1000094000
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
            1000225000
        );
        assert_eq!(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, 49);
        assert_eq!(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, 51);
        assert_eq!(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, 53);
        assert_eq!(VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, 26);
        assert_eq!(
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            25
        );
        assert_eq!(VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, 27);
        assert_eq!(
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            20
        );
        assert_eq!(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 30);
        assert_eq!(VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, 24);
        assert_eq!(
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
            1000101001
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT,
            1000102000
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT,
            1000102001
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceDepthClipEnableFeaturesEXT,
                depth_clip_enable
            ),
            16
        );
        assert_eq!(
            offset_of!(
                VkPipelineRasterizationDepthClipStateCreateInfoEXT,
                depth_clip_enable
            ),
            20
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES,
            1_000_199_000
        );
        assert_eq!(
            size_of::<VkPhysicalDeviceDepthStencilResolveProperties>(),
            32
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceDepthStencilResolveProperties,
                supported_depth_resolve_modes
            ),
            16
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceDepthStencilResolveProperties,
                supported_stencil_resolve_modes
            ),
            20
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceDepthStencilResolveProperties,
                independent_resolve_none
            ),
            24
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceDepthStencilResolveProperties,
                independent_resolve
            ),
            28
        );
        assert_eq!(VK_RESOLVE_MODE_NONE, 0);
        assert_eq!(VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, 1);
        assert_eq!(VK_RESOLVE_MODE_AVERAGE_BIT, 2);
        assert_eq!(VK_RESOLVE_MODE_MIN_BIT, 4);
        assert_eq!(VK_RESOLVE_MODE_MAX_BIT, 8);
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
            1_000_203_000
        );
        assert_eq!(
            size_of::<VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR>(),
            24
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR,
                fragment_shader_barycentric
            ),
            16
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            23
        );
        assert_eq!(VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, 1000044002);
        assert_eq!(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 18);
        assert_eq!(
            VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
            21
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            19
        );
        assert_eq!(VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, 22);
        assert_eq!(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, 1000044001);
        assert_eq!(VK_STRUCTURE_TYPE_RENDERING_INFO, 1000044000);
        assert_eq!(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, 9);
        assert_eq!(VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, 1000207005);
        assert_eq!(VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, 1000207002);
        assert_eq!(VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, 1000207004);
        assert_eq!(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 16);
        assert_eq!(VK_STRUCTURE_TYPE_SUBMIT_INFO, 4);
        assert_eq!(VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, 1000207003);
        assert_eq!(VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, 0x4);
        assert_eq!(VK_SUBGROUP_FEATURE_BALLOT_BIT, 0x8);
        assert_eq!(VK_SUBGROUP_FEATURE_BASIC_BIT, 0x1);
        assert_eq!(VK_SUBGROUP_FEATURE_CLUSTERED_BIT, 0x40);
        assert_eq!(VK_SUBGROUP_FEATURE_QUAD_BIT, 0x80);
        assert_eq!(VK_SUBGROUP_FEATURE_SHUFFLE_BIT, 0x10);
        assert_eq!(VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT, 0x20);
        assert_eq!(VK_SUBGROUP_FEATURE_VOTE_BIT, 0x2);
        assert_eq!(VK_SUCCESS, 0);
        assert_eq!(VK_VERTEX_INPUT_RATE_INSTANCE, 1);
        assert_eq!(VK_VERTEX_INPUT_RATE_VERTEX, 0);
        assert_eq!(
            crate::pso_cache::VK_ERROR_OUT_OF_POOL_MEMORY,
            -1_000_069_000
        );
        assert_eq!(crate::pso_cache::VK_ERROR_FRAGMENTED_POOL, -12);
    }

    #[test]
    fn vulkan_core_struct_layouts_match_vk14_header() {
        assert_eq!(size_of::<VkPhysicalDeviceProperties2>(), 840);
        assert_eq!(offset_of!(VkPhysicalDeviceProperties2, s_type), 0);
        assert_eq!(offset_of!(VkPhysicalDeviceProperties2, p_next), 8);
        assert_eq!(offset_of!(VkPhysicalDeviceProperties2, properties), 16);
        assert_eq!(size_of::<VkPhysicalDeviceSubgroupProperties>(), 32);
        assert_eq!(offset_of!(VkPhysicalDeviceSubgroupProperties, s_type), 0);
        assert_eq!(offset_of!(VkPhysicalDeviceSubgroupProperties, p_next), 8);
        assert_eq!(
            offset_of!(VkPhysicalDeviceSubgroupProperties, subgroup_size),
            16
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceSubgroupProperties, supported_stages),
            20
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceSubgroupProperties, supported_operations),
            24
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceSubgroupProperties,
                quad_operations_in_all_stages
            ),
            28
        );
        assert_eq!(
            size_of::<VkPhysicalDeviceSubgroupSizeControlProperties>(),
            32
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceSubgroupSizeControlProperties, s_type),
            0
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceSubgroupSizeControlProperties, p_next),
            8
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceSubgroupSizeControlProperties,
                min_subgroup_size
            ),
            16
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceSubgroupSizeControlProperties,
                max_subgroup_size
            ),
            20
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceSubgroupSizeControlProperties,
                max_compute_workgroup_subgroups
            ),
            24
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceSubgroupSizeControlProperties,
                required_subgroup_size_stages
            ),
            28
        );
        assert_eq!(size_of::<VkPhysicalDeviceIDProperties>(), 64);
        assert_eq!(offset_of!(VkPhysicalDeviceIDProperties, s_type), 0);
        assert_eq!(offset_of!(VkPhysicalDeviceIDProperties, p_next), 8);
        assert_eq!(offset_of!(VkPhysicalDeviceIDProperties, device_uuid), 16);
        assert_eq!(offset_of!(VkPhysicalDeviceIDProperties, driver_uuid), 32);
        assert_eq!(offset_of!(VkPhysicalDeviceIDProperties, device_luid), 48);
        assert_eq!(
            offset_of!(VkPhysicalDeviceIDProperties, device_node_mask),
            56
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceIDProperties, device_luid_valid),
            60
        );
        assert_eq!(size_of::<VkPhysicalDeviceMemoryProperties>(), 520);
        assert_eq!(
            offset_of!(VkPhysicalDeviceMemoryProperties, memory_type_count),
            0
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceMemoryProperties, memory_types),
            4
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceMemoryProperties, memory_heap_count),
            260
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceMemoryProperties, memory_heaps),
            264
        );
        assert_eq!(size_of::<VkPhysicalDeviceMemoryProperties2>(), 536);
        assert_eq!(offset_of!(VkPhysicalDeviceMemoryProperties2, s_type), 0);
        assert_eq!(offset_of!(VkPhysicalDeviceMemoryProperties2, p_next), 8);
        assert_eq!(
            offset_of!(VkPhysicalDeviceMemoryProperties2, memory_properties),
            16
        );
        assert_eq!(size_of::<VkPhysicalDeviceMemoryBudgetPropertiesEXT>(), 272);
        assert_eq!(
            offset_of!(VkPhysicalDeviceMemoryBudgetPropertiesEXT, s_type),
            0
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceMemoryBudgetPropertiesEXT, p_next),
            8
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceMemoryBudgetPropertiesEXT, heap_budget),
            16
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceMemoryBudgetPropertiesEXT, heap_usage),
            144
        );
        // Zero-budget heaps are skipped so malformed usage never skews the sum,
        // and extreme values saturate cleanly without overflow.
        assert_eq!(
            aggregate_device_local_heaps(&[(0, 999_999), (8_000, 9_500), (2_000, 500)]),
            (10_000, 10_000)
        );
        assert_eq!(
            aggregate_device_local_heaps(&[(u64::MAX, u64::MAX), (1_024, 2_048)]),
            (u64::MAX, u64::MAX)
        );
        let t0 = monotonic_budget_timestamp_ns();
        let t1 = monotonic_budget_timestamp_ns();
        assert!(t0 >= 1 && t1 >= t0);
        assert_eq!(size_of::<VkPhysicalDeviceVulkan11Features>(), 64);
        assert_eq!(offset_of!(VkPhysicalDeviceVulkan11Features, s_type), 0);
        assert_eq!(offset_of!(VkPhysicalDeviceVulkan11Features, p_next), 8);
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan11Features,
                storage_buffer_16bit_access
            ),
            16
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan11Features,
                uniform_and_storage_buffer_16bit_access
            ),
            20
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan11Features, storage_push_constant_16),
            24
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan11Features, storage_input_output_16),
            28
        );
        assert_eq!(offset_of!(VkPhysicalDeviceVulkan11Features, multiview), 32);
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan11Features, multiview_geometry_shader),
            36
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan11Features,
                multiview_tessellation_shader
            ),
            40
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan11Features,
                variable_pointers_storage_buffer
            ),
            44
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan11Features, variable_pointers),
            48
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan11Features, protected_memory),
            52
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan11Features, sampler_ycbcr_conversion),
            56
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan11Features, shader_draw_parameters),
            60
        );
        assert_eq!(size_of::<VkPhysicalDeviceVulkan12Features>(), 208);
        assert_eq!(offset_of!(VkPhysicalDeviceVulkan12Features, s_type), 0);
        assert_eq!(offset_of!(VkPhysicalDeviceVulkan12Features, p_next), 8);
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                sampler_mirror_clamp_to_edge
            ),
            16
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, draw_indirect_count),
            20
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, storage_buffer_8bit_access),
            24
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                uniform_and_storage_buffer_8bit_access
            ),
            28
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, storage_push_constant_8),
            32
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_buffer_int64_atomics
            ),
            36
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_shared_int64_atomics
            ),
            40
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, shader_float16),
            44
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, shader_int8),
            48
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, descriptor_indexing),
            52
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_input_attachment_array_dynamic_indexing
            ),
            56
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_uniform_texel_buffer_array_dynamic_indexing
            ),
            60
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_storage_texel_buffer_array_dynamic_indexing
            ),
            64
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_uniform_buffer_array_non_uniform_indexing
            ),
            68
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_sampled_image_array_non_uniform_indexing
            ),
            72
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_storage_buffer_array_non_uniform_indexing
            ),
            76
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_storage_image_array_non_uniform_indexing
            ),
            80
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_input_attachment_array_non_uniform_indexing
            ),
            84
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_uniform_texel_buffer_array_non_uniform_indexing
            ),
            88
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_storage_texel_buffer_array_non_uniform_indexing
            ),
            92
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                descriptor_binding_uniform_buffer_update_after_bind
            ),
            96
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                descriptor_binding_sampled_image_update_after_bind
            ),
            100
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                descriptor_binding_storage_image_update_after_bind
            ),
            104
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                descriptor_binding_storage_buffer_update_after_bind
            ),
            108
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                descriptor_binding_uniform_texel_buffer_update_after_bind
            ),
            112
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                descriptor_binding_storage_texel_buffer_update_after_bind
            ),
            116
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                descriptor_binding_update_unused_while_pending
            ),
            120
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                descriptor_binding_partially_bound
            ),
            124
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                descriptor_binding_variable_descriptor_count
            ),
            128
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, runtime_descriptor_array),
            132
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, sampler_filter_minmax),
            136
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, scalar_block_layout),
            140
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, imageless_framebuffer),
            144
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                uniform_buffer_standard_layout
            ),
            148
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_subgroup_extended_types
            ),
            152
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                separate_depth_stencil_layouts
            ),
            156
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, host_query_reset),
            160
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, timeline_semaphore),
            164
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, buffer_device_address),
            168
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                buffer_device_address_capture_replay
            ),
            172
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                buffer_device_address_multi_device
            ),
            176
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, vulkan_memory_model),
            180
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                vulkan_memory_model_device_scope
            ),
            184
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                vulkan_memory_model_availability_visibility_chains
            ),
            188
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                shader_output_viewport_index
            ),
            192
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan12Features, shader_output_layer),
            196
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan12Features,
                subgroup_broadcast_dynamic_id
            ),
            200
        );
        assert_eq!(size_of::<VkPhysicalDeviceVulkan13Features>(), 80);
        assert_eq!(offset_of!(VkPhysicalDeviceVulkan13Features, s_type), 0);
        assert_eq!(offset_of!(VkPhysicalDeviceVulkan13Features, p_next), 8);
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan13Features, robust_image_access),
            16
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan13Features, inline_uniform_block),
            20
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan13Features,
                descriptor_binding_inline_uniform_block_update_after_bind
            ),
            24
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan13Features,
                pipeline_creation_cache_control
            ),
            28
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan13Features, private_data),
            32
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan13Features,
                shader_demote_to_helper_invocation
            ),
            36
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan13Features,
                shader_terminate_invocation
            ),
            40
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan13Features, subgroup_size_control),
            44
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan13Features, compute_full_subgroups),
            48
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan13Features, synchronization2),
            52
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan13Features,
                texture_compression_astc_hdr
            ),
            56
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceVulkan13Features,
                shader_zero_initialize_workgroup_memory
            ),
            60
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan13Features, dynamic_rendering),
            64
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan13Features, shader_integer_dot_product),
            68
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceVulkan13Features, maintenance4),
            72
        );
        assert_eq!(
            size_of::<VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR>(),
            24
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR, s_type),
            0
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR, p_next),
            8
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR,
                compute_derivative_group_quads
            ),
            16
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR,
                compute_derivative_group_linear
            ),
            20
        );
        assert_eq!(size_of::<VkPhysicalDeviceMeshShaderFeaturesEXT>(), 40);
        assert_eq!(offset_of!(VkPhysicalDeviceMeshShaderFeaturesEXT, s_type), 0);
        assert_eq!(offset_of!(VkPhysicalDeviceMeshShaderFeaturesEXT, p_next), 8);
        assert_eq!(
            offset_of!(VkPhysicalDeviceMeshShaderFeaturesEXT, task_shader),
            16
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceMeshShaderFeaturesEXT, mesh_shader),
            20
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceMeshShaderFeaturesEXT, multiview_mesh_shader),
            24
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceMeshShaderFeaturesEXT,
                primitive_fragment_shading_rate_mesh_shader
            ),
            28
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceMeshShaderFeaturesEXT, mesh_shader_queries),
            32
        );
        assert_eq!(
            size_of::<VkPhysicalDeviceFragmentShadingRateFeaturesKHR>(),
            32
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceFragmentShadingRateFeaturesKHR, s_type),
            0
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceFragmentShadingRateFeaturesKHR, p_next),
            8
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceFragmentShadingRateFeaturesKHR,
                pipeline_fragment_shading_rate
            ),
            16
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceFragmentShadingRateFeaturesKHR,
                primitive_fragment_shading_rate
            ),
            20
        );
        assert_eq!(
            offset_of!(
                VkPhysicalDeviceFragmentShadingRateFeaturesKHR,
                attachment_fragment_shading_rate
            ),
            24
        );
        assert_eq!(size_of::<VkRenderingInfo>(), 72);
        assert_eq!(offset_of!(VkRenderingInfo, s_type), 0);
        assert_eq!(offset_of!(VkRenderingInfo, p_next), 8);
        assert_eq!(offset_of!(VkRenderingInfo, flags), 16);
        assert_eq!(offset_of!(VkRenderingInfo, render_area), 20);
        assert_eq!(offset_of!(VkRenderingInfo, layer_count), 36);
        assert_eq!(offset_of!(VkRenderingInfo, view_mask), 40);
        assert_eq!(offset_of!(VkRenderingInfo, color_attachment_count), 44);
        assert_eq!(offset_of!(VkRenderingInfo, p_color_attachments), 48);
        assert_eq!(offset_of!(VkRenderingInfo, p_depth_attachment), 56);
        assert_eq!(offset_of!(VkRenderingInfo, p_stencil_attachment), 64);
        assert_eq!(size_of::<VkRenderingAttachmentInfo>(), 72);
        assert_eq!(offset_of!(VkRenderingAttachmentInfo, s_type), 0);
        assert_eq!(offset_of!(VkRenderingAttachmentInfo, p_next), 8);
        assert_eq!(offset_of!(VkRenderingAttachmentInfo, image_view), 16);
        assert_eq!(offset_of!(VkRenderingAttachmentInfo, image_layout), 24);
        assert_eq!(offset_of!(VkRenderingAttachmentInfo, resolve_mode), 28);
        assert_eq!(
            offset_of!(VkRenderingAttachmentInfo, resolve_image_view),
            32
        );
        assert_eq!(
            offset_of!(VkRenderingAttachmentInfo, resolve_image_layout),
            40
        );
        assert_eq!(offset_of!(VkRenderingAttachmentInfo, load_op), 44);
        assert_eq!(offset_of!(VkRenderingAttachmentInfo, store_op), 48);
        assert_eq!(offset_of!(VkRenderingAttachmentInfo, clear_value), 52);
        assert_eq!(size_of::<VkPipelineRenderingCreateInfo>(), 40);
        assert_eq!(offset_of!(VkPipelineRenderingCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkPipelineRenderingCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkPipelineRenderingCreateInfo, view_mask), 16);
        assert_eq!(
            offset_of!(VkPipelineRenderingCreateInfo, color_attachment_count),
            20
        );
        assert_eq!(
            offset_of!(VkPipelineRenderingCreateInfo, p_color_attachment_formats),
            24
        );
        assert_eq!(
            offset_of!(VkPipelineRenderingCreateInfo, depth_attachment_format),
            32
        );
        assert_eq!(
            offset_of!(VkPipelineRenderingCreateInfo, stencil_attachment_format),
            36
        );
        assert_eq!(size_of::<VkCommandBufferInheritanceInfo>(), 56);
        assert_eq!(offset_of!(VkCommandBufferInheritanceInfo, s_type), 0);
        assert_eq!(offset_of!(VkCommandBufferInheritanceInfo, p_next), 8);
        assert_eq!(offset_of!(VkCommandBufferInheritanceInfo, render_pass), 16);
        assert_eq!(offset_of!(VkCommandBufferInheritanceInfo, subpass), 24);
        assert_eq!(offset_of!(VkCommandBufferInheritanceInfo, framebuffer), 32);
        assert_eq!(
            offset_of!(VkCommandBufferInheritanceInfo, occlusion_query_enable),
            40
        );
        assert_eq!(offset_of!(VkCommandBufferInheritanceInfo, query_flags), 44);
        assert_eq!(
            offset_of!(VkCommandBufferInheritanceInfo, pipeline_statistics),
            48
        );
        assert_eq!(size_of::<VkCommandBufferInheritanceRenderingInfo>(), 56);
        assert_eq!(
            offset_of!(VkCommandBufferInheritanceRenderingInfo, s_type),
            0
        );
        assert_eq!(
            offset_of!(VkCommandBufferInheritanceRenderingInfo, p_next),
            8
        );
        assert_eq!(
            offset_of!(VkCommandBufferInheritanceRenderingInfo, flags),
            16
        );
        assert_eq!(
            offset_of!(VkCommandBufferInheritanceRenderingInfo, view_mask),
            20
        );
        assert_eq!(
            offset_of!(
                VkCommandBufferInheritanceRenderingInfo,
                color_attachment_count
            ),
            24
        );
        assert_eq!(
            offset_of!(
                VkCommandBufferInheritanceRenderingInfo,
                p_color_attachment_formats
            ),
            32
        );
        assert_eq!(
            offset_of!(
                VkCommandBufferInheritanceRenderingInfo,
                depth_attachment_format
            ),
            40
        );
        assert_eq!(
            offset_of!(
                VkCommandBufferInheritanceRenderingInfo,
                stencil_attachment_format
            ),
            44
        );
        assert_eq!(
            offset_of!(
                VkCommandBufferInheritanceRenderingInfo,
                rasterization_samples
            ),
            48
        );
        assert_eq!(size_of::<VkGraphicsPipelineCreateInfo>(), 144);
        assert_eq!(offset_of!(VkGraphicsPipelineCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkGraphicsPipelineCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkGraphicsPipelineCreateInfo, flags), 16);
        assert_eq!(offset_of!(VkGraphicsPipelineCreateInfo, stage_count), 20);
        assert_eq!(offset_of!(VkGraphicsPipelineCreateInfo, p_stages), 24);
        assert_eq!(
            offset_of!(VkGraphicsPipelineCreateInfo, p_vertex_input_state),
            32
        );
        assert_eq!(
            offset_of!(VkGraphicsPipelineCreateInfo, p_input_assembly_state),
            40
        );
        assert_eq!(
            offset_of!(VkGraphicsPipelineCreateInfo, p_tessellation_state),
            48
        );
        assert_eq!(
            offset_of!(VkGraphicsPipelineCreateInfo, p_viewport_state),
            56
        );
        assert_eq!(
            offset_of!(VkGraphicsPipelineCreateInfo, p_rasterization_state),
            64
        );
        assert_eq!(
            offset_of!(VkGraphicsPipelineCreateInfo, p_multisample_state),
            72
        );
        assert_eq!(
            offset_of!(VkGraphicsPipelineCreateInfo, p_depth_stencil_state),
            80
        );
        assert_eq!(
            offset_of!(VkGraphicsPipelineCreateInfo, p_color_blend_state),
            88
        );
        assert_eq!(
            offset_of!(VkGraphicsPipelineCreateInfo, p_dynamic_state),
            96
        );
        assert_eq!(offset_of!(VkGraphicsPipelineCreateInfo, layout), 104);
        assert_eq!(offset_of!(VkGraphicsPipelineCreateInfo, render_pass), 112);
        assert_eq!(offset_of!(VkGraphicsPipelineCreateInfo, subpass), 120);
        assert_eq!(
            offset_of!(VkGraphicsPipelineCreateInfo, base_pipeline_handle),
            128
        );
        assert_eq!(
            offset_of!(VkGraphicsPipelineCreateInfo, base_pipeline_index),
            136
        );
        assert_eq!(size_of::<VkPipelineViewportStateCreateInfo>(), 48);
        assert_eq!(offset_of!(VkPipelineViewportStateCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkPipelineViewportStateCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkPipelineViewportStateCreateInfo, flags), 16);
        assert_eq!(
            offset_of!(VkPipelineViewportStateCreateInfo, viewport_count),
            20
        );
        assert_eq!(
            offset_of!(VkPipelineViewportStateCreateInfo, p_viewports),
            24
        );
        assert_eq!(
            offset_of!(VkPipelineViewportStateCreateInfo, scissor_count),
            32
        );
        assert_eq!(
            offset_of!(VkPipelineViewportStateCreateInfo, p_scissors),
            40
        );
        assert_eq!(size_of::<VkPipelineRasterizationStateCreateInfo>(), 64);
        assert_eq!(
            offset_of!(VkPipelineRasterizationStateCreateInfo, s_type),
            0
        );
        assert_eq!(
            offset_of!(VkPipelineRasterizationStateCreateInfo, p_next),
            8
        );
        assert_eq!(
            offset_of!(VkPipelineRasterizationStateCreateInfo, flags),
            16
        );
        assert_eq!(
            offset_of!(VkPipelineRasterizationStateCreateInfo, depth_clamp_enable),
            20
        );
        assert_eq!(
            offset_of!(
                VkPipelineRasterizationStateCreateInfo,
                rasterizer_discard_enable
            ),
            24
        );
        assert_eq!(
            offset_of!(VkPipelineRasterizationStateCreateInfo, polygon_mode),
            28
        );
        assert_eq!(
            offset_of!(VkPipelineRasterizationStateCreateInfo, cull_mode),
            32
        );
        assert_eq!(
            offset_of!(VkPipelineRasterizationStateCreateInfo, front_face),
            36
        );
        assert_eq!(
            offset_of!(VkPipelineRasterizationStateCreateInfo, depth_bias_enable),
            40
        );
        assert_eq!(
            offset_of!(
                VkPipelineRasterizationStateCreateInfo,
                depth_bias_constant_factor
            ),
            44
        );
        assert_eq!(
            offset_of!(VkPipelineRasterizationStateCreateInfo, depth_bias_clamp),
            48
        );
        assert_eq!(
            offset_of!(
                VkPipelineRasterizationStateCreateInfo,
                depth_bias_slope_factor
            ),
            52
        );
        assert_eq!(
            offset_of!(VkPipelineRasterizationStateCreateInfo, line_width),
            56
        );
        assert_eq!(size_of::<VkPipelineDepthStencilStateCreateInfo>(), 104);
        assert_eq!(offset_of!(VkPipelineDepthStencilStateCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkPipelineDepthStencilStateCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkPipelineDepthStencilStateCreateInfo, flags), 16);
        assert_eq!(
            offset_of!(VkPipelineDepthStencilStateCreateInfo, depth_test_enable),
            20
        );
        assert_eq!(
            offset_of!(VkPipelineDepthStencilStateCreateInfo, depth_write_enable),
            24
        );
        assert_eq!(
            offset_of!(VkPipelineDepthStencilStateCreateInfo, depth_compare_op),
            28
        );
        assert_eq!(
            offset_of!(
                VkPipelineDepthStencilStateCreateInfo,
                depth_bounds_test_enable
            ),
            32
        );
        assert_eq!(
            offset_of!(VkPipelineDepthStencilStateCreateInfo, stencil_test_enable),
            36
        );
        assert_eq!(offset_of!(VkPipelineDepthStencilStateCreateInfo, front), 40);
        assert_eq!(offset_of!(VkPipelineDepthStencilStateCreateInfo, back), 68);
        assert_eq!(
            offset_of!(VkPipelineDepthStencilStateCreateInfo, min_depth_bounds),
            96
        );
        assert_eq!(
            offset_of!(VkPipelineDepthStencilStateCreateInfo, max_depth_bounds),
            100
        );
        assert_eq!(size_of::<VkPipelineColorBlendStateCreateInfo>(), 56);
        assert_eq!(offset_of!(VkPipelineColorBlendStateCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkPipelineColorBlendStateCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkPipelineColorBlendStateCreateInfo, flags), 16);
        assert_eq!(
            offset_of!(VkPipelineColorBlendStateCreateInfo, logic_op_enable),
            20
        );
        assert_eq!(
            offset_of!(VkPipelineColorBlendStateCreateInfo, logic_op),
            24
        );
        assert_eq!(
            offset_of!(VkPipelineColorBlendStateCreateInfo, attachment_count),
            28
        );
        assert_eq!(
            offset_of!(VkPipelineColorBlendStateCreateInfo, p_attachments),
            32
        );
        assert_eq!(
            offset_of!(VkPipelineColorBlendStateCreateInfo, blend_constants),
            40
        );
        assert_eq!(size_of::<VkPipelineDynamicStateCreateInfo>(), 32);
        assert_eq!(offset_of!(VkPipelineDynamicStateCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkPipelineDynamicStateCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkPipelineDynamicStateCreateInfo, flags), 16);
        assert_eq!(
            offset_of!(VkPipelineDynamicStateCreateInfo, dynamic_state_count),
            20
        );
        assert_eq!(
            offset_of!(VkPipelineDynamicStateCreateInfo, p_dynamic_states),
            24
        );
        assert_eq!(size_of::<VkPipelineTessellationStateCreateInfo>(), 24);
        assert_eq!(offset_of!(VkPipelineTessellationStateCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkPipelineTessellationStateCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkPipelineTessellationStateCreateInfo, flags), 16);
        assert_eq!(
            offset_of!(VkPipelineTessellationStateCreateInfo, patch_control_points),
            20
        );
        assert_eq!(size_of::<VkBufferMemoryBarrier>(), 56);
        assert_eq!(offset_of!(VkBufferMemoryBarrier, s_type), 0);
        assert_eq!(offset_of!(VkBufferMemoryBarrier, p_next), 8);
        assert_eq!(offset_of!(VkBufferMemoryBarrier, src_access_mask), 16);
        assert_eq!(offset_of!(VkBufferMemoryBarrier, dst_access_mask), 20);
        assert_eq!(
            offset_of!(VkBufferMemoryBarrier, src_queue_family_index),
            24
        );
        assert_eq!(
            offset_of!(VkBufferMemoryBarrier, dst_queue_family_index),
            28
        );
        assert_eq!(offset_of!(VkBufferMemoryBarrier, buffer), 32);
        assert_eq!(offset_of!(VkBufferMemoryBarrier, offset), 40);
        assert_eq!(offset_of!(VkBufferMemoryBarrier, size), 48);
        assert_eq!(size_of::<VkImageMemoryBarrier>(), 72);
        assert_eq!(offset_of!(VkImageMemoryBarrier, s_type), 0);
        assert_eq!(offset_of!(VkImageMemoryBarrier, p_next), 8);
        assert_eq!(offset_of!(VkImageMemoryBarrier, src_access_mask), 16);
        assert_eq!(offset_of!(VkImageMemoryBarrier, dst_access_mask), 20);
        assert_eq!(offset_of!(VkImageMemoryBarrier, old_layout), 24);
        assert_eq!(offset_of!(VkImageMemoryBarrier, new_layout), 28);
        assert_eq!(offset_of!(VkImageMemoryBarrier, src_queue_family_index), 32);
        assert_eq!(offset_of!(VkImageMemoryBarrier, dst_queue_family_index), 36);
        assert_eq!(offset_of!(VkImageMemoryBarrier, image), 40);
        assert_eq!(offset_of!(VkImageMemoryBarrier, subresource_range), 48);
        assert_eq!(size_of::<VkSubmitInfo>(), 72);
        assert_eq!(offset_of!(VkSubmitInfo, s_type), 0);
        assert_eq!(offset_of!(VkSubmitInfo, p_next), 8);
        assert_eq!(offset_of!(VkSubmitInfo, wait_semaphore_count), 16);
        assert_eq!(offset_of!(VkSubmitInfo, p_wait_semaphores), 24);
        assert_eq!(offset_of!(VkSubmitInfo, p_wait_dst_stage_mask), 32);
        assert_eq!(offset_of!(VkSubmitInfo, command_buffer_count), 40);
        assert_eq!(offset_of!(VkSubmitInfo, p_command_buffers), 48);
        assert_eq!(offset_of!(VkSubmitInfo, signal_semaphore_count), 56);
        assert_eq!(offset_of!(VkSubmitInfo, p_signal_semaphores), 64);
        assert_eq!(size_of::<VkTimelineSemaphoreSubmitInfo>(), 48);
        assert_eq!(offset_of!(VkTimelineSemaphoreSubmitInfo, s_type), 0);
        assert_eq!(offset_of!(VkTimelineSemaphoreSubmitInfo, p_next), 8);
        assert_eq!(
            offset_of!(VkTimelineSemaphoreSubmitInfo, wait_semaphore_value_count),
            16
        );
        assert_eq!(
            offset_of!(VkTimelineSemaphoreSubmitInfo, p_wait_semaphore_values),
            24
        );
        assert_eq!(
            offset_of!(VkTimelineSemaphoreSubmitInfo, signal_semaphore_value_count),
            32
        );
        assert_eq!(
            offset_of!(VkTimelineSemaphoreSubmitInfo, p_signal_semaphore_values),
            40
        );
        assert_eq!(size_of::<VkSemaphoreWaitInfo>(), 40);
        assert_eq!(offset_of!(VkSemaphoreWaitInfo, s_type), 0);
        assert_eq!(offset_of!(VkSemaphoreWaitInfo, p_next), 8);
        assert_eq!(offset_of!(VkSemaphoreWaitInfo, flags), 16);
        assert_eq!(offset_of!(VkSemaphoreWaitInfo, semaphore_count), 20);
        assert_eq!(offset_of!(VkSemaphoreWaitInfo, p_semaphores), 24);
        assert_eq!(offset_of!(VkSemaphoreWaitInfo, p_values), 32);
        assert_eq!(size_of::<VkSemaphoreSignalInfo>(), 32);
        assert_eq!(offset_of!(VkSemaphoreSignalInfo, s_type), 0);
        assert_eq!(offset_of!(VkSemaphoreSignalInfo, p_next), 8);
        assert_eq!(offset_of!(VkSemaphoreSignalInfo, semaphore), 16);
        assert_eq!(offset_of!(VkSemaphoreSignalInfo, value), 24);
        assert_eq!(size_of::<VkBufferCreateInfo>(), 56);
        assert_eq!(offset_of!(VkBufferCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkBufferCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkBufferCreateInfo, flags), 16);
        assert_eq!(offset_of!(VkBufferCreateInfo, size), 24);
        assert_eq!(offset_of!(VkBufferCreateInfo, usage), 32);
        assert_eq!(offset_of!(VkBufferCreateInfo, sharing_mode), 36);
        assert_eq!(offset_of!(VkBufferCreateInfo, queue_family_index_count), 40);
        assert_eq!(offset_of!(VkBufferCreateInfo, p_queue_family_indices), 48);
        assert_eq!(size_of::<VkImageCreateInfo>(), 88);
        assert_eq!(offset_of!(VkImageCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkImageCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkImageCreateInfo, flags), 16);
        assert_eq!(offset_of!(VkImageCreateInfo, image_type), 20);
        assert_eq!(offset_of!(VkImageCreateInfo, format), 24);
        assert_eq!(offset_of!(VkImageCreateInfo, extent), 28);
        assert_eq!(offset_of!(VkImageCreateInfo, mip_levels), 40);
        assert_eq!(offset_of!(VkImageCreateInfo, array_layers), 44);
        assert_eq!(offset_of!(VkImageCreateInfo, samples), 48);
        assert_eq!(offset_of!(VkImageCreateInfo, tiling), 52);
        assert_eq!(offset_of!(VkImageCreateInfo, usage), 56);
        assert_eq!(offset_of!(VkImageCreateInfo, sharing_mode), 60);
        assert_eq!(offset_of!(VkImageCreateInfo, queue_family_index_count), 64);
        assert_eq!(offset_of!(VkImageCreateInfo, p_queue_family_indices), 72);
        assert_eq!(offset_of!(VkImageCreateInfo, initial_layout), 80);
        assert_eq!(size_of::<VkImageViewCreateInfo>(), 80);
        assert_eq!(offset_of!(VkImageViewCreateInfo, s_type), 0);
        assert_eq!(offset_of!(VkImageViewCreateInfo, p_next), 8);
        assert_eq!(offset_of!(VkImageViewCreateInfo, flags), 16);
        assert_eq!(offset_of!(VkImageViewCreateInfo, image), 24);
        assert_eq!(offset_of!(VkImageViewCreateInfo, view_type), 32);
        assert_eq!(offset_of!(VkImageViewCreateInfo, format), 36);
        assert_eq!(offset_of!(VkImageViewCreateInfo, components), 40);
        assert_eq!(offset_of!(VkImageViewCreateInfo, subresource_range), 56);
        assert_eq!(size_of::<VkPhysicalDevicePropertiesHeader>(), 824);
    }
}
