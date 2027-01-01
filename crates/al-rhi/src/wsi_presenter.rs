//! Live native OS window & real-time Vulkan `VK_KHR_swapchain` presenter (`crates/al-rhi/src/wsi_presenter.rs`).
//!
//! Pure-`std` implementation (zero external crates):
//! - Windows (`Win32` via `user32.dll` + `kernel32.dll` + `VK_KHR_win32_surface`)
//! - Linux (`X11/XCB` via dynamic `dlopen("libxcb.so.1")` + `VK_KHR_xcb_surface`, falling back
//!   gracefully to offscreen headless presentation when no X display / XCB runtime is present)
//! - `VK_KHR_swapchain` with `FIFO` + `MAILBOX` (+ `IMMEDIATE` VRR) present-mode negotiation,
//!   `3`-in-flight frame synchronization (`image_available` + `in_flight` fence per slot,
//!   `render_finished` semaphore per swapchain image), and live `VK_ERROR_OUT_OF_DATE_KHR` /
//!   `VK_SUBOPTIMAL_KHR` + `WM_SIZE` / `ConfigureNotify` resize recovery.

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_swapchain.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_surface.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_win32_surface.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_xcb_surface.html

use crate::d3d12_vk_exec::timestamps::timestamp_delta_ticks;
use crate::deferred_mrt::{create_shader_mod, readback_host_vec};
use crate::hdr_post::SpirvBuilder;
use crate::oracle::{encode_png_rgba8, sha256_hex};
use crate::swapchain::{
    PresentMode, SwapchainBridge, SwapchainCapabilities, SwapchainColorFormat, SwapchainConfig,
};
use crate::vulkan::{
    device_proc, VkBuffer, VkBufferImageCopy, VkClearColorValue, VkClearValue, VkCommandBuffer,
    VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo, VkDevice, VkFence, VkFenceCreateInfo,
    VkFlags, VkGraphicsPipelineCreateInfo, VkImage, VkImageMemoryBarrier, VkImageSubresourceLayers,
    VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo, VkInstance, VkPhysicalDevice,
    VkPipeline, VkPipelineColorBlendAttachmentState, VkPipelineColorBlendStateCreateInfo,
    VkPipelineDepthStencilStateCreateInfo, VkPipelineDynamicStateCreateInfo,
    VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VkPipelineMultisampleStateCreateInfo, VkPipelineRasterizationStateCreateInfo,
    VkPipelineRenderingCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPipelineVertexInputStateCreateInfo, VkPipelineViewportStateCreateInfo, VkPushConstantRange,
    VkQueue, VkRect2D, VkRenderingAttachmentInfo, VkRenderingInfo, VkResult, VkSemaphore,
    VkSemaphoreCreateInfo, VkShaderModule, VkStencilOpState, VkSubmitInfo, VkViewport,
    VulkanDevice, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR,
    VK_ATTACHMENT_STORE_OP_STORE, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_COLOR_COMPONENT_ALL,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMPARE_OP_LESS, VK_DYNAMIC_STATE_SCISSOR,
    VK_DYNAMIC_STATE_VIEWPORT, VK_FALSE, VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_VIEW_TYPE_2D,
    VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_PIPELINE_BIND_POINT_GRAPHICS,
    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_HOST_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_POLYGON_MODE_FILL,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_QUEUE_FAMILY_IGNORED, VK_SAMPLE_COUNT_1_BIT,
    VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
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
    VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_SUCCESS, VK_TRUE,
};
use crate::wsi::{
    SurfacePresentStatus, VendorDriverProfile, WsiPlatform, WsiResizeAction, WsiSurfaceController,
};
use al_bench::{FramePaceStats, FramePaceTarget, FramePacer};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::mem::size_of;
#[cfg(windows)]
use std::mem::zeroed;
use std::path::PathBuf;
use std::ptr;
use std::time::{Duration, Instant};

/// Standard 60 Hz display vertical-blank period in nanoseconds (`16.666667 ms`),
/// used to pace DXGI `Present(sync_interval, flags)` when Vulkan present modes
/// (such as `MAILBOX` or headless/software Lavapipe) do not block on hardware vblank.
const DXGI_VBLANK_PERIOD_NS: u64 = 16_666_667;

/// Number of frames kept in flight simultaneously by the Vulkan swapchain loop (`3`).
pub const SWAPCHAIN_FRAMES_IN_FLIGHT: usize = 3;

const VK_SUBOPTIMAL_KHR: VkResult = 1_000_001_003;
const VK_ERROR_OUT_OF_DATE_KHR: VkResult = -1_000_001_004;
const VK_ERROR_SURFACE_LOST_KHR: VkResult = -1_000_000_000;

const VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR: u32 = 1_000_001_000;
const VK_STRUCTURE_TYPE_PRESENT_INFO_KHR: u32 = 1_000_001_001;
const VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: u32 = 1_000_001_002;
const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
const VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR: u32 = 0x1;
const VK_FENCE_CREATE_SIGNALED_BIT: u32 = 0x1;
const VK_CULL_MODE_NONE: VkFlags = 0;

const VK_FORMAT_FEATURE_BLIT_SRC_BIT: u32 = 0x0000_0400;
const VK_FORMAT_FEATURE_BLIT_DST_BIT: u32 = 0x0000_0800;
const VK_FILTER_LINEAR: u32 = 1;
const VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT_LOCAL: VkFlags = 0x0000_0080;
const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: VkFlags = 0x0001_0000;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
const VK_ACCESS_MEMORY_WRITE_BIT: VkFlags = 0x0001_0000;
const VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO: u32 = 31;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: u32 = 1;

const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
const VK_QUERY_RESULT_64_BIT: u32 = 0x0000_0001;
const VK_QUERY_RESULT_WAIT_BIT: u32 = 0x0000_0002;
const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: VkFlags = 0x0000_2000;
const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;
const VK_FORMAT_B8G8R8A8_SRGB: u32 = 50;
const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;
const VK_COLOR_SPACE_SRGB_NONLINEAR_KHR: u32 = 0;

const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_POW: u32 = 26;
const GLSL_EXP: u32 = 27;
const GLSL_SQRT: u32 = 31;
const GLSL_FABS: u32 = 4;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_FMIX: u32 = 46;
const GLSL_LENGTH: u32 = 66;
const GLSL_NORMALIZE: u32 = 69;

type VkSurfaceKHR = u64;
type VkSwapchainKHR = u64;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkExtent2D {
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkSurfaceCapabilitiesKHR {
    min_image_count: u32,
    max_image_count: u32,
    current_extent: VkExtent2D,
    min_image_extent: VkExtent2D,
    max_image_extent: VkExtent2D,
    max_image_array_layers: u32,
    supported_transforms: u32,
    current_transform: u32,
    supported_composite_alpha: u32,
    supported_usage_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkSurfaceFormatKHR {
    format: u32,
    color_space: u32,
}

#[repr(C)]
struct VkSwapchainCreateInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    surface: VkSurfaceKHR,
    min_image_count: u32,
    image_format: u32,
    image_color_space: u32,
    image_extent: VkExtent2D,
    image_array_layers: u32,
    image_usage: VkFlags,
    image_sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
    pre_transform: u32,
    composite_alpha: u32,
    present_mode: u32,
    clipped: u32,
    old_swapchain: VkSwapchainKHR,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkOffset3D {
    x: i32,
    y: i32,
    z: i32,
}

#[repr(C)]
struct VkImageBlit {
    src_subresource: VkImageSubresourceLayers,
    src_offsets: [VkOffset3D; 2],
    dst_subresource: VkImageSubresourceLayers,
    dst_offsets: [VkOffset3D; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkFormatProperties {
    linear_tiling_features: u32,
    optimal_tiling_features: u32,
    buffer_features: u32,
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
    descriptor_pool: u64,
    descriptor_set_count: u32,
    p_set_layouts: *const u64,
}

#[repr(C)]
struct VkDescriptorImageInfo {
    sampler: u64,
    image_view: VkImageView,
    image_layout: u32,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: u64,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const VkDescriptorImageInfo,
    p_buffer_info: *const c_void,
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

type FnGetPhysicalDeviceFormatProperties =
    unsafe extern "system" fn(VkPhysicalDevice, u32, *mut VkFormatProperties);
type FnCmdBlitImage = unsafe extern "system" fn(
    VkCommandBuffer,
    VkImage,
    u32,
    VkImage,
    u32,
    u32,
    *const VkImageBlit,
    u32,
);
type FnCreateDescriptorSetLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut u64,
) -> VkResult;
type FnDestroyDescriptorSetLayout = unsafe extern "system" fn(VkDevice, u64, *const c_void);
type FnCreateDescriptorPool = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut u64,
) -> VkResult;
type FnDestroyDescriptorPool = unsafe extern "system" fn(VkDevice, u64, *const c_void);
type FnAllocateDescriptorSets =
    unsafe extern "system" fn(VkDevice, *const VkDescriptorSetAllocateInfo, *mut u64) -> VkResult;
type FnUpdateDescriptorSets =
    unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type FnCmdBindDescriptorSets = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const u64,
    u32,
    *const u32,
);
type FnCreateSampler = unsafe extern "system" fn(
    VkDevice,
    *const VkSamplerCreateInfo,
    *const c_void,
    *mut u64,
) -> VkResult;
type FnDestroySampler = unsafe extern "system" fn(VkDevice, u64, *const c_void);

#[derive(Clone, Copy)]
struct BlitFns {
    get_format_props: FnGetPhysicalDeviceFormatProperties,
    cmd_blit_image: FnCmdBlitImage,
    create_desc_layout: FnCreateDescriptorSetLayout,
    destroy_desc_layout: FnDestroyDescriptorSetLayout,
    create_desc_pool: FnCreateDescriptorPool,
    destroy_desc_pool: FnDestroyDescriptorPool,
    alloc_desc_sets: FnAllocateDescriptorSets,
    update_desc_sets: FnUpdateDescriptorSets,
    cmd_bind_desc_sets: FnCmdBindDescriptorSets,
    create_sampler: FnCreateSampler,
    destroy_sampler: FnDestroySampler,
}

impl BlitFns {
    unsafe fn load(vk_dev: &VulkanDevice) -> Result<Self, AlError> {
        let loader = vk_dev.vk_loader();
        let inst = vk_dev.vk_instance();
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;
        let dev = vk_dev.vk_device();
        Ok(Self {
            get_format_props: loader
                .instance_proc(inst, b"vkGetPhysicalDeviceFormatProperties\0")?,
            cmd_blit_image: device_proc(gdpa, dev, b"vkCmdBlitImage\0")?,
            create_desc_layout: device_proc(gdpa, dev, b"vkCreateDescriptorSetLayout\0")?,
            destroy_desc_layout: device_proc(gdpa, dev, b"vkDestroyDescriptorSetLayout\0")?,
            create_desc_pool: device_proc(gdpa, dev, b"vkCreateDescriptorPool\0")?,
            destroy_desc_pool: device_proc(gdpa, dev, b"vkDestroyDescriptorPool\0")?,
            alloc_desc_sets: device_proc(gdpa, dev, b"vkAllocateDescriptorSets\0")?,
            update_desc_sets: device_proc(gdpa, dev, b"vkUpdateDescriptorSets\0")?,
            cmd_bind_desc_sets: device_proc(gdpa, dev, b"vkCmdBindDescriptorSets\0")?,
            create_sampler: device_proc(gdpa, dev, b"vkCreateSampler\0")?,
            destroy_sampler: device_proc(gdpa, dev, b"vkDestroySampler\0")?,
        })
    }
}

#[repr(C)]
struct VkPresentInfoKHR {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const VkSemaphore,
    swapchain_count: u32,
    p_swapchains: *const VkSwapchainKHR,
    p_image_indices: *const u32,
    p_results: *mut VkResult,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwapchainPushConstants {
    time_sec: f32,
    aspect: f32,
    is_srgb_swapchain: f32,
    frame_norm: f32,
}

type FnDestroySurfaceKHR = unsafe extern "system" fn(VkInstance, VkSurfaceKHR, *const c_void);
type FnGetPhysicalDeviceSurfaceSupportKHR =
    unsafe extern "system" fn(VkPhysicalDevice, u32, VkSurfaceKHR, *mut u32) -> VkResult;
type FnGetPhysicalDeviceSurfaceCapabilitiesKHR = unsafe extern "system" fn(
    VkPhysicalDevice,
    VkSurfaceKHR,
    *mut VkSurfaceCapabilitiesKHR,
) -> VkResult;
type FnGetPhysicalDeviceSurfaceFormatsKHR = unsafe extern "system" fn(
    VkPhysicalDevice,
    VkSurfaceKHR,
    *mut u32,
    *mut VkSurfaceFormatKHR,
) -> VkResult;
type FnGetPhysicalDeviceSurfacePresentModesKHR =
    unsafe extern "system" fn(VkPhysicalDevice, VkSurfaceKHR, *mut u32, *mut u32) -> VkResult;

type FnCreateSwapchainKHR = unsafe extern "system" fn(
    VkDevice,
    *const VkSwapchainCreateInfoKHR,
    *const c_void,
    *mut VkSwapchainKHR,
) -> VkResult;
type FnDestroySwapchainKHR = unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *const c_void);
type FnGetSwapchainImagesKHR =
    unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *mut u32, *mut VkImage) -> VkResult;
type FnAcquireNextImageKHR = unsafe extern "system" fn(
    VkDevice,
    VkSwapchainKHR,
    u64,
    VkSemaphore,
    VkFence,
    *mut u32,
) -> VkResult;
type FnQueuePresentKHR = unsafe extern "system" fn(VkQueue, *const VkPresentInfoKHR) -> VkResult;

struct WsiSurfaceFns {
    destroy_surface: FnDestroySurfaceKHR,
    get_surface_support: FnGetPhysicalDeviceSurfaceSupportKHR,
    get_surface_caps: FnGetPhysicalDeviceSurfaceCapabilitiesKHR,
    get_surface_formats: FnGetPhysicalDeviceSurfaceFormatsKHR,
    get_surface_present_modes: FnGetPhysicalDeviceSurfacePresentModesKHR,
}

struct SwapchainFns {
    create_swapchain: FnCreateSwapchainKHR,
    destroy_swapchain: FnDestroySwapchainKHR,
    get_swapchain_images: FnGetSwapchainImagesKHR,
    acquire_next_image: FnAcquireNextImageKHR,
    queue_present: FnQueuePresentKHR,
}

type VkQueryPool = u64;

#[repr(C)]
struct VkQueryPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    query_type: u32,
    query_count: u32,
    pipeline_statistics: u32,
}

type FnCreateQueryPool = unsafe extern "system" fn(
    VkDevice,
    *const VkQueryPoolCreateInfo,
    *const c_void,
    *mut VkQueryPool,
) -> VkResult;
type FnDestroyQueryPool = unsafe extern "system" fn(VkDevice, VkQueryPool, *const c_void);
type FnCmdResetQueryPool = unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32, u32);
type FnCmdWriteTimestamp = unsafe extern "system" fn(VkCommandBuffer, VkFlags, VkQueryPool, u32);
type FnGetQueryPoolResults = unsafe extern "system" fn(
    VkDevice,
    VkQueryPool,
    u32,
    u32,
    usize,
    *mut c_void,
    u64,
    u32,
) -> VkResult;

struct DemoTimestampPool {
    device: VkDevice,
    pool: VkQueryPool,
    valid_bits: u32,
    timestamp_period_ns: f32,
    destroy_query_pool: FnDestroyQueryPool,
    cmd_reset_query_pool: FnCmdResetQueryPool,
    cmd_write_timestamp: FnCmdWriteTimestamp,
    get_query_pool_results: FnGetQueryPoolResults,
}

/// Converts a pair of hardware GPU timestamp ticks into elapsed microseconds,
/// respecting `valid_bits` wrap-around and `timestamp_period_ns`.
fn timestamp_ticks_to_us(
    t0: u64,
    t1: u64,
    valid_bits: u32,
    timestamp_period_ns: f32,
) -> Option<f64> {
    if valid_bits == 0 || !timestamp_period_ns.is_finite() || timestamp_period_ns <= 0.0 {
        return None;
    }
    let delta_ticks = timestamp_delta_ticks(t0, t1, valid_bits);
    Some((delta_ticks as f64) * f64::from(timestamp_period_ns) / 1_000.0)
}

impl DemoTimestampPool {
    fn create(vk_dev: &VulkanDevice, slot_count: usize) -> Option<Self> {
        let info = vk_dev.adapter_info();
        let valid_bits = info.graphics_timestamp_valid_bits;
        let timestamp_period_ns = info.timestamp_period_ns();
        if !info.timestamp_compute_and_graphics
            || valid_bits == 0
            || !timestamp_period_ns.is_finite()
            || timestamp_period_ns <= 0.0
            || slot_count == 0
        {
            return None;
        }
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;
        let device = vk_dev.vk_device();
        let create_query_pool: FnCreateQueryPool =
            unsafe { device_proc(gdpa, device, b"vkCreateQueryPool\0") }.ok()?;
        let destroy_query_pool: FnDestroyQueryPool =
            unsafe { device_proc(gdpa, device, b"vkDestroyQueryPool\0") }.ok()?;
        let cmd_reset_query_pool: FnCmdResetQueryPool =
            unsafe { device_proc(gdpa, device, b"vkCmdResetQueryPool\0") }.ok()?;
        let cmd_write_timestamp: FnCmdWriteTimestamp =
            unsafe { device_proc(gdpa, device, b"vkCmdWriteTimestamp\0") }.ok()?;
        let get_query_pool_results: FnGetQueryPoolResults =
            unsafe { device_proc(gdpa, device, b"vkGetQueryPoolResults\0") }.ok()?;

        let ci = VkQueryPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            query_type: VK_QUERY_TYPE_TIMESTAMP,
            query_count: (slot_count as u32) * 2,
            pipeline_statistics: 0,
        };
        let mut pool: VkQueryPool = VK_NULL_HANDLE;
        let res = unsafe { create_query_pool(device, &ci, ptr::null(), &mut pool) };
        if res != VK_SUCCESS || pool == VK_NULL_HANDLE {
            return None;
        }
        Some(Self {
            device,
            pool,
            valid_bits,
            timestamp_period_ns,
            destroy_query_pool,
            cmd_reset_query_pool,
            cmd_write_timestamp,
            get_query_pool_results,
        })
    }

    fn record_begin(&self, cmd: VkCommandBuffer, slot_idx: usize) {
        let base = (slot_idx as u32) * 2;
        unsafe {
            (self.cmd_reset_query_pool)(cmd, self.pool, base, 2);
            (self.cmd_write_timestamp)(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, self.pool, base);
        }
    }

    fn record_end(&self, cmd: VkCommandBuffer, slot_idx: usize) {
        let end_query = (slot_idx as u32) * 2 + 1;
        unsafe {
            (self.cmd_write_timestamp)(
                cmd,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                self.pool,
                end_query,
            );
        }
    }

    fn read_slot_us(&self, slot_idx: usize) -> Option<f64> {
        let base = (slot_idx as u32) * 2;
        let mut stamps = [0u64; 2];
        let res = unsafe {
            (self.get_query_pool_results)(
                self.device,
                self.pool,
                base,
                2,
                size_of::<[u64; 2]>(),
                stamps.as_mut_ptr().cast::<c_void>(),
                size_of::<u64>() as u64,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        };
        if res != VK_SUCCESS {
            return None;
        }
        timestamp_ticks_to_us(
            stamps[0],
            stamps[1],
            self.valid_bits,
            self.timestamp_period_ns,
        )
    }

    fn destroy(self) {
        if self.pool != VK_NULL_HANDLE {
            unsafe {
                (self.destroy_query_pool)(self.device, self.pool, ptr::null());
            }
        }
    }
}

impl WsiSurfaceFns {
    unsafe fn load(vk_dev: &VulkanDevice) -> Result<Self, AlError> {
        let loader = vk_dev.vk_loader();
        let inst = vk_dev.vk_instance();
        Ok(Self {
            destroy_surface: loader.instance_proc(inst, b"vkDestroySurfaceKHR\0")?,
            get_surface_support: loader
                .instance_proc(inst, b"vkGetPhysicalDeviceSurfaceSupportKHR\0")?,
            get_surface_caps: loader
                .instance_proc(inst, b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR\0")?,
            get_surface_formats: loader
                .instance_proc(inst, b"vkGetPhysicalDeviceSurfaceFormatsKHR\0")?,
            get_surface_present_modes: loader
                .instance_proc(inst, b"vkGetPhysicalDeviceSurfacePresentModesKHR\0")?,
        })
    }
}

impl SwapchainFns {
    unsafe fn load(vk_dev: &VulkanDevice) -> Result<Self, AlError> {
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;
        let dev = vk_dev.vk_device();
        Ok(Self {
            create_swapchain: device_proc(gdpa, dev, b"vkCreateSwapchainKHR\0")?,
            destroy_swapchain: device_proc(gdpa, dev, b"vkDestroySwapchainKHR\0")?,
            get_swapchain_images: device_proc(gdpa, dev, b"vkGetSwapchainImagesKHR\0")?,
            acquire_next_image: device_proc(gdpa, dev, b"vkAcquireNextImageKHR\0")?,
            queue_present: device_proc(gdpa, dev, b"vkQueuePresentKHR\0")?,
        })
    }
}

/// Configuration for running the live native window & Vulkan swapchain presentation loop.
#[derive(Debug, Clone)]
pub struct SwapchainDemoConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    /// `None` runs interactively until closed (`Esc` / window close); `Some(n)` self-closes after `n` presented frames.
    pub demo_frames: Option<u64>,
    pub preferred_present_mode: PresentMode,
    /// Optional closed-loop `FramePacer` FPS cap (e.g. `Some(60)`).
    pub target_fps: Option<u32>,
    /// Number of initial warmup/resize frames before resetting `FramePacer` for steady-state stats.
    pub pacer_warmup_frames: u64,
    /// Optional `(at_frame_index, new_width, new_height)` scripted OS resize steps.
    pub simulated_resize_sequence: Vec<(u64, u32, u32)>,
    /// Optional PNG path where the final presented frame is saved.
    pub capture_png_path: Option<PathBuf>,
    /// Force headless offscreen mode even when a desktop display server is available.
    pub force_headless: bool,
}

impl Default for SwapchainDemoConfig {
    fn default() -> Self {
        Self {
            title: "AnotherLayer — Live Vulkan Swapchain".to_owned(),
            width: 1280,
            height: 720,
            demo_frames: Some(60),
            preferred_present_mode: PresentMode::Mailbox,
            target_fps: Some(60),
            pacer_warmup_frames: 0,
            simulated_resize_sequence: Vec::new(),
            capture_png_path: None,
            force_headless: false,
        }
    }
}

/// Telemetry & validation report produced by [`run_swapchain_demo`].
#[derive(Debug, Clone)]
pub struct SwapchainDemoReport {
    pub device_name: String,
    pub api_version: String,
    pub wsi_platform: WsiPlatform,
    pub is_headless_fallback: bool,
    pub swapchain_format: u32,
    pub swapchain_color_space: u32,
    pub present_mode_selected: PresentMode,
    pub swapchain_image_count: usize,
    pub frames_in_flight: usize,
    pub frames_presented: u64,
    pub resize_events_observed: u64,
    pub swapchain_recreate_count: u64,
    pub out_of_date_or_suboptimal_count: u64,
    pub final_extent: (u32, u32),
    pub pacer_stats: Option<FramePaceStats>,
    pub gpu_frame_mean_us: f64,
    pub gpu_frame_p50_us: f64,
    pub gpu_frame_p99_us: f64,
    pub captured_png_sha256: Option<String>,
    pub captured_png_dimensions: Option<(u32, u32)>,
    pub captured_non_black_pixels: usize,
    pub clean_shutdown: bool,
}

// Wayland can interleave key and pointer callbacks in one dispatch. Keep
// the two existing queues and record only the boundaries between runs.
#[cfg(target_os = "linux")]
#[derive(Default)]
struct InputOrder(Vec<(usize, usize)>);

#[cfg(target_os = "linux")]
impl InputOrder {
    fn before_pointer(&mut self, keys: usize, mouse: usize) {
        if keys > self.0.last().map_or(0, |&(n, _)| n) {
            self.0.push((keys, mouse));
        }
    }

    fn dispatch<K, M>(self, keys: &[K], mouse: &[M], mut emit: impl FnMut(&[M], &[K])) {
        let (mut k, mut m) = (0, 0);
        for (next_k, next_m) in self.0 {
            emit(&mouse[m..next_m], &keys[k..next_k]);
            (k, m) = (next_k, next_m);
        }
        emit(&mouse[m..], &keys[k..]);
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct WindowEventSnapshot {
    should_close: bool,
    resized_to: Option<(u32, u32)>,
    minimized: bool,
}

#[cfg(target_os = "linux")]
#[derive(Clone)]
enum InputUpdate {
    Keyboard(HostKey, Option<std::sync::Arc<KeyboardProfile>>),
    // Keep focus and raw motion in the same ordered run as key updates.
    Pointer(VirtualWindowEvent),
    PointerRemoved,
}

trait NativeOsWindow {
    fn platform(&self) -> WsiPlatform;
    fn client_extent(&self) -> (u32, u32);
    fn poll_events(&mut self) -> WindowEventSnapshot;
    #[cfg(target_os = "linux")]
    fn set_title(&mut self, _title: &str) {}
    #[cfg(target_os = "linux")]
    fn set_pointer_lock(&mut self, _hwnd: u64, _enabled: bool) {}
    #[cfg(target_os = "linux")]
    fn pointer_lock_inhibited(&self) -> bool {
        false
    }
    #[cfg(target_os = "linux")]
    fn discard_keyboard(&mut self) {}
    #[cfg(target_os = "linux")]
    fn keyboard_snapshot(&self) -> Option<InputUpdate> {
        None
    }
    #[cfg(target_os = "linux")]
    fn take_input_updates(&mut self) -> Vec<InputUpdate> {
        Vec::new()
    }
    #[cfg(target_os = "linux")]
    fn take_input_order(&mut self) -> InputOrder {
        InputOrder::default()
    }
    /// Pending mouse input as `(window message, wParam, x, y)` in client coordinates.
    #[cfg(target_os = "linux")]
    fn take_mouse_events(&mut self) -> Vec<(u32, u32, i32, i32)> {
        Vec::new()
    }
    fn sync_pending_resize(&mut self) {}
    fn request_resize(&mut self, width: u32, height: u32);
    fn create_vk_surface(&self, vk_dev: &VulkanDevice) -> Result<VkSurfaceKHR, AlError>;
}

#[cfg(target_os = "windows")]
mod os_window {
    use super::*;

    const VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR: u32 = 1_000_009_000;
    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const CW_USEDEFAULT: i32 = i32::MIN;
    const SW_SHOW: i32 = 5;
    const PM_REMOVE: u32 = 0x0001;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_CLOSE: u32 = 0x0010;
    const WM_NCCREATE: u32 = 0x0081;
    const WM_KEYDOWN: u32 = 0x0100;
    const VK_ESCAPE: usize = 0x1B;
    const SIZE_MINIMIZED: usize = 1;
    const GWLP_USERDATA: i32 = -21;
    const GWLP_HINSTANCE: i32 = -6;
    const GWL_STYLE: i32 = -16;
    const SWP_NOMOVE: u32 = 0x0002;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;
    const IDC_ARROW: usize = 32512;

    #[repr(C)]
    struct VkWin32SurfaceCreateInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        hinstance: *mut c_void,
        hwnd: *mut c_void,
    }

    type FnCreateWin32SurfaceKHR = unsafe extern "system" fn(
        VkInstance,
        *const VkWin32SurfaceCreateInfoKHR,
        *const c_void,
        *mut VkSurfaceKHR,
    ) -> VkResult;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Win32Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct Win32Msg {
        hwnd: *mut c_void,
        message: u32,
        _pad0: u32,
        wparam: usize,
        lparam: isize,
        time: u32,
        pt_x: i32,
        pt_y: i32,
        l_private: u32,
    }
    const _: () = assert!(size_of::<Win32Msg>() == 48);

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: *mut c_void,
        h_icon: *mut c_void,
        h_cursor: *mut c_void,
        hbr_background: *mut c_void,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: *mut c_void,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> *mut c_void;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassExW(lpwcx: *const WndClassExW) -> u16;
        fn UnregisterClassW(lp_class_name: *const u16, h_instance: *mut c_void) -> i32;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: *mut c_void,
            h_menu: *mut c_void,
            h_instance: *mut c_void,
            lp_param: *mut c_void,
        ) -> *mut c_void;
        fn DestroyWindow(hwnd: *mut c_void) -> i32;
        fn ShowWindow(hwnd: *mut c_void, n_cmd_show: i32) -> i32;
        fn PeekMessageW(
            lp_msg: *mut Win32Msg,
            hwnd: *mut c_void,
            w_msg_filter_min: u32,
            w_msg_filter_max: u32,
            w_remove_msg: u32,
        ) -> i32;
        fn TranslateMessage(lp_msg: *const Win32Msg) -> i32;
        fn DispatchMessageW(lp_msg: *const Win32Msg) -> isize;
        fn DefWindowProcW(hwnd: *mut c_void, msg: u32, wparam: usize, lparam: isize) -> isize;
        fn AdjustWindowRectEx(
            lp_rect: *mut Win32Rect,
            dw_style: u32,
            b_menu: i32,
            dw_ex_style: u32,
        ) -> i32;
        fn SetWindowPos(
            hwnd: *mut c_void,
            hwnd_insert_after: *mut c_void,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            u_flags: u32,
        ) -> i32;
        fn GetClientRect(hwnd: *mut c_void, lp_rect: *mut Win32Rect) -> i32;
        fn SetWindowLongPtrW(hwnd: *mut c_void, n_index: i32, dw_new_long: isize) -> isize;
        fn GetWindowLongPtrW(hwnd: *mut c_void, n_index: i32) -> isize;
        fn LoadCursorW(h_instance: *mut c_void, lp_cursor_name: *const u16) -> *mut c_void;
        fn IsWindow(hwnd: *mut c_void) -> i32;
        fn IsIconic(hwnd: *mut c_void) -> i32;
    }

    struct Win32State {
        width: u32,
        height: u32,
        resized: bool,
        minimized: bool,
        should_close: bool,
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: *mut c_void,
        msg: u32,
        wparam: usize,
        lparam: isize,
    ) -> isize {
        if msg == WM_NCCREATE {
            let create_ptr = *(lparam as *const *mut c_void);
            let _ = SetWindowLongPtrW(hwnd, GWLP_USERDATA, create_ptr as isize);
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        }

        let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut Win32State;
        if !ptr.is_null() {
            let state = &mut *ptr;
            match msg {
                WM_SIZE => {
                    let w = (lparam as usize & 0xFFFF) as u32;
                    let h = ((lparam as usize >> 16) & 0xFFFF) as u32;
                    state.width = w;
                    state.height = h;
                    state.minimized = wparam == SIZE_MINIMIZED || w == 0 || h == 0;
                    state.resized = true;
                    return 0;
                }
                WM_CLOSE | WM_DESTROY => {
                    state.should_close = true;
                    return 0;
                }
                WM_KEYDOWN if wparam == VK_ESCAPE => {
                    state.should_close = true;
                    return 0;
                }
                _ => {}
            }
        }
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }

    fn to_utf16_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub(super) struct Win32Window {
        hinstance: *mut c_void,
        hwnd: *mut c_void,
        class_name: Vec<u16>,
        state: Box<Win32State>,
    }

    impl Win32Window {
        pub(super) fn try_open(
            title: &str,
            width: u32,
            height: u32,
        ) -> Result<Option<Self>, AlError> {
            let hinstance = unsafe { GetModuleHandleW(ptr::null()) };
            let unique_class = format!("AnotherLayerSwapchainClass_{}", std::process::id());
            let class_name = to_utf16_nul(&unique_class);
            let title_w = to_utf16_nul(title);
            let cursor = unsafe { LoadCursorW(ptr::null_mut(), IDC_ARROW as *const u16) };

            let wc = WndClassExW {
                cb_size: size_of::<WndClassExW>() as u32,
                style: 0x0020, // CS_OWNDC
                lpfn_wnd_proc: wnd_proc,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: hinstance,
                h_icon: ptr::null_mut(),
                h_cursor: cursor,
                hbr_background: ptr::null_mut(),
                lpsz_menu_name: ptr::null(),
                lpsz_class_name: class_name.as_ptr(),
                h_icon_sm: ptr::null_mut(),
            };
            let atom = unsafe { RegisterClassExW(&wc) };
            if atom == 0 {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    "RegisterClassExW failed",
                ));
            }

            let style = WS_OVERLAPPEDWINDOW | WS_VISIBLE;
            let mut rect = Win32Rect {
                left: 0,
                top: 0,
                right: width.max(64) as i32,
                bottom: height.max(64) as i32,
            };
            unsafe {
                let _ = AdjustWindowRectEx(&mut rect, style, 0, 0);
            }

            let mut state = Box::new(Win32State {
                width: width.max(64),
                height: height.max(64),
                resized: false,
                minimized: false,
                should_close: false,
            });
            let state_ptr: *mut Win32State = &mut *state;

            let hwnd = unsafe {
                CreateWindowExW(
                    0,
                    class_name.as_ptr(),
                    title_w.as_ptr(),
                    style,
                    CW_USEDEFAULT,
                    CW_USEDEFAULT,
                    rect.right - rect.left,
                    rect.bottom - rect.top,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    hinstance,
                    state_ptr.cast(),
                )
            };
            if hwnd.is_null() {
                unsafe {
                    let _ = UnregisterClassW(class_name.as_ptr(), hinstance);
                }
                return Ok(None);
            }
            unsafe {
                let _ = ShowWindow(hwnd, SW_SHOW);
            }
            let mut client = Win32Rect::default();
            if unsafe { GetClientRect(hwnd, &mut client) } != 0 {
                state.width = (client.right - client.left).max(0) as u32;
                state.height = (client.bottom - client.top).max(0) as u32;
                state.resized = false;
            }
            Ok(Some(Self {
                hinstance,
                hwnd,
                class_name,
                state,
            }))
        }
    }

    impl NativeOsWindow for Win32Window {
        fn platform(&self) -> WsiPlatform {
            WsiPlatform::WindowsWin32
        }

        fn client_extent(&self) -> (u32, u32) {
            (self.state.width, self.state.height)
        }

        fn poll_events(&mut self) -> WindowEventSnapshot {
            let mut msg: Win32Msg = unsafe { zeroed() };
            unsafe {
                while PeekMessageW(&mut msg, self.hwnd, 0, 0, PM_REMOVE) != 0 {
                    let _ = TranslateMessage(&msg);
                    let _ = DispatchMessageW(&msg);
                }
            }
            let resized_to = if self.state.resized {
                self.state.resized = false;
                Some((self.state.width, self.state.height))
            } else {
                None
            };
            WindowEventSnapshot {
                should_close: self.state.should_close,
                resized_to,
                minimized: self.state.minimized,
            }
        }

        fn request_resize(&mut self, width: u32, height: u32) {
            let mut rect = Win32Rect {
                left: 0,
                top: 0,
                right: width.max(64) as i32,
                bottom: height.max(64) as i32,
            };
            unsafe {
                let _ = AdjustWindowRectEx(&mut rect, WS_OVERLAPPEDWINDOW | WS_VISIBLE, 0, 0);
                let _ = SetWindowPos(
                    self.hwnd,
                    ptr::null_mut(),
                    0,
                    0,
                    rect.right - rect.left,
                    rect.bottom - rect.top,
                    SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
                );
            }
            let _ = self.poll_events();
            self.state.width = width.max(64);
            self.state.height = height.max(64);
            self.state.resized = true;
        }

        fn create_vk_surface(&self, vk_dev: &VulkanDevice) -> Result<VkSurfaceKHR, AlError> {
            let create_surface: FnCreateWin32SurfaceKHR = unsafe {
                vk_dev
                    .vk_loader()
                    .instance_proc(vk_dev.vk_instance(), b"vkCreateWin32SurfaceKHR\0")?
            };
            let mut info = VkWin32SurfaceCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
                p_next: ptr::null(),
                flags: 0,
                hinstance: self.hinstance,
                hwnd: self.hwnd,
            };
            let mut surface: VkSurfaceKHR = VK_NULL_HANDLE;
            let mut res =
                unsafe { create_surface(vk_dev.vk_instance(), &info, ptr::null(), &mut surface) };
            if res != VK_SUCCESS || surface == VK_NULL_HANDLE {
                // Retry once with the host process HINSTANCE in case the ICD requires an OS module handle.
                let host_hinst = unsafe { GetModuleHandleW(ptr::null()) };
                if !host_hinst.is_null() && host_hinst != self.hinstance {
                    info.hinstance = host_hinst;
                    surface = VK_NULL_HANDLE;
                    res = unsafe {
                        create_surface(vk_dev.vk_instance(), &info, ptr::null(), &mut surface)
                    };
                }
            }
            if res != VK_SUCCESS || surface == VK_NULL_HANDLE {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    format!("vkCreateWin32SurfaceKHR failed: {res}"),
                ));
            }
            Ok(surface)
        }
    }

    impl Drop for Win32Window {
        fn drop(&mut self) {
            if !self.hwnd.is_null() {
                unsafe {
                    let _ = SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
                    let _ = DestroyWindow(self.hwnd);
                }
                self.hwnd = ptr::null_mut();
            }
            if !self.hinstance.is_null() {
                unsafe {
                    let _ = UnregisterClassW(self.class_name.as_ptr(), self.hinstance);
                }
            }
        }
    }

    /// Non-owning attachment to a caller-created Win32 `HWND` (`VK_KHR_win32_surface`).
    pub(super) struct ExternalWin32Window {
        hinstance: *mut c_void,
        hwnd: *mut c_void,
    }

    impl ExternalWin32Window {
        pub(super) fn try_attach(hwnd_u64: u64) -> Option<Self> {
            if hwnd_u64 == 0 {
                return None;
            }
            let hwnd = hwnd_u64 as usize as *mut c_void;
            if unsafe { IsWindow(hwnd) } == 0 {
                return None;
            }
            let mut hinstance = unsafe { GetWindowLongPtrW(hwnd, GWLP_HINSTANCE) as *mut c_void };
            if hinstance.is_null() {
                hinstance = unsafe { GetModuleHandleW(ptr::null()) };
            }
            Some(Self { hinstance, hwnd })
        }
    }

    impl NativeOsWindow for ExternalWin32Window {
        fn platform(&self) -> WsiPlatform {
            WsiPlatform::WindowsWin32
        }

        fn client_extent(&self) -> (u32, u32) {
            if unsafe { IsWindow(self.hwnd) == 0 || IsIconic(self.hwnd) != 0 } {
                return (0, 0);
            }
            let mut client = Win32Rect::default();
            if unsafe { GetClientRect(self.hwnd, &mut client) } != 0 {
                (
                    (client.right - client.left).max(0) as u32,
                    (client.bottom - client.top).max(0) as u32,
                )
            } else {
                (0, 0)
            }
        }

        fn poll_events(&mut self) -> WindowEventSnapshot {
            let alive = unsafe { IsWindow(self.hwnd) != 0 };
            let (w, h) = self.client_extent();
            WindowEventSnapshot {
                should_close: !alive,
                resized_to: None,
                minimized: alive && (w == 0 || h == 0),
            }
        }

        fn request_resize(&mut self, width: u32, height: u32) {
            if unsafe { IsWindow(self.hwnd) } == 0 {
                return;
            }
            let style = unsafe { GetWindowLongPtrW(self.hwnd, GWL_STYLE) as u32 };
            let mut rect = Win32Rect {
                left: 0,
                top: 0,
                right: width.max(64) as i32,
                bottom: height.max(64) as i32,
            };
            unsafe {
                let _ = AdjustWindowRectEx(&mut rect, style, 0, 0);
                let _ = SetWindowPos(
                    self.hwnd,
                    ptr::null_mut(),
                    0,
                    0,
                    rect.right - rect.left,
                    rect.bottom - rect.top,
                    SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
                );
            }
        }

        fn create_vk_surface(&self, vk_dev: &VulkanDevice) -> Result<VkSurfaceKHR, AlError> {
            let create_surface: FnCreateWin32SurfaceKHR = unsafe {
                vk_dev
                    .vk_loader()
                    .instance_proc(vk_dev.vk_instance(), b"vkCreateWin32SurfaceKHR\0")?
            };
            let mut info = VkWin32SurfaceCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
                p_next: ptr::null(),
                flags: 0,
                hinstance: self.hinstance,
                hwnd: self.hwnd,
            };
            let mut surface: VkSurfaceKHR = VK_NULL_HANDLE;
            let mut res =
                unsafe { create_surface(vk_dev.vk_instance(), &info, ptr::null(), &mut surface) };
            if res != VK_SUCCESS || surface == VK_NULL_HANDLE {
                // Retry once with the host process HINSTANCE in case the ICD requires an OS module handle.
                let host_hinst = unsafe { GetModuleHandleW(ptr::null()) };
                if !host_hinst.is_null() && host_hinst != self.hinstance {
                    info.hinstance = host_hinst;
                    surface = VK_NULL_HANDLE;
                    res = unsafe {
                        create_surface(vk_dev.vk_instance(), &info, ptr::null(), &mut surface)
                    };
                }
            }
            if res != VK_SUCCESS || surface == VK_NULL_HANDLE {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    format!("vkCreateWin32SurfaceKHR failed: {res}"),
                ));
            }
            Ok(surface)
        }
    }

    pub(super) fn attach_external_hwnd(
        vk_dev: &VulkanDevice,
        hwnd_u64: u64,
    ) -> Option<Box<dyn NativeOsWindow>> {
        let has_win32 = vk_dev
            .enabled_instance_extensions()
            .iter()
            .any(|e| e == "VK_KHR_win32_surface");
        if !has_win32 || !vk_dev.swapchain_extension_enabled() {
            return None;
        }
        ExternalWin32Window::try_attach(hwnd_u64).map(|w| Box::new(w) as Box<dyn NativeOsWindow>)
    }

    pub(super) fn query_win32_client_extent(hwnd_u64: u64) -> Option<(u32, u32)> {
        ExternalWin32Window::try_attach(hwnd_u64).map(|w| w.client_extent())
    }

    pub(super) fn try_open_fallback_window(
        _vk_dev: &VulkanDevice,
        _target: &SwapchainSurfaceTarget,
        _width: u32,
        _height: u32,
        _failed_platform: WsiPlatform,
    ) -> Option<Box<dyn NativeOsWindow>> {
        None
    }

    pub(super) fn try_open_native_window(
        vk_dev: &VulkanDevice,
        title: &str,
        width: u32,
        height: u32,
    ) -> Result<Option<Box<dyn NativeOsWindow>>, AlError> {
        let has_win32 = vk_dev
            .enabled_instance_extensions()
            .iter()
            .any(|e| e == "VK_KHR_win32_surface");
        if !has_win32 || !vk_dev.swapchain_extension_enabled() {
            return Ok(None);
        }
        Ok(Win32Window::try_open(title, width, height)?
            .map(|w| Box::new(w) as Box<dyn NativeOsWindow>))
    }
}

mod keyboard;
pub use keyboard::{virtual_key_for_scan, KeyboardProfile};

#[cfg(all(target_os = "linux", feature = "xkb-test"))]
pub use os_window::TestKeyboard;

#[cfg(target_os = "linux")]
mod os_window {
    #[cfg(feature = "xkb-test")]
    mod fixture;
    mod xkb;
    #[cfg(feature = "xkb-test")]
    pub use fixture::TestKeyboard;
    mod xkeyboard;

    impl InputUpdate {
        fn plain(key: HostKey) -> Self {
            Self::Keyboard(key, None)
        }

        fn signal(map: Option<&xkb::Map>, action: KeyAction) -> Self {
            Self::Keyboard(xkb::signal(map, action), map.and_then(xkb::Map::profile))
        }

        fn order_held(updates: &mut [Self]) {
            // Physical Ctrl must already be held when RAlt decides whether
            // the guest needs an additional synthetic Ctrl.
            updates.sort_unstable_by_key(
                |update| !matches!(update, Self::Keyboard(k, _) if matches!(k.vkey, 162 | 163)),
            );
        }
    }

    use super::*;
    use std::collections::VecDeque;
    use std::ffi::CString;
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    const RTLD_LAZY: i32 = 1;
    const VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR: u32 = 1_000_005_000;
    const VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR: u32 = 1_000_006_000;
    const XCB_COPY_FROM_PARENT: u32 = 0;
    const XCB_WINDOW_CLASS_INPUT_OUTPUT: u16 = 1;
    const XCB_CW_EVENT_MASK: u32 = 2048;
    const XCB_EVENT_MASK_KEY_PRESS: u32 = 1;
    const XCB_EVENT_MASK_KEY_RELEASE: u32 = 2;
    // Spec: https://www.x.org/releases/current/doc/xproto/x11protocol.html (FocusChange, KeymapState)
    const XCB_EVENT_MASK_FOCUS: u32 = (1 << 21) | (1 << 14);
    const XCB_EVENT_MASK_STRUCTURE_NOTIFY: u32 = 131_072;
    const XCB_CONFIG_WINDOW_WIDTH: u16 = 4;
    const XCB_CONFIG_WINDOW_HEIGHT: u16 = 8;
    const XCB_PROP_MODE_REPLACE: u8 = 0;
    const XCB_ATOM_STRING: u32 = 31;
    const XCB_ATOM_WM_NAME: u32 = 39;
    const XCB_ATOM_ATOM: u32 = 4;
    const XCB_KEY_PRESS: u8 = 2;
    const XCB_KEY_RELEASE: u8 = 3;
    const XCB_CONFIGURE_NOTIFY: u8 = 22;
    const XCB_CLIENT_MESSAGE: u8 = 33;

    #[repr(C)]
    struct VkXcbSurfaceCreateInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        connection: *mut c_void,
        window: u32,
    }

    type FnCreateXcbSurfaceKHR = unsafe extern "system" fn(
        VkInstance,
        *const VkXcbSurfaceCreateInfoKHR,
        *const c_void,
        *mut VkSurfaceKHR,
    ) -> VkResult;

    #[repr(C)]
    struct VkWaylandSurfaceCreateInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        display: *mut c_void,
        surface: *mut c_void,
    }

    type FnCreateWaylandSurfaceKHR = unsafe extern "system" fn(
        VkInstance,
        *const VkWaylandSurfaceCreateInfoKHR,
        *const c_void,
        *mut VkSurfaceKHR,
    ) -> VkResult;

    #[repr(C)]
    struct XcbScreen {
        root: u32,
        default_colormap: u32,
        white_pixel: u32,
        black_pixel: u32,
        current_input_masks: u32,
        width_in_pixels: u16,
        height_in_pixels: u16,
        width_in_millimeters: u16,
        height_in_millimeters: u16,
        min_installed_maps: u16,
        max_installed_maps: u16,
        root_visual: u32,
        backing_stores: u8,
        save_unders: u8,
        root_depth: u8,
        allowed_depths_len: u8,
    }

    #[repr(C)]
    struct XcbScreenIterator {
        data: *mut XcbScreen,
        rem: i32,
        index: i32,
    }

    #[repr(C)]
    struct XcbInternAtomReply {
        response_type: u8,
        pad0: u8,
        sequence: u16,
        length: u32,
        atom: u32,
    }

    #[repr(C)]
    struct XcbGenericEvent {
        response_type: u8,
        pad0: u8,
        sequence: u16,
        pad: [u32; 7],
        full_sequence: u32,
    }

    #[repr(C)]
    struct XcbConfigureNotifyEvent {
        response_type: u8,
        pad0: u8,
        sequence: u16,
        event: u32,
        window: u32,
        above_sibling: u32,
        x: i16,
        y: i16,
        width: u16,
        height: u16,
        border_width: u16,
        override_redirect: u8,
        pad1: u8,
    }

    #[repr(C)]
    struct XcbClientMessageEvent {
        response_type: u8,
        format: u8,
        sequence: u16,
        window: u32,
        type_: u32,
        data: [u32; 5],
    }

    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }

    const POLLIN: i16 = 0x0001;
    // Spec: https://man7.org/linux/man-pages/man2/poll.2.html
    const POLLOUT: i16 = 0x0004;
    // Spec: https://man7.org/linux/man-pages/man2/shutdown.2.html
    const SHUT_RDWR: i32 = 2;

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }

    extern "C" {
        fn free(ptr: *mut c_void);

        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
        // Spec: https://man7.org/linux/man-pages/man2/shutdown.2.html
        fn shutdown(fd: i32, how: i32) -> i32;
    }

    #[test]
    fn linux_keyboard_snapshot_and_focus_boundary_reach_consumer() {
        let hwnd = 0xff00_574c_0181;
        register_virtual_hwnd(hwnd, "held", 100, 100, false);
        let mut keys = WaylandKeyboard::default();
        keys.enter([42]);
        keys.leave();
        push_virtual_hwnd_events(hwnd, &keys.pending, None, false);
        let events = drain_virtual_hwnd_events(hwnd);
        unregister_virtual_hwnd(hwnd);
        assert_eq!(events.len(), 3, "held, release and composition reset");
    }

    #[test]
    fn linux_keyboard_minimize_and_replacement_release() {
        let hwnd = 0xff00_574c_0182;
        register_virtual_hwnd(hwnd, "boundary", 100, 100, false);
        let mut keys = WaylandKeyboard::default();
        keys.key(30, true);
        push_virtual_hwnd_events(hwnd, &keys.pending, None, false);
        let _ = drain_virtual_hwnd_events(hwnd);
        update_virtual_hwnd_extent(hwnd, 0, 0);
        let down = virtual_hwnd_key_down(Some(hwnd), 65);
        let events = drain_virtual_hwnd_events(hwnd);
        unregister_virtual_hwnd(hwnd);
        assert!(!down);
        assert_eq!(events, [test_key(65, 30, false), reset_event()]);
    }

    #[test]
    fn linux_keyboard_order_across_windows() {
        let [a, b, c] = [0xff00_574c_0184, 0xff00_574c_0185, 0xff00_574c_0186];
        for h in [a, b, c] {
            register_virtual_hwnd(h, "order", 1, 1, false);
        }
        for h in [b, c, a, b] {
            post_close_to_virtual_hwnd(h);
        }
        let got = drain_linux_virtual_input_events(&[a, b]);
        assert_eq!(
            got.into_iter().map(|(h, _)| h).collect::<Vec<_>>(),
            [b, a, b]
        );
        assert_eq!(drain_virtual_hwnd_events(c).len(), 1);
        for h in [a, b, c] {
            unregister_virtual_hwnd(h);
        }
    }

    #[test]
    fn linux_keyboard_replaced_bridge_discards_prior_repeats() {
        let hwnd = 0xff00_574c_0189;
        register_virtual_hwnd(hwnd, "replace", 10, 10, false);
        for leave in [false, true] {
            let mut keys = WaylandKeyboard::default();
            keys.key(30, true);
            keys.key(30, true);
            if leave {
                keys.leave();
            }
            push_virtual_hwnd_events(hwnd, &keys.pending, None, false);
            attach_headless_hwnd_bridge(hwnd).unwrap();
            let events = drain_virtual_hwnd_events(hwnd);
            assert!(!events.iter().any(
                |e| matches!(e,VirtualWindowEvent::Keyboard(k) if k.action==KeyAction::Repeat)
            ));
            assert_eq!(virtual_hwnd_async_key_state(Some(hwnd), 65), 0);
            assert!(events.contains(&reset_event()));
        }
        unregister_virtual_hwnd(hwnd);
    }

    #[test]
    fn linux_keyboard_overflow_ctrl_held_before_release() {
        use KeyAction::*;
        use VirtualWindowEvent::Keyboard;
        let hwnd = 0xff00_574c_0198;
        let alt = HostKey {
            layout: 0x409,
            ..HostKey::new(165, 0xe038, Down)
        };
        let e = HostKey {
            scan: 18,
            vkey: 69,
            ..alt
        };
        let up = HostKey { action: Up, ..e };
        let ctrl = HostKey {
            scan: 0xe01d,
            vkey: 163,
            ..alt
        };
        let held = HostKey {
            action: Held,
            ..ctrl
        };
        let layout = HostKey {
            layout: 0x407,
            ..HostKey::new(0, 0, Layout)
        };
        let locks = HostKey {
            action: Locks,
            locks: 3,
            altgr: true,
            ..layout
        };
        for count in [8193, 16381] {
            register_virtual_hwnd(hwnd, "ctrl", 1, 1, false);
            push_virtual_hwnd_events(hwnd, &[alt, e].map(InputUpdate::plain), None, false);
            drain_virtual_hwnd_events(hwnd);
            let mut queue = [ctrl, up, layout].map(InputUpdate::plain).to_vec();
            queue.resize(count, InputUpdate::plain(locks));
            push_virtual_hwnd_events(hwnd, &queue, None, false);
            let events = drain_virtual_hwnd_events(hwnd);
            unregister_virtual_hwnd(hwnd);
            assert_eq!(events, [held, up, layout, locks, locks].map(Keyboard));
        }
        // A trailing pair recovers in make order, including when a real
        // Ctrl was pressed after AltGr. Both get the latest mask snapshot.
        for pair in [[alt, ctrl], [ctrl, alt]] {
            register_virtual_hwnd(hwnd, "pair", 1, 1, false);
            let mut queue = pair.map(InputUpdate::plain).to_vec();
            queue.push(InputUpdate::plain(layout));
            queue.resize(16381, InputUpdate::plain(locks));
            push_virtual_hwnd_events(hwnd, &queue, None, false);
            let events = drain_virtual_hwnd_events(hwnd);
            unregister_virtual_hwnd(hwnd);
            let [first, second] = pair.map(|k| HostKey {
                action: Held,
                scan: k.scan,
                vkey: k.vkey,
                ..locks
            });
            assert_eq!(events, [layout, locks, first, second, locks].map(Keyboard));
        }
    }

    #[test]
    fn keyboard_xkb_repeated_overflow_separates_snapshot_and_held_keys() {
        use KeyAction::*;
        use VirtualWindowEvent::Keyboard;
        let hwnd = 0xff00_574c_0373;
        let p = HostKey::new(80, 25, Down);
        let shift = HostKey::new(160, 42, Down);
        let e = HostKey::new(69, 32, Down);
        let d = HostKey::new(68, 32, Down);
        let layout = HostKey {
            layout: 0x409,
            ..HostKey::new(0, 0, Layout)
        };
        let tap = HostKey::new(65, 30, Down);
        register_virtual_hwnd(hwnd, "two overflows", 1, 1, false);
        push_virtual_hwnd_events(hwnd, &[InputUpdate::plain(p)], None, false);
        assert_eq!(drain_virtual_hwnd_events(hwnd), [Keyboard(p)]);
        // The layout and the two held keys now share one publication order.
        let mut events = [e, shift, layout].map(InputUpdate::plain).to_vec();
        events.resize(
            8192,
            InputUpdate::plain(HostKey {
                action: Repeat,
                ..p
            }),
        );
        events.push(InputUpdate::plain(e.release()));
        push_virtual_hwnd_events(hwnd, &events, None, false);
        push_virtual_hwnd_mouse(hwnd, &[(0x201, 0, 0, 0)]);
        // Reuse scan 32 in the new layout before the next compaction.
        let mut events = [d, p.release()].map(InputUpdate::plain).to_vec();
        for _ in 0..4093 {
            events.extend([tap, tap.release()].map(InputUpdate::plain));
        }
        events.extend([shift.release(), d.release()].map(InputUpdate::plain));
        push_virtual_hwnd_events(hwnd, &events, None, false);
        let got = drain_virtual_hwnd_events(hwnd);
        unregister_virtual_hwnd(hwnd);
        assert_eq!(got.len(), 7);
        assert!(matches!(got[2], VirtualWindowEvent::Mouse { .. }));
        let keys: Vec<_> = got
            .into_iter()
            .filter_map(|event| match event {
                Keyboard(key) => Some((key.action, key.scan, key.vkey)),
                _ => None,
            })
            .collect();
        assert_eq!(
            keys,
            [
                (Layout, 0, 0),
                (Held, 42, 160),
                (Held, 32, 68),
                (Up, 25, 80),
                (Up, 42, 160),
                (Up, 32, 68)
            ]
        );
    }

    #[test]
    fn linux_keyboard_overflow_release_context() {
        use KeyAction::*;
        use VirtualWindowEvent::Keyboard;
        let hwnd = 0xff00_574c_0197;
        for signal in [Layout, Locks] {
            for altgr in [true, false] {
                let change = HostKey {
                    layout: if signal == Layout && altgr {
                        0x407
                    } else {
                        0x409
                    },
                    locks: if altgr { 1 } else { 2 },
                    altgr,
                    ..HostKey::new(0, 0, signal)
                };
                let initial = HostKey {
                    layout: if signal == Layout && !altgr {
                        0x407
                    } else {
                        0x409
                    },
                    locks: 0,
                    altgr: !altgr,
                    ..HostKey::new(69, 18, Down)
                };
                let up = HostKey {
                    action: Up,
                    ..initial
                };
                for order in [[up, change], [change, up]] {
                    for count in [8192, 8193, 16383] {
                        register_virtual_hwnd(hwnd, "release", 1, 1, false);
                        let alt = HostKey {
                            scan: 0xe038,
                            vkey: 165,
                            ..initial
                        };
                        push_virtual_hwnd_events(
                            hwnd,
                            &[alt, initial].map(InputUpdate::plain),
                            None,
                            false,
                        );
                        drain_virtual_hwnd_events(hwnd);
                        let mut queue = order.map(InputUpdate::plain).to_vec();
                        for _ in 0..4095 {
                            for action in [Down, Up] {
                                queue.push(InputUpdate::plain(HostKey::new(65, 30, action)));
                            }
                        }
                        queue.resize(count, InputUpdate::plain(HostKey::new(165, 0xe038, Repeat)));
                        push_virtual_hwnd_events(hwnd, &queue, None, false);
                        let events = drain_virtual_hwnd_events(hwnd);
                        unregister_virtual_hwnd(hwnd);
                        assert_eq!(&events[..2], &order.map(Keyboard), "{count}");
                        assert_eq!(events.len(), if count == 8192 { 8192 } else { 3 });
                    }
                }
            }
        }
    }

    #[test]
    fn linux_keyboard_overflow_keeps_uninterrupted_guest_positions() {
        use KeyAction::*;
        use VirtualWindowEvent::Keyboard;
        let hwnd = 0xff00_574c_0192;
        let down = HostKey {
            layout: 0x407,
            ..HostKey::new(90, 21, Down)
        };
        let up = HostKey { action: Up, ..down };
        let reset = HostKey::new(0, 0, Reset);
        let layout = HostKey {
            layout: 0x409,
            ..HostKey::new(0, 0, Layout)
        };
        let locks = HostKey {
            action: Locks,
            locks: 3,
            altgr: true,
            ..layout
        };
        let held = HostKey {
            action: Held,
            layout: 0x409,
            locks: 3,
            altgr: true,
            ..down
        };
        let run = |initial: &[HostKey], count| {
            register_virtual_hwnd(hwnd, "overflow", 1, 1, false);
            push_virtual_hwnd_events(hwnd, &[InputUpdate::plain(down)], None, false);
            assert_eq!(drain_virtual_hwnd_events(hwnd), [Keyboard(down)]);
            let mut queue = initial
                .iter()
                .copied()
                .map(InputUpdate::plain)
                .collect::<Vec<_>>();
            // Release scan 21 on the update that crosses the queue limit.
            while queue.len() < count {
                for action in [Down, Up] {
                    queue.push(InputUpdate::plain(HostKey::new(65, 30, action)));
                }
            }
            assert_eq!(queue.len(), count);
            queue.push(InputUpdate::plain(up));
            push_virtual_hwnd_events(hwnd, &queue, None, false);
            let result = drain_virtual_hwnd_events(hwnd);
            unregister_virtual_hwnd(hwnd);
            result
        };
        assert_eq!(run(&[], 8192), [Keyboard(up)]);
        assert_eq!(
            run(&[layout, locks], 8192),
            [Keyboard(layout), Keyboard(locks), Keyboard(up)]
        );
        // Repeat after a second overflow, including the four recovered packets.
        for count in [8192, 16380] {
            assert_eq!(
                run(&[up, down, layout, locks], count),
                [
                    Keyboard(up),
                    Keyboard(layout),
                    Keyboard(locks),
                    Keyboard(held),
                    Keyboard(up)
                ]
            );
        }
        assert_eq!(
            run(&[up, reset, layout, held], 8192),
            [
                Keyboard(up),
                Keyboard(reset),
                Keyboard(layout),
                Keyboard(held),
                Keyboard(up)
            ]
        );
    }

    #[test]
    fn linux_keyboard_pressure_releases() {
        let hwnd = 0xff00_574c_0183;
        register_virtual_hwnd(hwnd, "pressure", 100, 100, false);
        let mut keys = WaylandKeyboard::default();
        for _ in 0..5000 {
            keys.key(30, true);
            keys.key(30, false);
        }
        keys.leave();
        push_virtual_hwnd_events(hwnd, &keys.pending, None, false);
        let events = drain_virtual_hwnd_events(hwnd);
        unregister_virtual_hwnd(hwnd);
        assert_eq!(events.last(), Some(&reset_event()));
        assert!(events.len() <= 8192);
    }

    #[test]
    fn linux_keyboard_enter_aliases() {
        let hwnd = 0xff00_574c_0187;
        register_virtual_hwnd(hwnd, "Enter", 10, 10, false);
        let mut keys = WaylandKeyboard::default();
        for code in [28, 96] {
            keys.key(code, true);
        }
        keys.key(28, false);
        push_virtual_hwnd_events(hwnd, &keys.pending, None, false);
        let first = virtual_hwnd_async_key_state(Some(hwnd), 13);
        keys.pending.clear();
        keys.key(96, false);
        push_virtual_hwnd_events(hwnd, &keys.pending, None, false);
        let second = virtual_hwnd_async_key_state(Some(hwnd), 13);
        unregister_virtual_hwnd(hwnd);
        assert_eq!((first, second), (i16::MIN | 1, 0));
    }
    #[test]
    fn linux_keyboard_pressure_preserves_mouse_and_resize() {
        let hwnd = 0xff00_574c_0188;
        register_virtual_hwnd(hwnd, "pressure", 1, 1, false);
        push_virtual_hwnd_mouse(hwnd, &[(0x202, 0, 1, 1)]);
        let mut keys = WaylandKeyboard::default();
        for _ in 0..5000 {
            keys.key(30, true);
            keys.key(30, false);
        }
        push_virtual_hwnd_events(hwnd, &[], Some((2, 2)), true);
        push_virtual_hwnd_events(hwnd, &keys.pending, None, false);
        let events = drain_virtual_hwnd_events(hwnd);
        unregister_virtual_hwnd(hwnd);
        assert!(matches!(
            events[..3],
            [
                VirtualWindowEvent::Mouse { message: 0x202, .. },
                VirtualWindowEvent::Resized { .. },
                VirtualWindowEvent::CloseRequested
            ]
        ));
    }
    #[test]
    fn linux_keyboard_xkb_layout_and_group() {
        use std::os::fd::IntoRawFd;
        let Some(fns) = WaylandFns::open() else {
            return;
        };
        if xkb::Library::open(c"libxkbcommon.so.0").is_none()
            || !std::path::Path::new("/usr/share/X11/xkb/symbols/de").exists()
        {
            return;
        }
        let ifaces = XdgIfaces::build(fns.wl_surface_interface);
        let mut state = Box::new(WaylandState {
            relative: PointerProtocol::relative(&fns),
            constraints: PointerProtocol::constraints(&fns),
            lock: PointerLock::Free,
            release_pending: false,
            fns,
            ifaces,
            registry: ptr::null_mut(),
            compositor: ptr::null_mut(),
            xdg_wm_base: ptr::null_mut(),
            xdg_wm_base_ver: 1,
            seat: ptr::null_mut(),
            seat_ver: 1,
            seat_name: 0,
            surface: ptr::null_mut(),
            focus: PointerFocus::default(),
            keyboard: ptr::null_mut(),
            pointer: ptr::null_mut(),
            input_order: InputOrder::default(),
            mouse: super::MouseState::default(),
            width: 100,
            height: 100,
            resized: false,
            should_close: false,
            configured: false,
            keys: WaylandKeyboard {
                close_on_escape: false,
                ..Default::default()
            },
        });

        let keyboard = ptr::dangling_mut::<u8>().cast();
        state.keyboard = keyboard;
        state.focus.keyboard = KeyboardFocus::Inside;
        let data = ptr::from_mut(&mut *state).cast();
        let bytes=b"xkb_keymap { xkb_keycodes { include \"evdev\" }; xkb_types { include \"complete\" }; xkb_compatibility { include \"complete\" override indicator \"Scroll Lock\" { modifiers=Mod3; whichModState=Locked; }; }; xkb_symbols { include \"pc+de+us:2+fr:3\" }; };\0";
        let path = std::env::temp_dir().join(format!("al-keymap-{}", std::process::id()));
        let mut file = std::fs::File::create_new(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        std::io::Write::write_all(&mut file, bytes).unwrap();
        // SAFETY: this test owns the state and transfers a fresh descriptor.
        unsafe {
            wl_on_keymap(data, keyboard, 1, file.into_raw_fd(), bytes.len() as u32);
            wl_on_kb_key(data, keyboard, 0, 0, 21, 1);
            wl_on_kb_mods(data, keyboard, 0, 0, 0, 0, 1);
            wl_on_kb_key(data, keyboard, 0, 1, 21, 0);
            wl_on_kb_key(data, keyboard, 0, 2, 21, 1);
        }
        assert!(
            state.keys.map.is_some(),
            "Failed to load pc+de+us:2+fr:3. Check the XKB layout data and XKB_CONFIG_ROOT."
        );
        let letters: Vec<_> = state
            .keys
            .pending
            .iter()
            .filter_map(|u| match u {
                InputUpdate::Keyboard(k, _) if k.scan == 21 => Some((k.vkey, k.text, k.layout)),
                _ => None,
            })
            .collect();
        assert_eq!(
            letters,
            [
                (90, Some('z'), 0x407),
                (90, None, 0x407),
                (89, Some('y'), 0x409)
            ]
        );
        for (masks, code, ch, layout, dead) in [
            ([0, 0, 0, 2], 16, 'a', 0x40c, false),
            ([0, 1, 0, 0], 30, 'A', 0x407, false),
            ([128, 0, 0, 0], 16, '@', 0x407, false),
            ([128, 0, 0, 0], 18, '€', 0x407, false),
            ([0, 0, 0, 0], 13, '´', 0x407, true),
        ] {
            state.keys.modifiers(masks);
            state.keys.key(code, true);
            let k = state.keys.held[&code];
            assert_eq!(
                (k.text, k.layout, k.dead, k.altgr),
                (Some(ch), layout, dead, masks[0] == 128)
            );
            state.keys.key(code, false);
        }
        // Layout and LED notifications have no keycode, but still carry
        // the current LevelThree state while an older key remains held.
        state.keys.modifiers([128, 0, 0, 0]);
        for (masks, action, altgr) in [
            ([128, 0, 0, 1], KeyAction::Layout, true),
            ([128, 0, 2, 1], KeyAction::Locks, true),
            ([0, 0, 0, 1], KeyAction::Locks, false),
            ([0, 0, 0, 0], KeyAction::Layout, false),
        ] {
            state.keys.modifiers(masks);
            let Some(InputUpdate::Keyboard(k, _)) = state.keys.pending.last() else {
                panic!("missing keyboard notification");
            };
            assert_eq!((k.action, k.altgr), (action, altgr), "{masks:?}");
        }
        // Spec: https://xkbcommon.org/doc/current/group__state.html
        for (masks, locks, flags) in [
            ([0, 0, 2, 0], 1, 0),
            ([0, 0, 16, 0], 2, 0),
            ([0, 0, 32, 0], 4, 0),
            ([1, 4, 50, 0], 7, MK_CONTROL | MK_SHIFT),
            ([0, 0, 0, 0], 0, 0),
        ] {
            // SAFETY: synthetic complete modifier notifications on the live fixture.
            unsafe {
                wl_on_kb_mods(data, keyboard, 0, masks[0], masks[1], masks[2], masks[3]);
            }
            assert_eq!(state.mouse.hwheel_modifiers, flags);
            assert!(
                matches!(state.keys.pending.last(),Some(InputUpdate::Keyboard(k, _)) if k.action==KeyAction::Locks&&k.locks==locks),
                "{masks:?}"
            );
        }
        state.seat_ver = 3;
        // SAFETY: the synthetic v3 listener must ignore this v4 event.
        unsafe {
            wl_on_kb_repeat(data, keyboard, 25, 400);
        }
        assert_eq!(state.keys.rate, 0);
        state.seat_ver = 5;
        // SAFETY: test listener data and proxy identity remain live.
        unsafe {
            wl_on_kb_repeat(data, keyboard, 25, 400);
        }
        let start = std::time::Instant::now();
        state.keys.pending.clear();
        state.keys.key_at(14, true, start);
        for (ms, count) in [(399, 1), (400, 2), (400, 2), (440, 3), (480, 4)] {
            state
                .keys
                .tick(start + std::time::Duration::from_millis(ms));
            assert_eq!(state.keys.pending.len(), count);
        }
        state
            .keys
            .key_at(14, false, start + std::time::Duration::from_millis(481));
        state
            .keys
            .tick(start + std::time::Duration::from_millis(520));
        assert_eq!(state.keys.pending.len(), 5);
        let keys = &mut state.keys;
        keys.pending.clear();
        keys.key_at(30, true, start);
        keys.key_at(42, true, start);
        keys.modifiers([1, 0, 0, 0]);
        keys.tick(start + Duration::from_millis(400));
        assert!(
            matches!(keys.pending.last(),Some(InputUpdate::Keyboard(k, _)) if k.action==KeyAction::Repeat&&k.text==Some('A'))
        );
        keys.key_at(48, true, start);
        keys.configure_repeat(0, 10, start);
        keys.tick(start + Duration::from_secs(60));
        let n = keys.pending.len();
        keys.configure_repeat(20, 50, start);
        keys.tick(start + Duration::from_secs(60));
        keys.tick(start + Duration::from_secs(60));
        assert_eq!(keys.pending.len(), n + 8);
        assert!(
            matches!(keys.pending.last(),Some(InputUpdate::Keyboard(k, _)) if k.text==Some('B'))
        );
        keys.leave();
        keys.tick(start + Duration::from_secs(120));
        assert!(
            matches!(keys.pending.last(),Some(InputUpdate::Keyboard(k, _)) if k.action==KeyAction::Reset)
        );
        let mut code = 21_u32;
        let snapshot = WlArray {
            size: 4,
            alloc: 4,
            data: ptr::from_mut(&mut code).cast(),
        };
        for (group, vkey) in [(1, 89), (0, 90)] {
            // SAFETY: snapshot owns one live u32 and the listener data lives across these calls.
            unsafe {
                wl_on_kb_enter(data, keyboard, 0, ptr::null_mut(), &snapshot);
                wl_on_kb_mods(data, keyboard, 0, 0, 0, 0, group);
            }
            assert_eq!(state.keys.held[&21].vkey, vkey);
            state.leave_keyboard(KeyboardFocus::Outside);
        }
        // A close request may still be queued when the socket dies.
        state.focus.keyboard = KeyboardFocus::Inside;
        state.keys.key(30, true);
        state.should_close = true;
        state.keyboard = ptr::null_mut();
        state.disconnect_input();
        assert!(state.keys.held.is_empty() && state.keys.repeating.is_none());
        assert!(state.keys.map.is_none() && state.keys.rate == 0);
        state.keyboard = keyboard;
        let path = std::env::temp_dir().join(format!("al-keymap-reinit-{}", std::process::id()));
        let mut file = std::fs::File::create_new(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        std::io::Write::write_all(&mut file, bytes).unwrap();
        // SAFETY: fresh descriptor and the original boxed callback state.
        unsafe {
            wl_on_keymap(data, keyboard, 1, file.into_raw_fd(), bytes.len() as u32);
        }
        assert!(state.keys.map.is_some() && state.keys.held.is_empty());
        let lib = xkb::Library::open(c"libxkbcommon.so.0").unwrap();
        // SAFETY: a deliberately absent symbol returns None without invoking it.
        assert!(
            unsafe { dl_sym::<unsafe extern "C" fn()>(lib.0, c"al_missing_xkb_symbol") }.is_none()
        );
        for (i, (format, size, bytes)) in [
            (0, 0, &b""[..]),
            (1, 1, b"x"),
            (1, 4, b"x\0"),
            (1, 4, b"x\0x\0"),
            (1, 4, b"xxxx"),
            (1, 4, b"bad\0"),
            (1, u32::MAX, b"x"),
            (9, 4, b"bad\0"),
        ]
        .into_iter()
        .enumerate()
        {
            let name = format!("al-invalid-keymap-{}-{i}", std::process::id());
            let path = std::env::temp_dir().join(&name);
            for attempt in 0..4 {
                let mut file = std::fs::File::create_new(&path).unwrap();
                std::fs::remove_file(&path).unwrap();
                std::io::Write::write_all(&mut file, bytes).unwrap();
                // SAFETY: one transferred descriptor per call, first on an obsolete proxy.
                unsafe {
                    wl_on_keymap(
                        data,
                        ptr::null_mut(),
                        format,
                        file.try_clone().unwrap().into_raw_fd(),
                        size,
                    );

                    if i == 0 && attempt == 0 {
                        assert!(state.keys.map.is_some());
                    }
                    wl_on_keymap(data, keyboard, format, file.into_raw_fd(), size);
                }
                assert!(state.keys.map.is_none());
            }
            assert!(!std::fs::read_dir("/proc/self/fd")
                .unwrap()
                .flatten()
                .filter_map(|e| std::fs::read_link(e.path()).ok())
                .any(|p| p.to_string_lossy().contains(&name)));
        }
        // SAFETY: invalid fd exercises fallback without transferring any resource.
        unsafe {
            wl_on_keymap(data, keyboard, 0, -1, 0);
        }
        assert!(state.keys.map.is_none());
    }

    #[test]
    fn linux_keyboard_num_lock_and_pause_keep_distinct_scan_identities() {
        let mut keys = WaylandKeyboard::default();
        for code in [69, 119] {
            keys.key(code, true);
            keys.key(code, false);
        }
        let transitions: Vec<_> = keys
            .pending
            .iter()
            .filter_map(|event| match event {
                InputUpdate::Keyboard(k, _) => Some((k.action, k.scan, k.vkey)),
                _ => None,
            })
            .collect();
        use KeyAction::{Down, Up};
        assert_eq!(
            transitions,
            [
                (Down, 0xe045, 0x90),
                (Up, 0xe045, 0x90),
                (Down, 0xe11d, 0x13),
                (Up, 0xe11d, 0x13),
            ]
        );
        for layout in [0x407, 0x409] {
            assert_eq!(virtual_key_for_scan(0x45, layout), Some(0x90));
            assert_eq!(virtual_key_for_scan(0xe045, layout), Some(0x90));
            assert_eq!(virtual_key_for_scan(0xe11d, layout), Some(0x13));
        }
    }

    #[test]
    fn linux_keyboard_physical_positions_and_aliases() {
        let hwnd = 0xff00_574c_0180;
        register_virtual_hwnd(hwnd, "positions", 100, 100, false);
        let mut keys = WaylandKeyboard::default();
        for code in [97, 100, 96, 103, 86, 39, 42, 54] {
            keys.key(code, true);
        }
        keys.key(42, false);
        push_virtual_hwnd_events(hwnd, &keys.pending, None, false);
        let events = drain_virtual_hwnd_events(hwnd);
        let held = [0x10, 0xa0, 0xa1, 0x11, 0xa3, 0x12, 0xa5]
            .map(|vk| virtual_hwnd_key_down(Some(hwnd), vk));
        unregister_virtual_hwnd(hwnd);
        let actual: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                VirtualWindowEvent::Keyboard(k) if k.action == KeyAction::Down => {
                    Some((k.vkey, k.scan))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            actual,
            [
                (0xa3, 0xe01d),
                (0xa5, 0xe038),
                (13, 0xe01c),
                (38, 0xe048),
                (0xe2, 86),
                (0xba, 39),
                (0xa0, 42),
                (0xa1, 54)
            ]
        );
        assert_eq!(held, [true, false, true, true, true, true, true]);
    }

    fn position(code: u32) -> Option<(u16, u16)> {
        let scan = keyboard::windows_scan(code)?;
        Some((scan, virtual_key_for_scan(scan, 0)?))
    }

    #[derive(Clone, Copy, Default)]
    struct VirtualKeyState {
        down: bool,
        recently_pressed: bool,
    }

    impl VirtualKeyState {
        fn update(&mut self, down: bool, press_event: bool) {
            self.recently_pressed |= press_event && down && !self.down;
            self.down = down;
        }
    }

    struct LinuxVirtualHwndEntry {
        bridge: Arc<()>,
        lock_inhibited: bool,
        title: String,
        title_dirty: bool,
        width: u32,
        height: u32,
        extent_dirty: bool,
        allow_live_window: bool,
        events: VecDeque<ProfiledEvent>,
        queued_keys: usize,
        held: BTreeMap<u16, HostKey>,
        keyboard_active: bool,
        visible: bool,
        epoch: u64,
        keys: [VirtualKeyState; 256],
        cursor: (i32, i32),
    }

    impl LinuxVirtualHwndEntry {
        fn queue(&mut self, event: VirtualWindowEvent) {
            self.queue_with_profile(event, None);
        }

        fn queue_with_profile(
            &mut self,
            event: VirtualWindowEvent,
            profile: Option<Arc<KeyboardProfile>>,
        ) {
            // Assign order while publishing the entire dispatch under the registry lock.
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let keyboard = matches!(event, VirtualWindowEvent::Keyboard(_));
            if keyboard && self.queued_keys >= 8192 {
                self.compact_keyboard();
            }
            self.queued_keys += usize::from(keyboard);
            self.events.push_back((
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                event,
                profile,
            ));
        }

        fn compact_keyboard(&mut self) {
            use KeyAction::*;
            use VirtualWindowEvent::Keyboard;
            // Keep releases of previously delivered presses. An entire tap
            // inside discarded history is lossy, even for modifiers.
            let mut started = std::collections::BTreeSet::new();
            let mut lost_focus = false;
            self.events.retain(|&(_, event, _)| {
                let Keyboard(key) = event else { return true };
                match key.action {
                    Down | Held => {
                        started.insert(key.scan);
                        self.held.contains_key(&key.scan)
                    }
                    Up => !lost_focus && !started.contains(&key.scan),
                    Reset => {
                        started.clear();
                        !std::mem::replace(&mut lost_focus, true)
                    }
                    Layout | Locks => true,
                    Repeat => false,
                }
            });

            // Walk backwards to select at most one Layout and one Locks
            // between survivors. Keep their original sequence numbers, even
            // across input from other windows. A Layout includes all masks.
            let mut keep = Vec::new();
            let mut trailing = Vec::new();
            let mut current = None;
            let mut before_release = false;
            let (mut need_layout, mut need_locks) = (true, true);
            // Restored keys can share a sequence number with the last
            // snapshot. Use deque indices to distinguish those entries.
            for (index, &(seq, event, ref profile)) in self.events.iter().enumerate().rev() {
                let Keyboard(mut key) = event else { continue };
                match key.action {
                    Layout | Locks => {
                        current.get_or_insert((seq, key, profile));
                        if key.action == Layout {
                            if !need_layout {
                                continue;
                            }
                            need_layout = false;
                        } else if !need_locks {
                            continue;
                        }
                        need_locks = false;
                    }
                    Reset => {
                        need_layout = false;
                        need_locks = false;
                    }
                    Down | Held if !started.remove(&key.scan) => continue,
                    Down | Held if !before_release => {
                        // Only trailing associations can be replayed after
                        // the final state changes. Preserve their make order.
                        key.action = Held;
                        let (order, state, profile) = current.unwrap_or((seq, key, profile));
                        key.layout = state.layout;
                        key.locks = state.locks;
                        // A profiled make records the right Alt action and
                        // whether it was active when each Shift went down.
                        // Legacy snapshots carry the current modifier mask.
                        if !matches!(key.vkey, 160 | 161 | 165) || profile.is_none() {
                            key.altgr = state.altgr;
                        }
                        trailing.push((order, Keyboard(key), profile.clone()));
                        continue;
                    }
                    Down | Held | Up => {
                        before_release = true;
                        need_layout = true;
                        need_locks = true;
                    }
                    Repeat => unreachable!(),
                }
                keep.push(index);
            }
            self.queued_keys = keep.len();
            let mut index = 0;
            self.events.retain_mut(|(_, event, _)| {
                let selected = keep.last() == Some(&index);
                index += 1;
                let Keyboard(key) = event else { return true };
                if !selected {
                    return false;
                }
                keep.pop();
                if key.action == Down {
                    key.action = Held;
                }
                true
            });
            // Restore at the original make or the last mask update. Giving
            // Held a new sequence could undo a later layout on another HWND.
            self.queued_keys += trailing.len();
            for entry in trailing.into_iter().rev() {
                let index = self.events.partition_point(|e| e.0 <= entry.0);
                self.events.insert(index, entry);
            }
        }

        fn reset_keyboard(&mut self) {
            self.epoch = self.epoch.wrapping_add(1);
            // A pending leave can already have cleared keyboard_active.
            // Retire old repeats and polling edges even in that case.
            self.keys[8..].fill(VirtualKeyState::default());
            if self.queued_keys != 0 {
                let before = self.events.len();
                self.events.retain(|(_,event,_)|{
                    !matches!(event,VirtualWindowEvent::Keyboard(key) if key.action==KeyAction::Repeat)
                });
                self.queued_keys -= before - self.events.len();
            }
            if !std::mem::take(&mut self.keyboard_active) {
                return;
            }
            for (_, key) in std::mem::take(&mut self.held) {
                self.queue(VirtualWindowEvent::Keyboard(key.release()));
            }
            self.queue(VirtualWindowEvent::Keyboard(HostKey::new(
                0,
                0,
                KeyAction::Reset,
            )));
        }

        fn replace_bridge(&mut self, bridge: Arc<()>) {
            self.reset_keyboard();
            self.epoch = 0;
            self.bridge = bridge;
            // The previous bridge can outlive its replacement. Once its token
            // expires, Drop cannot clear its focus. XCB sends no new raw focus.
            self.queue(VirtualWindowEvent::PointerFocus {
                focused: false,
                relative: false,
            });
        }

        fn allow_pointer_lock(&mut self, bridge: &Arc<()>, enabled: bool) -> bool {
            if !Arc::ptr_eq(&self.bridge, bridge) {
                return false;
            }
            // Escape and unlock apply to the HWND across swapchain changes.
            self.lock_inhibited &= enabled;
            enabled && !self.lock_inhibited
        }
    }

    static LINUX_VIRTUAL_HWNDS: OnceLock<Mutex<BTreeMap<u64, LinuxVirtualHwndEntry>>> =
        OnceLock::new();

    fn virtual_hwnds() -> &'static Mutex<BTreeMap<u64, LinuxVirtualHwndEntry>> {
        LINUX_VIRTUAL_HWNDS.get_or_init(|| Mutex::new(BTreeMap::new()))
    }

    pub(super) fn register_virtual_hwnd(
        hwnd: u64,
        title: &str,
        width: u32,
        height: u32,
        allow_live_window: bool,
    ) {
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.insert(
            hwnd,
            LinuxVirtualHwndEntry {
                bridge: Arc::new(()),
                lock_inhibited: false,
                title: title.to_owned(),
                title_dirty: false,
                width: width.max(1),
                height: height.max(1),
                extent_dirty: false,
                allow_live_window,
                events: VecDeque::new(),
                queued_keys: 0,
                held: BTreeMap::new(),
                keyboard_active: false,
                visible: true,
                epoch: 0,
                keys: [VirtualKeyState::default(); 256],
                cursor: (0, 0),
            },
        );
    }

    pub(super) fn unregister_virtual_hwnd(hwnd: u64) {
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.remove(&hwnd);
    }

    pub(super) fn update_virtual_hwnd_title(hwnd: u64, title: &str) {
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = map.get_mut(&hwnd) {
            if entry.title != title {
                entry.title = title.to_owned();
                entry.title_dirty = true;
            }
        }
    }

    pub(super) fn take_virtual_hwnd_title_if_dirty(
        hwnd: u64,
        bridge: Option<&Arc<()>>,
    ) -> Option<String> {
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = map.get_mut(&hwnd)?;
        // An older swapchain may still poll the same HWND after replacement.
        if bridge.is_some_and(|id| !Arc::ptr_eq(id, &entry.bridge)) {
            return None;
        }
        std::mem::take(&mut entry.title_dirty).then(|| entry.title.clone())
    }

    pub(super) fn update_virtual_hwnd_extent(hwnd: u64, width: u32, height: u32) {
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = map.get_mut(&hwnd) {
            if entry.width != width || entry.height != height {
                if width == 0 || height == 0 {
                    entry.reset_keyboard();
                }
                entry.width = width;
                entry.height = height;
                entry.extent_dirty = width > 0 && height > 0;
            }
        }
    }

    pub(super) fn take_virtual_hwnd_extent_if_dirty(
        hwnd: u64,
        bridge: Option<&Arc<()>>,
    ) -> Option<(u32, u32)> {
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = map.get_mut(&hwnd)?;
        // An older swapchain may still poll or present the same HWND after replacement.
        if bridge.is_some_and(|id| !Arc::ptr_eq(id, &entry.bridge)) {
            return None;
        }
        if entry.width == 0 || entry.height == 0 {
            return None;
        }
        std::mem::take(&mut entry.extent_dirty).then_some((entry.width, entry.height))
    }

    pub(super) fn attach_headless_hwnd_bridge(hwnd_u64: u64) -> Option<(u64, Arc<()>)> {
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = map.get_mut(&hwnd_u64)?;
        let bridge = Arc::new(());
        entry.extent_dirty = false;
        entry.replace_bridge(bridge.clone());
        Some((hwnd_u64, bridge))
    }

    pub(super) fn query_bridge_client_extent(hwnd: u64, bridge: &Arc<()>) -> Option<(u32, u32)> {
        let map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = map.get(&hwnd)?;
        if entry.width == 0 || entry.height == 0 {
            return Some((0, 0));
        }
        (entry.extent_dirty && Arc::ptr_eq(bridge, &entry.bridge))
            .then_some((entry.width, entry.height))
    }

    pub(super) fn post_close_to_virtual_hwnd(hwnd: u64) {
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = map.get_mut(&hwnd) {
            entry.queue(VirtualWindowEvent::CloseRequested);
        }
    }

    pub(super) fn drain_virtual_hwnd_events(hwnd: u64) -> Vec<VirtualWindowEvent> {
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = map.get_mut(&hwnd) else {
            return Vec::new();
        };
        entry.queued_keys = 0;
        entry.events.drain(..).map(|(_, e, _)| e).collect()
    }

    pub(super) fn input_events(hwnds: &[u64]) -> Vec<ProfiledEvent> {
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let [hwnd] = hwnds {
            let Some(entry) = map.get_mut(hwnd) else {
                return Vec::new();
            };
            entry.queued_keys = 0;
            return entry
                .events
                .drain(..)
                .map(|(_, e, profile)| (*hwnd, e, profile))
                .collect();
        }
        let mut out = Vec::new();
        while let Some(hwnd) = hwnds
            .iter()
            .copied()
            .filter_map(|h| Some((h, map.get(&h)?.events.front()?.0)))
            .min_by_key(|&(_, seq)| seq)
            .map(|p| p.0)
        {
            if let Some((_, event, profile)) = map.get_mut(&hwnd).and_then(|e| e.events.pop_front())
            {
                if matches!(event, VirtualWindowEvent::Keyboard(_)) {
                    if let Some(entry) = map.get_mut(&hwnd) {
                        entry.queued_keys -= 1;
                    }
                }
                out.push((hwnd, event, profile));
            }
        }
        out
    }

    pub(super) fn set_visible(hwnd: u64, visible: bool) {
        if let Some(entry) = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_mut(&hwnd)
        {
            if entry.visible != visible {
                entry.reset_keyboard();
                entry.visible = visible;
            }
        }
    }

    pub(super) fn virtual_hwnd_key_down(hwnd: Option<u64>, vkey: u16) -> bool {
        let idx = usize::from(vkey);
        if idx >= 256 {
            return false;
        }
        let map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(h) = hwnd {
            map.get(&h).is_some_and(|e| e.keys[idx].down)
        } else {
            map.values().any(|e| e.keys[idx].down)
        }
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getasynckeystate
    pub(super) fn virtual_hwnd_async_key_state(hwnd: Option<u64>, vkey: u16) -> i16 {
        let idx = usize::from(vkey);
        if idx >= 256 {
            return 0;
        }
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut bits = 0;
        // A global query must consume every matching press under the same lock.
        for (&handle, entry) in map.iter_mut() {
            if hwnd.is_some_and(|h| h != handle) {
                continue;
            }
            let key = &mut entry.keys[idx];
            if key.down {
                bits |= i16::MIN;
            }
            bits |= i16::from(std::mem::take(&mut key.recently_pressed));
        }
        bits
    }

    pub(super) fn virtual_hwnd_cursor_pos() -> (i32, i32) {
        virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .find(|e| e.allow_live_window)
            .map_or((0, 0), |e| e.cursor)
    }

    #[cfg(test)]
    fn push_virtual_hwnd_mouse(hwnd: u64, events: &[(u32, u32, i32, i32)]) {
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = map.get_mut(&hwnd) else {
            return;
        };
        push_mouse(entry, events);
    }

    fn push_mouse(entry: &mut LinuxVirtualHwndEntry, events: &[(u32, u32, i32, i32)]) {
        for &(message, wparam, x, y) in events {
            entry.cursor = (x, y);
            // VK_LBUTTON, VK_RBUTTON, VK_MBUTTON for `GetAsyncKeyState`.
            // Motion and wheel messages also carry button state, but no press.
            entry.keys[1].update(wparam & MK_LBUTTON != 0, message == 0x0201);
            entry.keys[2].update(wparam & MK_RBUTTON != 0, message == 0x0204);
            entry.keys[4].update(wparam & MK_MBUTTON != 0, message == 0x0207);
            entry.queue(VirtualWindowEvent::Mouse {
                message,
                wparam,
                x,
                y,
            });
        }
    }

    #[cfg(any(test, feature = "xkb-test"))]
    fn push_virtual_hwnd_events(
        hwnd: u64,
        keys: &[InputUpdate],
        resized_to: Option<(u32, u32)>,
        close_requested: bool,
    ) {
        let mut map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = map.get_mut(&hwnd) else {
            return;
        };
        push_events(entry, keys, resized_to, close_requested);
    }

    fn push_events(
        entry: &mut LinuxVirtualHwndEntry,
        keys: &[InputUpdate],
        resized_to: Option<(u32, u32)>,
        close_requested: bool,
    ) {
        for update in keys {
            let (vkey, down, press) = match update {
                InputUpdate::Keyboard(key, profile) => {
                    if !entry.visible || entry.width == 0 || entry.height == 0 {
                        continue;
                    }
                    let mut key = *key;
                    if matches!(key.vkey, 160 | 161)
                        && key.action == KeyAction::Down
                        && profile.is_some()
                    {
                        // A complete right Alt tap may disappear during
                        // compaction. Save its action on the Shift make.
                        key.altgr = entry.held.values().any(|k| k.vkey == 165 && k.altgr);
                    }
                    entry.queue_with_profile(VirtualWindowEvent::Keyboard(key), profile.clone());
                    entry.keyboard_active = key.action != KeyAction::Reset;
                    match key.action {
                        KeyAction::Down | KeyAction::Held => {
                            entry.held.insert(key.scan, key);
                        }
                        KeyAction::Up => {
                            entry.held.remove(&key.scan);
                        }
                        KeyAction::Reset => entry.held.clear(),
                        _ => {}
                    }
                    match key.action {
                        KeyAction::Down | KeyAction::Held => {
                            (key.vkey, true, key.action == KeyAction::Down)
                        }
                        KeyAction::Up => (
                            key.vkey,
                            entry.held.values().any(|k| k.vkey == key.vkey),
                            false,
                        ),
                        KeyAction::Reset => {
                            // A held snapshot in the next focus must not inherit
                            // unconsumed keyboard presses. Preserve mouse buttons.
                            entry.keys[8..].fill(VirtualKeyState::default());
                            continue;
                        }
                        _ => continue,
                    }
                }
                InputUpdate::PointerRemoved => {
                    for button in [1, 2, 4] {
                        entry.keys[button].update(false, false);
                    }
                    continue;
                }
                InputUpdate::Pointer(event) => {
                    // A guest may present without reading. Keep up to four seconds
                    // at 1 kHz and drop new motion first. Never drop a focus edge.
                    if entry.events.len() < 4096
                        || !matches!(event, VirtualWindowEvent::RelativeMotion { .. })
                    {
                        entry.queue(*event);
                    }
                    continue;
                }
            };
            if let Some(state) = entry.keys.get_mut(usize::from(vkey)) {
                state.update(down, press);
                if (0xa0..=0xa5).contains(&vkey) {
                    let side = usize::from(vkey);
                    let active = down || entry.keys[side ^ 1].down;
                    entry.keys[0x10 + (side - 0xa0) / 2].update(active, press);
                }
            }
        }
        if let Some((w, h)) = resized_to {
            if entry.width != w || entry.height != h {
                entry.width = w;
                entry.height = h;
                entry.queue(VirtualWindowEvent::Resized {
                    width: w,
                    height: h,
                });
            }
        }
        if close_requested {
            entry.queue(VirtualWindowEvent::CloseRequested);
        }
    }

    type FnXcbConnect = unsafe extern "C" fn(*const u8, *mut i32) -> *mut c_void;
    type FnXcbDisconnect = unsafe extern "C" fn(*mut c_void);
    type FnXcbConnectionHasError = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnXcbGetSetup = unsafe extern "C" fn(*mut c_void) -> *const c_void;
    type FnXcbSetupRootsIterator = unsafe extern "C" fn(*const c_void) -> XcbScreenIterator;
    type FnXcbGenerateId = unsafe extern "C" fn(*mut c_void) -> u32;
    type FnXcbCreateWindow = unsafe extern "C" fn(
        *mut c_void,
        u8,
        u32,
        u32,
        i16,
        i16,
        u16,
        u16,
        u16,
        u16,
        u32,
        u32,
        *const u32,
    ) -> u32;
    type FnXcbMapWindow = unsafe extern "C" fn(*mut c_void, u32) -> u32;
    type FnXcbConfigureWindow = unsafe extern "C" fn(*mut c_void, u32, u16, *const u32) -> u32;
    type FnXcbDestroyWindow = unsafe extern "C" fn(*mut c_void, u32) -> u32;
    type FnXcbFlush = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnXcbPollForEvent = unsafe extern "C" fn(*mut c_void) -> *mut XcbGenericEvent;
    type FnXcbInternAtom = unsafe extern "C" fn(*mut c_void, u8, u16, *const u8) -> u32;
    type FnXcbInternAtomReply =
        unsafe extern "C" fn(*mut c_void, u32, *mut *mut c_void) -> *mut XcbInternAtomReply;
    type FnXcbChangeProperty =
        unsafe extern "C" fn(*mut c_void, u8, u32, u32, u32, u8, u32, *const c_void) -> u32;

    #[derive(Clone, Copy)]
    struct XcbFns {
        _lib: *mut c_void,
        connect: FnXcbConnect,
        disconnect: FnXcbDisconnect,
        connection_has_error: FnXcbConnectionHasError,
        get_setup: FnXcbGetSetup,
        setup_roots_iterator: FnXcbSetupRootsIterator,
        generate_id: FnXcbGenerateId,
        create_window: FnXcbCreateWindow,
        map_window: FnXcbMapWindow,
        configure_window: FnXcbConfigureWindow,
        destroy_window: FnXcbDestroyWindow,
        flush: FnXcbFlush,
        poll_for_event: FnXcbPollForEvent,
        intern_atom: FnXcbInternAtom,
        intern_atom_reply: FnXcbInternAtomReply,
        change_property: FnXcbChangeProperty,
    }

    unsafe fn dl_sym<T: Copy>(lib: *mut c_void, name: &std::ffi::CStr) -> Option<T> {
        let p = dlsym(lib, name.as_ptr().cast());
        if p.is_null() {
            None
        } else {
            Some(std::mem::transmute_copy(&p))
        }
    }

    // SAFETY: Once initialized via `OnceLock`, XCB entry points are immutable function
    // pointers and the underlying `libxcb.so.1` handle stays resident for the process lifetime
    // (never `dlclose`d on presenter teardown).
    unsafe impl Send for XcbFns {}
    unsafe impl Sync for XcbFns {}

    static XCB_FNS: std::sync::OnceLock<Option<XcbFns>> = std::sync::OnceLock::new();

    impl XcbFns {
        fn open() -> Option<Self> {
            *XCB_FNS.get_or_init(Self::open_uncached)
        }

        fn open_uncached() -> Option<Self> {
            let lib = unsafe { dlopen(c"libxcb.so.1".as_ptr().cast(), RTLD_LAZY) };
            if lib.is_null() {
                return None;
            }
            unsafe {
                let loaded = (|| -> Option<Self> {
                    Some(Self {
                        _lib: lib,
                        connect: dl_sym(lib, c"xcb_connect")?,
                        disconnect: dl_sym(lib, c"xcb_disconnect")?,
                        connection_has_error: dl_sym(lib, c"xcb_connection_has_error")?,
                        get_setup: dl_sym(lib, c"xcb_get_setup")?,
                        setup_roots_iterator: dl_sym(lib, c"xcb_setup_roots_iterator")?,
                        generate_id: dl_sym(lib, c"xcb_generate_id")?,
                        create_window: dl_sym(lib, c"xcb_create_window")?,
                        map_window: dl_sym(lib, c"xcb_map_window")?,
                        configure_window: dl_sym(lib, c"xcb_configure_window")?,
                        destroy_window: dl_sym(lib, c"xcb_destroy_window")?,
                        flush: dl_sym(lib, c"xcb_flush")?,
                        poll_for_event: dl_sym(lib, c"xcb_poll_for_event")?,
                        intern_atom: dl_sym(lib, c"xcb_intern_atom")?,
                        intern_atom_reply: dl_sym(lib, c"xcb_intern_atom_reply")?,
                        change_property: dl_sym(lib, c"xcb_change_property")?,
                    })
                })();
                if loaded.is_none() {
                    let _ = dlclose(lib);
                }
                loaded
            }
        }
    }

    pub(super) struct XcbWindow {
        fns: XcbFns,
        conn: *mut c_void,
        window: u32,
        wm_delete_atom: u32,
        width: u32,
        height: u32,
        resized: bool,
        should_close: bool,
        input: xkeyboard::Input,
    }

    impl XcbWindow {
        unsafe fn intern_atom(&self, name: &str) -> u32 {
            let cookie = (self.fns.intern_atom)(self.conn, 0, name.len() as u16, name.as_ptr());
            let reply = (self.fns.intern_atom_reply)(self.conn, cookie, ptr::null_mut());
            if reply.is_null() {
                return 0;
            }
            let atom = (*reply).atom;
            free(reply.cast());
            atom
        }

        pub(super) fn try_open(
            title: &str,
            width: u32,
            height: u32,
            close_on_escape: bool,
        ) -> Option<Self> {
            if crate::wsi::is_headless_env_forced() {
                return None;
            }
            let display_set = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty());
            if !display_set {
                return None;
            }
            let fns = XcbFns::open()?;
            let mut screen_num = 0i32;
            let conn = unsafe { (fns.connect)(ptr::null(), &mut screen_num) };
            if conn.is_null() || unsafe { (fns.connection_has_error)(conn) } != 0 {
                if !conn.is_null() {
                    unsafe { (fns.disconnect)(conn) };
                }
                return None;
            }
            let setup = unsafe { (fns.get_setup)(conn) };
            let iter = unsafe { (fns.setup_roots_iterator)(setup) };
            if iter.data.is_null() {
                unsafe { (fns.disconnect)(conn) };
                return None;
            }
            let screen = unsafe { &*iter.data };
            let window = unsafe { (fns.generate_id)(conn) };
            let mask = XCB_CW_EVENT_MASK;
            let values = [XCB_EVENT_MASK_KEY_PRESS
                | XCB_EVENT_MASK_KEY_RELEASE
                | XCB_EVENT_MASK_FOCUS
                | crate::x11_pointer::XCB_POINTER_EVENT_MASK
                | XCB_EVENT_MASK_STRUCTURE_NOTIFY];
            let w = width.max(64);
            let h = height.max(64);
            unsafe {
                let _ = (fns.create_window)(
                    conn,
                    XCB_COPY_FROM_PARENT as u8,
                    window,
                    screen.root,
                    0,
                    0,
                    w as u16,
                    h as u16,
                    0,
                    XCB_WINDOW_CLASS_INPUT_OUTPUT,
                    screen.root_visual,
                    mask,
                    values.as_ptr(),
                );
                if let Ok(title_cs) = CString::new(title) {
                    let _ = (fns.change_property)(
                        conn,
                        XCB_PROP_MODE_REPLACE,
                        window,
                        XCB_ATOM_WM_NAME,
                        XCB_ATOM_STRING,
                        8,
                        title.len() as u32,
                        title_cs.as_ptr().cast(),
                    );
                }
            }
            let mut win = Self {
                fns,
                conn,
                window,
                wm_delete_atom: 0,
                width: w,
                height: h,
                resized: false,
                should_close: false,
                input: xkeyboard::Input::new(close_on_escape),
            };
            win.input.setup(conn, win.fns._lib);
            unsafe {
                let wm_protocols = win.intern_atom("WM_PROTOCOLS");
                let wm_delete = win.intern_atom("WM_DELETE_WINDOW");
                if wm_protocols != 0 && wm_delete != 0 {
                    win.wm_delete_atom = wm_delete;
                    let _ = (win.fns.change_property)(
                        win.conn,
                        XCB_PROP_MODE_REPLACE,
                        win.window,
                        wm_protocols,
                        XCB_ATOM_ATOM,
                        32,
                        1,
                        (&raw const wm_delete).cast(),
                    );
                }
                let _ = (win.fns.map_window)(win.conn, win.window);
                let _ = (win.fns.flush)(win.conn);
            }
            Some(win)
        }
    }

    impl NativeOsWindow for XcbWindow {
        fn platform(&self) -> WsiPlatform {
            WsiPlatform::LinuxXcb
        }

        fn client_extent(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        fn poll_events(&mut self) -> WindowEventSnapshot {
            unsafe {
                for _ in 0..8192 {
                    let ev = (self.fns.poll_for_event)(self.conn);
                    if ev.is_null() {
                        break;
                    }
                    let kind = (*ev).response_type & 0x7F;
                    // SAFETY: every live XCB event includes the 32-byte core wire prefix.
                    let wire = &*ev.cast::<[u8; 32]>();
                    self.input.event(wire);
                    self.input.notify(wire, self.conn, self.fns._lib);
                    match kind {
                        XCB_CONFIGURE_NOTIFY => {
                            let cfg = &*(ev.cast::<XcbConfigureNotifyEvent>());
                            let nw = u32::from(cfg.width);
                            let nh = u32::from(cfg.height);
                            if nw != self.width || nh != self.height {
                                self.width = nw;
                                self.height = nh;
                                self.resized = true;
                            }
                        }

                        XCB_CLIENT_MESSAGE => {
                            let cm = &*(ev.cast::<XcbClientMessageEvent>());
                            if self.wm_delete_atom != 0 && cm.data[0] == self.wm_delete_atom {
                                self.should_close = true;
                            }
                        }
                        _ => {}
                    }
                    free(ev.cast());
                }
            }
            self.input.finish_poll();
            // SAFETY: the window owns its connection until Drop. This only inspects local status.
            if unsafe { (self.fns.connection_has_error)(self.conn) } != 0 {
                self.input.leave();
                self.should_close = true;
            }
            self.should_close |= self.input.should_close;
            let resized_to = if self.resized {
                self.resized = false;
                Some((self.width, self.height))
            } else {
                None
            };
            WindowEventSnapshot {
                should_close: self.should_close,
                resized_to,
                minimized: self.width == 0 || self.height == 0,
            }
        }

        fn set_title(&mut self, title: &str) {
            if !self.conn.is_null() {
                if let Ok(title_cs) = CString::new(title) {
                    unsafe {
                        let _ = (self.fns.change_property)(
                            self.conn,
                            XCB_PROP_MODE_REPLACE,
                            self.window,
                            XCB_ATOM_WM_NAME,
                            XCB_ATOM_STRING,
                            8,
                            title.len() as u32,
                            title_cs.as_ptr().cast(),
                        );
                        let _ = (self.fns.flush)(self.conn);
                    }
                }
            }
        }

        fn discard_keyboard(&mut self) {
            self.input.discard();
        }
        fn keyboard_snapshot(&self) -> Option<InputUpdate> {
            self.input.keyboard_snapshot()
        }
        fn take_input_order(&mut self) -> InputOrder {
            std::mem::take(&mut self.input.order)
        }
        fn take_input_updates(&mut self) -> Vec<InputUpdate> {
            std::mem::take(&mut self.input.pending_keys)
        }

        fn take_mouse_events(&mut self) -> Vec<(u32, u32, i32, i32)> {
            self.input.mouse.take_pending()
        }

        fn request_resize(&mut self, width: u32, height: u32) {
            let vals = [width.max(64), height.max(64)];
            if !self.conn.is_null() {
                unsafe {
                    let _ = (self.fns.configure_window)(
                        self.conn,
                        self.window,
                        XCB_CONFIG_WINDOW_WIDTH | XCB_CONFIG_WINDOW_HEIGHT,
                        vals.as_ptr(),
                    );
                    let _ = (self.fns.flush)(self.conn);
                }
                // Dispatch input only from the normal poll. The bridge must
                // retire pre-restore holds before receiving fresh presses.
            }
            let changed = self.width != vals[0] || self.height != vals[1];
            self.width = vals[0];
            self.height = vals[1];
            self.resized |= changed;
        }

        fn create_vk_surface(&self, vk_dev: &VulkanDevice) -> Result<VkSurfaceKHR, AlError> {
            let create_surface: FnCreateXcbSurfaceKHR = unsafe {
                vk_dev
                    .vk_loader()
                    .instance_proc(vk_dev.vk_instance(), b"vkCreateXcbSurfaceKHR\0")?
            };
            let info = VkXcbSurfaceCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR,
                p_next: ptr::null(),
                flags: 0,
                connection: self.conn,
                window: self.window,
            };
            let mut surface: VkSurfaceKHR = VK_NULL_HANDLE;
            let res =
                unsafe { create_surface(vk_dev.vk_instance(), &info, ptr::null(), &mut surface) };
            if res != VK_SUCCESS || surface == VK_NULL_HANDLE {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    format!("vkCreateXcbSurfaceKHR failed: {res}"),
                ));
            }
            Ok(surface)
        }
    }

    impl Drop for XcbWindow {
        fn drop(&mut self) {
            if !self.conn.is_null() {
                unsafe {
                    let _ = (self.fns.destroy_window)(self.conn, self.window);
                    let _ = (self.fns.flush)(self.conn);
                    (self.fns.disconnect)(self.conn);
                }
                self.conn = ptr::null_mut();
            }
        }
    }

    // ---- Wayland (`libwayland-client.so.0` + `xdg-shell` + `VK_KHR_wayland_surface`) ----

    const WL_MARSHAL_FLAG_DESTROY: u32 = 1;
    const WL_SEAT_CAPABILITY_POINTER: u32 = 1;
    const WL_SEAT_CAPABILITY_KEYBOARD: u32 = 2;

    #[repr(C)]
    #[derive(Clone, Copy)]
    union WlArgument {
        i: i32,
        u: u32,
        s: *const u8,
        o: *mut c_void,
        n: u32,
    }

    #[repr(C)]
    struct WlMessage {
        name: *const u8,
        signature: *const u8,
        types: *const *const WlInterface,
    }

    #[repr(C)]
    struct WlInterface {
        name: *const u8,
        version: i32,
        method_count: i32,
        methods: *const WlMessage,
        event_count: i32,
        events: *const WlMessage,
    }

    unsafe impl Sync for WlInterface {}
    unsafe impl Send for WlInterface {}

    #[repr(C)]
    struct WlRegistryListener {
        global: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *const u8, u32),
        global_remove: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
    }

    #[repr(C)]
    struct WlSeatListener {
        capabilities: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
        name: unsafe extern "C" fn(*mut c_void, *mut c_void, *const u8),
    }

    // Spec: https://wayland.app/protocols/wayland#wl_pointer (events up to version 5)
    #[repr(C)]
    struct WlPointerListener {
        enter: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void, i32, i32),
        leave: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void),
        motion: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, i32, i32),
        button: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32, u32),
        axis: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, i32),
        frame: unsafe extern "C" fn(*mut c_void, *mut c_void),
        axis_source: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
        axis_stop: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32),
        axis_discrete: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, i32),
    }

    // Spec: https://wayland.freedesktop.org/docs/html/apb.html (wl_array)
    #[repr(C)]
    struct WlArray {
        size: usize,
        alloc: usize,
        data: *mut c_void,
    }

    // Spec: https://wayland.freedesktop.org/docs/html/apa.html (wl_keyboard)
    #[repr(C)]
    struct WlKeyboardListener {
        keymap: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, i32, u32),
        enter: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void, *const WlArray),
        leave: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void),
        key: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32, u32),
        modifiers: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, u32),
        repeat_info: unsafe extern "C" fn(*mut c_void, *mut c_void, i32, i32),
    }

    #[repr(C)]
    struct XdgWmBaseListener {
        ping: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
    }

    #[repr(C)]
    struct XdgSurfaceListener {
        configure: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
    }

    #[repr(C)]
    struct XdgToplevelListener {
        configure: unsafe extern "C" fn(*mut c_void, *mut c_void, i32, i32, *mut c_void),
        close: unsafe extern "C" fn(*mut c_void, *mut c_void),
        configure_bounds: unsafe extern "C" fn(*mut c_void, *mut c_void, i32, i32),
        wm_capabilities: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void),
    }

    type FnWlDisplayConnect = unsafe extern "C" fn(*const u8) -> *mut c_void;
    type FnWlDisplayDisconnect = unsafe extern "C" fn(*mut c_void);
    type FnWlDisplayGetFd = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnWlDisplayRoundtrip = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnWlDisplayDispatchPending = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnWlDisplayFlush = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnWlDisplayPrepareRead = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnWlDisplayReadEvents = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnWlDisplayCancelRead = unsafe extern "C" fn(*mut c_void);
    type FnWlProxyAddListener =
        unsafe extern "C" fn(*mut c_void, *const *const c_void, *mut c_void) -> i32;
    type FnWlProxyDestroy = unsafe extern "C" fn(*mut c_void);
    type FnWlProxyMarshalArrayFlags = unsafe extern "C" fn(
        *mut c_void,
        u32,
        *const WlInterface,
        u32,
        u32,
        *mut WlArgument,
    ) -> *mut c_void;

    #[derive(Clone, Copy)]
    struct WaylandFns {
        _lib: *mut c_void,
        display_connect: FnWlDisplayConnect,
        display_disconnect: FnWlDisplayDisconnect,
        display_get_fd: FnWlDisplayGetFd,
        display_roundtrip: FnWlDisplayRoundtrip,
        display_dispatch_pending: FnWlDisplayDispatchPending,
        display_flush: FnWlDisplayFlush,
        display_prepare_read: FnWlDisplayPrepareRead,
        display_read_events: FnWlDisplayReadEvents,
        display_cancel_read: FnWlDisplayCancelRead,
        proxy_add_listener: FnWlProxyAddListener,
        // Spec: https://wayland.freedesktop.org/docs/html/apb.html (wl_proxy_destroy)
        proxy_destroy: FnWlProxyDestroy,
        proxy_marshal_array_flags: FnWlProxyMarshalArrayFlags,
        wl_registry_interface: *const WlInterface,
        wl_compositor_interface: *const WlInterface,
        wl_surface_interface: *const WlInterface,
        wl_seat_interface: *const WlInterface,
        wl_keyboard_interface: *const WlInterface,
        wl_pointer_interface: *const WlInterface,
        wl_region_interface: *const WlInterface,
    }

    // SAFETY: Once initialized via `OnceLock`, Wayland client entry points and interface
    // descriptors are immutable process-global pointers and the underlying `libwayland-client.so.0`
    // handle stays resident for the process lifetime (never `dlclose`d on presenter teardown).
    unsafe impl Send for WaylandFns {}
    unsafe impl Sync for WaylandFns {}

    static WAYLAND_FNS: std::sync::OnceLock<Option<WaylandFns>> = std::sync::OnceLock::new();

    impl WaylandFns {
        fn open() -> Option<Self> {
            *WAYLAND_FNS.get_or_init(Self::open_uncached)
        }

        fn open_uncached() -> Option<Self> {
            let lib = unsafe { dlopen(c"libwayland-client.so.0".as_ptr().cast(), RTLD_LAZY) };
            if lib.is_null() {
                return None;
            }
            unsafe {
                let loaded = (|| -> Option<Self> {
                    let iface_ptr = |name: &std::ffi::CStr| -> Option<*const WlInterface> {
                        let p = dlsym(lib, name.as_ptr().cast());
                        (!p.is_null()).then_some(p.cast::<WlInterface>())
                    };
                    Some(Self {
                        _lib: lib,
                        display_connect: dl_sym(lib, c"wl_display_connect")?,
                        display_disconnect: dl_sym(lib, c"wl_display_disconnect")?,
                        display_get_fd: dl_sym(lib, c"wl_display_get_fd")?,
                        display_roundtrip: dl_sym(lib, c"wl_display_roundtrip")?,
                        display_dispatch_pending: dl_sym(lib, c"wl_display_dispatch_pending")?,
                        display_flush: dl_sym(lib, c"wl_display_flush")?,
                        display_prepare_read: dl_sym(lib, c"wl_display_prepare_read")?,
                        display_read_events: dl_sym(lib, c"wl_display_read_events")?,
                        display_cancel_read: dl_sym(lib, c"wl_display_cancel_read")?,
                        proxy_add_listener: dl_sym(lib, c"wl_proxy_add_listener")?,
                        proxy_destroy: dl_sym(lib, c"wl_proxy_destroy")?,
                        proxy_marshal_array_flags: dl_sym(lib, c"wl_proxy_marshal_array_flags")?,
                        wl_registry_interface: iface_ptr(c"wl_registry_interface")?,
                        wl_compositor_interface: iface_ptr(c"wl_compositor_interface")?,
                        wl_surface_interface: iface_ptr(c"wl_surface_interface")?,
                        wl_seat_interface: iface_ptr(c"wl_seat_interface")?,
                        wl_keyboard_interface: iface_ptr(c"wl_keyboard_interface")?,
                        wl_pointer_interface: iface_ptr(c"wl_pointer_interface")?,
                        wl_region_interface: iface_ptr(c"wl_region_interface")?,
                    })
                })();
                if loaded.is_none() {
                    let _ = dlclose(lib);
                }
                loaded
            }
        }
    }

    #[test]
    fn linux_wsi_client_library_handles_are_process_resident_and_reused() {
        for _ in 0..8 {
            let xcb_a = XcbFns::open();
            let xcb_b = XcbFns::open();
            match (xcb_a, xcb_b) {
                (Some(a), Some(b)) => {
                    assert_eq!(a._lib, b._lib, "libxcb.so.1 handle must be reused");
                    assert_eq!(
                        a.connect as usize, b.connect as usize,
                        "xcb_connect function pointer must stay identical"
                    );
                }
                (None, None) => {}
                _ => panic!("inconsistent libxcb.so.1 availability across repeated opens"),
            }

            let wl_a = WaylandFns::open();
            let wl_b = WaylandFns::open();
            match (wl_a, wl_b) {
                (Some(a), Some(b)) => {
                    assert_eq!(
                        a._lib, b._lib,
                        "libwayland-client.so.0 handle must be reused"
                    );
                    assert_eq!(
                        a.display_connect as usize, b.display_connect as usize,
                        "wl_display_connect function pointer must stay identical"
                    );
                }
                (None, None) => {}
                _ => {
                    panic!("inconsistent libwayland-client.so.0 availability across repeated opens")
                }
            }
        }
    }

    #[repr(transparent)]
    struct SyncTypePtrs([*const WlInterface; 4]);
    unsafe impl Sync for SyncTypePtrs {}

    static NULL_TYPES_4: SyncTypePtrs =
        SyncTypePtrs([ptr::null(), ptr::null(), ptr::null(), ptr::null()]);

    struct XdgIfaces {
        wm_base: WlInterface,
        xdg_surface: WlInterface,
        xdg_toplevel: WlInterface,
        _wm_methods: Box<[WlMessage; 4]>,
        _wm_events: Box<[WlMessage; 1]>,
        _surf_methods: Box<[WlMessage; 5]>,
        _surf_events: Box<[WlMessage; 1]>,
        _top_methods: Box<[WlMessage; 4]>,
        _top_events: Box<[WlMessage; 2]>,
        _get_xdg_surf_types: Box<[*const WlInterface; 2]>,
        _get_toplevel_types: Box<[*const WlInterface; 1]>,
    }

    impl XdgIfaces {
        fn build(wl_surface_interface: *const WlInterface) -> Box<Self> {
            let mut tbl = Box::new(Self {
                wm_base: WlInterface {
                    name: c"xdg_wm_base".as_ptr().cast(),
                    version: 2,
                    method_count: 4,
                    methods: ptr::null(),
                    event_count: 1,
                    events: ptr::null(),
                },
                xdg_surface: WlInterface {
                    name: c"xdg_surface".as_ptr().cast(),
                    version: 2,
                    method_count: 5,
                    methods: ptr::null(),
                    event_count: 1,
                    events: ptr::null(),
                },
                xdg_toplevel: WlInterface {
                    name: c"xdg_toplevel".as_ptr().cast(),
                    version: 2,
                    method_count: 4,
                    methods: ptr::null(),
                    event_count: 2,
                    events: ptr::null(),
                },
                _wm_methods: Box::new([
                    WlMessage {
                        name: c"destroy".as_ptr().cast(),
                        signature: c"".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                    WlMessage {
                        name: c"create_positioner".as_ptr().cast(),
                        signature: c"n".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                    WlMessage {
                        name: c"get_xdg_surface".as_ptr().cast(),
                        signature: c"no".as_ptr().cast(),
                        types: ptr::null(),
                    },
                    WlMessage {
                        name: c"pong".as_ptr().cast(),
                        signature: c"u".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                ]),
                _wm_events: Box::new([WlMessage {
                    name: c"ping".as_ptr().cast(),
                    signature: c"u".as_ptr().cast(),
                    types: NULL_TYPES_4.0.as_ptr(),
                }]),
                _surf_methods: Box::new([
                    WlMessage {
                        name: c"destroy".as_ptr().cast(),
                        signature: c"".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                    WlMessage {
                        name: c"get_toplevel".as_ptr().cast(),
                        signature: c"n".as_ptr().cast(),
                        types: ptr::null(),
                    },
                    WlMessage {
                        name: c"get_popup".as_ptr().cast(),
                        signature: c"n?oo".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                    WlMessage {
                        name: c"set_window_geometry".as_ptr().cast(),
                        signature: c"iiii".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                    WlMessage {
                        name: c"ack_configure".as_ptr().cast(),
                        signature: c"u".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                ]),
                _surf_events: Box::new([WlMessage {
                    name: c"configure".as_ptr().cast(),
                    signature: c"u".as_ptr().cast(),
                    types: NULL_TYPES_4.0.as_ptr(),
                }]),
                _top_methods: Box::new([
                    WlMessage {
                        name: c"destroy".as_ptr().cast(),
                        signature: c"".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                    WlMessage {
                        name: c"set_parent".as_ptr().cast(),
                        signature: c"?o".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                    WlMessage {
                        name: c"set_title".as_ptr().cast(),
                        signature: c"s".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                    WlMessage {
                        name: c"set_app_id".as_ptr().cast(),
                        signature: c"s".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                ]),
                _top_events: Box::new([
                    WlMessage {
                        name: c"configure".as_ptr().cast(),
                        signature: c"iia".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                    WlMessage {
                        name: c"close".as_ptr().cast(),
                        signature: c"".as_ptr().cast(),
                        types: NULL_TYPES_4.0.as_ptr(),
                    },
                ]),
                _get_xdg_surf_types: Box::new([ptr::null(), wl_surface_interface]),
                _get_toplevel_types: Box::new([ptr::null()]),
            });

            tbl._get_xdg_surf_types[0] = &raw const tbl.xdg_surface;
            tbl._get_toplevel_types[0] = &raw const tbl.xdg_toplevel;
            tbl._wm_methods[2].types = tbl._get_xdg_surf_types.as_ptr();
            tbl._surf_methods[1].types = tbl._get_toplevel_types.as_ptr();
            tbl.wm_base.methods = tbl._wm_methods.as_ptr();
            tbl.wm_base.events = tbl._wm_events.as_ptr();
            tbl.xdg_surface.methods = tbl._surf_methods.as_ptr();
            tbl.xdg_surface.events = tbl._surf_events.as_ptr();
            tbl.xdg_toplevel.methods = tbl._top_methods.as_ptr();
            tbl.xdg_toplevel.events = tbl._top_events.as_ptr();
            tbl
        }
    }

    #[derive(Default)]
    struct WaylandKeyboard {
        map: Option<xkb::Map>,
        fallback: xkb::Fallback,
        snapshot: Vec<u32>,
        rate: u32,
        delay: Duration,
        repeating: Option<(u32, Instant, u128)>,
        held: BTreeMap<u32, HostKey>, // Linux code to original press
        pending: Vec<InputUpdate>,
        close_on_escape: bool,
        should_close: bool,
    }

    // Spec: https://wayland.freedesktop.org/docs/html/apb.html (wl_interface, wl_message)
    // Keep both interfaces and all their referenced tables in one stable
    // allocation through display disconnect. Only the requests we use appear.
    struct PointerProtocol<const ARGS: usize, const EVENTS: usize> {
        manager: WlInterface,
        child: WlInterface,
        requests: [WlMessage; 2],
        types: [*const WlInterface; ARGS],
        events: [WlMessage; EVENTS],
        name: u32,
        global: *mut c_void,
        object: *mut c_void,
    }

    impl WlMessage {
        fn new(name: &'static std::ffi::CStr, sig: &'static std::ffi::CStr) -> Self {
            Self {
                name: name.as_ptr().cast(),
                signature: sig.as_ptr().cast(),
                types: ptr::null(),
            }
        }
    }

    impl PointerProtocol<2, 1> {
        // Spec: https://wayland.app/protocols/relative-pointer-unstable-v1
        fn relative(fns: &WaylandFns) -> Box<Self> {
            Self::new(
                c"zwp_relative_pointer_manager_v1",
                c"zwp_relative_pointer_v1",
                WlMessage::new(c"get_relative_pointer", c"no"),
                [ptr::null(), fns.wl_pointer_interface],
                [WlMessage::new(c"relative_motion", c"uuffff")],
            )
        }
    }

    impl PointerProtocol<5, 2> {
        // Spec: https://wayland.app/protocols/pointer-constraints-unstable-v1
        fn constraints(fns: &WaylandFns) -> Box<Self> {
            Self::new(
                c"zwp_pointer_constraints_v1",
                c"zwp_locked_pointer_v1",
                WlMessage::new(c"lock_pointer", c"noo?ou"),
                [
                    ptr::null(),
                    fns.wl_surface_interface,
                    fns.wl_pointer_interface,
                    fns.wl_region_interface,
                    ptr::null(),
                ],
                [
                    WlMessage::new(c"locked", c""),
                    WlMessage::new(c"unlocked", c""),
                ],
            )
        }
    }

    impl<const ARGS: usize, const EVENTS: usize> PointerProtocol<ARGS, EVENTS> {
        fn new(
            manager: &'static std::ffi::CStr,
            child: &'static std::ffi::CStr,
            create: WlMessage,
            types: [*const WlInterface; ARGS],
            events: [WlMessage; EVENTS],
        ) -> Box<Self> {
            let iface = |name: &'static std::ffi::CStr, method_count, event_count| WlInterface {
                name: name.as_ptr().cast(),
                version: 1,
                method_count,
                methods: ptr::null(),
                event_count,
                events: ptr::null(),
            };
            let mut p = Box::new(Self {
                manager: iface(manager, 2, 0),
                child: iface(child, 1, EVENTS as i32),
                requests: [WlMessage::new(c"destroy", c""), create],
                types,
                events,
                name: 0,
                global: ptr::null_mut(),
                object: ptr::null_mut(),
            });
            p.types[0] = &raw const p.child;
            p.requests[1].types = p.types.as_ptr();
            p.manager.methods = p.requests.as_ptr();
            p.child.methods = p.requests.as_ptr();
            p.child.events = p.events.as_ptr();
            p
        }

        fn bind(&mut self, fns: &WaylandFns, registry: *mut c_void, name: u32) {
            let mut args = [
                WlArgument { u: name },
                WlArgument {
                    s: self.manager.name,
                },
                WlArgument { u: 1 },
                WlArgument { n: 0 },
            ];
            // SAFETY: registry is the source of the current global callback.
            // wl_registry.bind takes name, interface, version and a new ID.
            self.global = unsafe {
                (fns.proxy_marshal_array_flags)(
                    registry,
                    0,
                    &raw const self.manager,
                    1,
                    0,
                    args.as_mut_ptr(),
                )
            };
            self.name = name;
        }
    }

    impl WaylandFns {
        fn release(&self, proxy: &mut *mut c_void, opcode: u32, ver: u32, since: u32) {
            let obj = std::mem::replace(proxy, ptr::null_mut());
            if obj.is_null() {
                return;
            }
            // SAFETY: the owner detaches each live proxy once, before its
            // parent. Older protocol versions lack a wire destructor.
            unsafe {
                if ver < since {
                    (self.proxy_destroy)(obj);
                } else {
                    (self.proxy_marshal_array_flags)(
                        obj,
                        opcode,
                        ptr::null(),
                        ver,
                        WL_MARSHAL_FLAG_DESTROY,
                        ptr::null_mut(),
                    );
                }
            }
        }
    }

    #[derive(Default, PartialEq, Eq)]
    enum KeyboardFocus {
        #[default]
        Absent,
        Removed,
        Outside,
        Inside,
    }

    #[derive(Default)]
    struct PointerFocus {
        inside: bool,
        keyboard: KeyboardFocus,
        reported: (bool, bool),
    }

    impl PointerFocus {
        fn enter(&mut self) {
            self.inside = true;
            // Unplug invalidates raw focus but does not stop classic pointer
            // events. A fresh pointer enter restores pointer-only input.
            if self.keyboard == KeyboardFocus::Removed {
                self.keyboard = KeyboardFocus::Absent;
            }
        }

        fn motion(&self, dx: i32, dy: i32, pending: &mut Vec<InputUpdate>) {
            if self.reported == (true, true) && (dx, dy) != (0, 0) {
                pending.push(InputUpdate::Pointer(VirtualWindowEvent::RelativeMotion {
                    dx,
                    dy,
                }));
            }
        }

        fn update(&mut self, relative: bool, pending: &mut Vec<InputUpdate>) {
            let focused = self.inside
                && matches!(self.keyboard, KeyboardFocus::Absent | KeyboardFocus::Inside);
            if self.reported != (focused, relative) {
                self.reported = (focused, relative);
                pending.push(InputUpdate::Pointer(VirtualWindowEvent::PointerFocus {
                    focused,
                    relative,
                }));
            }
        }
    }

    // Spec: https://wayland.app/protocols/relative-pointer-unstable-v1
    type RelativeMotion =
        unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, i32, i32, i32, i32);
    static RELATIVE_LISTENER: [RelativeMotion; 1] = [relative_motion];

    unsafe extern "C" fn relative_motion(
        data: *mut c_void,
        obj: *mut c_void,
        _: u32,
        _: u32,
        _: i32,
        _: i32,
        dx: i32,
        dy: i32,
    ) {
        // SAFETY: the listener's boxed state outlives every proxy. The event
        // loop serializes callbacks and never dispatches inside a callback.
        let st = unsafe { &mut *data.cast::<WaylandState>() };
        if st.relative.object == obj {
            st.focus.motion(dx, dy, &mut st.keys.pending);
        }
    }

    #[test]
    fn wayland_relative_motion_preserves_focus_key_and_click_order() {
        use VirtualWindowEvent::{Mouse, PointerFocus as Focus, RelativeMotion};
        let hwnd = 0xff00_574c_0701;
        register_virtual_hwnd(hwnd, "relative", 300, 300, false);
        let mut keys = WaylandKeyboard::default();
        let mut focus = PointerFocus {
            inside: true,
            ..PointerFocus::default()
        };
        let mut mouse = MouseState::default();
        let mut order = InputOrder::default();
        focus.update(true, &mut keys.pending);
        focus.update(true, &mut keys.pending);
        order.before_pointer(keys.pending.len(), 0);
        mouse.motion(111 << 8, 222 << 8);
        keys.key(29, true);
        focus.motion(0, 0, &mut keys.pending);
        focus.motion(768, -512, &mut keys.pending);
        order.before_pointer(keys.pending.len(), 1);
        mouse.button_with_modifiers(0x110, true, MK_CONTROL);
        focus.keyboard = KeyboardFocus::Outside;
        focus.update(true, &mut keys.pending);
        focus.motion(-1, 1, &mut keys.pending);
        keys.leave();
        focus.keyboard = KeyboardFocus::Inside;
        focus.update(true, &mut keys.pending);
        focus.motion(i32::MIN, i32::MAX, &mut keys.pending);
        order.dispatch(&keys.pending, mouse.pending(), |m, k| {
            push_virtual_hwnd_mouse(hwnd, m);
            push_virtual_hwnd_events(hwnd, k, None, false);
        });
        let events = drain_virtual_hwnd_events(hwnd);
        assert!(virtual_hwnd_key_down(Some(hwnd), 1));
        unregister_virtual_hwnd(hwnd);
        let key = |down| test_key(0xa2, 29, down);
        let focus = |focused| Focus {
            focused,
            relative: true,
        };
        assert_eq!(
            events,
            [
                focus(true),
                Mouse {
                    message: 0x200,
                    wparam: 0,
                    x: 111,
                    y: 222
                },
                key(true),
                RelativeMotion { dx: 768, dy: -512 },
                Mouse {
                    message: 0x201,
                    wparam: 9,
                    x: 111,
                    y: 222
                },
                focus(false),
                key(false),
                reset_event(),
                focus(true),
                RelativeMotion {
                    dx: i32::MIN,
                    dy: i32::MAX
                },
            ]
        );
    }

    #[test]
    fn wayland_keyboard_removal_requires_a_fresh_pointer_enter_for_raw_motion() {
        let mut focus = PointerFocus {
            inside: true,
            keyboard: KeyboardFocus::Inside,
            ..Default::default()
        };
        let mut events = Vec::new();
        focus.update(true, &mut events);
        focus.keyboard = KeyboardFocus::Removed;
        focus.update(true, &mut events);
        focus.motion(1, 2, &mut events);
        assert!(matches!(
            events.last(),
            Some(InputUpdate::Pointer(VirtualWindowEvent::PointerFocus {
                focused: false,
                ..
            }))
        ));
        focus.enter();
        focus.update(true, &mut events);
        focus.motion(3, 4, &mut events);
        assert!(matches!(
            events.last(),
            Some(InputUpdate::Pointer(VirtualWindowEvent::RelativeMotion {
                dx: 3,
                dy: 4
            }))
        ));
        assert!(!PointerLock::default().request(&focus, true));
        focus.keyboard = KeyboardFocus::Outside;
        focus.enter();
        focus.update(true, &mut events);
        assert_eq!(focus.reported, (false, true));
    }

    #[test]
    fn wayland_relative_motion_backlog_preserves_focus_loss_and_button_release() {
        let hwnd = 0xff00_574c_0702;
        register_virtual_hwnd(hwnd, "backlog", 100, 100, false);
        let motion = VirtualWindowEvent::RelativeMotion { dx: 1, dy: -1 };
        let lost = VirtualWindowEvent::PointerFocus {
            focused: false,
            relative: false,
        };
        push_virtual_hwnd_events(
            hwnd,
            &vec![InputUpdate::Pointer(motion); 10_000],
            None,
            false,
        );
        push_virtual_hwnd_mouse(hwnd, &[(0x201, 1, 1, 2)]);
        push_virtual_hwnd_events(
            hwnd,
            &[InputUpdate::Pointer(lost), InputUpdate::PointerRemoved],
            None,
            false,
        );
        let events = drain_virtual_hwnd_events(hwnd);
        assert!(!virtual_hwnd_key_down(Some(hwnd), 1));
        unregister_virtual_hwnd(hwnd);
        assert_eq!(events.len(), 4098);
        assert!(events[..4096].iter().all(|e| *e == motion));
        assert!(matches!(
            events[4096],
            VirtualWindowEvent::Mouse { message: 0x201, .. }
        ));
        assert_eq!(events[4097], lost);
    }

    // Spec: https://wayland.app/protocols/pointer-constraints-unstable-v1
    // A oneshot may stay pending forever. After revocation, require the guest
    // to leave camera mode before permitting another request.
    #[derive(Debug, Default, PartialEq, Eq)]
    enum PointerLock {
        #[default]
        Free,
        Pending,
        Locked,
        Inhibited,
    }

    impl PointerLock {
        fn request(&mut self, focus: &PointerFocus, available: bool) -> bool {
            // Require a focused keyboard so Escape can always release the lock.
            if *self == Self::Free
                && focus.reported == (true, true)
                && focus.keyboard == KeyboardFocus::Inside
                && available
            {
                *self = Self::Pending;
                true
            } else {
                false
            }
        }

        fn confirm(&mut self) {
            if *self == Self::Pending {
                *self = Self::Locked;
            }
        }
    }

    #[test]
    fn wayland_pointer_lock_needs_focus_and_waits_for_confirmation() {
        let mut focus = PointerFocus {
            inside: true,
            ..PointerFocus::default()
        };
        let mut lock = PointerLock::Free;
        let mut events = Vec::new();
        focus.update(true, &mut events);
        assert!(!lock.request(&focus, true));
        focus.keyboard = KeyboardFocus::Inside;
        focus.update(false, &mut events);
        assert!(!lock.request(&focus, true));
        focus.update(true, &mut events);
        assert!(!lock.request(&focus, false));
        assert!(lock.request(&focus, true));
        assert_eq!(lock, PointerLock::Pending);
        assert!(!lock.request(&focus, true));
        lock.confirm();
        assert_eq!(lock, PointerLock::Locked);
        assert!(!lock.request(&focus, true));
        lock = PointerLock::Inhibited;
        lock.confirm();
        assert_eq!(lock, PointerLock::Inhibited);
        assert!(!lock.request(&focus, true));
    }

    #[test]
    fn wayland_pointer_lock_keeps_escape_effective_across_swapchain_changes() {
        let hwnd = 0xff00_574c_0703;
        register_virtual_hwnd(hwnd, "camera", 100, 100, false);
        {
            let mut map = virtual_hwnds()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let e = map.get_mut(&hwnd).unwrap();
            let old = e.bridge.clone();
            assert!(e.allow_pointer_lock(&old, true));
            e.lock_inhibited = true;
            let current = Arc::new(());
            e.replace_bridge(current.clone());
            assert_eq!(
                e.events.pop_front().map(|(_, e, _)| e),
                Some(VirtualWindowEvent::PointerFocus {
                    focused: false,
                    relative: false
                })
            );
            assert!(!e.allow_pointer_lock(&old, false));
            assert!(!e.allow_pointer_lock(&current, true));
            assert!(!e.allow_pointer_lock(&current, false));
            assert!(e.allow_pointer_lock(&current, true));
            assert!(!e.allow_pointer_lock(&old, true));
        }
        unregister_virtual_hwnd(hwnd);
    }

    // Spec: https://wayland.app/protocols/pointer-constraints-unstable-v1 (locked, unlocked)
    static LOCK_LISTENER: [unsafe extern "C" fn(*mut c_void, *mut c_void); 2] = [locked, unlocked];

    unsafe extern "C" fn locked(data: *mut c_void, object: *mut c_void) {
        // SAFETY: the live listener borrows boxed state on the dispatch thread.
        let st = unsafe { &mut *data.cast::<WaylandState>() };
        if st.constraints.object == object {
            st.lock.confirm();
        }
    }

    unsafe extern "C" fn unlocked(data: *mut c_void, object: *mut c_void) {
        // SAFETY: same listener as locked. Reject stale notifications.
        let st = unsafe { &mut *data.cast::<WaylandState>() };
        if st.constraints.object == object {
            st.cancel_lock();
        }
    }

    impl WaylandState {
        fn cancel_lock(&mut self) {
            self.release_pending |= !self.constraints.object.is_null();
            self.fns.release(&mut self.constraints.object, 0, 1, 1);
            self.lock = PointerLock::Inhibited;
        }

        fn update_lock(&mut self, enabled: bool) {
            if !enabled {
                self.cancel_lock();
                self.lock = PointerLock::Free;
                return;
            }
            if !self.lock.request(
                &self.focus,
                !self.constraints.global.is_null() && !self.should_close,
            ) {
                return;
            }
            let data = ptr::from_mut(self).cast();
            let p = &mut self.constraints;
            // Spec: https://wayland.app/protocols/pointer-constraints-unstable-v1
            // lock_pointer (1), whole input region, oneshot (1). Leave the host
            // cursor image and position alone so release needs no cursor serial.
            let mut args = [
                WlArgument { n: 0 },
                WlArgument { o: self.surface },
                WlArgument { o: self.pointer },
                WlArgument { o: ptr::null_mut() },
                WlArgument { u: 1 },
            ];
            // SAFETY: focus implies live pointer and surface proxies. The
            // listener and its boxed callback data outlive this constraint.
            unsafe {
                p.object = (self.fns.proxy_marshal_array_flags)(
                    p.global,
                    1,
                    &raw const p.child,
                    1,
                    0,
                    args.as_mut_ptr(),
                );
                if p.object.is_null()
                    || (self.fns.proxy_add_listener)(p.object, LOCK_LISTENER.as_ptr().cast(), data)
                        != 0
                {
                    self.cancel_lock();
                }
            }
        }

        fn update_focus(&mut self) {
            self.focus
                .update(!self.relative.object.is_null(), &mut self.keys.pending);
            if self.focus.reported != (true, true) && !self.constraints.object.is_null() {
                self.cancel_lock();
            }
        }

        fn attach_relative(&mut self) {
            let data = ptr::from_mut(self).cast();
            let p = &mut self.relative;
            if p.global.is_null() || self.pointer.is_null() || !p.object.is_null() {
                return;
            }
            let mut args = [WlArgument { n: 0 }, WlArgument { o: self.pointer }];
            // Spec: https://wayland.app/protocols/relative-pointer-unstable-v1
            // SAFETY: get_relative_pointer (1) takes this seat's live pointer.
            // Both the static callback and boxed state outlive the new proxy.
            unsafe {
                p.object = (self.fns.proxy_marshal_array_flags)(
                    p.global,
                    1,
                    &raw const p.child,
                    1,
                    0,
                    args.as_mut_ptr(),
                );
                if !p.object.is_null()
                    && (self.fns.proxy_add_listener)(
                        p.object,
                        RELATIVE_LISTENER.as_ptr().cast(),
                        data,
                    ) != 0
                {
                    self.fns.release(&mut p.object, 0, 1, 1);
                }
            }
            self.update_focus();
        }

        // Spec: https://wayland.freedesktop.org/docs/html/apa.html (release versions and opcodes)
        fn drop_pointer(&mut self) {
            if !self.constraints.object.is_null() {
                self.cancel_lock();
            }
            self.focus.inside = false;
            self.fns.release(&mut self.relative.object, 0, 1, 1);
            self.fns.release(&mut self.pointer, 1, self.seat_ver, 3);
            self.update_focus();
            self.mouse.wheel_was_discrete = [false; 2];
            self.mouse.hwheel_remainder = 0;
            self.mouse.sync_buttons(0);
            self.keys.pending.push(InputUpdate::PointerRemoved);
        }

        fn leave_keyboard(&mut self, next: KeyboardFocus) {
            self.focus.keyboard = next;
            self.update_focus();
            self.keys.leave();
            self.mouse.set_wayland_modifiers(0, 0, 0);
        }

        fn disconnect_input(&mut self) {
            if !self.seat.is_null() || self.focus.keyboard != KeyboardFocus::Absent {
                self.drop_seat();
            }
            self.should_close = true;
        }

        fn drop_seat(&mut self) {
            self.drop_pointer();
            self.leave_keyboard(KeyboardFocus::Absent);
            self.keys.map = None;
            self.keys.fallback = Default::default();
            self.keys.rate = 0;
            self.fns.release(&mut self.keyboard, 0, self.seat_ver, 3);
            self.fns.release(&mut self.seat, 3, self.seat_ver, 5);
            self.seat_name = 0;
        }
    }

    struct WaylandState {
        fns: WaylandFns,
        ifaces: Box<XdgIfaces>,
        registry: *mut c_void,
        compositor: *mut c_void,
        xdg_wm_base: *mut c_void,
        xdg_wm_base_ver: u32,
        seat: *mut c_void,
        seat_ver: u32,
        seat_name: u32,
        surface: *mut c_void,
        focus: PointerFocus,
        relative: Box<PointerProtocol<2, 1>>,
        constraints: Box<PointerProtocol<5, 2>>,
        lock: PointerLock,
        release_pending: bool,
        keyboard: *mut c_void,
        pointer: *mut c_void,
        input_order: InputOrder,
        mouse: super::MouseState,
        width: u32,
        height: u32,
        resized: bool,
        should_close: bool,
        configured: bool,
        keys: WaylandKeyboard,
    }

    static WL_REGISTRY_LISTENER: WlRegistryListener = WlRegistryListener {
        global: wl_on_global,
        global_remove: wl_on_global_remove,
    };
    static WL_SEAT_LISTENER: WlSeatListener = WlSeatListener {
        capabilities: wl_on_seat_caps,
        name: wl_on_seat_name,
    };
    static WL_POINTER_LISTENER: WlPointerListener = WlPointerListener {
        enter: wl_on_ptr_enter,
        leave: wl_on_ptr_leave,
        motion: wl_on_ptr_motion,
        button: wl_on_ptr_button,
        axis: wl_on_ptr_axis,
        frame: wl_on_ptr_frame,
        axis_source: wl_on_ptr_axis_source,
        axis_stop: wl_on_ptr_axis_stop,
        axis_discrete: wl_on_ptr_axis_discrete,
    };
    static WL_KEYBOARD_LISTENER: WlKeyboardListener = WlKeyboardListener {
        keymap: wl_on_keymap,
        enter: wl_on_kb_enter,
        leave: wl_on_kb_leave,
        key: wl_on_kb_key,
        modifiers: wl_on_kb_mods,
        repeat_info: wl_on_kb_repeat,
    };
    static XDG_WM_BASE_LISTENER: XdgWmBaseListener = XdgWmBaseListener { ping: xdg_on_ping };
    static XDG_SURFACE_LISTENER: XdgSurfaceListener = XdgSurfaceListener {
        configure: xdg_surface_on_configure,
    };
    static XDG_TOPLEVEL_LISTENER: XdgToplevelListener = XdgToplevelListener {
        configure: xdg_toplevel_on_configure,
        close: xdg_toplevel_on_close,
        configure_bounds: xdg_toplevel_on_configure_bounds,
        wm_capabilities: xdg_toplevel_on_wm_caps,
    };

    unsafe extern "C" fn wl_on_global(
        data: *mut c_void,
        registry: *mut c_void,
        name: u32,
        interface: *const u8,
        version: u32,
    ) {
        if data.is_null() || interface.is_null() {
            return;
        }
        let st = &mut *(data.cast::<WaylandState>());
        let iface_str = std::ffi::CStr::from_ptr(interface.cast()).to_string_lossy();
        match iface_str.as_ref() {
            "wl_compositor" if st.compositor.is_null() => {
                let ver = version.clamp(1, 4);
                let mut args = [
                    WlArgument { u: name },
                    WlArgument {
                        s: c"wl_compositor".as_ptr().cast(),
                    },
                    WlArgument { u: ver },
                    WlArgument { n: 0 },
                ];
                st.compositor = (st.fns.proxy_marshal_array_flags)(
                    registry,
                    0,
                    st.fns.wl_compositor_interface,
                    ver,
                    0,
                    args.as_mut_ptr(),
                );
            }
            "xdg_wm_base" if st.xdg_wm_base.is_null() => {
                let ver = version.clamp(1, 2);
                let mut args = [
                    WlArgument { u: name },
                    WlArgument {
                        s: c"xdg_wm_base".as_ptr().cast(),
                    },
                    WlArgument { u: ver },
                    WlArgument { n: 0 },
                ];
                let wm = (st.fns.proxy_marshal_array_flags)(
                    registry,
                    0,
                    &raw const st.ifaces.wm_base,
                    ver,
                    0,
                    args.as_mut_ptr(),
                );
                if !wm.is_null() {
                    st.xdg_wm_base = wm;
                    st.xdg_wm_base_ver = ver;
                    // SAFETY: the proxy belongs to this registry and the listener is static.
                    if (st.fns.proxy_add_listener)(
                        wm,
                        (&raw const XDG_WM_BASE_LISTENER).cast(),
                        data,
                    ) != 0
                    {
                        st.fns.release(&mut st.xdg_wm_base, 0, ver, 1);
                    }
                }
            }
            "zwp_pointer_constraints_v1"
                if !st.keys.close_on_escape && st.constraints.global.is_null() && version >= 1 =>
            {
                st.constraints.bind(&st.fns, registry, name);
            }
            "zwp_relative_pointer_manager_v1"
                if !st.keys.close_on_escape && st.relative.global.is_null() && version >= 1 =>
            {
                st.relative.bind(&st.fns, registry, name);
                st.attach_relative();
            }
            "wl_seat" if st.seat.is_null() => {
                let ver = version.clamp(1, 5);
                let mut args = [
                    WlArgument { u: name },
                    WlArgument {
                        s: c"wl_seat".as_ptr().cast(),
                    },
                    WlArgument { u: ver },
                    WlArgument { n: 0 },
                ];
                let seat = (st.fns.proxy_marshal_array_flags)(
                    registry,
                    0,
                    st.fns.wl_seat_interface,
                    ver,
                    0,
                    args.as_mut_ptr(),
                );
                if !seat.is_null() {
                    st.seat = seat;
                    st.seat_ver = ver;
                    st.seat_name = name;
                    // SAFETY: this live seat belongs to the same boxed callback state.
                    if (st.fns.proxy_add_listener)(seat, (&raw const WL_SEAT_LISTENER).cast(), data)
                        != 0
                    {
                        st.drop_seat();
                    }
                }
            }
            _ => {}
        }
    }

    unsafe extern "C" fn wl_on_global_remove(data: *mut c_void, _: *mut c_void, name: u32) {
        // SAFETY: the registry listener uses the live, boxed window state.
        let st = unsafe { &mut *data.cast::<WaylandState>() };
        if name == st.seat_name {
            st.drop_seat();
        } else if name == st.constraints.name {
            st.cancel_lock();
            st.fns.release(&mut st.constraints.global, 0, 1, 1);
            st.constraints.name = 0;
        } else if name == st.relative.name {
            st.cancel_lock();
            st.fns.release(&mut st.relative.object, 0, 1, 1);
            st.fns.release(&mut st.relative.global, 0, 1, 1);
            st.relative.name = 0;
            st.update_focus();
        }
    }

    unsafe extern "C" fn wl_on_seat_caps(data: *mut c_void, seat: *mut c_void, caps: u32) {
        if data.is_null() {
            return;
        }
        let st = &mut *(data.cast::<WaylandState>());
        if seat != st.seat {
            return;
        }
        if caps & WL_SEAT_CAPABILITY_POINTER == 0 && !st.pointer.is_null() {
            st.drop_pointer();
        }
        if caps & WL_SEAT_CAPABILITY_KEYBOARD == 0
            && matches!(
                st.focus.keyboard,
                KeyboardFocus::Inside | KeyboardFocus::Outside
            )
        {
            st.leave_keyboard(KeyboardFocus::Removed);
            st.keys.map = None;
            st.keys.fallback = Default::default();
            st.keys.rate = 0;
            st.fns.release(&mut st.keyboard, 0, st.seat_ver, 3);
        }
        if (caps & WL_SEAT_CAPABILITY_POINTER) != 0 && st.pointer.is_null() {
            // wl_seat.get_pointer is opcode 0.
            let mut args = [WlArgument { n: 0 }];
            let pointer = (st.fns.proxy_marshal_array_flags)(
                seat,
                0,
                st.fns.wl_pointer_interface,
                st.seat_ver.max(1),
                0,
                args.as_mut_ptr(),
            );
            if !pointer.is_null() {
                st.pointer = pointer;
                // SAFETY: the proxy belongs to this seat. The static listener
                // borrows the same boxed state as the registry listener.
                if (st.fns.proxy_add_listener)(
                    pointer,
                    (&raw const WL_POINTER_LISTENER).cast(),
                    data,
                ) != 0
                {
                    st.drop_pointer();
                }
            }
        }
        if (caps & WL_SEAT_CAPABILITY_KEYBOARD) != 0 && st.keyboard.is_null() {
            let mut args = [WlArgument { n: 0 }];
            st.focus.keyboard = KeyboardFocus::Outside;
            st.update_focus();
            let kb = (st.fns.proxy_marshal_array_flags)(
                seat,
                1,
                st.fns.wl_keyboard_interface,
                st.seat_ver.max(1),
                0,
                args.as_mut_ptr(),
            );
            if !kb.is_null() {
                st.keyboard = kb;
                // SAFETY: same listener lifetime as the pointer above.
                if (st.fns.proxy_add_listener)(kb, (&raw const WL_KEYBOARD_LISTENER).cast(), data)
                    != 0
                {
                    st.fns.release(&mut st.keyboard, 0, st.seat_ver, 3);
                }
            }
        }
        st.attach_relative();
    }

    unsafe extern "C" fn wl_on_seat_name(_: *mut c_void, _: *mut c_void, _: *const u8) {}

    unsafe fn mouse_state<'a>(
        data: *mut c_void,
        pointer: *mut c_void,
    ) -> Option<&'a mut super::MouseState> {
        // SAFETY: callers borrow only for the duration of a pointer callback.
        let st = data.cast::<WaylandState>().as_mut()?;
        if st.pointer != pointer || !st.focus.inside {
            return None;
        }
        st.input_order
            .before_pointer(st.keys.pending.len(), st.mouse.pending.len());
        Some(&mut st.mouse)
    }

    unsafe extern "C" fn wl_on_ptr_enter(
        data: *mut c_void,
        pointer: *mut c_void,
        _: u32,
        surface: *mut c_void,
        x: i32,
        y: i32,
    ) {
        // SAFETY: callbacks borrow the boxed state for this dispatch only.
        let st = unsafe { &mut *data.cast::<WaylandState>() };
        if st.pointer != pointer || st.surface != surface {
            return;
        }
        st.focus.enter();
        st.update_focus();
        if let Some(m) = mouse_state(data, pointer) {
            m.motion(x, y);
        }
    }

    unsafe extern "C" fn wl_on_ptr_leave(
        data: *mut c_void,
        pointer: *mut c_void,
        _: u32,
        surface: *mut c_void,
    ) {
        // SAFETY: this listener uses the same boxed state as enter.
        let st = unsafe { &mut *data.cast::<WaylandState>() };
        if st.pointer == pointer && st.surface == surface {
            st.focus.inside = false;
            st.update_focus();
        }
    }

    unsafe extern "C" fn wl_on_ptr_motion(
        data: *mut c_void,
        pointer: *mut c_void,
        _: u32,
        x: i32,
        y: i32,
    ) {
        if let Some(m) = mouse_state(data, pointer) {
            m.motion(x, y);
        }
    }

    unsafe extern "C" fn wl_on_ptr_button(
        data: *mut c_void,
        pointer: *mut c_void,
        _: u32,
        _: u32,
        button: u32,
        state: u32,
    ) {
        if let Some(m) = mouse_state(data, pointer) {
            m.button_with_modifiers(button, state != 0, m.hwheel_modifiers);
        }
    }

    unsafe extern "C" fn wl_on_ptr_axis(
        data: *mut c_void,
        pointer: *mut c_void,
        _: u32,
        axis: u32,
        value: i32,
    ) {
        if let Some(m) = mouse_state(data, pointer) {
            m.axis(axis, value);
        }
    }

    unsafe extern "C" fn wl_on_ptr_frame(_: *mut c_void, _: *mut c_void) {}

    unsafe extern "C" fn wl_on_ptr_axis_source(_: *mut c_void, _: *mut c_void, _: u32) {}

    unsafe extern "C" fn wl_on_ptr_axis_stop(_: *mut c_void, _: *mut c_void, _: u32, _: u32) {}

    unsafe extern "C" fn wl_on_ptr_axis_discrete(
        data: *mut c_void,
        pointer: *mut c_void,
        axis: u32,
        discrete: i32,
    ) {
        if let Some(m) = mouse_state(data, pointer) {
            m.axis_discrete(axis, discrete);
        }
    }

    // Spec: https://wayland.freedesktop.org/docs/html/apa.html (wl_keyboard.keymap)
    unsafe extern "C" fn wl_on_keymap(
        data: *mut c_void,
        keyboard: *mut c_void,
        format: u32,
        fd: i32,
        size: u32,
    ) {
        use std::os::fd::FromRawFd;
        // SAFETY: libwayland transfers a fresh descriptor even for an obsolete proxy.
        let file = (fd >= 0).then(|| unsafe { std::fs::File::from_raw_fd(fd) });
        // SAFETY: listener data, when present, borrows the boxed window for this dispatch.
        let Some(st) = (unsafe { data.cast::<WaylandState>().as_mut() }) else {
            return;
        };
        if st.keyboard != keyboard {
            return;
        }
        st.keys.repeating = None;
        let result = if format == 0 {
            Err(xkb::Failure::Missing)
        } else {
            file.ok_or(xkb::Failure::Invalid)
                .and_then(|f| xkb::Map::read(f, format, size))
        };
        st.keys.map = st.keys.fallback.install("Wayland", result);
        st.mouse.set_wayland_modifiers(0, 0, 0);
        if st.focus.keyboard == KeyboardFocus::Inside {
            st.keys.signal(KeyAction::Layout);
        }
    }

    // Spec: https://wayland.freedesktop.org/docs/html/apa.html (wl_keyboard.enter, leave)
    impl WaylandKeyboard {
        // Spec: https://wayland.freedesktop.org/docs/html/apa.html (repeat_info, since v4)
        fn configure_repeat(&mut self, rate: i32, delay: i32, now: Instant) {
            self.rate = if delay < 0 {
                0
            } else {
                rate.clamp(0, 1000) as u32
            };
            self.delay = Duration::from_millis(delay.max(0) as u64);
            if let Some((code, _, _)) = self.repeating {
                self.repeating = Some((code, now + self.delay, 0));
            }
        }
        fn tick(&mut self, now: Instant) {
            let Some((code, first, done)) = self.repeating else {
                return;
            };
            if self.rate == 0 || first > now {
                return;
            }
            // Derive every deadline from the initial press. Discard excess
            // backlog after eight repeats per poll, including long suspends.
            let due =
                1 + now.duration_since(first).as_nanos() * u128::from(self.rate) / 1_000_000_000;
            for _ in 0..due.saturating_sub(done).min(8) {
                self.press(code, KeyAction::Repeat, xkb::HeldActions::default());
            }
            self.repeating = Some((code, first, due));
        }
        fn discard(&mut self) {
            self.held.clear();
            self.snapshot.clear();
            self.repeating = None;
        }
        fn signal(&mut self, action: KeyAction) {
            self.pending
                .push(InputUpdate::signal(self.map.as_ref(), action));
        }
        fn modifiers(&mut self, masks: [u32; 4]) {
            let Some(map) = &mut self.map else { return };
            if let Some(action) = map.masks(masks) {
                self.signal(action);
            }
        }
        fn restore_snapshot(&mut self) {
            let snapshot = std::mem::take(&mut self.snapshot);
            self.enter(snapshot);
        }
        fn enter(&mut self, keys: impl AsRef<[u32]>) {
            let keys = keys.as_ref();
            let held = self
                .map
                .as_ref()
                .map_or_else(xkb::HeldActions::default, |map| {
                    map.held_actions(keys.iter().filter_map(|&code| code.checked_add(8)))
                });
            let start = self.pending.len();
            for &key in keys {
                self.press(key, KeyAction::Held, held);
            }
            InputUpdate::order_held(&mut self.pending[start..]);
        }

        fn leave(&mut self) {
            self.repeating = None;
            self.snapshot.clear();
            for (_, key) in std::mem::take(&mut self.held) {
                self.pending.push(InputUpdate::plain(key.release()));
            }
            self.pending
                .push(InputUpdate::plain(HostKey::new(0, 0, KeyAction::Reset)));
        }

        fn press(&mut self, code: u32, action: KeyAction, held: xkb::HeldActions) {
            let Some((scan, vkey)) = position(code) else {
                return;
            };
            let mut key = HostKey::new(vkey, scan, action);
            if let Some(map) = &self.map {
                map.resolve_key(&mut key, code.checked_add(8), held);
            }
            if let Some(old) = self.held.get(&code) {
                if action == KeyAction::Held {
                    return;
                }
                key.vkey = old.vkey;
                if key.vkey == 165 {
                    key.altgr = old.altgr;
                }
                key.action = KeyAction::Repeat;
            } else {
                self.held.insert(code, key);
            }
            self.pending.push(InputUpdate::Keyboard(
                key,
                self.map.as_ref().and_then(xkb::Map::profile),
            ));
        }

        fn key(&mut self, code: u32, down: bool) {
            self.key_at(code, down, Instant::now());
        }
        fn key_at(&mut self, code: u32, down: bool, now: Instant) {
            if down {
                if self.close_on_escape && code == 1 {
                    self.should_close = true;
                }
                self.press(code, KeyAction::Down, xkb::HeldActions::default());
                if self.held.contains_key(&code)
                    && self.map.as_ref().map_or(
                        !matches!(
                            code,
                            29 | 42 | 54 | 56 | 58 | 69 | 70 | 97 | 100 | 125 | 126
                        ),
                        |map| map.repeats(code + 8),
                    )
                {
                    self.repeating = Some((code, now + self.delay, 0));
                }
            } else if let Some(key) = self.held.remove(&code) {
                if self.repeating.is_some_and(|r| r.0 == code) {
                    self.repeating = None;
                }
                self.pending.push(InputUpdate::plain(key.release()));
            }
        }
    }

    #[cfg(test)]
    fn test_key(vkey: u16, scan: u16, down: bool) -> VirtualWindowEvent {
        VirtualWindowEvent::Keyboard(HostKey::new(
            vkey,
            scan,
            if down { KeyAction::Down } else { KeyAction::Up },
        ))
    }

    #[cfg(test)]
    fn reset_event() -> VirtualWindowEvent {
        VirtualWindowEvent::Keyboard(HostKey::new(0, 0, KeyAction::Reset))
    }

    unsafe extern "C" fn wl_on_kb_enter(
        data: *mut c_void,
        keyboard: *mut c_void,
        _: u32,
        surface: *mut c_void,
        keys: *const WlArray,
    ) {
        let (Some(st), Some(keys)) = (data.cast::<WaylandState>().as_mut(), keys.as_ref()) else {
            return;
        };
        if st.keyboard != keyboard || st.surface != surface {
            return;
        }
        st.focus.keyboard = KeyboardFocus::Inside;
        st.update_focus();
        st.keys.signal(KeyAction::Layout);
        if keys.data.is_null() || keys.size % size_of::<u32>() != 0 {
            return;
        }
        // The effective group follows enter. Retain only the codes until
        // modifiers (or a key from a nonconforming server) completes the snapshot.
        // SAFETY: libwayland supplies size readable bytes for this callback.
        let count = keys.size / size_of::<u32>();
        st.keys.snapshot = (0..count.min(256))
            .map(|i| unsafe { keys.data.cast::<u32>().add(i).read_unaligned() })
            .collect();
    }

    unsafe extern "C" fn wl_on_kb_leave(
        data: *mut c_void,
        keyboard: *mut c_void,
        _: u32,
        surface: *mut c_void,
    ) {
        if let Some(st) = data.cast::<WaylandState>().as_mut() {
            if st.keyboard == keyboard && st.surface == surface {
                st.leave_keyboard(KeyboardFocus::Outside);
            }
        }
    }

    unsafe extern "C" fn wl_on_kb_key(
        data: *mut c_void,
        keyboard: *mut c_void,
        _: u32,
        _: u32,
        key: u32,
        state: u32,
    ) {
        if let Some(st) = data.cast::<WaylandState>().as_mut() {
            if st.keyboard != keyboard || st.focus.keyboard != KeyboardFocus::Inside {
                return;
            }
            if state > 1 {
                return;
            }
            st.keys.restore_snapshot();
            // The normal key transition still reaches the guest.
            if key == 1 && state != 0 {
                st.cancel_lock();
            }
            st.keys.key(key, state != 0);
        }
    }

    #[test]
    fn wayland_keyboard_focus_loss_releases_keys_but_preserves_mouse() {
        let mut kb = WaylandKeyboard::default();
        let hwnd = 0xff00_574c_0001;
        register_virtual_hwnd(hwnd, "focus", 100, 100, false);
        push_virtual_hwnd_mouse(hwnd, &[(0x0201, MK_LBUTTON, 0, 0)]);
        kb.key(17, true);
        push_virtual_hwnd_events(hwnd, &kb.pending, None, false);
        kb.pending.clear();
        assert!(virtual_hwnd_key_down(Some(hwnd), 0x57));
        drain_virtual_hwnd_events(hwnd);
        assert_eq!(
            linux_virtual_hwnd_async_key_state(Some(hwnd), 0x57),
            i16::MIN | 1
        );
        assert_eq!(
            linux_virtual_hwnd_async_key_state(Some(hwnd), 0x57),
            i16::MIN
        );
        assert_eq!(
            linux_virtual_hwnd_async_key_state(Some(hwnd), 1),
            i16::MIN | 1
        );
        kb.leave();
        // W released in another window. Our client receives no key-up.
        kb.enter([]);
        push_virtual_hwnd_events(hwnd, &kb.pending, None, false);
        let stuck = virtual_hwnd_key_down(Some(hwnd), 0x57);
        assert_eq!(linux_virtual_hwnd_async_key_state(Some(hwnd), 0x57), 0);
        let mouse = linux_virtual_hwnd_async_key_state(Some(hwnd), 1);
        let events = drain_virtual_hwnd_events(hwnd);
        unregister_virtual_hwnd(hwnd);
        assert!(!stuck, "W still down after focus loss");
        assert_eq!(mouse, i16::MIN);
        assert_eq!(events, vec![test_key(0x57, 17, false), reset_event()]);
    }

    #[test]
    fn wayland_keyboard_focus_enter_restores_held_keys_without_presses() {
        let mut kb = WaylandKeyboard {
            close_on_escape: true,
            ..Default::default()
        };
        let hwnd = 0xff00_574c_0002;
        register_virtual_hwnd(hwnd, "snapshot", 100, 100, false);
        kb.enter([1, 42, 54, u32::MAX]); // Escape, both Shift keys, unknown
        push_virtual_hwnd_events(hwnd, &kb.pending, None, false);
        kb.pending.clear();
        for _ in 0..2 {
            assert_eq!(
                linux_virtual_hwnd_async_key_state(Some(hwnd), 0x1b),
                i16::MIN
            );
        }
        assert!(virtual_hwnd_key_down(Some(hwnd), 0x10));
        let held = drain_virtual_hwnd_events(hwnd);
        assert_eq!(held.len(), 3);
        assert!(held
            .iter()
            .all(|e| matches!(e,VirtualWindowEvent::Keyboard(k) if k.action==KeyAction::Held)));
        assert!(!kb.should_close);
        kb.key(42, false);
        push_virtual_hwnd_events(hwnd, &kb.pending, None, false);
        kb.pending.clear();
        assert!(virtual_hwnd_key_down(Some(hwnd), 0x10));
        kb.key(17, true);
        kb.leave();
        kb.leave();
        push_virtual_hwnd_events(hwnd, &kb.pending, None, false);
        for vk in [0x1b, 0x10, 0x57] {
            assert!(!virtual_hwnd_key_down(Some(hwnd), vk));
        }
        let events = drain_virtual_hwnd_events(hwnd);
        unregister_virtual_hwnd(hwnd);
        let key = test_key;
        assert_eq!(
            events,
            vec![
                key(0xa0, 42, false),
                key(0x57, 17, true),
                key(0x1b, 1, false),
                key(0x57, 17, false),
                key(0xa1, 54, false),
                reset_event(),
                reset_event(),
            ]
        );
    }

    #[test]
    fn wayland_keyboard_reentry_drops_only_previous_focus_press_edges() {
        let [hwnd, other] = [0xff00_574c_0190, 0xff00_574c_0191];
        let codes = [30, 42, 97, 56];
        let vkeys = [65, 0xa0, 0xa3, 0xa4, 16, 17, 18];
        for boundary in ["leave", "hide", "replace"] {
            let mut keys = WaylandKeyboard::default();
            for code in codes {
                keys.key(code, true);
                keys.key(code, false);
            }
            for h in [hwnd, other] {
                register_virtual_hwnd(h, "focus", 100, 100, false);
                push_virtual_hwnd_events(h, &keys.pending, None, false);
            }
            push_virtual_hwnd_mouse(hwnd, &[(0x201, MK_LBUTTON, 0, 0)]);
            keys.pending.clear();
            match boundary {
                "leave" => keys.leave(),
                "hide" => {
                    set_visible(hwnd, false);
                    set_visible(hwnd, true);
                }
                _ => {
                    attach_headless_hwnd_bridge(hwnd).unwrap();
                }
            }
            keys.enter(codes);
            push_virtual_hwnd_events(hwnd, &keys.pending, None, false);
            let events = drain_virtual_hwnd_events(hwnd);
            let current = vkeys.map(|vk| virtual_hwnd_async_key_state(Some(hwnd), vk));
            let taps = vkeys.map(|vk| virtual_hwnd_async_key_state(Some(other), vk));
            let mouse = virtual_hwnd_async_key_state(Some(hwnd), 1);
            unregister_virtual_hwnd(hwnd);
            unregister_virtual_hwnd(other);
            assert_eq!(current, [i16::MIN; 7], "{boundary}");
            assert_eq!(taps, [1; 7], "{boundary}");
            assert_eq!(mouse, i16::MIN | 1);
            let after = events.iter().skip_while(|e| **e != reset_event()).skip(1);
            let actions: Vec<_> = after
                .filter_map(|e| match e {
                    VirtualWindowEvent::Keyboard(k) => Some(k.action),
                    _ => None,
                })
                .collect();
            assert_eq!(actions, [KeyAction::Held; 4]);
        }
    }

    #[test]
    fn wayland_keyboard_async_query_consumes_all_windows_and_keeps_quick_taps() {
        let windows = [0xff00_574c_0003, 0xff00_574c_0004];
        for hwnd in windows {
            register_virtual_hwnd(hwnd, "tap", 100, 100, false);
            let mut kb = WaylandKeyboard::default();
            kb.key(88, true); // F12
            kb.key(88, false);
            push_virtual_hwnd_events(hwnd, &kb.pending, None, false);
            assert!(!linux_virtual_hwnd_key_down(Some(hwnd), 0x7b));
        }
        assert_eq!(linux_virtual_hwnd_async_key_state(None, 0x7b), 1);
        assert_eq!(linux_virtual_hwnd_async_key_state(None, 0x7b), 0);
        for hwnd in windows {
            unregister_virtual_hwnd(hwnd);
        }
    }

    // Spec: https://wayland.freedesktop.org/docs/html/apa.html (wl_keyboard.modifiers)
    unsafe extern "C" fn wl_on_kb_mods(
        data: *mut c_void,
        keyboard: *mut c_void,
        _: u32,
        depressed: u32,
        latched: u32,
        locked: u32,
        group: u32,
    ) {
        // SAFETY: the keyboard listener borrows the live state during dispatch.
        let st = unsafe { &mut *data.cast::<WaylandState>() };
        if st.keyboard == keyboard && st.focus.keyboard == KeyboardFocus::Inside {
            st.keys.modifiers([depressed, latched, locked, group]);
            st.keys.restore_snapshot();
            if let Some(map) = &st.keys.map {
                st.mouse.hwheel_modifiers = (u32::from(map.active(c"Shift")) * MK_SHIFT)
                    | (u32::from(map.active(c"Control")) * MK_CONTROL);
            } else {
                st.mouse.set_wayland_modifiers(depressed, latched, locked);
            }
        }
    }

    unsafe extern "C" fn wl_on_kb_repeat(
        data: *mut c_void,
        keyboard: *mut c_void,
        rate: i32,
        delay: i32,
    ) {
        // SAFETY: the live listener owns the boxed state for this dispatch.
        if let Some(st) = unsafe { data.cast::<WaylandState>().as_mut() } {
            if st.keyboard == keyboard && st.seat_ver >= 4 {
                st.keys.configure_repeat(rate, delay, Instant::now());
            }
        }
    }

    unsafe extern "C" fn xdg_on_ping(data: *mut c_void, wm_base: *mut c_void, serial: u32) {
        if data.is_null() {
            return;
        }
        let st = &*(data.cast::<WaylandState>());
        let mut args = [WlArgument { u: serial }];
        let _ = (st.fns.proxy_marshal_array_flags)(
            wm_base,
            3,
            ptr::null(),
            st.xdg_wm_base_ver.max(1),
            0,
            args.as_mut_ptr(),
        );
    }

    unsafe extern "C" fn xdg_surface_on_configure(
        data: *mut c_void,
        xdg_surf: *mut c_void,
        serial: u32,
    ) {
        if data.is_null() {
            return;
        }
        let st = &mut *(data.cast::<WaylandState>());
        let mut args = [WlArgument { u: serial }];
        let _ = (st.fns.proxy_marshal_array_flags)(
            xdg_surf,
            4,
            ptr::null(),
            st.xdg_wm_base_ver.max(1),
            0,
            args.as_mut_ptr(),
        );
        st.configured = true;
    }

    unsafe extern "C" fn xdg_toplevel_on_configure(
        data: *mut c_void,
        _: *mut c_void,
        width: i32,
        height: i32,
        _: *mut c_void,
    ) {
        if data.is_null() {
            return;
        }
        let st = &mut *(data.cast::<WaylandState>());
        if width > 0 && height > 0 {
            let nw = width as u32;
            let nh = height as u32;
            if nw != st.width || nh != st.height {
                st.width = nw;
                st.height = nh;
                st.resized = true;
            }
        }
    }

    unsafe extern "C" fn xdg_toplevel_on_close(data: *mut c_void, _: *mut c_void) {
        if data.is_null() {
            return;
        }
        let st = &mut *(data.cast::<WaylandState>());
        st.cancel_lock();
        st.should_close = true;
    }

    unsafe extern "C" fn xdg_toplevel_on_configure_bounds(
        _: *mut c_void,
        _: *mut c_void,
        _: i32,
        _: i32,
    ) {
    }

    unsafe extern "C" fn xdg_toplevel_on_wm_caps(_: *mut c_void, _: *mut c_void, _: *mut c_void) {}

    pub(super) struct WaylandWindow {
        display: *mut c_void,
        surface: *mut c_void,
        xdg_surface: *mut c_void,
        xdg_toplevel: *mut c_void,
        state: Box<WaylandState>,
    }

    // Spec: https://wayland.freedesktop.org/docs/html/apb.html (wl_display_flush)
    // Only a lock release needs this bounded wait. The guest may stop polling
    // immediately. Never dispatch events or wait for compositor confirmation.
    fn flush_release(fd: i32, mut flush: impl FnMut() -> std::io::Result<()>) -> bool {
        use std::{io::ErrorKind, time::Duration};
        let deadline = Instant::now() + Duration::from_millis(50);
        let mut pfd = PollFd {
            fd,
            events: POLLOUT,
            revents: 0,
        };
        loop {
            match flush() {
                Ok(()) => return true,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {}
                Err(_) => return false,
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            // SAFETY: pfd is a writable single entry for this display's socket.
            let ready = unsafe { poll(&raw mut pfd, 1, remaining.as_millis().max(1) as i32) };
            if ready < 0 && std::io::Error::last_os_error().kind() == ErrorKind::Interrupted {
                continue;
            }
            if ready <= 0 || pfd.revents & POLLOUT == 0 {
                return false;
            }
        }
    }

    #[test]
    fn wayland_pointer_release_retries_writable_socket_and_bounds_stalls() {
        use std::os::{fd::AsRawFd, unix::net::UnixStream};
        let (client, _server) = UnixStream::pair().unwrap();
        let mut attempts = 0;
        assert!(flush_release(client.as_raw_fd(), || {
            attempts += 1;
            if attempts == 1 {
                return Err(std::io::ErrorKind::WouldBlock.into());
            }
            Ok(())
        }));
        assert_eq!(attempts, 2);
        // poll ignores negative descriptors. Force a timeout without depending
        // on a reader thread, scheduler, or the host's socket buffer size.
        assert!(!flush_release(-1, || Err(
            std::io::ErrorKind::WouldBlock.into()
        )));
    }

    impl WaylandWindow {
        pub(super) fn try_open(
            title: &str,
            width: u32,
            height: u32,
            close_on_escape: bool,
        ) -> Option<Self> {
            if crate::wsi::is_headless_env_forced() {
                return None;
            }
            let has_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
            if !has_wayland {
                return None;
            }
            let fns = WaylandFns::open()?;
            let display = unsafe { (fns.display_connect)(ptr::null()) };
            if display.is_null() {
                return None;
            }
            let ifaces = XdgIfaces::build(fns.wl_surface_interface);
            let state = Box::new(WaylandState {
                relative: PointerProtocol::relative(&fns),
                constraints: PointerProtocol::constraints(&fns),
                lock: PointerLock::Free,
                release_pending: false,
                fns,
                ifaces,
                registry: ptr::null_mut(),
                compositor: ptr::null_mut(),
                xdg_wm_base: ptr::null_mut(),
                xdg_wm_base_ver: 1,
                seat: ptr::null_mut(),
                seat_ver: 1,
                seat_name: 0,
                surface: ptr::null_mut(),
                focus: PointerFocus::default(),
                keyboard: ptr::null_mut(),
                pointer: ptr::null_mut(),
                input_order: InputOrder::default(),
                mouse: super::MouseState::default(),
                width: width.max(64),
                height: height.max(64),
                resized: false,
                should_close: false,
                configured: false,
                keys: WaylandKeyboard {
                    close_on_escape,
                    ..Default::default()
                },
            });
            // Install the owner before creating any proxies. Every partial
            // setup follows the same dependency order through Drop.
            let mut win = Self {
                display,
                surface: ptr::null_mut(),
                xdg_surface: ptr::null_mut(),
                xdg_toplevel: ptr::null_mut(),
                state,
            };
            let state = &mut win.state;
            let state_ptr = (&raw mut **state).cast::<c_void>();
            let registry = unsafe {
                let mut args = [WlArgument { n: 0 }];
                (state.fns.proxy_marshal_array_flags)(
                    display,
                    1,
                    state.fns.wl_registry_interface,
                    1,
                    0,
                    args.as_mut_ptr(),
                )
            };
            if registry.is_null() {
                return None;
            }
            state.registry = registry;
            // SAFETY: the listener and boxed state live through disconnect.
            if unsafe {
                (state.fns.proxy_add_listener)(
                    registry,
                    (&raw const WL_REGISTRY_LISTENER).cast(),
                    state_ptr,
                ) != 0
                    || (state.fns.display_roundtrip)(display) < 0
            } || state.compositor.is_null()
                || state.xdg_wm_base.is_null()
            {
                return None;
            }
            let surface = unsafe {
                let mut args = [WlArgument { n: 0 }];
                (state.fns.proxy_marshal_array_flags)(
                    state.compositor,
                    0,
                    state.fns.wl_surface_interface,
                    4,
                    0,
                    args.as_mut_ptr(),
                )
            };
            if surface.is_null() {
                return None;
            }
            win.surface = surface;
            state.surface = surface;
            let xdg_surface = unsafe {
                let mut args = [WlArgument { n: 0 }, WlArgument { o: surface }];
                (state.fns.proxy_marshal_array_flags)(
                    state.xdg_wm_base,
                    2,
                    &raw const state.ifaces.xdg_surface,
                    state.xdg_wm_base_ver,
                    0,
                    args.as_mut_ptr(),
                )
            };
            win.xdg_surface = xdg_surface;
            // SAFETY: the static listener uses the original boxed state.
            if xdg_surface.is_null()
                || unsafe {
                    (state.fns.proxy_add_listener)(
                        xdg_surface,
                        (&raw const XDG_SURFACE_LISTENER).cast(),
                        state_ptr,
                    ) != 0
                }
            {
                return None;
            }
            let xdg_toplevel = unsafe {
                let mut args = [WlArgument { n: 0 }];
                (state.fns.proxy_marshal_array_flags)(
                    xdg_surface,
                    1,
                    &raw const state.ifaces.xdg_toplevel,
                    state.xdg_wm_base_ver,
                    0,
                    args.as_mut_ptr(),
                )
            };
            win.xdg_toplevel = xdg_toplevel;
            // SAFETY: this live toplevel shares the xdg_surface listener lifetime.
            if xdg_toplevel.is_null()
                || unsafe {
                    (state.fns.proxy_add_listener)(
                        xdg_toplevel,
                        (&raw const XDG_TOPLEVEL_LISTENER).cast(),
                        state_ptr,
                    ) != 0
                }
            {
                return None;
            }
            unsafe {
                if let Ok(title_cs) = CString::new(title) {
                    let mut t_args = [WlArgument {
                        s: title_cs.as_ptr().cast(),
                    }];
                    let _ = (state.fns.proxy_marshal_array_flags)(
                        xdg_toplevel,
                        2,
                        ptr::null(),
                        state.xdg_wm_base_ver,
                        0,
                        t_args.as_mut_ptr(),
                    );
                }
                // Initial commit triggers the compositor's first xdg_surface.configure event.
                let _ = (state.fns.proxy_marshal_array_flags)(
                    surface,
                    6,
                    ptr::null(),
                    4,
                    0,
                    ptr::null_mut(),
                );
                if (state.fns.display_roundtrip)(display) < 0 {
                    return None;
                }
                let _ = (state.fns.display_flush)(display);
            }
            Some(win)
        }

        fn flush_output(&mut self) {
            // SAFETY: this window owns the live display. Flush and poll never
            // dispatch, and all prepared reads have already finished.
            let flush = || {
                if unsafe { (self.state.fns.display_flush)(self.display) } >= 0 {
                    Ok(())
                } else {
                    Err(std::io::Error::last_os_error())
                }
            };
            if !self.state.release_pending {
                // Ordinary buffered requests get another attempt next poll.
                let _ = flush();
                return;
            }
            // SAFETY: libwayland retains ownership until display_disconnect.
            let fd = unsafe { (self.state.fns.display_get_fd)(self.display) };
            if !flush_release(fd, flush) {
                // SAFETY: shut down only this window's socket. The compositor
                // drops its lock on disconnect. Keep the display allocation
                // alive for the Vulkan surface until normal teardown.
                unsafe {
                    shutdown(fd, SHUT_RDWR);
                }
                self.state.drop_seat();
                self.state.should_close = true;
            }
            self.state.release_pending = false;
        }

        fn cleanup_proxies(&mut self) {
            let st = &mut self.state;
            st.drop_seat();
            st.fns.release(&mut st.constraints.global, 0, 1, 1);
            st.fns.release(&mut st.relative.global, 0, 1, 1);
            st.fns
                .release(&mut self.xdg_toplevel, 0, st.xdg_wm_base_ver, 1);
            st.fns
                .release(&mut self.xdg_surface, 0, st.xdg_wm_base_ver, 1);
            st.fns.release(&mut self.surface, 0, 4, 1);
            st.fns
                .release(&mut st.xdg_wm_base, 0, st.xdg_wm_base_ver, 1);
            // wl_compositor and wl_registry have no destructor request.
            st.fns.release(&mut st.compositor, 0, 0, 1);
            st.fns.release(&mut st.registry, 0, 0, 1);
            // SAFETY: disconnect once after destroying dependent objects.
            unsafe {
                if !self.display.is_null() {
                    let _ = (self.state.fns.display_flush)(self.display);
                    (self.state.fns.display_disconnect)(self.display);
                    self.display = ptr::null_mut();
                }
            }
        }
    }

    impl NativeOsWindow for WaylandWindow {
        fn platform(&self) -> WsiPlatform {
            WsiPlatform::LinuxWayland
        }

        fn client_extent(&self) -> (u32, u32) {
            (self.state.width, self.state.height)
        }

        fn pointer_lock_inhibited(&self) -> bool {
            self.state.lock == PointerLock::Inhibited
        }

        fn set_pointer_lock(&mut self, _hwnd: u64, enabled: bool) {
            let previous = self.state.constraints.object;
            self.state.update_lock(enabled);
            if self.state.release_pending || self.state.constraints.object != previous {
                self.flush_output();
            }
        }

        fn poll_events(&mut self) -> WindowEventSnapshot {
            // SAFETY: callbacks use this live display on the owning event
            // loop. Each successful prepare is paired with read or cancel.
            unsafe {
                let mut failed = (self.state.fns.display_dispatch_pending)(self.display) < 0;
                if !failed && (self.state.fns.display_prepare_read)(self.display) == 0 {
                    let fd = (self.state.fns.display_get_fd)(self.display);
                    let mut pfd = PollFd {
                        fd,
                        events: POLLIN,
                        revents: 0,
                    };
                    if poll(&raw mut pfd, 1, 0) > 0 && (pfd.revents & POLLIN) != 0 {
                        failed = (self.state.fns.display_read_events)(self.display) < 0;
                    } else {
                        (self.state.fns.display_cancel_read)(self.display);
                    }
                    failed |= (self.state.fns.display_dispatch_pending)(self.display) < 0;
                }
                if failed {
                    self.state.disconnect_input();
                }
            }
            self.state.keys.tick(Instant::now());
            self.flush_output();
            let resized_to = if self.state.resized {
                self.state.resized = false;
                Some((self.state.width, self.state.height))
            } else {
                None
            };
            WindowEventSnapshot {
                should_close: self.state.should_close || self.state.keys.should_close,
                resized_to,
                minimized: self.state.width == 0 || self.state.height == 0,
            }
        }

        fn set_title(&mut self, title: &str) {
            if !self.xdg_toplevel.is_null() && !self.display.is_null() {
                if let Ok(title_cs) = CString::new(title) {
                    unsafe {
                        let mut t_args = [WlArgument {
                            s: title_cs.as_ptr().cast(),
                        }];
                        let _ = (self.state.fns.proxy_marshal_array_flags)(
                            self.xdg_toplevel,
                            2,
                            ptr::null(),
                            self.state.xdg_wm_base_ver,
                            0,
                            t_args.as_mut_ptr(),
                        );
                        let _ = (self.state.fns.display_flush)(self.display);
                    }
                }
            }
        }

        fn discard_keyboard(&mut self) {
            self.state.keys.discard();
        }
        fn keyboard_snapshot(&self) -> Option<InputUpdate> {
            (self.state.focus.keyboard == KeyboardFocus::Inside)
                .then(|| InputUpdate::signal(self.state.keys.map.as_ref(), KeyAction::Layout))
        }
        fn take_input_updates(&mut self) -> Vec<InputUpdate> {
            std::mem::take(&mut self.state.keys.pending)
        }

        fn take_mouse_events(&mut self) -> Vec<(u32, u32, i32, i32)> {
            std::mem::take(&mut self.state.mouse.pending)
        }

        fn take_input_order(&mut self) -> InputOrder {
            std::mem::take(&mut self.state.input_order)
        }

        fn request_resize(&mut self, width: u32, height: u32) {
            let w = width.max(64);
            let h = height.max(64);
            let changed = self.state.width != w || self.state.height != h;
            self.state.width = w;
            self.state.height = h;
            self.state.resized |= changed;
            if !self.xdg_surface.is_null() && !self.display.is_null() {
                unsafe {
                    let mut args = [
                        WlArgument { i: 0 },
                        WlArgument { i: 0 },
                        WlArgument { i: w as i32 },
                        WlArgument { i: h as i32 },
                    ];
                    let _ = (self.state.fns.proxy_marshal_array_flags)(
                        self.xdg_surface,
                        3,
                        ptr::null(),
                        self.state.xdg_wm_base_ver.max(1),
                        0,
                        args.as_mut_ptr(),
                    );
                    let _ = (self.state.fns.display_flush)(self.display);
                }
            }
        }

        fn create_vk_surface(&self, vk_dev: &VulkanDevice) -> Result<VkSurfaceKHR, AlError> {
            let create_surface: FnCreateWaylandSurfaceKHR = unsafe {
                vk_dev
                    .vk_loader()
                    .instance_proc(vk_dev.vk_instance(), b"vkCreateWaylandSurfaceKHR\0")?
            };
            let info = VkWaylandSurfaceCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
                p_next: ptr::null(),
                flags: 0,
                display: self.display,
                surface: self.surface,
            };
            let mut surface: VkSurfaceKHR = VK_NULL_HANDLE;
            let res =
                unsafe { create_surface(vk_dev.vk_instance(), &info, ptr::null(), &mut surface) };
            if res != VK_SUCCESS || surface == VK_NULL_HANDLE {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    format!("vkCreateWaylandSurfaceKHR failed: {res}"),
                ));
            }
            Ok(surface)
        }
    }

    impl Drop for WaylandWindow {
        fn drop(&mut self) {
            self.cleanup_proxies();
        }
    }

    struct VirtualHwndBridgeWindow {
        bridge: Arc<()>,
        hwnd: u64,
        inner: Box<dyn NativeOsWindow>,
        close_forwarded: bool,
        epoch: u64,
    }

    impl NativeOsWindow for VirtualHwndBridgeWindow {
        fn platform(&self) -> WsiPlatform {
            self.inner.platform()
        }

        fn client_extent(&self) -> (u32, u32) {
            if let Some(ext) = query_bridge_client_extent(self.hwnd, &self.bridge) {
                return ext;
            }
            self.inner.client_extent()
        }

        fn set_pointer_lock(&mut self, hwnd: u64, enabled: bool) {
            if hwnd != self.hwnd {
                return;
            }
            let current = virtual_hwnds()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_mut(&hwnd)
                .is_some_and(|e| e.allow_pointer_lock(&self.bridge, enabled));
            self.inner.set_pointer_lock(hwnd, current);
        }

        fn poll_events(&mut self) -> WindowEventSnapshot {
            self.sync_pending_resize();
            if let Some(new_title) = take_virtual_hwnd_title_if_dirty(self.hwnd, Some(&self.bridge))
            {
                self.inner.set_title(&new_title);
            }
            let (epoch, active) = virtual_hwnds()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&self.hwnd)
                .filter(|e| Arc::ptr_eq(&e.bridge, &self.bridge))
                .map_or((0, false), |e| {
                    (e.epoch, e.visible && e.width != 0 && e.height != 0)
                });
            // Consume a visibility change only on reactivation. Restoring a
            // zero extent does not itself advance the epoch. Sample before
            // dispatch so the first new key sees the correct group and LEDs.
            let resume = if active && self.epoch != epoch {
                self.inner.discard_keyboard();
                self.epoch = epoch;
                self.inner.keyboard_snapshot()
            } else {
                None
            };
            let ev = self.inner.poll_events();
            if !active {
                // Capture presses first observed while hidden, even if a
                // nonzero extent restores the window without a new epoch.
                self.inner.discard_keyboard();
            }
            let keys = self.inner.take_input_updates();
            let mouse = self.inner.take_mouse_events();
            let order = self.inner.take_input_order();
            let inhibited = self.inner.pointer_lock_inhibited();
            // The Wayland callbacks ran without the registry lock. Publish
            // this dispatch atomically only to the original HWND attachment.
            let mut map = virtual_hwnds()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = map
                .get_mut(&self.hwnd)
                .filter(|e| Arc::ptr_eq(&e.bridge, &self.bridge))
            {
                entry.lock_inhibited |= inhibited;
                let accept_keys = active && epoch == entry.epoch;
                if let Some(snapshot) = resume.filter(|_| accept_keys) {
                    // A native leave or replacement map before any make
                    // supersedes the pre-dispatch snapshot.
                    let first = keys.iter().find_map(|update| match update {
                        InputUpdate::Keyboard(k, _) if k.action != KeyAction::Locks => {
                            Some(k.action)
                        }
                        _ => None,
                    });
                    if !matches!(first, Some(KeyAction::Reset | KeyAction::Layout)) {
                        push_events(entry, &[snapshot], None, false);
                    }
                }
                order.dispatch(&keys, &mouse, |mouse, keys| {
                    push_mouse(entry, mouse);
                    if accept_keys {
                        push_events(entry, keys, None, false);
                    } else {
                        for item in keys {
                            if !matches!(item, InputUpdate::Keyboard(..)) {
                                push_events(entry, std::slice::from_ref(item), None, false);
                            }
                        }
                    }
                });
                let new_close = ev.should_close && !self.close_forwarded;
                self.close_forwarded |= ev.should_close;
                push_events(entry, &[], ev.resized_to, new_close);
            }
            ev
        }

        fn sync_pending_resize(&mut self) {
            if let Some((w, h)) = take_virtual_hwnd_extent_if_dirty(self.hwnd, Some(&self.bridge)) {
                self.inner.request_resize(w, h);
            }
        }

        fn request_resize(&mut self, width: u32, height: u32) {
            self.inner.request_resize(width, height);
        }

        fn create_vk_surface(&self, vk_dev: &VulkanDevice) -> Result<VkSurfaceKHR, AlError> {
            self.inner.create_vk_surface(vk_dev)
        }
    }

    #[test]
    fn wayland_replaced_bridge_cannot_take_title_or_forward_close() {
        use std::{cell::RefCell, rc::Rc};

        #[derive(Default)]
        struct TestWindow(Rc<RefCell<Vec<String>>>);

        impl NativeOsWindow for TestWindow {
            fn platform(&self) -> WsiPlatform {
                WsiPlatform::LinuxWayland
            }
            fn client_extent(&self) -> (u32, u32) {
                (640, 360)
            }
            fn set_title(&mut self, title: &str) {
                self.0.borrow_mut().push(title.to_owned());
            }
            fn poll_events(&mut self) -> WindowEventSnapshot {
                WindowEventSnapshot {
                    should_close: true,
                    ..Default::default()
                }
            }
            fn request_resize(&mut self, _: u32, _: u32) {}
            fn create_vk_surface(&self, _: &VulkanDevice) -> Result<VkSurfaceKHR, AlError> {
                unreachable!()
            }
        }

        let hwnd = 0xff00_574c_0704;
        register_virtual_hwnd(hwnd, "Initial", 640, 360, true);
        let attach = |inner| {
            let bridge = Arc::new(());
            virtual_hwnds()
                .lock()
                .unwrap()
                .get_mut(&hwnd)
                .unwrap()
                .replace_bridge(bridge.clone());
            VirtualHwndBridgeWindow {
                bridge,
                hwnd,
                inner: Box::new(inner),
                close_forwarded: false,
                epoch: 0,
            }
        };
        let mut old = attach(TestWindow::default());
        let next = TestWindow::default();
        let titles = next.0.clone();
        let mut current = attach(next);
        drain_virtual_hwnd_events(hwnd);
        update_virtual_hwnd_title(hwnd, "Current");
        old.poll_events();
        drop(old);
        assert!(drain_virtual_hwnd_events(hwnd).is_empty());
        current.poll_events();
        current.poll_events();
        let events = drain_virtual_hwnd_events(hwnd);
        unregister_virtual_hwnd(hwnd);
        assert_eq!(events, vec![VirtualWindowEvent::CloseRequested]);
        assert_eq!(&*titles.borrow(), &["Current"]);
    }

    #[test]
    fn wayland_replaced_bridge_cannot_consume_extent_resize() {
        use std::{cell::RefCell, rc::Rc};

        struct ResizeTestWindow {
            extent: (u32, u32),
            resized: bool,
            requests: Rc<RefCell<Vec<(u32, u32)>>>,
        }

        impl ResizeTestWindow {
            fn new() -> Self {
                Self {
                    extent: (640, 360),
                    resized: false,
                    requests: Rc::new(RefCell::new(Vec::new())),
                }
            }
        }

        impl NativeOsWindow for ResizeTestWindow {
            fn platform(&self) -> WsiPlatform {
                WsiPlatform::LinuxWayland
            }
            fn client_extent(&self) -> (u32, u32) {
                self.extent
            }
            fn poll_events(&mut self) -> WindowEventSnapshot {
                let resized_to = self.resized.then_some(self.extent);
                self.resized = false;
                WindowEventSnapshot {
                    resized_to,
                    ..Default::default()
                }
            }
            fn request_resize(&mut self, width: u32, height: u32) {
                let next = (width.max(64), height.max(64));
                self.requests.borrow_mut().push(next);
                self.resized |= self.extent != next;
                self.extent = next;
            }
            fn create_vk_surface(&self, _: &VulkanDevice) -> Result<VkSurfaceKHR, AlError> {
                unreachable!()
            }
        }

        let hwnd = 0xff00_574c_0705;
        register_virtual_hwnd(hwnd, "Initial", 640, 360, true);
        let attach = |inner| {
            let bridge = Arc::new(());
            virtual_hwnds()
                .lock()
                .unwrap()
                .get_mut(&hwnd)
                .unwrap()
                .replace_bridge(bridge.clone());
            VirtualHwndBridgeWindow {
                bridge,
                hwnd,
                inner: Box::new(inner),
                close_forwarded: false,
                epoch: 0,
            }
        };
        let old_inner = ResizeTestWindow::new();
        let old_reqs = old_inner.requests.clone();
        let mut old = attach(old_inner);
        let cur_inner = ResizeTestWindow::new();
        let cur_reqs = cur_inner.requests.clone();
        let mut current = attach(cur_inner);
        drain_virtual_hwnd_events(hwnd);

        // Guest SetWindowPos without SWP_NOSIZE marks the extent dirty for the current bridge only.
        update_virtual_hwnd_extent(hwnd, 800, 450);
        assert_eq!(old.client_extent(), (640, 360));
        assert_eq!(current.client_extent(), (800, 450));
        old.sync_pending_resize();
        let _ = old.poll_events();
        drop(old);
        assert!(old_reqs.borrow().is_empty());

        // Current bridge consumes the guest resize once and does not echo WM_SIZE back to the guest.
        current.sync_pending_resize();
        assert_eq!(&*cur_reqs.borrow(), &[(800, 450)]);
        assert_eq!(current.client_extent(), (800, 450));
        let _ = current.poll_events();
        assert!(drain_virtual_hwnd_events(hwnd).is_empty());

        // Minimized 0x0 survival must remain intact without sending 0x0 to request_resize.
        update_virtual_hwnd_extent(hwnd, 0, 0);
        assert_eq!(current.client_extent(), (0, 0));
        current.sync_pending_resize();
        assert_eq!(&*cur_reqs.borrow(), &[(800, 450)]);

        unregister_virtual_hwnd(hwnd);
    }

    impl Drop for VirtualHwndBridgeWindow {
        fn drop(&mut self) {
            {
                let mut map = virtual_hwnds()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(entry) = map
                    .get_mut(&self.hwnd)
                    .filter(|e| Arc::ptr_eq(&e.bridge, &self.bridge))
                {
                    entry.reset_keyboard();
                    if self.inner.platform() != WsiPlatform::LinuxWayland {
                        return;
                    }
                    entry.queue(VirtualWindowEvent::PointerFocus {
                        focused: false,
                        relative: false,
                    });
                }
            }
        }
    }

    fn try_open_with_escape_policy(
        vk_dev: &VulkanDevice,
        title: &str,
        width: u32,
        height: u32,
        close_on_escape: bool,
    ) -> Option<Box<dyn NativeOsWindow>> {
        if crate::wsi::is_headless_env_forced() || !vk_dev.swapchain_extension_enabled() {
            return None;
        }
        let exts = vk_dev.enabled_instance_extensions();
        let has_wayland = exts.iter().any(|e| e == "VK_KHR_wayland_surface");
        let has_xcb = exts.iter().any(|e| e == "VK_KHR_xcb_surface");
        let hint = crate::wsi::detect_host_session_hint();
        if hint == crate::wsi::WsiSessionHint::LinuxWaylandPreferred {
            if has_wayland {
                if let Some(w) = WaylandWindow::try_open(title, width, height, close_on_escape) {
                    return Some(Box::new(w));
                }
            }
            if has_xcb {
                if let Some(w) = XcbWindow::try_open(title, width, height, close_on_escape) {
                    return Some(Box::new(w));
                }
            }
        } else {
            if has_xcb {
                if let Some(w) = XcbWindow::try_open(title, width, height, close_on_escape) {
                    return Some(Box::new(w));
                }
            }
            if has_wayland {
                if let Some(w) = WaylandWindow::try_open(title, width, height, close_on_escape) {
                    return Some(Box::new(w));
                }
            }
        }
        None
    }

    fn try_open_secondary_backend(
        vk_dev: &VulkanDevice,
        title: &str,
        width: u32,
        height: u32,
        close_on_escape: bool,
        failed_platform: WsiPlatform,
    ) -> Option<Box<dyn NativeOsWindow>> {
        if crate::wsi::is_headless_env_forced() || !vk_dev.swapchain_extension_enabled() {
            return None;
        }
        let exts = vk_dev.enabled_instance_extensions();
        match failed_platform {
            WsiPlatform::LinuxWayland if exts.iter().any(|e| e == "VK_KHR_xcb_surface") => {
                XcbWindow::try_open(title, width, height, close_on_escape)
                    .map(|w| Box::new(w) as Box<dyn NativeOsWindow>)
            }
            WsiPlatform::LinuxXcb if exts.iter().any(|e| e == "VK_KHR_wayland_surface") => {
                WaylandWindow::try_open(title, width, height, close_on_escape)
                    .map(|w| Box::new(w) as Box<dyn NativeOsWindow>)
            }
            _ => None,
        }
    }

    pub(super) fn attach_external_hwnd(
        vk_dev: &VulkanDevice,
        hwnd_u64: u64,
    ) -> Option<Box<dyn NativeOsWindow>> {
        open_hwnd_bridge(vk_dev, hwnd_u64, None)
    }

    fn open_hwnd_bridge(
        vk_dev: &VulkanDevice,
        hwnd_u64: u64,
        failed: Option<WsiPlatform>,
    ) -> Option<Box<dyn NativeOsWindow>> {
        let (title, width, height, allow_live_window, previous) = {
            let map = virtual_hwnds()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = map.get(&hwnd_u64)?;
            (
                entry.title.clone(),
                entry.width,
                entry.height,
                entry.allow_live_window,
                entry.bridge.clone(),
            )
        };
        if !allow_live_window {
            return None;
        }
        let inner = match failed {
            None => try_open_with_escape_policy(vk_dev, &title, width, height, false),
            Some(platform) => {
                try_open_secondary_backend(vk_dev, &title, width, height, false, platform)
            }
        }?;
        let bridge = Arc::new(());
        {
            let mut map = virtual_hwnds()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = map
                .get_mut(&hwnd_u64)
                .filter(|e| Arc::ptr_eq(&e.bridge, &previous))?;
            if entry.width == width && entry.height == height {
                entry.extent_dirty = false;
            }
            entry.replace_bridge(bridge.clone());
        }
        Some(Box::new(VirtualHwndBridgeWindow {
            bridge,
            hwnd: hwnd_u64,
            inner,
            close_forwarded: false,
            epoch: 0,
        }))
    }

    pub(super) fn try_open_fallback_window(
        vk_dev: &VulkanDevice,
        target: &SwapchainSurfaceTarget,
        width: u32,
        height: u32,
        failed_platform: WsiPlatform,
    ) -> Option<Box<dyn NativeOsWindow>> {
        match target {
            SwapchainSurfaceTarget::ExternalWin32Hwnd(hwnd_u64) => {
                open_hwnd_bridge(vk_dev, *hwnd_u64, Some(failed_platform))
            }
            SwapchainSurfaceTarget::ManagedOsOrHeadless {
                title,
                force_headless,
            } => {
                if *force_headless {
                    return None;
                }
                try_open_secondary_backend(vk_dev, title, width, height, true, failed_platform)
            }
        }
    }

    pub(super) fn query_win32_client_extent(hwnd_u64: u64) -> Option<(u32, u32)> {
        let map = virtual_hwnds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.get(&hwnd_u64).map(|e| (e.width, e.height))
    }

    pub(super) fn try_open_native_window(
        vk_dev: &VulkanDevice,
        title: &str,
        width: u32,
        height: u32,
    ) -> Result<Option<Box<dyn NativeOsWindow>>, AlError> {
        Ok(try_open_with_escape_policy(
            vk_dev, title, width, height, true,
        ))
    }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
mod os_window {
    use super::*;

    pub(super) fn attach_external_hwnd(
        _vk_dev: &VulkanDevice,
        _hwnd_u64: u64,
    ) -> Option<Box<dyn NativeOsWindow>> {
        None
    }

    pub(super) fn query_win32_client_extent(_hwnd_u64: u64) -> Option<(u32, u32)> {
        None
    }

    pub(super) fn try_open_fallback_window(
        _vk_dev: &VulkanDevice,
        _target: &SwapchainSurfaceTarget,
        _width: u32,
        _height: u32,
        _failed_platform: WsiPlatform,
    ) -> Option<Box<dyn NativeOsWindow>> {
        None
    }

    pub(super) fn try_open_native_window(
        _vk_dev: &VulkanDevice,
        _title: &str,
        _width: u32,
        _height: u32,
    ) -> Result<Option<Box<dyn NativeOsWindow>>, AlError> {
        Ok(None)
    }
}

/// Builds a fullscreen-triangle SPIR-V 1.5 vertex shader (`gl_VertexIndex` -> `gl_Position`, `location 0: vec2 uv`).
#[must_use]
pub fn build_swapchain_demo_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let gl_pv_var = s.id();
    let gl_vid_var = s.id();
    let out_uv_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v2 = s.id();
    let t_v4 = s.id();
    let t_pv_struct = s.id();
    let t_ptr_out_pv = s.id();
    let t_ptr_out_v4 = s.id();
    let t_ptr_in_i32 = s.id();
    let t_ptr_out_v2 = s.id();

    let c_i32_0 = s.id();
    let c_i32_1 = s.id();
    let c_i32_2 = s.id();
    let c_f32_0 = s.id();
    let c_f32_1 = s.id();
    let c_f32_2 = s.id();

    let lbl = s.id();
    let vid = s.id();
    let vid_shl = s.id();
    let u_int = s.id();
    let v_int = s.id();
    let u_f = s.id();
    let v_f = s.id();
    let ndc_x0 = s.id();
    let ndc_x = s.id();
    let ndc_y0 = s.id();
    let ndc_y = s.id();
    let pos4 = s.id();
    let pv_ptr = s.id();
    let uv2 = s.id();

    s.emit(17, &[1]); // OpCapability Shader
    s.emit(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    s.entry_point(0, main_id, "main", &[gl_pv_var, gl_vid_var, out_uv_var]);

    // Decorations
    s.emit(71, &[t_pv_struct, 2]); // Block
    s.emit(72, &[t_pv_struct, 0, 11, 0]); // Member 0 BuiltIn Position
    s.emit(71, &[gl_vid_var, 11, 42]); // BuiltIn VertexIndex (42)
    s.emit(71, &[out_uv_var, 30, 0]); // Location 0

    // Types
    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2, t_f32, 2]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(30, &[t_pv_struct, t_v4]);
    s.emit(32, &[t_ptr_out_pv, 3, t_pv_struct]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);
    s.emit(32, &[t_ptr_in_i32, 1, t_i32]);
    s.emit(32, &[t_ptr_out_v2, 3, t_v2]);

    // Constants
    s.emit(43, &[t_i32, c_i32_0, 0]);
    s.emit(43, &[t_i32, c_i32_1, 1]);
    s.emit(43, &[t_i32, c_i32_2, 2]);
    s.emit(43, &[t_f32, c_f32_0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, c_f32_1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, c_f32_2, 2.0f32.to_bits()]);

    // Interface variables
    s.emit(59, &[t_ptr_out_pv, gl_pv_var, 3]);
    s.emit(59, &[t_ptr_in_i32, gl_vid_var, 1]);
    s.emit(59, &[t_ptr_out_v2, out_uv_var, 3]);

    // Function
    s.emit(54, &[t_void, main_id, 0, t_fn]);
    s.emit(248, &[lbl]);
    s.emit(61, &[t_i32, vid, gl_vid_var]);
    s.emit(196, &[t_i32, vid_shl, vid, c_i32_1]); // OpShiftLeftLogical
    s.emit(199, &[t_i32, u_int, vid_shl, c_i32_2]); // OpBitwiseAnd
    s.emit(199, &[t_i32, v_int, vid, c_i32_2]); // OpBitwiseAnd
    s.emit(111, &[t_f32, u_f, u_int]); // OpConvertSToF
    s.emit(111, &[t_f32, v_f, v_int]); // OpConvertSToF
    s.emit(133, &[t_f32, ndc_x0, u_f, c_f32_2]); // u * 2
    s.emit(131, &[t_f32, ndc_x, ndc_x0, c_f32_1]); // u * 2 - 1
    s.emit(133, &[t_f32, ndc_y0, v_f, c_f32_2]); // v * 2
    s.emit(131, &[t_f32, ndc_y, ndc_y0, c_f32_1]); // v * 2 - 1
    s.emit(80, &[t_v4, pos4, ndc_x, ndc_y, c_f32_0, c_f32_1]);
    s.emit(65, &[t_ptr_out_v4, pv_ptr, gl_pv_var, c_i32_0]);
    s.emit(62, &[pv_ptr, pos4]);
    s.emit(80, &[t_v2, uv2, u_f, v_f]);
    s.emit(62, &[out_uv_var, uv2]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds a branchless procedural 3D horizon-grid + hovering iridescent sphere SPIR-V 1.5 fragment shader.
#[must_use]
pub fn build_swapchain_demo_frag_spv() -> Vec<u32> {
    build_swapchain_demo_frag_spv_clean()
}

fn build_swapchain_demo_frag_spv_clean() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let in_uv_var = s.id();
    let out_col_var = s.id();
    let pc_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v2 = s.id();
    let t_v3 = s.id();
    let t_v4 = s.id();
    let t_v3bool = s.id();
    let t_pc_struct = s.id();
    let t_ptr_in_v2 = s.id();
    let t_ptr_out_v4 = s.id();
    let t_ptr_pc_struct = s.id();
    let t_ptr_pc_v4 = s.id();

    s.emit(17, &[1]); // OpCapability Shader
    s.emit(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    s.entry_point(4, main_id, "main", &[in_uv_var, out_col_var, pc_var]);
    s.emit(16, &[main_id, 7]); // OriginUpperLeft

    s.emit(71, &[in_uv_var, 30, 0]);
    s.emit(71, &[out_col_var, 30, 0]);
    s.emit(71, &[t_pc_struct, 2]);
    s.emit(72, &[t_pc_struct, 0, 35, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2, t_f32, 2]);
    s.emit(23, &[t_v3, t_f32, 3]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(23, &[t_v3bool, t_bool, 3]);
    s.emit(30, &[t_pc_struct, t_v4]);
    s.emit(32, &[t_ptr_in_v2, 1, t_v2]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);
    s.emit(32, &[t_ptr_pc_struct, 9, t_pc_struct]);
    s.emit(32, &[t_ptr_pc_v4, 9, t_v4]);

    let c_i32_0 = s.id();
    s.emit(43, &[t_i32, c_i32_0, 0]);

    let mut fc = |val: f32| -> u32 {
        let id = s.id();
        s.emit(43, &[t_f32, id, val.to_bits()]);
        id
    };
    let c_0 = fc(0.0);
    let c_1 = fc(1.0);
    let c_2 = fc(2.0);
    let c_half = fc(0.5);
    let c_eps = fc(1e-5);
    let c_006 = fc(0.06);
    let c_neg006 = fc(-0.06);
    let c_005 = fc(0.05);
    let c_0015 = fc(0.015);
    let c_094 = fc(0.94);
    let c_pi = fc(std::f32::consts::PI);
    let c_135 = fc(1.35);
    let c_160 = fc(1.6);
    let c_260 = fc(2.6);
    let c_10 = fc(10.0);
    let c_004 = fc(0.04);
    let c_neg9 = fc(-9.0);
    let c_016 = fc(0.16);
    let c_0045 = fc(0.045);
    let c_22 = fc(2.2);
    let c_rad = fc(0.42);
    let c_rad2 = fc(0.42 * 0.42);
    let c_09 = fc(0.9);
    let c_055 = fc(0.55);
    let c_072 = fc(0.72);
    let c_065 = fc(0.65);
    let c_48 = fc(48.0);
    let c_3 = fc(3.0);
    let c_5 = fc(5.0);
    let c_4 = fc(4.0);
    let c_25 = fc(2.5);
    let c_018 = fc(0.18);
    let c_092 = fc(0.92);
    let c_neg65 = fc(-6.5);
    let c_inv22 = fc(1.0 / 2.2);
    let c_003 = fc(0.03);
    let c_008 = fc(0.08);
    let c_019 = fc(0.19);
    let c_009 = fc(0.09);
    let c_036 = fc(0.36);
    let c_054 = fc(0.54);
    let c_045 = fc(0.45);
    let c_022 = fc(0.22);
    let c_011 = fc(0.11);
    let c_010 = fc(0.10);
    let c_078 = fc(0.78);
    let c_088 = fc(0.88);
    let c_096 = fc(0.96);
    let c_062 = fc(0.62);
    let c_014 = fc(0.14);
    let c_035 = fc(0.35);
    let c_085 = fc(0.85);

    let mut vc = |a: u32, b: u32, c: u32| -> u32 {
        let id = s.id();
        s.emit(44, &[t_v3, id, a, b, c]);
        id
    };
    let c_zenith = vc(c_003, c_008, c_019);
    let c_horizon = vc(c_009, c_036, c_054);
    let c_sunset = vc(c_045, c_022, c_006);
    let c_floor_base = vc(c_003, c_006, c_011);
    let c_grid_glow = vc(c_010, c_072, c_092);
    let c_teal = vc(c_008, c_078, c_088);
    let c_gold = vc(c_096, c_062, c_014);
    let c_spec_col = vc(c_1, c_096, c_09);
    let c_rim_col = vc(c_035, c_085, c_1);
    let c_halo_col = vc(c_008, c_045, c_062);
    let c_v3_zero = vc(c_0, c_0, c_0);
    let c_v3_one = vc(c_1, c_1, c_1);
    let c_v3_eps = vc(c_eps, c_eps, c_eps);
    let c_v3_inv22 = vc(c_inv22, c_inv22, c_inv22);
    let c_view_z = vc(c_0, c_0, c_1);

    s.emit(59, &[t_ptr_in_v2, in_uv_var, 1]);
    s.emit(59, &[t_ptr_out_v4, out_col_var, 3]);
    s.emit(59, &[t_ptr_pc_struct, pc_var, 9]);

    let lbl = s.id();
    s.emit(54, &[t_void, main_id, 0, t_fn]);
    s.emit(248, &[lbl]);

    fn glsl_op(s: &mut SpirvBuilder, glsl: u32, ty: u32, inst: u32, args: &[u32]) -> u32 {
        let id = s.id();
        let mut ops = vec![ty, id, glsl, inst];
        ops.extend_from_slice(args);
        s.emit(12, &ops);
        id
    }
    fn op2(s: &mut SpirvBuilder, opcode: u16, ty: u32, a: u32, b: u32) -> u32 {
        let id = s.id();
        s.emit(opcode, &[ty, id, a, b]);
        id
    }

    let uv = s.id();
    let uvx = s.id();
    let uvy = s.id();
    let pc_ptr = s.id();
    let pc = s.id();
    let time_sec = s.id();
    let aspect = s.id();
    let is_srgb = s.id();
    s.emit(61, &[t_v2, uv, in_uv_var]);
    s.emit(81, &[t_f32, uvx, uv, 0]);
    s.emit(81, &[t_f32, uvy, uv, 1]);
    s.emit(65, &[t_ptr_pc_v4, pc_ptr, pc_var, c_i32_0]);
    s.emit(61, &[t_v4, pc, pc_ptr]);
    s.emit(81, &[t_f32, time_sec, pc, 0]);
    s.emit(81, &[t_f32, aspect, pc, 1]);
    s.emit(81, &[t_f32, is_srgb, pc, 2]);

    // nx = (uvx * 2 - 1) * aspect; ny = 1 - uvy * 2
    let nx0 = op2(&mut s, 133, t_f32, uvx, c_2);
    let nx1 = op2(&mut s, 131, t_f32, nx0, c_1);
    let nx = op2(&mut s, 133, t_f32, nx1, aspect);
    let ny0 = op2(&mut s, 133, t_f32, uvy, c_2);
    let ny = op2(&mut s, 131, t_f32, c_1, ny0);

    // Sky gradient + sunset glow
    let sky_t0 = op2(&mut s, 129, t_f32, ny, c_006);
    let sky_t1 = op2(&mut s, 133, t_f32, sky_t0, c_094);
    let sky_t = glsl_op(&mut s, glsl, t_f32, GLSL_FCLAMP, &[sky_t1, c_0, c_1]);
    let sky_t3 = s.id();
    s.emit(80, &[t_v3, sky_t3, sky_t, sky_t, sky_t]);
    let sky_base = glsl_op(
        &mut s,
        glsl,
        t_v3,
        GLSL_FMIX,
        &[c_horizon, c_zenith, sky_t3],
    );
    let sun_dy = op2(&mut s, 129, t_f32, ny, c_004);
    let sun_abs = glsl_op(&mut s, glsl, t_f32, GLSL_FABS, &[sun_dy]);
    let sun_k = op2(&mut s, 133, t_f32, sun_abs, c_neg9);
    let sun_exp = glsl_op(&mut s, glsl, t_f32, GLSL_EXP, &[sun_k]);
    let sun_add = op2(&mut s, 142, t_v3, c_sunset, sun_exp);
    let sky_col = op2(&mut s, 129, t_v3, sky_base, sun_add);

    // Perspective grid floor (ny < -0.06)
    let neg_ny = op2(&mut s, 131, t_f32, c_0, ny);
    let depth_raw = op2(&mut s, 131, t_f32, neg_ny, c_005);
    let depth_den = glsl_op(&mut s, glsl, t_f32, GLSL_FMAX, &[depth_raw, c_0015]);
    let fx = op2(&mut s, 136, t_f32, nx, depth_den);
    let fz0 = op2(&mut s, 136, t_f32, c_135, depth_den);
    let fz_spd = op2(&mut s, 133, t_f32, time_sec, c_160);
    let fz = op2(&mut s, 129, t_f32, fz0, fz_spd);
    let gx_ang = op2(&mut s, 133, t_f32, fx, c_pi);
    let gz_ang = op2(&mut s, 133, t_f32, fz, c_pi);
    let gx_sin = glsl_op(&mut s, glsl, t_f32, GLSL_SIN, &[gx_ang]);
    let gz_sin = glsl_op(&mut s, glsl, t_f32, GLSL_SIN, &[gz_ang]);
    let gx = glsl_op(&mut s, glsl, t_f32, GLSL_FABS, &[gx_sin]);
    let gz = glsl_op(&mut s, glsl, t_f32, GLSL_FABS, &[gz_sin]);
    let lx_sub = op2(&mut s, 131, t_f32, c_1, gx);
    let lz_sub = op2(&mut s, 131, t_f32, c_1, gz);
    let lx0 = glsl_op(&mut s, glsl, t_f32, GLSL_FMAX, &[lx_sub, c_eps]);
    let lz0 = glsl_op(&mut s, glsl, t_f32, GLSL_FMAX, &[lz_sub, c_eps]);
    let lx = glsl_op(&mut s, glsl, t_f32, GLSL_POW, &[lx0, c_10]);
    let lz = glsl_op(&mut s, glsl, t_f32, GLSL_POW, &[lz0, c_10]);
    let lxz = op2(&mut s, 129, t_f32, lx, lz);
    let grid_sum = glsl_op(&mut s, glsl, t_f32, GLSL_FMIN, &[lxz, c_1]);
    let fog_sub = op2(&mut s, 131, t_f32, neg_ny, c_006);
    let fog_mul = op2(&mut s, 133, t_f32, fog_sub, c_260);
    let fog_f = glsl_op(&mut s, glsl, t_f32, GLSL_FCLAMP, &[fog_mul, c_0, c_1]);
    let grid = op2(&mut s, 133, t_f32, grid_sum, fog_f);
    let grid_col_scaled = op2(&mut s, 142, t_v3, c_grid_glow, grid);
    let floor_col = op2(&mut s, 129, t_v3, c_floor_base, grid_col_scaled);

    let is_floor_b = op2(&mut s, 184, t_bool, ny, c_neg006);
    let is_floor_b3 = s.id();
    s.emit(
        80,
        &[t_v3bool, is_floor_b3, is_floor_b, is_floor_b, is_floor_b],
    );
    let bg_col = s.id();
    s.emit(169, &[t_v3, bg_col, is_floor_b3, floor_col, sky_col]);

    // Hovering 3D iridescent sphere centered at (0.0, 0.16 + 0.045 * sin(t*2.2)), R = 0.42
    let t_bob = op2(&mut s, 133, t_f32, time_sec, c_22);
    let sin_bob = glsl_op(&mut s, glsl, t_f32, GLSL_SIN, &[t_bob]);
    let bob_off = op2(&mut s, 133, t_f32, sin_bob, c_0045);
    let cy = op2(&mut s, 129, t_f32, c_016, bob_off);
    let dx = nx;
    let dy = op2(&mut s, 131, t_f32, ny, cy);
    let dx2 = op2(&mut s, 133, t_f32, dx, dx);
    let dy2 = op2(&mut s, 133, t_f32, dy, dy);
    let r2 = op2(&mut s, 129, t_f32, dx2, dy2);
    let nz2_sub = op2(&mut s, 131, t_f32, c_rad2, r2);
    let nz2 = glsl_op(&mut s, glsl, t_f32, GLSL_FMAX, &[nz2_sub, c_eps]);
    let nz = glsl_op(&mut s, glsl, t_f32, GLSL_SQRT, &[nz2]);
    let nx_n = op2(&mut s, 136, t_f32, dx, c_rad);
    let ny_n = op2(&mut s, 136, t_f32, dy, c_rad);
    let nz_n = op2(&mut s, 136, t_f32, nz, c_rad);
    let n_vec = s.id();
    s.emit(80, &[t_v3, n_vec, nx_n, ny_n, nz_n]);

    // Light dir L = normalize(vec3(0.55 * cos(time * 0.9), 0.72, 0.65))
    let l_ang = op2(&mut s, 133, t_f32, time_sec, c_09);
    let l_cos = glsl_op(&mut s, glsl, t_f32, GLSL_COS, &[l_ang]);
    let lx_l = op2(&mut s, 133, t_f32, c_055, l_cos);
    let l_raw = s.id();
    s.emit(80, &[t_v3, l_raw, lx_l, c_072, c_065]);
    let l_dir = glsl_op(&mut s, glsl, t_v3, GLSL_NORMALIZE, &[l_raw]);
    let ndotl_raw = op2(&mut s, 148, t_f32, n_vec, l_dir);
    let ndotl = glsl_op(&mut s, glsl, t_f32, GLSL_FMAX, &[ndotl_raw, c_0]);
    let lv_sum = op2(&mut s, 129, t_v3, l_dir, c_view_z);
    let h_dir = glsl_op(&mut s, glsl, t_v3, GLSL_NORMALIZE, &[lv_sum]);
    let ndoth_raw = op2(&mut s, 148, t_f32, n_vec, h_dir);
    let ndoth = glsl_op(&mut s, glsl, t_f32, GLSL_FMAX, &[ndoth_raw, c_eps]);
    let spec = glsl_op(&mut s, glsl, t_f32, GLSL_POW, &[ndoth, c_48]);
    let n_z = s.id();
    s.emit(81, &[t_f32, n_z, n_vec, 2]);
    let fres_sub = op2(&mut s, 131, t_f32, c_1, n_z);
    let fres_base = glsl_op(&mut s, glsl, t_f32, GLSL_FMAX, &[fres_sub, c_eps]);
    let rim = glsl_op(&mut s, glsl, t_f32, GLSL_POW, &[fres_base, c_3]);

    // Iridescent band
    let n_x = s.id();
    let n_y = s.id();
    s.emit(81, &[t_f32, n_x, n_vec, 0]);
    s.emit(81, &[t_f32, n_y, n_vec, 1]);
    let ph_x = op2(&mut s, 133, t_f32, n_x, c_5);
    let ph_y = op2(&mut s, 133, t_f32, n_y, c_4);
    let ph_xy = op2(&mut s, 129, t_f32, ph_x, ph_y);
    let ph_t = op2(&mut s, 133, t_f32, time_sec, c_25);
    let phase = op2(&mut s, 129, t_f32, ph_xy, ph_t);
    let sin_ph = glsl_op(&mut s, glsl, t_f32, GLSL_SIN, &[phase]);
    let sin_half = op2(&mut s, 133, t_f32, sin_ph, c_half);
    let irid = op2(&mut s, 129, t_f32, c_half, sin_half);
    let irid3 = s.id();
    s.emit(80, &[t_v3, irid3, irid, irid, irid]);
    let base_col = glsl_op(&mut s, glsl, t_v3, GLSL_FMIX, &[c_teal, c_gold, irid3]);
    let shade_lit = op2(&mut s, 133, t_f32, c_092, ndotl);
    let shade_k = op2(&mut s, 129, t_f32, c_018, shade_lit);
    let sph0 = op2(&mut s, 142, t_v3, base_col, shade_k);
    let spec_scaled = op2(&mut s, 142, t_v3, c_spec_col, spec);
    let sph1 = op2(&mut s, 129, t_v3, sph0, spec_scaled);
    let rim_scaled = op2(&mut s, 142, t_v3, c_rim_col, rim);
    let sph_col = op2(&mut s, 129, t_v3, sph1, rim_scaled);

    // Outer halo when outside sphere
    let d_xy = s.id();
    s.emit(80, &[t_v2, d_xy, dx, dy]);
    let dist = glsl_op(&mut s, glsl, t_f32, GLSL_LENGTH, &[d_xy]);
    let halo_sub = op2(&mut s, 131, t_f32, dist, c_rad);
    let halo_d = glsl_op(&mut s, glsl, t_f32, GLSL_FMAX, &[halo_sub, c_0]);
    let halo_neg = op2(&mut s, 133, t_f32, halo_d, c_neg65);
    let halo_k = glsl_op(&mut s, glsl, t_f32, GLSL_EXP, &[halo_neg]);
    let halo_scaled = op2(&mut s, 142, t_v3, c_halo_col, halo_k);
    let bg_plus_halo = op2(&mut s, 129, t_v3, bg_col, halo_scaled);

    let in_sph = op2(&mut s, 184, t_bool, r2, c_rad2);
    let in_sph3 = s.id();
    s.emit(80, &[t_v3bool, in_sph3, in_sph, in_sph, in_sph]);
    let linear_raw = s.id();
    s.emit(169, &[t_v3, linear_raw, in_sph3, sph_col, bg_plus_halo]);

    let linear_clamped = glsl_op(
        &mut s,
        glsl,
        t_v3,
        GLSL_FCLAMP,
        &[linear_raw, c_v3_zero, c_v3_one],
    );
    let safe_lin = glsl_op(&mut s, glsl, t_v3, GLSL_FMAX, &[linear_clamped, c_v3_eps]);
    let gamma_col = glsl_op(&mut s, glsl, t_v3, GLSL_POW, &[safe_lin, c_v3_inv22]);

    let is_srgb_b = op2(&mut s, 182, t_bool, is_srgb, c_half);
    let is_srgb_b3 = s.id();
    s.emit(80, &[t_v3bool, is_srgb_b3, is_srgb_b, is_srgb_b, is_srgb_b]);
    let final_rgb = s.id();
    s.emit(
        169,
        &[t_v3, final_rgb, is_srgb_b3, linear_clamped, gamma_col],
    );

    let rx = s.id();
    let ry = s.id();
    let rz = s.id();
    let out4 = s.id();
    s.emit(81, &[t_f32, rx, final_rgb, 0]);
    s.emit(81, &[t_f32, ry, final_rgb, 1]);
    s.emit(81, &[t_f32, rz, final_rgb, 2]);
    s.emit(80, &[t_v4, out4, rx, ry, rz, c_1]);
    s.emit(62, &[out_col_var, out4]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

struct DemoPipeline {
    layout: VkPipelineLayout,
    pipeline: VkPipeline,
    format: u32,
}

impl DemoPipeline {
    fn create(vk_dev: &VulkanDevice, format: u32) -> Result<Self, AlError> {
        let dfns = vk_dev.device_fns();
        let dev = vk_dev.vk_device();
        let vs_mod: VkShaderModule =
            unsafe { create_shader_mod(vk_dev, &build_swapchain_demo_vert_spv()) }?;
        let fs_mod: VkShaderModule =
            unsafe { create_shader_mod(vk_dev, &build_swapchain_demo_frag_spv()) }?;

        let pc_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
            offset: 0,
            size: size_of::<SwapchainPushConstants>() as u32,
        };
        let layout_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 0,
            p_set_layouts: ptr::null(),
            push_constant_range_count: 1,
            p_push_constant_ranges: (&raw const pc_range).cast(),
        };
        let mut layout: VkPipelineLayout = VK_NULL_HANDLE;
        let res =
            unsafe { (dfns.create_pipeline_layout)(dev, &layout_info, ptr::null(), &mut layout) };
        if res != VK_SUCCESS {
            unsafe {
                (dfns.destroy_shader_module)(dev, vs_mod, ptr::null());
                (dfns.destroy_shader_module)(dev, fs_mod, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::wsi_presenter",
                format!("vkCreatePipelineLayout failed: {res}"),
            ));
        }

        let stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: vs_mod,
                p_name: c"main".as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: fs_mod,
                p_name: c"main".as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
        ];
        let vert_in = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 0,
            p_vertex_binding_descriptions: ptr::null(),
            vertex_attribute_description_count: 0,
            p_vertex_attribute_descriptions: ptr::null(),
        };
        let ia = VkPipelineInputAssemblyStateCreateInfo {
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
        let rast = VkPipelineRasterizationStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_clamp_enable: VK_FALSE,
            rasterizer_discard_enable: VK_FALSE,
            polygon_mode: VK_POLYGON_MODE_FILL,
            cull_mode: VK_CULL_MODE_NONE,
            front_face: VK_FRONT_FACE_COUNTER_CLOCKWISE,
            depth_bias_enable: VK_FALSE,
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
            sample_shading_enable: VK_FALSE,
            min_sample_shading: 1.0,
            p_sample_mask: ptr::null(),
            alpha_to_coverage_enable: VK_FALSE,
            alpha_to_one_enable: VK_FALSE,
        };
        let ds = VkPipelineDepthStencilStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_test_enable: VK_FALSE,
            depth_write_enable: VK_FALSE,
            depth_compare_op: VK_COMPARE_OP_LESS,
            depth_bounds_test_enable: VK_FALSE,
            stencil_test_enable: VK_FALSE,
            front: VkStencilOpState::default(),
            back: VkStencilOpState::default(),
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
        };
        let blend_att = VkPipelineColorBlendAttachmentState {
            blend_enable: VK_FALSE,
            src_color_blend_factor: 1,
            dst_color_blend_factor: 0,
            color_blend_op: 0,
            src_alpha_blend_factor: 1,
            dst_alpha_blend_factor: 0,
            alpha_blend_op: 0,
            color_write_mask: VK_COLOR_COMPONENT_ALL,
        };
        let blend = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: VK_FALSE,
            logic_op: 0,
            attachment_count: 1,
            p_attachments: &blend_att,
            blend_constants: [0.0; 4],
        };
        let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let dyn_info = VkPipelineDynamicStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            dynamic_state_count: dyn_states.len() as u32,
            p_dynamic_states: dyn_states.as_ptr(),
        };
        let ren_info = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachment_formats: &format,
            depth_attachment_format: 0,
            stencil_attachment_format: 0,
        };
        let gp_info = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const ren_info).cast(),
            flags: 0,
            stage_count: stages.len() as u32,
            p_stages: stages.as_ptr(),
            p_vertex_input_state: &vert_in,
            p_input_assembly_state: &ia,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&raw const ds).cast(),
            p_color_blend_state: &blend,
            p_dynamic_state: &dyn_info,
            layout,
            render_pass: 0,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };

        let mut pipeline: VkPipeline = VK_NULL_HANDLE;
        let res = unsafe {
            (dfns.create_graphics_pipelines)(dev, 0, 1, &gp_info, ptr::null(), &mut pipeline)
        };
        unsafe {
            (dfns.destroy_shader_module)(dev, vs_mod, ptr::null());
            (dfns.destroy_shader_module)(dev, fs_mod, ptr::null());
        }
        if res != VK_SUCCESS {
            unsafe { (dfns.destroy_pipeline_layout)(dev, layout, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::wsi_presenter",
                format!("vkCreateGraphicsPipelines failed: {res}"),
            ));
        }

        Ok(Self {
            layout,
            pipeline,
            format,
        })
    }

    fn destroy(self, vk_dev: &VulkanDevice) {
        let dfns = vk_dev.device_fns();
        let dev = vk_dev.vk_device();
        unsafe {
            if self.pipeline != VK_NULL_HANDLE {
                (dfns.destroy_pipeline)(dev, self.pipeline, ptr::null());
            }
            if self.layout != VK_NULL_HANDLE {
                (dfns.destroy_pipeline_layout)(dev, self.layout, ptr::null());
            }
        }
    }
}

struct FrameSyncSlot {
    cmd: VkCommandBuffer,
    image_available: VkSemaphore,
    in_flight: VkFence,
}

struct ActiveSwapchain {
    handle: VkSwapchainKHR,
    format: u32,
    color_space: u32,
    present_mode: PresentMode,
    extent: (u32, u32),
    supports_transfer_src: bool,
    supports_transfer_dst: bool,
    supports_blit_dst: bool,
    images: Vec<VkImage>,
    views: Vec<VkImageView>,
    render_finished: Vec<VkSemaphore>,
}

fn format_is_srgb(format: u32) -> bool {
    matches!(format, VK_FORMAT_B8G8R8A8_SRGB | VK_FORMAT_R8G8B8A8_SRGB)
}

fn format_is_bgra(format: u32) -> bool {
    matches!(format, VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB)
}

fn choose_surface_format_with_srgb(
    formats: &[VkSurfaceFormatKHR],
    prefer_srgb: bool,
) -> VkSurfaceFormatKHR {
    let prefs = if prefer_srgb {
        [
            VK_FORMAT_B8G8R8A8_SRGB,
            VK_FORMAT_R8G8B8A8_SRGB,
            VK_FORMAT_B8G8R8A8_UNORM,
            VK_FORMAT_R8G8B8A8_UNORM,
        ]
    } else {
        [
            VK_FORMAT_B8G8R8A8_UNORM,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_FORMAT_B8G8R8A8_SRGB,
            VK_FORMAT_R8G8B8A8_SRGB,
        ]
    };
    for &pref in &prefs {
        if let Some(found) = formats
            .iter()
            .copied()
            .find(|f| f.format == pref && f.color_space == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
        {
            return found;
        }
    }
    formats.first().copied().unwrap_or(VkSurfaceFormatKHR {
        format: if prefer_srgb {
            VK_FORMAT_B8G8R8A8_SRGB
        } else {
            VK_FORMAT_B8G8R8A8_UNORM
        },
        color_space: VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
    })
}

#[cfg(test)]
fn choose_surface_format(formats: &[VkSurfaceFormatKHR]) -> VkSurfaceFormatKHR {
    choose_surface_format_with_srgb(formats, false)
}

fn choose_present_mode(available: &[u32], preferred: PresentMode) -> PresentMode {
    let has = |pm: PresentMode| available.contains(&pm.vk_present_mode());
    if has(preferred) {
        return preferred;
    }
    if preferred == PresentMode::ImmediateAllowTearing && has(PresentMode::Mailbox) {
        return PresentMode::Mailbox;
    }
    if preferred != PresentMode::Fifo && has(PresentMode::Mailbox) {
        return PresentMode::Mailbox;
    }
    PresentMode::Fifo
}

fn create_swapchain_image_view(
    vk_dev: &VulkanDevice,
    image: VkImage,
    format: u32,
) -> Result<VkImageView, AlError> {
    let info = VkImageViewCreateInfo {
        s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        image,
        view_type: VK_IMAGE_VIEW_TYPE_2D,
        format,
        components: [0, 0, 0, 0],
        subresource_range: VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        },
    };
    let mut view: VkImageView = VK_NULL_HANDLE;
    let res = unsafe {
        (vk_dev.device_fns().create_image_view)(vk_dev.vk_device(), &info, ptr::null(), &mut view)
    };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::wsi_presenter",
            format!("vkCreateImageView failed: {res}"),
        ));
    }
    Ok(view)
}

fn create_semaphore(vk_dev: &VulkanDevice) -> Result<VkSemaphore, AlError> {
    let info = VkSemaphoreCreateInfo {
        s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
    };
    let mut sem: VkSemaphore = VK_NULL_HANDLE;
    let res = unsafe {
        (vk_dev.device_fns().create_semaphore)(vk_dev.vk_device(), &info, ptr::null(), &mut sem)
    };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::wsi_presenter",
            format!("vkCreateSemaphore failed: {res}"),
        ));
    }
    Ok(sem)
}

fn create_fence(vk_dev: &VulkanDevice, signaled: bool) -> Result<VkFence, AlError> {
    let info = VkFenceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        p_next: ptr::null(),
        flags: if signaled {
            VK_FENCE_CREATE_SIGNALED_BIT
        } else {
            0
        },
    };
    let mut fence: VkFence = VK_NULL_HANDLE;
    let res = unsafe {
        (vk_dev.device_fns().create_fence)(vk_dev.vk_device(), &info, ptr::null(), &mut fence)
    };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::wsi_presenter",
            format!("vkCreateFence failed: {res}"),
        ));
    }
    Ok(fence)
}

fn destroy_active_swapchain_views_and_sems(vk_dev: &VulkanDevice, sc: &mut ActiveSwapchain) {
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();
    for view in sc.views.drain(..) {
        if view != VK_NULL_HANDLE {
            unsafe { (dfns.destroy_image_view)(dev, view, ptr::null()) };
        }
    }
    for sem in sc.render_finished.drain(..) {
        if sem != VK_NULL_HANDLE {
            unsafe { (dfns.destroy_semaphore)(dev, sem, ptr::null()) };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn create_or_recreate_swapchain(
    vk_dev: &VulkanDevice,
    surface_fns: &WsiSurfaceFns,
    sc_fns: &SwapchainFns,
    surface: VkSurfaceKHR,
    desired_w: u32,
    desired_h: u32,
    preferred_mode: PresentMode,
    prefer_srgb: bool,
    mut old: Option<ActiveSwapchain>,
) -> Result<ActiveSwapchain, AlError> {
    unsafe {
        let _ = (vk_dev.device_fns().device_wait_idle)(vk_dev.vk_device());
    }
    if let Some(ref mut prev) = old {
        destroy_active_swapchain_views_and_sems(vk_dev, prev);
    }

    let mut caps = VkSurfaceCapabilitiesKHR::default();
    let res =
        unsafe { (surface_fns.get_surface_caps)(vk_dev.vk_physical_device(), surface, &mut caps) };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::wsi_presenter",
            format!("vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed: {res}"),
        ));
    }

    let extent_w = if caps.current_extent.width != u32::MAX {
        caps.current_extent.width.max(1)
    } else {
        desired_w.clamp(
            caps.min_image_extent.width.max(1),
            caps.max_image_extent.width.max(1),
        )
    };
    let extent_h = if caps.current_extent.height != u32::MAX {
        caps.current_extent.height.max(1)
    } else {
        desired_h.clamp(
            caps.min_image_extent.height.max(1),
            caps.max_image_extent.height.max(1),
        )
    };

    let mut fmt_count = 0u32;
    let _ = unsafe {
        (surface_fns.get_surface_formats)(
            vk_dev.vk_physical_device(),
            surface,
            &mut fmt_count,
            ptr::null_mut(),
        )
    };
    let mut formats = vec![VkSurfaceFormatKHR::default(); fmt_count as usize];
    if fmt_count > 0 {
        let _ = unsafe {
            (surface_fns.get_surface_formats)(
                vk_dev.vk_physical_device(),
                surface,
                &mut fmt_count,
                formats.as_mut_ptr(),
            )
        };
    }
    let chosen_fmt = choose_surface_format_with_srgb(&formats, prefer_srgb);

    let mut pm_count = 0u32;
    let _ = unsafe {
        (surface_fns.get_surface_present_modes)(
            vk_dev.vk_physical_device(),
            surface,
            &mut pm_count,
            ptr::null_mut(),
        )
    };
    let mut pms = vec![0u32; pm_count as usize];
    if pm_count > 0 {
        let _ = unsafe {
            (surface_fns.get_surface_present_modes)(
                vk_dev.vk_physical_device(),
                surface,
                &mut pm_count,
                pms.as_mut_ptr(),
            )
        };
    }
    let present_mode = choose_present_mode(&pms, preferred_mode);

    let mut min_images = caps.min_image_count.max(SWAPCHAIN_FRAMES_IN_FLIGHT as u32);
    if caps.max_image_count > 0 {
        min_images = min_images.min(caps.max_image_count);
    }

    let supports_transfer_src = (caps.supported_usage_flags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
    let supports_transfer_dst = (caps.supported_usage_flags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0;
    let image_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
        | if supports_transfer_src {
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        } else {
            0
        }
        | if supports_transfer_dst {
            VK_IMAGE_USAGE_TRANSFER_DST_BIT
        } else {
            0
        };
    let supports_blit_dst = unsafe {
        let get_fmt_props: FnGetPhysicalDeviceFormatProperties = vk_dev.vk_loader().instance_proc(
            vk_dev.vk_instance(),
            b"vkGetPhysicalDeviceFormatProperties\0",
        )?;
        let mut props = VkFormatProperties::default();
        get_fmt_props(vk_dev.vk_physical_device(), chosen_fmt.format, &mut props);
        (props.optimal_tiling_features & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0
    };
    let composite_alpha =
        if (caps.supported_composite_alpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) != 0 {
            VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
        } else {
            1u32 << caps.supported_composite_alpha.trailing_zeros().min(3)
        };

    let old_handle = old.as_ref().map_or(VK_NULL_HANDLE, |o| o.handle);
    let create_info = VkSwapchainCreateInfoKHR {
        s_type: VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        p_next: ptr::null(),
        flags: 0,
        surface,
        min_image_count: min_images,
        image_format: chosen_fmt.format,
        image_color_space: chosen_fmt.color_space,
        image_extent: VkExtent2D {
            width: extent_w,
            height: extent_h,
        },
        image_array_layers: 1,
        image_usage,
        image_sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
        queue_family_index_count: 0,
        p_queue_family_indices: ptr::null(),
        pre_transform: caps.current_transform,
        composite_alpha,
        present_mode: present_mode.vk_present_mode(),
        clipped: VK_TRUE,
        old_swapchain: old_handle,
    };

    let mut new_handle: VkSwapchainKHR = VK_NULL_HANDLE;
    let res = unsafe {
        (sc_fns.create_swapchain)(
            vk_dev.vk_device(),
            &create_info,
            ptr::null(),
            &mut new_handle,
        )
    };
    if let Some(prev) = old {
        if prev.handle != VK_NULL_HANDLE {
            unsafe { (sc_fns.destroy_swapchain)(vk_dev.vk_device(), prev.handle, ptr::null()) };
        }
    }
    if res != VK_SUCCESS || new_handle == VK_NULL_HANDLE {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::wsi_presenter",
            format!("vkCreateSwapchainKHR failed: {res}"),
        ));
    }

    let mut img_count = 0u32;
    let res = unsafe {
        (sc_fns.get_swapchain_images)(
            vk_dev.vk_device(),
            new_handle,
            &mut img_count,
            ptr::null_mut(),
        )
    };
    if res != VK_SUCCESS || img_count == 0 {
        unsafe { (sc_fns.destroy_swapchain)(vk_dev.vk_device(), new_handle, ptr::null()) };
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::wsi_presenter",
            format!("vkGetSwapchainImagesKHR(count) failed: {res}"),
        ));
    }
    let mut images = vec![VK_NULL_HANDLE; img_count as usize];
    let res = unsafe {
        (sc_fns.get_swapchain_images)(
            vk_dev.vk_device(),
            new_handle,
            &mut img_count,
            images.as_mut_ptr(),
        )
    };
    if res != VK_SUCCESS {
        unsafe { (sc_fns.destroy_swapchain)(vk_dev.vk_device(), new_handle, ptr::null()) };
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::wsi_presenter",
            format!("vkGetSwapchainImagesKHR(list) failed: {res}"),
        ));
    }

    let mut views = Vec::with_capacity(images.len());
    let mut render_finished = Vec::with_capacity(images.len());
    for &img in &images {
        views.push(create_swapchain_image_view(vk_dev, img, chosen_fmt.format)?);
        render_finished.push(create_semaphore(vk_dev)?);
    }

    Ok(ActiveSwapchain {
        handle: new_handle,
        format: chosen_fmt.format,
        color_space: chosen_fmt.color_space,
        present_mode,
        extent: (extent_w, extent_h),
        supports_transfer_src,
        supports_transfer_dst,
        supports_blit_dst,
        images,
        views,
        render_finished,
    })
}

#[allow(clippy::too_many_arguments)]
fn record_swapchain_render_commands(
    vk_dev: &VulkanDevice,
    cmd: VkCommandBuffer,
    image: VkImage,
    view: VkImageView,
    extent: (u32, u32),
    pipeline: &DemoPipeline,
    push: SwapchainPushConstants,
    copy_dst_buffer: Option<VkBuffer>,
    final_layout: u32,
    ts_query: Option<(&DemoTimestampPool, usize)>,
) -> Result<(), AlError> {
    let dfns = vk_dev.device_fns();
    unsafe {
        let res = (dfns.reset_command_buffer)(cmd, 0);
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::wsi_presenter",
                format!("vkResetCommandBuffer failed: {res}"),
            ));
        }
    }
    let begin_info = VkCommandBufferBeginInfo {
        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        p_next: ptr::null(),
        flags: 0,
        p_inheritance_info: ptr::null(),
    };
    let res = unsafe { (dfns.begin_command_buffer)(cmd, &begin_info) };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::wsi_presenter",
            format!("vkBeginCommandBuffer failed: {res}"),
        ));
    }

    if let Some((tp, slot_idx)) = ts_query {
        tp.record_begin(cmd, slot_idx);
    }

    let range = VkImageSubresourceRange {
        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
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
        subresource_range: range,
    };
    unsafe {
        (dfns.cmd_pipeline_barrier)(
            cmd,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            0,
            0,
            ptr::null(),
            0,
            ptr::null(),
            1,
            &to_color,
        );
    }

    let color_att = VkRenderingAttachmentInfo {
        s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
        p_next: ptr::null(),
        image_view: view,
        image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        resolve_mode: 0,
        resolve_image_view: VK_NULL_HANDLE,
        resolve_image_layout: 0,
        load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
        store_op: VK_ATTACHMENT_STORE_OP_STORE,
        clear_value: VkClearValue {
            color: VkClearColorValue {
                float32: [0.02, 0.05, 0.12, 1.0],
            },
        },
    };
    let render_info = VkRenderingInfo {
        s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        render_area: VkRect2D {
            offset: [0, 0],
            extent: [extent.0, extent.1],
        },
        layer_count: 1,
        view_mask: 0,
        color_attachment_count: 1,
        p_color_attachments: &color_att,
        p_depth_attachment: ptr::null(),
        p_stencil_attachment: ptr::null(),
    };

    let viewport = VkViewport {
        x: 0.0,
        y: 0.0,
        width: extent.0 as f32,
        height: extent.1 as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = VkRect2D {
        offset: [0, 0],
        extent: [extent.0, extent.1],
    };

    unsafe {
        (dfns.cmd_begin_rendering)(cmd, &render_info);
        (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.pipeline);
        (dfns.cmd_set_viewport)(cmd, 0, 1, &viewport);
        (dfns.cmd_set_scissor)(cmd, 0, 1, &scissor);
        (dfns.cmd_push_constants)(
            cmd,
            pipeline.layout,
            VK_SHADER_STAGE_FRAGMENT_BIT,
            0,
            size_of::<SwapchainPushConstants>() as u32,
            (&raw const push).cast(),
        );
        (dfns.cmd_draw)(cmd, 3, 1, 0, 0);
        (dfns.cmd_end_rendering)(cmd);
    }

    if let Some((tp, slot_idx)) = ts_query {
        tp.record_end(cmd, slot_idx);
    }

    if let Some(dst_buf) = copy_dst_buffer {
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
            subresource_range: range,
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
        }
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
            image_offset: [0, 0, 0],
            image_extent: [extent.0, extent.1, 1],
        };
        unsafe {
            (dfns.cmd_copy_image_to_buffer)(
                cmd,
                image,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                dst_buf,
                1,
                &region,
            );
        }
        let to_final = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
            dst_access_mask: VK_ACCESS_HOST_READ_BIT,
            old_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            new_layout: final_layout,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image,
            subresource_range: range,
        };
        let dst_stage = if final_layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR {
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
        } else {
            VK_PIPELINE_STAGE_HOST_BIT
        };
        unsafe {
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                dst_stage,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &to_final,
            );
        }
    } else {
        let to_present = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            dst_access_mask: 0,
            old_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            new_layout: final_layout,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image,
            subresource_range: range,
        };
        unsafe {
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &to_present,
            );
        }
    }

    let res = unsafe { (dfns.end_command_buffer)(cmd) };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::wsi_presenter",
            format!("vkEndCommandBuffer failed: {res}"),
        ));
    }
    Ok(())
}

fn convert_captured_to_rgba8(raw: &mut [u8], format: u32) {
    if format_is_bgra(format) {
        for px in raw.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
    }
    // Vulkan sRGB swapchain images (`VK_FORMAT_*_SRGB`) already contain hardware-encoded
    // sRGB bytes; reading them via `vkCmdCopyImageToBuffer` returns those encoded bytes directly,
    // so applying `pow(1/2.2)` here would double-gamma-encode the capture.
}

fn render_offscreen_capture(
    vk_dev: &VulkanDevice,
    extent: (u32, u32),
    push: SwapchainPushConstants,
    pipeline: &DemoPipeline,
    ts_pool: Option<&DemoTimestampPool>,
) -> Result<(Vec<u8>, u32, f64), AlError> {
    let format = pipeline.format;
    let byte_len = u64::from(extent.0) * u64::from(extent.1) * 4;
    let (img, img_mem) = vk_dev.create_image_2d_with_format(
        extent.0,
        extent.1,
        format,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let view = create_swapchain_image_view(vk_dev, img, format)?;
    let (rb_buf, rb_mem) = vk_dev.create_buffer_with_memory(
        byte_len,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    let res = (|| -> Result<(Vec<u8>, f64), AlError> {
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        let _ = unsafe { (vk_dev.device_fns().end_command_buffer)(cmd) };
        record_swapchain_render_commands(
            vk_dev,
            cmd,
            img,
            view,
            extent,
            pipeline,
            push,
            Some(rb_buf),
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            ts_pool.map(|tp| (tp, 0)),
        )?;
        let fence = create_fence(vk_dev, false)?;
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
        let submit_t0 = Instant::now();
        let sub_res = unsafe {
            (vk_dev.device_fns().queue_submit)(vk_dev.graphics_queue(), 1, &submit, fence)
        };
        let submit_elapsed_us = submit_t0.elapsed().as_secs_f64() * 1_000_000.0;
        let wait_res = if sub_res == VK_SUCCESS {
            unsafe {
                (vk_dev.device_fns().wait_for_fences)(
                    vk_dev.vk_device(),
                    1,
                    &fence,
                    VK_TRUE,
                    u64::MAX,
                )
            }
        } else {
            sub_res
        };
        unsafe {
            (vk_dev.device_fns().destroy_fence)(vk_dev.vk_device(), fence, ptr::null());
            (vk_dev.device_fns().free_command_buffers)(
                vk_dev.vk_device(),
                vk_dev.command_pool(),
                1,
                &cmd,
            );
        }
        if wait_res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::wsi_presenter",
                format!("offscreen capture submit/wait failed: {wait_res}"),
            ));
        }
        let gpu_us = ts_pool
            .and_then(|tp| tp.read_slot_us(0))
            .unwrap_or(submit_elapsed_us);
        let mut raw = unsafe { readback_host_vec(vk_dev, rb_mem, byte_len as usize) }?;
        convert_captured_to_rgba8(&mut raw, format);
        Ok((raw, gpu_us))
    })();

    unsafe {
        (vk_dev.device_fns().destroy_image_view)(vk_dev.vk_device(), view, ptr::null());
        (vk_dev.device_fns().destroy_image)(vk_dev.vk_device(), img, ptr::null());
        (vk_dev.device_fns().free_memory)(vk_dev.vk_device(), img_mem, ptr::null());
        (vk_dev.device_fns().destroy_buffer)(vk_dev.vk_device(), rb_buf, ptr::null());
        (vk_dev.device_fns().free_memory)(vk_dev.vk_device(), rb_mem, ptr::null());
    }

    res.map(|(b, gpu_us)| (b, format, gpu_us))
}

fn summarize_gpu_us(samples_us: &[f64]) -> (f64, f64, f64) {
    if samples_us.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = samples_us.iter().sum::<f64>() / (samples_us.len() as f64);
    let mut sorted = samples_us.to_vec();
    sorted.sort_by(f64::total_cmp);
    let p50 = sorted[((sorted.len() - 1) as f64 * 0.50).round() as usize];
    let p99 = sorted[((sorted.len() - 1) as f64 * 0.99).round() as usize];
    (mean, p50, p99)
}

/// Runs the live native OS window & Vulkan `VK_KHR_swapchain` presenter loop (or clean
/// headless fallback when no display server / WSI surface is available).
pub fn run_swapchain_demo(
    vk_dev: &VulkanDevice,
    cfg: &SwapchainDemoConfig,
    recorder: Option<&FlightRecorder>,
) -> Result<SwapchainDemoReport, AlError> {
    let adapter = vk_dev.adapter_info();
    let profile = VendorDriverProfile::from_adapter(adapter.vendor_id, &adapter.device_name);
    let initial_w = cfg.width.max(64);
    let initial_h = cfg.height.max(64);

    let mut native_win = if cfg.force_headless {
        None
    } else {
        os_window::try_open_native_window(vk_dev, &cfg.title, initial_w, initial_h)?
    };

    let mut surface: VkSurfaceKHR = VK_NULL_HANDLE;
    let mut surface_fns: Option<WsiSurfaceFns> = None;
    let mut sc_fns: Option<SwapchainFns> = None;

    if let Some(ref win) = native_win {
        match win.create_vk_surface(vk_dev) {
            Ok(surf) => {
                let sfns = unsafe { WsiSurfaceFns::load(vk_dev) }?;
                let mut supported: u32 = VK_FALSE;
                let sup_res = unsafe {
                    (sfns.get_surface_support)(
                        vk_dev.vk_physical_device(),
                        vk_dev.graphics_queue_family(),
                        surf,
                        &mut supported,
                    )
                };
                if sup_res == VK_SUCCESS && supported == VK_TRUE {
                    surface = surf;
                    surface_fns = Some(sfns);
                    sc_fns = Some(unsafe { SwapchainFns::load(vk_dev) }?);
                } else {
                    unsafe { (sfns.destroy_surface)(vk_dev.vk_instance(), surf, ptr::null()) };
                    native_win = None;
                }
            }
            Err(_) => {
                native_win = None;
            }
        }
    }

    let wsi_platform = native_win
        .as_ref()
        .map_or(WsiPlatform::Headless, |w| w.platform());
    let is_headless_fallback = native_win.is_none();

    let mut pacer = cfg
        .target_fps
        .filter(|&fps| fps > 0)
        .map(|fps| FramePacer::new(FramePaceTarget::CustomFps(fps)));

    if is_headless_fallback {
        return run_headless_swapchain_fallback(vk_dev, cfg, profile, pacer.as_mut(), recorder);
    }

    let win = native_win.as_mut().expect("window present");
    let sfns = surface_fns.as_ref().expect("surface fns present");
    let sc_api = sc_fns.as_ref().expect("swapchain fns present");

    let (init_cw, init_ch) = win.client_extent();
    let mut wsi_ctrl =
        WsiSurfaceController::new(wsi_platform, profile, init_cw.max(1), init_ch.max(1), 1000)?;
    let mut bridge = SwapchainBridge::new(
        SwapchainConfig {
            width: init_cw.max(1),
            height: init_ch.max(1),
            image_count: SWAPCHAIN_FRAMES_IN_FLIGHT as u32,
            preferred_format: SwapchainColorFormat::SdrSrgb,
            preferred_present_mode: cfg.preferred_present_mode,
            hdr_max_luminance_nits: 1000.0,
        },
        SwapchainCapabilities {
            supported_formats: vec![SwapchainColorFormat::SdrSrgb],
            supported_present_modes: vec![
                PresentMode::Fifo,
                PresentMode::Mailbox,
                PresentMode::ImmediateAllowTearing,
            ],
            dxgi_allow_tearing: false,
            vk_khr_surface: true,
            vk_khr_swapchain: true,
            vk_ext_swapchain_colorspace: false,
            vk_ext_hdr_metadata: false,
        },
        recorder,
    )?;

    let mut active_sc_slot = Some(create_or_recreate_swapchain(
        vk_dev,
        sfns,
        sc_api,
        surface,
        init_cw.max(1),
        init_ch.max(1),
        cfg.preferred_present_mode,
        false,
        None,
    )?);
    let mut pipeline_slot = Some(DemoPipeline::create(
        vk_dev,
        active_sc_slot.as_ref().expect("active swapchain").format,
    )?);

    let mut cmd_bufs = [ptr::null_mut(); SWAPCHAIN_FRAMES_IN_FLIGHT];
    let alloc_info = VkCommandBufferAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        p_next: ptr::null(),
        command_pool: vk_dev.command_pool(),
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        command_buffer_count: SWAPCHAIN_FRAMES_IN_FLIGHT as u32,
    };
    let alloc_res = unsafe {
        (vk_dev.device_fns().allocate_command_buffers)(
            vk_dev.vk_device(),
            &alloc_info,
            cmd_bufs.as_mut_ptr(),
        )
    };
    if alloc_res != VK_SUCCESS {
        if let Some(p) = pipeline_slot.take() {
            p.destroy(vk_dev);
        }
        if let Some(mut sc) = active_sc_slot.take() {
            destroy_active_swapchain_views_and_sems(vk_dev, &mut sc);
            unsafe {
                (sc_api.destroy_swapchain)(vk_dev.vk_device(), sc.handle, ptr::null());
            }
        }
        unsafe {
            (sfns.destroy_surface)(vk_dev.vk_instance(), surface, ptr::null());
        }
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::wsi_presenter",
            format!("vkAllocateCommandBuffers failed: {alloc_res}"),
        ));
    }

    let mut slots: Vec<FrameSyncSlot> = Vec::with_capacity(SWAPCHAIN_FRAMES_IN_FLIGHT);
    for cmd in cmd_bufs {
        slots.push(FrameSyncSlot {
            cmd,
            image_available: create_semaphore(vk_dev)?,
            in_flight: create_fence(vk_dev, true)?,
        });
    }

    let ts_pool = DemoTimestampPool::create(vk_dev, SWAPCHAIN_FRAMES_IN_FLIGHT);
    let mut slot_pending_ts = [false; SWAPCHAIN_FRAMES_IN_FLIGHT];
    let mut frames_presented = 0u64;
    let mut resize_events_observed = 0u64;
    let mut swapchain_recreate_count = 0u64;
    let mut out_of_date_or_suboptimal_count = 0u64;
    let mut gpu_samples_us = Vec::new();
    let mut slot_idx = 0usize;
    let mut next_resize_idx = 0usize;
    let mut captured_rgba8: Option<(Vec<u8>, u32, u32, u32)> = None;
    let mut last_capture_state: Option<(SwapchainPushConstants, (u32, u32))> = None;
    let mut pending_recreate = false;
    let effective_warmup_frames = if cfg.pacer_warmup_frames > 0 {
        cfg.pacer_warmup_frames
    } else if cfg.demo_frames.map_or(true, |n| n >= 60) {
        25
    } else if cfg.demo_frames.is_some_and(|n| n >= 30) {
        let sc_imgs = active_sc_slot
            .as_ref()
            .map_or(SWAPCHAIN_FRAMES_IN_FLIGHT as u64, |sc| {
                sc.images.len() as u64
            });
        sc_imgs.max(SWAPCHAIN_FRAMES_IN_FLIGHT as u64) + 2
    } else {
        0
    };
    let start_time = Instant::now();
    if let Some(ref mut p) = pacer {
        p.reset();
    }

    let loop_res: Result<(), AlError> = (|| {
        loop {
            if let Some(limit) = cfg.demo_frames {
                if frames_presented >= limit {
                    break;
                }
            }

            if next_resize_idx < cfg.simulated_resize_sequence.len() {
                let (at_frame, rw, rh) = cfg.simulated_resize_sequence[next_resize_idx];
                if frames_presented == at_frame {
                    win.request_resize(rw, rh);
                    next_resize_idx += 1;
                }
            }

            let ev = win.poll_events();
            if ev.should_close {
                break;
            }
            if let Some((rw, rh)) = ev.resized_to {
                resize_events_observed += 1;
                let _ = wsi_ctrl.queue_resize(rw, rh, 1000);
                pending_recreate = true;
            }
            if ev.minimized {
                let _ = wsi_ctrl.flush_resize_and_present_status(
                    SurfacePresentStatus::Ok,
                    &mut bridge,
                    Ok,
                    recorder,
                )?;
                std::thread::sleep(std::time::Duration::from_millis(10));
                continue;
            }

            if pending_recreate {
                let (cw, ch) = win.client_extent();
                if cw > 0 && ch > 0 {
                    let act = wsi_ctrl.flush_resize_and_present_status(
                        SurfacePresentStatus::OutOfDate,
                        &mut bridge,
                        Ok,
                        recorder,
                    )?;
                    if act != WsiResizeAction::MinimizedZeroExtent {
                        let prev = active_sc_slot.take();
                        let next_sc = create_or_recreate_swapchain(
                            vk_dev,
                            sfns,
                            sc_api,
                            surface,
                            cw,
                            ch,
                            cfg.preferred_present_mode,
                            false,
                            prev,
                        )?;
                        let next_fmt = next_sc.format;
                        active_sc_slot = Some(next_sc);
                        let cur_fmt = pipeline_slot.as_ref().map(|p| p.format);
                        if cur_fmt != Some(next_fmt) {
                            if let Some(old_p) = pipeline_slot.take() {
                                old_p.destroy(vk_dev);
                            }
                            pipeline_slot = Some(DemoPipeline::create(vk_dev, next_fmt)?);
                        }
                        swapchain_recreate_count += 1;
                    }
                    pending_recreate = false;
                } else {
                    continue;
                }
            }

            let active_sc = active_sc_slot.as_ref().expect("active swapchain");
            let pipeline = pipeline_slot.as_ref().expect("active pipeline");
            let slot = &slots[slot_idx];
            let dfns = vk_dev.device_fns();
            let dev = vk_dev.vk_device();
            unsafe {
                let wres = (dfns.wait_for_fences)(dev, 1, &slot.in_flight, VK_TRUE, u64::MAX);
                if wres != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::wsi_presenter",
                        format!("vkWaitForFences failed: {wres}"),
                    ));
                }
            }
            if slot_pending_ts[slot_idx] {
                if let Some(ref tp) = ts_pool {
                    if let Some(gpu_us) = tp.read_slot_us(slot_idx) {
                        gpu_samples_us.push(gpu_us);
                    }
                }
                slot_pending_ts[slot_idx] = false;
            }

            let mut image_index = 0u32;
            let acq_res = unsafe {
                (sc_api.acquire_next_image)(
                    dev,
                    active_sc.handle,
                    u64::MAX,
                    slot.image_available,
                    VK_NULL_HANDLE,
                    &mut image_index,
                )
            };
            if acq_res == VK_ERROR_OUT_OF_DATE_KHR {
                out_of_date_or_suboptimal_count += 1;
                pending_recreate = true;
                continue;
            }
            if acq_res == VK_SUBOPTIMAL_KHR {
                out_of_date_or_suboptimal_count += 1;
                pending_recreate = true;
            } else if acq_res == VK_ERROR_SURFACE_LOST_KHR {
                let _ = wsi_ctrl.flush_resize_and_present_status(
                    SurfacePresentStatus::SurfaceLost,
                    &mut bridge,
                    Ok,
                    recorder,
                )?;
                break;
            } else if acq_res != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    format!("vkAcquireNextImageKHR failed: {acq_res}"),
                ));
            }

            unsafe {
                let rres = (dfns.reset_fences)(dev, 1, &slot.in_flight);
                if rres != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::wsi_presenter",
                        format!("vkResetFences failed: {rres}"),
                    ));
                }
            }

            let idx = image_index as usize;
            let is_last_demo_frame = cfg
                .demo_frames
                .is_some_and(|limit| frames_presented + 1 == limit)
                && cfg.capture_png_path.is_some();

            let (cap_buf, cap_mem, cap_bytes) =
                if is_last_demo_frame && active_sc.supports_transfer_src {
                    let bytes = u64::from(active_sc.extent.0) * u64::from(active_sc.extent.1) * 4;
                    let (b, m) = vk_dev.create_buffer_with_memory(
                        bytes,
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    )?;
                    (Some(b), Some(m), bytes as usize)
                } else {
                    (None, None, 0)
                };

            let push = SwapchainPushConstants {
                time_sec: start_time.elapsed().as_secs_f32(),
                aspect: (active_sc.extent.0 as f32) / (active_sc.extent.1.max(1) as f32),
                is_srgb_swapchain: if format_is_srgb(active_sc.format) {
                    1.0
                } else {
                    0.0
                },
                frame_norm: ((frames_presented % 60) as f32) / 60.0,
            };
            if cfg.capture_png_path.is_some() {
                last_capture_state = Some((push, active_sc.extent));
            }

            record_swapchain_render_commands(
                vk_dev,
                slot.cmd,
                active_sc.images[idx],
                active_sc.views[idx],
                active_sc.extent,
                pipeline,
                push,
                cap_buf,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                ts_pool.as_ref().map(|tp| (tp, slot_idx)),
            )?;

            let wait_stage: VkFlags = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            let render_finished_sem = active_sc.render_finished[idx];
            let submit = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: ptr::null(),
                wait_semaphore_count: 1,
                p_wait_semaphores: &slot.image_available,
                p_wait_dst_stage_mask: &wait_stage,
                command_buffer_count: 1,
                p_command_buffers: &slot.cmd,
                signal_semaphore_count: 1,
                p_signal_semaphores: &render_finished_sem,
            };
            let submit_t0 = Instant::now();
            let sub_res =
                unsafe { (dfns.queue_submit)(vk_dev.graphics_queue(), 1, &submit, slot.in_flight) };
            let submit_elapsed_us = submit_t0.elapsed().as_secs_f64() * 1_000_000.0;
            if sub_res != VK_SUCCESS {
                if let (Some(b), Some(m)) = (cap_buf, cap_mem) {
                    unsafe {
                        (dfns.destroy_buffer)(dev, b, ptr::null());
                        (dfns.free_memory)(dev, m, ptr::null());
                    }
                }
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    format!("vkQueueSubmit failed: {sub_res}"),
                ));
            }
            if ts_pool.is_some() {
                slot_pending_ts[slot_idx] = true;
            } else {
                // Fallback when GPU timestamp queries are unavailable: measure queue submission only,
                // never wrapping vkQueuePresentKHR (which may block on FIFO vsync).
                gpu_samples_us.push(submit_elapsed_us);
            }

            let present_info = VkPresentInfoKHR {
                s_type: VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                p_next: ptr::null(),
                wait_semaphore_count: 1,
                p_wait_semaphores: &render_finished_sem,
                swapchain_count: 1,
                p_swapchains: &active_sc.handle,
                p_image_indices: &image_index,
                p_results: ptr::null_mut(),
            };
            let pres_res =
                unsafe { (sc_api.queue_present)(vk_dev.graphics_queue(), &present_info) };

            // Pace before any capture readback, which would otherwise count as frame time.
            if let Some(ref mut p) = pacer {
                p.set_hardware_paced(active_sc.present_mode == PresentMode::Fifo);
                let _ = p.pace_frame();
                if effective_warmup_frames > 0 && frames_presented + 1 == effective_warmup_frames {
                    p.reset();
                }
            }

            if let (Some(b), Some(m)) = (cap_buf, cap_mem) {
                unsafe {
                    let _ = (dfns.wait_for_fences)(dev, 1, &slot.in_flight, VK_TRUE, u64::MAX);
                }
                let mut raw = unsafe { readback_host_vec(vk_dev, m, cap_bytes) }?;
                convert_captured_to_rgba8(&mut raw, active_sc.format);
                captured_rgba8 = Some((
                    raw,
                    active_sc.extent.0,
                    active_sc.extent.1,
                    active_sc.format,
                ));
                unsafe {
                    (dfns.destroy_buffer)(dev, b, ptr::null());
                    (dfns.free_memory)(dev, m, ptr::null());
                }
            } else if is_last_demo_frame && cfg.capture_png_path.is_some() {
                let (raw, fmt, _) =
                    render_offscreen_capture(vk_dev, active_sc.extent, push, pipeline, None)?;
                captured_rgba8 = Some((raw, active_sc.extent.0, active_sc.extent.1, fmt));
            }

            if pres_res == VK_ERROR_OUT_OF_DATE_KHR || pres_res == VK_SUBOPTIMAL_KHR {
                out_of_date_or_suboptimal_count += 1;
                pending_recreate = true;
            } else if pres_res == VK_ERROR_SURFACE_LOST_KHR {
                let _ = wsi_ctrl.flush_resize_and_present_status(
                    SurfacePresentStatus::SurfaceLost,
                    &mut bridge,
                    Ok,
                    recorder,
                )?;
                break;
            } else if pres_res != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    format!("vkQueuePresentKHR failed: {pres_res}"),
                ));
            }

            frames_presented += 1;
            slot_idx = (slot_idx + 1) % SWAPCHAIN_FRAMES_IN_FLIGHT;
        }
        Ok(())
    })();

    // Clean Vulkan teardown order: device_wait_idle -> sync/views/swapchain -> pipeline -> surface -> window
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();
    unsafe {
        let _ = (dfns.device_wait_idle)(dev);
    }
    if let Some(tp) = ts_pool {
        for offset in 0..SWAPCHAIN_FRAMES_IN_FLIGHT {
            let s = (slot_idx + offset) % SWAPCHAIN_FRAMES_IN_FLIGHT;
            if slot_pending_ts[s] {
                if let Some(gpu_us) = tp.read_slot_us(s) {
                    gpu_samples_us.push(gpu_us);
                }
                slot_pending_ts[s] = false;
            }
        }
        tp.destroy();
    }
    let (final_fmt, final_cs, final_pm, final_img_count, final_extent) =
        if let Some(mut active_sc) = active_sc_slot.take() {
            let meta = (
                active_sc.format,
                active_sc.color_space,
                active_sc.present_mode,
                active_sc.images.len(),
                active_sc.extent,
            );
            destroy_active_swapchain_views_and_sems(vk_dev, &mut active_sc);
            unsafe {
                (sc_api.destroy_swapchain)(dev, active_sc.handle, ptr::null());
            }
            meta
        } else {
            (
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
                cfg.preferred_present_mode,
                0,
                (0, 0),
            )
        };
    if loop_res.is_ok() && cfg.capture_png_path.is_some() && captured_rgba8.is_none() {
        if let (Some(pipeline), Some((push, extent))) = (pipeline_slot.as_ref(), last_capture_state)
        {
            if let Ok((raw, fmt, _)) =
                render_offscreen_capture(vk_dev, extent, push, pipeline, None)
            {
                captured_rgba8 = Some((raw, extent.0, extent.1, fmt));
            }
        }
    }
    if let Some(pipeline) = pipeline_slot.take() {
        pipeline.destroy(vk_dev);
    }
    let cmds: Vec<VkCommandBuffer> = slots.iter().map(|s| s.cmd).collect();
    unsafe {
        (dfns.free_command_buffers)(dev, vk_dev.command_pool(), cmds.len() as u32, cmds.as_ptr());
    }
    for s in slots {
        unsafe {
            (dfns.destroy_semaphore)(dev, s.image_available, ptr::null());
            (dfns.destroy_fence)(dev, s.in_flight, ptr::null());
        }
    }
    unsafe {
        (sfns.destroy_surface)(vk_dev.vk_instance(), surface, ptr::null());
    }
    drop(native_win);

    loop_res?;

    let capture = finalize_capture(cfg.capture_png_path.as_ref(), captured_rgba8)?;
    let captured_png_sha256 = capture.sha256;
    let captured_png_dimensions = capture.dimensions;
    let captured_non_black_pixels = capture.non_black_pixels;
    let pacer_stats = if let Some(ref p) = pacer {
        if let Some(rec) = recorder {
            Some(p.emit_telemetry(rec)?)
        } else {
            p.stats().ok()
        }
    } else {
        None
    };
    let (gpu_frame_mean_us, gpu_frame_p50_us, gpu_frame_p99_us) = summarize_gpu_us(&gpu_samples_us);

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert(
            "wsi_platform".to_owned(),
            TelemetryValue::Str(wsi_platform.as_str().to_owned()),
        );
        fields.insert(
            "frames_presented".to_owned(),
            TelemetryValue::U64(frames_presented),
        );
        fields.insert(
            "swapchain_recreates".to_owned(),
            TelemetryValue::U64(swapchain_recreate_count),
        );
        fields.insert(
            "present_mode".to_owned(),
            TelemetryValue::Str(final_pm.as_str().to_owned()),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "rhi.m8_swapchain_present",
            None,
            format!(
                "SwapchainPresenter ({}) presented {} frames ({}x{}, mode={}, recreates={}, mean_gpu={:.1} us)",
                wsi_platform.as_str(),
                frames_presented,
                final_extent.0,
                final_extent.1,
                final_pm.as_str(),
                swapchain_recreate_count,
                gpu_frame_mean_us
            ),
            fields,
        );
    }

    Ok(SwapchainDemoReport {
        device_name: adapter.device_name.clone(),
        api_version: adapter.api_version_string(),
        wsi_platform,
        is_headless_fallback: false,
        swapchain_format: final_fmt,
        swapchain_color_space: final_cs,
        present_mode_selected: final_pm,
        swapchain_image_count: final_img_count,
        frames_in_flight: SWAPCHAIN_FRAMES_IN_FLIGHT,
        frames_presented,
        resize_events_observed,
        swapchain_recreate_count,
        out_of_date_or_suboptimal_count,
        final_extent,
        pacer_stats,
        gpu_frame_mean_us,
        gpu_frame_p50_us,
        gpu_frame_p99_us,
        captured_png_sha256,
        captured_png_dimensions,
        captured_non_black_pixels,
        clean_shutdown: true,
    })
}

fn run_headless_swapchain_fallback(
    vk_dev: &VulkanDevice,
    cfg: &SwapchainDemoConfig,
    profile: VendorDriverProfile,
    mut pacer: Option<&mut FramePacer>,
    recorder: Option<&FlightRecorder>,
) -> Result<SwapchainDemoReport, AlError> {
    let adapter = vk_dev.adapter_info();
    let mut extent = (cfg.width.max(64), cfg.height.max(64));
    let mut wsi_ctrl =
        WsiSurfaceController::new(WsiPlatform::Headless, profile, extent.0, extent.1, 1000)?;
    let mut bridge = SwapchainBridge::new(
        SwapchainConfig {
            width: extent.0,
            height: extent.1,
            image_count: SWAPCHAIN_FRAMES_IN_FLIGHT as u32,
            preferred_format: SwapchainColorFormat::SdrSrgb,
            preferred_present_mode: PresentMode::Fifo,
            hdr_max_luminance_nits: 1000.0,
        },
        SwapchainCapabilities::default(),
        recorder,
    )?;

    let pipeline = DemoPipeline::create(vk_dev, VK_FORMAT_R8G8B8A8_UNORM)?;
    let ts_pool = DemoTimestampPool::create(vk_dev, 1);
    let total_frames = cfg.demo_frames.unwrap_or(60);
    let mut next_resize_idx = 0usize;
    let mut resize_events_observed = 0u64;
    let mut swapchain_recreate_count = 0u64;
    let mut gpu_samples_us = Vec::new();
    let mut captured_rgba8: Option<(Vec<u8>, u32, u32, u32)> = None;
    let start_time = Instant::now();
    if let Some(ref mut p) = pacer {
        p.reset();
    }

    for frame_idx in 0..total_frames {
        if next_resize_idx < cfg.simulated_resize_sequence.len() {
            let (at_frame, rw, rh) = cfg.simulated_resize_sequence[next_resize_idx];
            if frame_idx == at_frame {
                resize_events_observed += 1;
                let _ = wsi_ctrl.queue_resize(rw, rh, 1000);
                let act = wsi_ctrl.flush_resize_and_present_status(
                    SurfacePresentStatus::OutOfDate,
                    &mut bridge,
                    Ok,
                    recorder,
                )?;
                if act == WsiResizeAction::Recreated {
                    extent = bridge.dimensions();
                    swapchain_recreate_count += 1;
                }
                next_resize_idx += 1;
            }
        }

        let push = SwapchainPushConstants {
            time_sec: start_time.elapsed().as_secs_f32(),
            aspect: (extent.0 as f32) / (extent.1.max(1) as f32),
            is_srgb_swapchain: 0.0,
            frame_norm: ((frame_idx % 60) as f32) / 60.0,
        };
        let (raw, fmt, gpu_us) =
            render_offscreen_capture(vk_dev, extent, push, &pipeline, ts_pool.as_ref())?;
        gpu_samples_us.push(gpu_us);
        if frame_idx + 1 == total_frames && cfg.capture_png_path.is_some() {
            captured_rgba8 = Some((raw, extent.0, extent.1, fmt));
        }
        if let Some(ref mut p) = pacer {
            let _ = p.pace_frame();
            if cfg.pacer_warmup_frames > 0 && frame_idx + 1 == cfg.pacer_warmup_frames {
                p.reset();
            }
        }
    }

    if let Some(tp) = ts_pool {
        tp.destroy();
    }
    pipeline.destroy(vk_dev);
    let capture = finalize_capture(cfg.capture_png_path.as_ref(), captured_rgba8)?;
    let captured_png_sha256 = capture.sha256;
    let captured_png_dimensions = capture.dimensions;
    let captured_non_black_pixels = capture.non_black_pixels;
    let pacer_stats = if let Some(p) = pacer {
        if let Some(rec) = recorder {
            Some(p.emit_telemetry(rec)?)
        } else {
            p.stats().ok()
        }
    } else {
        None
    };
    let (gpu_frame_mean_us, gpu_frame_p50_us, gpu_frame_p99_us) = summarize_gpu_us(&gpu_samples_us);

    Ok(SwapchainDemoReport {
        device_name: adapter.device_name.clone(),
        api_version: adapter.api_version_string(),
        wsi_platform: WsiPlatform::Headless,
        is_headless_fallback: true,
        swapchain_format: VK_FORMAT_R8G8B8A8_UNORM,
        swapchain_color_space: VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
        present_mode_selected: PresentMode::Fifo,
        swapchain_image_count: SWAPCHAIN_FRAMES_IN_FLIGHT,
        frames_in_flight: SWAPCHAIN_FRAMES_IN_FLIGHT,
        frames_presented: total_frames,
        resize_events_observed,
        swapchain_recreate_count,
        out_of_date_or_suboptimal_count: 0,
        final_extent: extent,
        pacer_stats,
        gpu_frame_mean_us,
        gpu_frame_p50_us,
        gpu_frame_p99_us,
        captured_png_sha256,
        captured_png_dimensions,
        captured_non_black_pixels,
        clean_shutdown: true,
    })
}

struct CaptureOutcome {
    sha256: Option<String>,
    dimensions: Option<(u32, u32)>,
    non_black_pixels: usize,
}

fn finalize_capture(
    path: Option<&PathBuf>,
    captured: Option<(Vec<u8>, u32, u32, u32)>,
) -> Result<CaptureOutcome, AlError> {
    let (Some(out_path), Some((rgba, w, h, _))) = (path, captured) else {
        return Ok(CaptureOutcome {
            sha256: None,
            dimensions: None,
            non_black_pixels: 0,
        });
    };
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                AlError::new(
                    ErrorKind::Io,
                    "rhi::wsi_presenter",
                    format!("create capture dir {}: {e}", parent.display()),
                )
            })?;
        }
    }
    let non_black = rgba
        .chunks_exact(4)
        .filter(|px| px[0] > 8 || px[1] > 8 || px[2] > 8)
        .count();
    let png_bytes = encode_png_rgba8(&rgba, w, h);
    let sha = sha256_hex(&png_bytes);
    fs::write(out_path, &png_bytes).map_err(|e| {
        AlError::new(
            ErrorKind::Io,
            "rhi::wsi_presenter",
            format!("write capture {}: {e}", out_path.display()),
        )
    })?;
    Ok(CaptureOutcome {
        sha256: Some(sha),
        dimensions: Some((w, h)),
        non_black_pixels: non_black,
    })
}

/// Ordered host keyboard transitions. Held restores polling state silently.
/// Reset ends a focus epoch. Layout invalidates a pending composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyAction {
    Down,
    Up,
    Repeat,
    Held,
    Reset,
    Layout,
    Locks,
}

/// Copy the translation inputs at dispatch time, before later modifier changes.
/// Scan includes its E0/E1 prefix. Layout is a LANGID, zero for fallback,
/// or u16::MAX for a usable host map without a matching Windows layout.
/// Low lock bits are Caps, Num, Scroll. Dead text is the spacing accent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostKey {
    pub vkey: u16,
    pub scan: u16,
    pub action: KeyAction,
    pub layout: u16,
    pub text: Option<char>,
    pub dead: bool,
    pub altgr: bool,
    pub locks: u8,
}

#[cfg(target_os = "linux")]
impl HostKey {
    fn release(self) -> Self {
        Self {
            action: KeyAction::Up,
            text: None,
            dead: false,
            ..self
        }
    }

    fn new(vkey: u16, scan: u16, action: KeyAction) -> Self {
        Self {
            vkey,
            scan,
            action,
            layout: 0,
            text: None,
            dead: false,
            altgr: false,
            locks: 0,
        }
    }
}

/// Events forwarded from a Linux Wayland/XCB surface or swapchain auto-close into guest `PeekMessageW`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtualWindowEvent {
    Keyboard(HostKey),
    CloseRequested,
    Resized {
        width: u32,
        height: u32,
    },
    Key {
        vkey: u16,
        scan_code: u16,
        down: bool,
    },
    /// Wayland pointer focus and relative protocol availability, in dispatch order.
    PointerFocus {
        focused: bool,
        relative: bool,
    },
    /// Unaccelerated compositor deltas in signed 24.8 units, independent of cursor motion.
    // Spec: https://wayland.app/protocols/relative-pointer-unstable-v1
    RelativeMotion {
        dx: i32,
        dy: i32,
    },
    /// A ready-made mouse window message with client coordinates.
    Mouse {
        message: u32,
        wparam: u32,
        x: i32,
        y: i32,
    },
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/about-mouse-input
pub(crate) const MK_LBUTTON: u32 = 0x1;
pub(crate) const MK_RBUTTON: u32 = 0x2;
pub(crate) const MK_SHIFT: u32 = 0x4;
pub(crate) const MK_CONTROL: u32 = 0x8;
pub(crate) const MK_MBUTTON: u32 = 0x10;

/// Upper bound on queued Win32 mouse messages retained by [`MouseState`] when
/// a guest window stops polling, preventing unbounded heap growth under pointer floods.
pub const MAX_PENDING_MOUSE_EVENTS: usize = 4096;

/// Turns Wayland and X11/XCB pointer events into Win32 mouse messages `(message, wParam, x, y)`.
#[derive(Debug, Default)]
pub struct MouseState {
    x: i32,
    y: i32,
    buttons: u32,
    #[cfg(any(target_os = "linux", test))]
    wheel_was_discrete: [bool; 2],
    #[cfg(any(target_os = "linux", test))]
    hwheel_remainder: i64,
    #[cfg(any(target_os = "linux", test))]
    hwheel_modifiers: u32,
    pub(crate) pending: Vec<(u32, u32, i32, i32)>,
}

impl MouseState {
    fn push(&mut self, message: u32, wparam: u32) {
        if self.pending.len() >= MAX_PENDING_MOUSE_EVENTS {
            // Coalesce consecutive WM_MOUSEMOVE events at the tail; otherwise drop oldest.
            if message == 0x0200 {
                if let Some(last) = self.pending.last_mut() {
                    if last.0 == 0x0200 {
                        *last = (message, wparam, self.x, self.y);
                        return;
                    }
                }
            }
            self.pending.remove(0);
        }
        self.pending.push((message, wparam, self.x, self.y));
    }

    /// Returns the most recent pointer coordinates `(x, y)`.
    #[must_use]
    pub const fn position(&self) -> (i32, i32) {
        (self.x, self.y)
    }

    /// Returns the currently held Win32 `MK_*BUTTON` bitmask.
    #[must_use]
    pub const fn buttons(&self) -> u32 {
        self.buttons
    }

    /// Returns queued `(message, wParam, x, y)` events without draining them.
    #[must_use]
    pub fn pending(&self) -> &[(u32, u32, i32, i32)] {
        &self.pending
    }

    /// Drains and returns all queued `(message, wParam, x, y)` mouse events.
    pub fn take_pending(&mut self) -> Vec<(u32, u32, i32, i32)> {
        std::mem::take(&mut self.pending)
    }

    /// Clamps integer pixel coordinates to signed 16-bit Win32 client bounds.
    pub fn set_position_px(&mut self, x: i32, y: i32) {
        self.x = x.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
        self.y = y.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
    }

    /// Replaces the held button mask (restricted to `MK_LBUTTON | MK_RBUTTON | MK_MBUTTON`).
    pub fn sync_buttons(&mut self, buttons: u32) {
        self.buttons = buttons & (MK_LBUTTON | MK_RBUTTON | MK_MBUTTON);
    }

    /// Updates cursor position from integer pixel coordinates and pushes `WM_MOUSEMOVE`.
    pub fn motion_px(&mut self, x: i32, y: i32) {
        self.motion_px_with_state(x, y, 0);
    }

    /// Updates cursor position from integer pixel coordinates and pushes `WM_MOUSEMOVE`
    /// with extra `MK_*` state flags.
    pub fn motion_px_with_state(&mut self, x: i32, y: i32, extra_wparam: u32) {
        self.set_position_px(x, y);
        self.push(0x0200, (self.buttons | extra_wparam) & 0xFFFF); // WM_MOUSEMOVE
    }

    /// `x` / `y` are `wl_fixed_t` (24.8) surface coordinates.
    #[cfg(any(target_os = "linux", test))]
    fn motion(&mut self, x: i32, y: i32) {
        self.set_position_px(x >> 8, y >> 8);
        self.push(0x0200, self.buttons); // WM_MOUSEMOVE
    }

    /// `button` is an evdev code (`BTN_LEFT` = 0x110).
    pub fn button(&mut self, button: u32, down: bool) {
        self.button_with_modifiers(button, down, 0);
    }

    /// Handles an evdev button transition while preserving optional `MK_SHIFT` / `MK_CONTROL` flags.
    pub fn button_with_modifiers(&mut self, button: u32, down: bool, modifiers: u32) {
        let (mask, down_msg) = match button {
            0x110 => (MK_LBUTTON, 0x0201),
            0x111 => (MK_RBUTTON, 0x0204),
            0x112 => (MK_MBUTTON, 0x0207),
            _ => return,
        };
        if down {
            self.buttons |= mask;
        } else {
            self.buttons &= !mask;
        }
        let mods = modifiers & (MK_SHIFT | MK_CONTROL);
        self.push(down_msg + u32::from(!down), self.buttons | mods);
    }

    fn push_wheel_message(&mut self, message: u32, delta: i32, extra_wparam: u32) {
        let delta = delta.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as u16;
        let low = (self.buttons | extra_wparam) & 0xFFFF;
        self.push(message, (u32::from(delta) << 16) | low);
    }

    /// Emits `WM_MOUSEWHEEL` (`delta > 0` scrolls up, away from user).
    pub fn wheel(&mut self, delta: i32) {
        self.wheel_with_wparam_flags(delta, 0);
    }

    /// Emits `WM_MOUSEWHEEL` with optional low-word `MK_*` state flags.
    pub fn wheel_with_wparam_flags(&mut self, delta: i32, extra_wparam: u32) {
        // WM_MOUSEWHEEL: signed delta in the high word, positive away from the user.
        self.push_wheel_message(0x020A, delta, extra_wparam);
    }

    /// Emits `WM_MOUSEHWHEEL` (`delta > 0` scrolls right) with optional low-word `MK_*` state flags.
    pub fn hwheel_with_wparam_flags(&mut self, delta: i32, extra_wparam: u32) {
        self.push_wheel_message(0x020E, delta, extra_wparam);
    }

    // Spec: https://xkbcommon.org/doc/1.13.0/keymap-text-format-v1-v2.html (real modifiers)
    #[cfg(any(target_os = "linux", test))]
    fn set_wayland_modifiers(&mut self, depressed: u32, latched: u32, locked: u32) {
        const XKB_SHIFT: u32 = 0x01;
        const XKB_CONTROL: u32 = 0x04;
        let effective = depressed | latched | locked;
        self.hwheel_modifiers = 0;
        if effective & XKB_SHIFT != 0 {
            self.hwheel_modifiers |= MK_SHIFT;
        }
        if effective & XKB_CONTROL != 0 {
            self.hwheel_modifiers |= MK_CONTROL;
        }
    }

    // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-mousehwheel
    #[cfg(any(target_os = "linux", test))]
    fn wayland_hwheel(&mut self, mut delta: i32) {
        // Keep full notches together when splitting the signed high word.
        // Limit one compositor event to 16 messages (at least 4,368 notches)
        // so an extreme input cannot flood the guest queue.
        const FULL_NOTCH_CHUNK: i32 = i16::MAX as i32 / 120 * 120;
        for _ in 0..16 {
            if delta == 0 {
                break;
            }
            let part = if i16::try_from(delta).is_ok() {
                delta
            } else {
                delta.signum() * FULL_NOTCH_CHUNK
            };
            self.hwheel_with_wparam_flags(part, self.hwheel_modifiers);
            delta -= part;
        }
    }

    // Spec: https://wayland.freedesktop.org/docs/html/apa.html (wl_pointer.axis_discrete)
    // Spec: https://learn.microsoft.com/en-us/windows/win32/inputdev/wm-mousehwheel
    // Each discrete step count is followed by a matching axis event in the
    // same frame. Vertical (0) and horizontal (1) events can interleave.
    #[cfg(any(target_os = "linux", test))]
    fn axis_discrete(&mut self, axis: u32, discrete: i32) {
        let Some(paired) = self.wheel_was_discrete.get_mut(axis as usize) else {
            return;
        };
        *paired = true;
        if axis == 0 {
            self.wheel(discrete.saturating_mul(-120));
        } else {
            self.wayland_hwheel(discrete.saturating_mul(120));
        }
    }

    /// Continuous scrolling (10 units per notch); skipped when a discrete event covered it.
    #[cfg(any(target_os = "linux", test))]
    fn axis(&mut self, axis: u32, value: i32) {
        let Some(paired) = self.wheel_was_discrete.get_mut(axis as usize) else {
            return;
        };
        if std::mem::take(paired) {
            return;
        }
        if axis == 0 {
            self.wheel(value.saturating_mul(-12) >> 8);
        } else {
            // Both Wayland and Win32 use positive horizontal deltas for right.
            // Carry the 24.8 fraction so fine touchpad motion isn't lost or
            // rounded asymmetrically when the direction changes.
            let scaled = i64::from(value) * 12 + self.hwheel_remainder;
            self.hwheel_remainder = scaled % 256;
            self.wayland_hwheel((scaled / 256) as i32);
        }
    }
}

/// Registers a guest virtual `HWND` on Linux so `CreateSwapChainForHwnd` can back it with a live
/// Wayland/X11 window (or Vulkan headless fallback) and pump keyboard/close/resize events.
pub fn register_linux_virtual_hwnd(
    hwnd: u64,
    title: &str,
    width: u32,
    height: u32,
    allow_live_window: bool,
) {
    #[cfg(target_os = "linux")]
    os_window::register_virtual_hwnd(hwnd, title, width, height, allow_live_window);
    #[cfg(not(target_os = "linux"))]
    let _ = (hwnd, title, width, height, allow_live_window);
}

/// Removes a Linux virtual `HWND` registration when destroyed or when the guest terminates.
pub fn unregister_linux_virtual_hwnd(hwnd: u64) {
    #[cfg(target_os = "linux")]
    os_window::unregister_virtual_hwnd(hwnd);
    #[cfg(not(target_os = "linux"))]
    let _ = hwnd;
}

/// Updates the title associated with a Linux virtual `HWND`.
pub fn update_linux_virtual_hwnd_title(hwnd: u64, title: &str) {
    #[cfg(target_os = "linux")]
    os_window::update_virtual_hwnd_title(hwnd, title);
    #[cfg(not(target_os = "linux"))]
    let _ = (hwnd, title);
}

/// Updates the client dimensions associated with a Linux virtual `HWND`.
pub fn update_linux_virtual_hwnd_extent(hwnd: u64, width: u32, height: u32) {
    #[cfg(target_os = "linux")]
    os_window::update_virtual_hwnd_extent(hwnd, width, height);
    #[cfg(not(target_os = "linux"))]
    let _ = (hwnd, width, height);
}

/// Enqueues a synthetic `WM_CLOSE` request onto a Linux virtual `HWND`.
pub fn post_close_to_linux_virtual_hwnd(hwnd: u64) {
    #[cfg(target_os = "linux")]
    os_window::post_close_to_virtual_hwnd(hwnd);
    #[cfg(not(target_os = "linux"))]
    let _ = hwnd;
}

/// Last pointer position over the live Linux virtual window, in client coordinates.
#[must_use]
pub fn linux_virtual_hwnd_cursor_pos() -> (i32, i32) {
    #[cfg(target_os = "linux")]
    {
        os_window::virtual_hwnd_cursor_pos()
    }
    #[cfg(not(target_os = "linux"))]
    {
        (0, 0)
    }
}

/// A window identifier, its event, and the immutable group that produced it.
pub type ProfiledEvent = (
    u64,
    VirtualWindowEvent,
    Option<std::sync::Arc<KeyboardProfile>>,
);

/// Drain selected HWNDs in host publication order, leaving other sessions untouched.
/// This consumes the events and discards their profiles. Use
/// [`drain_profiled_input_events`] for guest layout queries.
#[must_use]
pub fn drain_linux_virtual_input_events(hwnds: &[u64]) -> Vec<(u64, VirtualWindowEvent)> {
    drain_profiled_input_events(hwnds)
        .into_iter()
        .map(|(hwnd, event, _)| (hwnd, event))
        .collect()
}

/// Drain the same queue with the profiles needed for guest layout queries.
/// Pass each keyboard event and its optional profile to
/// `WindowRuntime::post_profiled_keyboard` in publication order.
#[must_use]
pub fn drain_profiled_input_events(hwnds: &[u64]) -> Vec<ProfiledEvent> {
    #[cfg(target_os = "linux")]
    {
        os_window::input_events(hwnds)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = hwnds;
        Vec::new()
    }
}

/// End the keyboard focus epoch on guest hide or minimize.
pub fn set_linux_virtual_hwnd_keyboard_visible(hwnd: u64, visible: bool) {
    #[cfg(target_os = "linux")]
    os_window::set_visible(hwnd, visible);
    #[cfg(not(target_os = "linux"))]
    let _ = (hwnd, visible);
}

/// Drains pending OS surface events (close, resize, key transitions) for a Linux virtual `HWND`.
/// This discards profiles. Use [`drain_profiled_input_events`] for guest layout queries.
#[must_use]
pub fn drain_linux_virtual_hwnd_events(hwnd: u64) -> Vec<VirtualWindowEvent> {
    #[cfg(target_os = "linux")]
    {
        os_window::drain_virtual_hwnd_events(hwnd)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = hwnd;
        Vec::new()
    }
}

/// Returns `true` if `vkey` is currently pressed on the given (or any active) Linux virtual `HWND`.
#[must_use]
pub fn linux_virtual_hwnd_key_down(hwnd: Option<u64>, vkey: u16) -> bool {
    #[cfg(target_os = "linux")]
    {
        os_window::virtual_hwnd_key_down(hwnd, vkey)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (hwnd, vkey);
        false
    }
}

/// Returns the Win32 async key bits and consumes the recent press for this key.
/// Passing `None` queries all Linux virtual windows in one operation.
#[must_use]
pub fn linux_virtual_hwnd_async_key_state(hwnd: Option<u64>, vkey: u16) -> i16 {
    #[cfg(target_os = "linux")]
    {
        os_window::virtual_hwnd_async_key_state(hwnd, vkey)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (hwnd, vkey);
        0
    }
}

/// Queries the client area `(width, height)` of a real Win32 `HWND` (`None` on non-Windows
/// or synthetic HWNDs where `IsWindow(hwnd) == 0`).
#[must_use]
pub fn query_external_hwnd_client_extent(hwnd: u64) -> Option<(u32, u32)> {
    os_window::query_win32_client_extent(hwnd)
}

/// Target surface selection for [`LiveVkSwapchain`].
#[derive(Debug, Clone)]
pub enum SwapchainSurfaceTarget {
    /// Attach non-owningly to a caller/guest Win32 `HWND` (`VK_KHR_win32_surface` when valid,
    /// cleanly falling back to headless offscreen swapchain for synthetic/non-Win32 HWNDs).
    ExternalWin32Hwnd(u64),
    /// Open a managed OS window (Win32 on Windows, XCB on Linux if available) or clean headless.
    ManagedOsOrHeadless { title: String, force_headless: bool },
}

/// Configuration for creating a [`LiveVkSwapchain`].
#[derive(Debug, Clone)]
pub struct LiveSwapchainConfig {
    pub target: SwapchainSurfaceTarget,
    pub width: u32,
    pub height: u32,
    pub buffer_count: u32,
    pub preferred_present_mode: PresentMode,
}

/// Source `VkImage` passed into [`LiveVkSwapchain::present_vk_image`].
#[derive(Debug, Clone, Copy)]
pub struct LiveSwapchainSourceImage {
    pub image: VkImage,
    pub view: VkImageView,
    pub width: u32,
    pub height: u32,
    pub vk_format: u32,
    pub current_layout: u32,
}

/// Captured RGBA8 frame bytes with `(width, height)`.
pub type CapturedSwapchainRgba8 = (Vec<u8>, u32, u32);

/// Outcome of presenting a frame to [`LiveVkSwapchain`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapchainPresentOutcome {
    Presented,
    Minimized,
    Recreated,
}

/// Live runtime metrics from [`LiveVkSwapchain`].
#[derive(Debug, Clone)]
pub struct LiveSwapchainMetrics {
    pub wsi_platform: WsiPlatform,
    pub is_headless_fallback: bool,
    pub is_minimized: bool,
    pub should_close: bool,
    pub width: u32,
    pub height: u32,
    pub swapchain_format: u32,
    pub present_mode: PresentMode,
    pub swapchain_image_count: usize,
    pub frames_presented: u64,
    pub swapchain_recreate_count: u64,
    pub out_of_date_or_suboptimal_count: u64,
    pub zero_extent_resize_survivals: u64,
    pub blit_count: u64,
    pub graphics_fallback_count: u64,
}

fn layout_barrier_params(layout: u32) -> (VkFlags, VkFlags) {
    match layout {
        VK_IMAGE_LAYOUT_UNDEFINED => (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0),
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL => (
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        ),
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT)
        }
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT)
        }
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL => (
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT_LOCAL,
            VK_ACCESS_SHADER_READ_BIT,
        ),
        _ => (
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_MEMORY_WRITE_BIT,
        ),
    }
}

fn build_blit_quad_frag_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let in_uv_var = s.id();
    let out_col_var = s.id();
    let samp_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v2 = s.id();
    let t_v4 = s.id();
    let t_img = s.id();
    let t_samp_img = s.id();
    let t_ptr_in_v2 = s.id();
    let t_ptr_out_v4 = s.id();
    let t_ptr_uni_samp = s.id();

    let lbl = s.id();
    let uv = s.id();
    let samp_val = s.id();
    let sampled = s.id();

    s.emit(17, &[1]); // OpCapability Shader
    s.emit(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    s.entry_point(4, main_id, "main", &[in_uv_var, out_col_var, samp_var]);
    s.emit(16, &[main_id, 7]); // OriginUpperLeft

    s.emit(71, &[in_uv_var, 30, 0]);
    s.emit(71, &[out_col_var, 30, 0]);
    s.emit(71, &[samp_var, 34, 0]);
    s.emit(71, &[samp_var, 33, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2, t_f32, 2]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(25, &[t_img, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(27, &[t_samp_img, t_img]);
    s.emit(32, &[t_ptr_in_v2, 1, t_v2]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);
    s.emit(32, &[t_ptr_uni_samp, 0, t_samp_img]);

    s.emit(59, &[t_ptr_in_v2, in_uv_var, 1]);
    s.emit(59, &[t_ptr_out_v4, out_col_var, 3]);
    s.emit(59, &[t_ptr_uni_samp, samp_var, 0]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    s.emit(248, &[lbl]);
    s.emit(61, &[t_v2, uv, in_uv_var]);
    s.emit(61, &[t_samp_img, samp_val, samp_var]);
    s.emit(87, &[t_v4, sampled, samp_val, uv]);
    s.emit(62, &[out_col_var, sampled]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

struct BlitQuadPipeline {
    desc_layout: u64,
    sampler: u64,
    layout: VkPipelineLayout,
    pipeline: VkPipeline,
    format: u32,
}

impl BlitQuadPipeline {
    fn create(vk_dev: &VulkanDevice, blit_fns: &BlitFns, format: u32) -> Result<Self, AlError> {
        let dfns = vk_dev.device_fns();
        let dev = vk_dev.vk_device();

        let binding = VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
            p_immutable_samplers: ptr::null(),
        };
        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 1,
            p_bindings: &binding,
        };
        let mut desc_layout = 0u64;
        let res =
            unsafe { (blit_fns.create_desc_layout)(dev, &dsl_info, ptr::null(), &mut desc_layout) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::wsi_presenter",
                format!("vkCreateDescriptorSetLayout(blit quad) failed: {res}"),
            ));
        }

        let samp_info = VkSamplerCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            mag_filter: VK_FILTER_LINEAR,
            min_filter: VK_FILTER_LINEAR,
            mipmap_mode: 0,
            address_mode_u: 2,
            address_mode_v: 2,
            address_mode_w: 2,
            mip_lod_bias: 0.0,
            anisotropy_enable: 0,
            max_anisotropy: 1.0,
            compare_enable: 0,
            compare_op: 0,
            min_lod: 0.0,
            max_lod: 1.0,
            border_color: 0,
            unnormalized_coordinates: 0,
        };
        let mut sampler = 0u64;
        let res = unsafe { (blit_fns.create_sampler)(dev, &samp_info, ptr::null(), &mut sampler) };
        if res != VK_SUCCESS {
            unsafe { (blit_fns.destroy_desc_layout)(dev, desc_layout, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::wsi_presenter",
                format!("vkCreateSampler(blit quad) failed: {res}"),
            ));
        }

        let pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &desc_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let mut layout: VkPipelineLayout = VK_NULL_HANDLE;
        let res = unsafe { (dfns.create_pipeline_layout)(dev, &pl_info, ptr::null(), &mut layout) };
        if res != VK_SUCCESS {
            unsafe {
                (blit_fns.destroy_sampler)(dev, sampler, ptr::null());
                (blit_fns.destroy_desc_layout)(dev, desc_layout, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::wsi_presenter",
                format!("vkCreatePipelineLayout(blit quad) failed: {res}"),
            ));
        }

        let vs_mod = unsafe { create_shader_mod(vk_dev, &build_swapchain_demo_vert_spv()) }?;
        let fs_mod = match unsafe { create_shader_mod(vk_dev, &build_blit_quad_frag_spv()) } {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    (dfns.destroy_shader_module)(dev, vs_mod, ptr::null());
                    (dfns.destroy_pipeline_layout)(dev, layout, ptr::null());
                    (blit_fns.destroy_sampler)(dev, sampler, ptr::null());
                    (blit_fns.destroy_desc_layout)(dev, desc_layout, ptr::null());
                }
                return Err(e);
            }
        };

        let entry = c"main".as_ptr().cast();
        let stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: vs_mod,
                p_name: entry,
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: fs_mod,
                p_name: entry,
                p_specialization_info: ptr::null(),
            },
        ];
        let vert_in = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 0,
            p_vertex_binding_descriptions: ptr::null(),
            vertex_attribute_description_count: 0,
            p_vertex_attribute_descriptions: ptr::null(),
        };
        let ia = VkPipelineInputAssemblyStateCreateInfo {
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
        let rast = VkPipelineRasterizationStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_clamp_enable: VK_FALSE,
            rasterizer_discard_enable: VK_FALSE,
            polygon_mode: VK_POLYGON_MODE_FILL,
            cull_mode: VK_CULL_MODE_NONE,
            front_face: VK_FRONT_FACE_COUNTER_CLOCKWISE,
            depth_bias_enable: VK_FALSE,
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
            sample_shading_enable: VK_FALSE,
            min_sample_shading: 1.0,
            p_sample_mask: ptr::null(),
            alpha_to_coverage_enable: VK_FALSE,
            alpha_to_one_enable: VK_FALSE,
        };
        let ds = VkPipelineDepthStencilStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_test_enable: VK_FALSE,
            depth_write_enable: VK_FALSE,
            depth_compare_op: VK_COMPARE_OP_LESS,
            depth_bounds_test_enable: VK_FALSE,
            stencil_test_enable: VK_FALSE,
            front: VkStencilOpState::default(),
            back: VkStencilOpState::default(),
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
        };
        let blend_att = VkPipelineColorBlendAttachmentState {
            blend_enable: VK_FALSE,
            src_color_blend_factor: 1,
            dst_color_blend_factor: 0,
            color_blend_op: 0,
            src_alpha_blend_factor: 1,
            dst_alpha_blend_factor: 0,
            alpha_blend_op: 0,
            color_write_mask: VK_COLOR_COMPONENT_ALL,
        };
        let blend = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: VK_FALSE,
            logic_op: 0,
            attachment_count: 1,
            p_attachments: &blend_att,
            blend_constants: [0.0; 4],
        };
        let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let dyn_info = VkPipelineDynamicStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            dynamic_state_count: dyn_states.len() as u32,
            p_dynamic_states: dyn_states.as_ptr(),
        };
        let ren_info = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachment_formats: &format,
            depth_attachment_format: 0,
            stencil_attachment_format: 0,
        };
        let gp_info = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const ren_info).cast(),
            flags: 0,
            stage_count: stages.len() as u32,
            p_stages: stages.as_ptr(),
            p_vertex_input_state: &vert_in,
            p_input_assembly_state: &ia,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&raw const ds).cast(),
            p_color_blend_state: &blend,
            p_dynamic_state: &dyn_info,
            layout,
            render_pass: 0,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = VK_NULL_HANDLE;
        let res = unsafe {
            (dfns.create_graphics_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &gp_info,
                ptr::null(),
                &mut pipeline,
            )
        };
        unsafe {
            (dfns.destroy_shader_module)(dev, fs_mod, ptr::null());
            (dfns.destroy_shader_module)(dev, vs_mod, ptr::null());
        }
        if res != VK_SUCCESS {
            unsafe {
                (dfns.destroy_pipeline_layout)(dev, layout, ptr::null());
                (blit_fns.destroy_sampler)(dev, sampler, ptr::null());
                (blit_fns.destroy_desc_layout)(dev, desc_layout, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::wsi_presenter",
                format!("vkCreateGraphicsPipelines(blit quad) failed: {res}"),
            ));
        }
        Ok(Self {
            desc_layout,
            sampler,
            layout,
            pipeline,
            format,
        })
    }

    fn destroy_raw(
        &self,
        dev: VkDevice,
        destroy_pipeline: unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void),
        destroy_pipeline_layout: unsafe extern "system" fn(
            VkDevice,
            VkPipelineLayout,
            *const c_void,
        ),
        blit_fns: &BlitFns,
    ) {
        unsafe {
            if self.pipeline != VK_NULL_HANDLE {
                destroy_pipeline(dev, self.pipeline, ptr::null());
            }
            if self.layout != VK_NULL_HANDLE {
                destroy_pipeline_layout(dev, self.layout, ptr::null());
            }
            if self.sampler != 0 {
                (blit_fns.destroy_sampler)(dev, self.sampler, ptr::null());
            }
            if self.desc_layout != 0 {
                (blit_fns.destroy_desc_layout)(dev, self.desc_layout, ptr::null());
            }
        }
    }
}

struct LiveSwapchainCleanup {
    vk_inst: VkInstance,
    vk_dev: VkDevice,
    cmd_pool: u64,
    device_wait_idle: unsafe extern "system" fn(VkDevice) -> VkResult,
    free_command_buffers: unsafe extern "system" fn(VkDevice, u64, u32, *const VkCommandBuffer),
    destroy_semaphore: unsafe extern "system" fn(VkDevice, VkSemaphore, *const c_void),
    destroy_fence: unsafe extern "system" fn(VkDevice, VkFence, *const c_void),
    destroy_image_view: unsafe extern "system" fn(VkDevice, VkImageView, *const c_void),
    destroy_image: unsafe extern "system" fn(VkDevice, VkImage, *const c_void),
    free_memory: unsafe extern "system" fn(VkDevice, u64, *const c_void),
    destroy_pipeline: unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void),
    destroy_pipeline_layout: unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void),
}

/// Reusable live Vulkan `VK_KHR_swapchain` presenter (with Win32/XCB OS surface binding
/// and clean headless fallback) for DXGI swapchains (`IDXGIFactory4::CreateSwapChainForHwnd`).
pub struct LiveVkSwapchain {
    native_win: Option<Box<dyn NativeOsWindow>>,
    #[cfg(target_os = "linux")]
    headless_hwnd_bridge: Option<(u64, std::sync::Arc<()>)>,
    surface: VkSurfaceKHR,
    surface_fns: Option<WsiSurfaceFns>,
    sc_fns: Option<SwapchainFns>,
    blit_fns: BlitFns,
    cleanup: LiveSwapchainCleanup,
    active_sc: Option<ActiveSwapchain>,
    quad_pipeline: Option<BlitQuadPipeline>,
    slots: Vec<FrameSyncSlot>,
    slot_desc_pools: Vec<u64>,
    slot_idx: usize,
    headless_image: VkImage,
    headless_mem: u64,
    headless_view: VkImageView,
    headless_extent: (u32, u32),
    wsi_platform: WsiPlatform,
    is_headless_fallback: bool,
    prefer_srgb: bool,
    preferred_present_mode: PresentMode,
    logical_w: u32,
    logical_h: u32,
    minimized: bool,
    should_close: bool,
    frames_presented: u64,
    swapchain_recreate_count: u64,
    out_of_date_or_suboptimal_count: u64,
    zero_extent_resize_survivals: u64,
    blit_count: u64,
    graphics_fallback_count: u64,
    last_sync_present_at: Option<Instant>,
    cleaned_up: bool,
    /// Window client extent seen at the last create/resize. A client extent that still equals this
    /// has not been changed by the compositor or user since then.
    last_client_extent: (u32, u32),
}

/// Picks the extent for a swapchain resize.
///
/// A client extent that differs from `last_seen_client` was changed by the compositor or user, so it
/// wins. Otherwise the window has not reacted yet (on Wayland the new size arrives later in a
/// configure event), so the requested `target` is used instead of the stale client extent.
fn effective_resize_extent(
    client: (u32, u32),
    last_seen_client: (u32, u32),
    target: (u32, u32),
) -> (u32, u32) {
    if client.0 > 0 && client.1 > 0 && client != last_seen_client {
        client
    } else {
        target
    }
}

impl LiveVkSwapchain {
    /// Creates a live swapchain attached to `cfg.target` (`VK_KHR_win32_surface` / XCB or clean headless).
    pub fn create(vk_dev: &VulkanDevice, cfg: &LiveSwapchainConfig) -> Result<Self, AlError> {
        Self::create_with_srgb(vk_dev, cfg, false)
    }

    /// Creates a live swapchain attached to `cfg.target`, optionally preferring an sRGB surface
    /// format (`VK_FORMAT_B8G8R8A8_SRGB` / `VK_FORMAT_R8G8B8A8_SRGB`) when `prefer_srgb` is true.
    pub fn create_with_srgb(
        vk_dev: &VulkanDevice,
        cfg: &LiveSwapchainConfig,
        prefer_srgb: bool,
    ) -> Result<Self, AlError> {
        let init_w = cfg.width.max(1);
        let init_h = cfg.height.max(1);
        let blit_fns = unsafe { BlitFns::load(vk_dev) }?;
        let dfns = vk_dev.device_fns();
        let cleanup = LiveSwapchainCleanup {
            vk_inst: vk_dev.vk_instance(),
            vk_dev: vk_dev.vk_device(),
            cmd_pool: vk_dev.command_pool(),
            device_wait_idle: dfns.device_wait_idle,
            free_command_buffers: dfns.free_command_buffers,
            destroy_semaphore: dfns.destroy_semaphore,
            destroy_fence: dfns.destroy_fence,
            destroy_image_view: dfns.destroy_image_view,
            destroy_image: dfns.destroy_image,
            free_memory: dfns.free_memory,
            destroy_pipeline: dfns.destroy_pipeline,
            destroy_pipeline_layout: dfns.destroy_pipeline_layout,
        };

        let mut native_win: Option<Box<dyn NativeOsWindow>> = match &cfg.target {
            SwapchainSurfaceTarget::ExternalWin32Hwnd(hwnd) => {
                os_window::attach_external_hwnd(vk_dev, *hwnd)
            }
            SwapchainSurfaceTarget::ManagedOsOrHeadless {
                title,
                force_headless,
            } => {
                if *force_headless {
                    None
                } else {
                    os_window::try_open_native_window(vk_dev, title, init_w, init_h)?
                }
            }
        };

        let mut surface: VkSurfaceKHR = VK_NULL_HANDLE;
        let mut surface_fns: Option<WsiSurfaceFns> = None;
        let mut sc_fns: Option<SwapchainFns> = None;
        let mut active_sc: Option<ActiveSwapchain> = None;

        for _ in 0..2 {
            let Some(ref win) = native_win else {
                break;
            };
            let failed_platform = win.platform();
            let mut created_ok = false;
            if let Ok(surf) = win.create_vk_surface(vk_dev) {
                if let Ok(sfns) = unsafe { WsiSurfaceFns::load(vk_dev) } {
                    let mut supported: u32 = VK_FALSE;
                    let sup_res = unsafe {
                        (sfns.get_surface_support)(
                            vk_dev.vk_physical_device(),
                            vk_dev.graphics_queue_family(),
                            surf,
                            &mut supported,
                        )
                    };
                    let mut sc_ok = false;
                    if sup_res == VK_SUCCESS && supported == VK_TRUE {
                        if let Ok(sc_api) = unsafe { SwapchainFns::load(vk_dev) } {
                            let (cand_w, cand_h) = win.client_extent();
                            let (cand_w, cand_h) = if cand_w > 0 && cand_h > 0 {
                                (cand_w, cand_h)
                            } else {
                                (init_w, init_h)
                            };
                            if let Ok(sc) = create_or_recreate_swapchain(
                                vk_dev,
                                &sfns,
                                &sc_api,
                                surf,
                                cand_w,
                                cand_h,
                                cfg.preferred_present_mode,
                                prefer_srgb,
                                None,
                            ) {
                                surface = surf;
                                sc_fns = Some(sc_api);
                                active_sc = Some(sc);
                                sc_ok = true;
                            }
                        }
                    }
                    if sc_ok {
                        surface_fns = Some(sfns);
                        created_ok = true;
                    } else {
                        unsafe { (sfns.destroy_surface)(vk_dev.vk_instance(), surf, ptr::null()) };
                    }
                }
            }
            if created_ok {
                break;
            }
            native_win = os_window::try_open_fallback_window(
                vk_dev,
                &cfg.target,
                init_w,
                init_h,
                failed_platform,
            );
        }

        let is_headless_fallback = active_sc.is_none();
        if is_headless_fallback {
            native_win = None;
        }
        #[cfg(target_os = "linux")]
        let headless_hwnd_bridge = if is_headless_fallback {
            match &cfg.target {
                SwapchainSurfaceTarget::ExternalWin32Hwnd(hwnd) => {
                    os_window::attach_headless_hwnd_bridge(*hwnd)
                }
                SwapchainSurfaceTarget::ManagedOsOrHeadless { .. } => None,
            }
        } else {
            None
        };
        let wsi_platform = native_win
            .as_ref()
            .map_or(WsiPlatform::Headless, |w| w.platform());

        let (eff_w, eff_h) = native_win
            .as_ref()
            .map(|w| w.client_extent())
            .filter(|&(w, h)| w > 0 && h > 0)
            .unwrap_or((init_w, init_h));

        let headless_fmt = if prefer_srgb {
            VK_FORMAT_R8G8B8A8_SRGB
        } else {
            VK_FORMAT_R8G8B8A8_UNORM
        };
        let (headless_image, headless_mem, headless_view, headless_extent) = if is_headless_fallback
        {
            let (img, mem) = vk_dev.create_image_2d_with_format(
                eff_w,
                eff_h,
                headless_fmt,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                    | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                    | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            )?;
            let view = create_swapchain_image_view(vk_dev, img, headless_fmt)?;
            (img, mem, view, (eff_w, eff_h))
        } else {
            (VK_NULL_HANDLE, 0, VK_NULL_HANDLE, (eff_w, eff_h))
        };

        let slot_count = SWAPCHAIN_FRAMES_IN_FLIGHT.max(cfg.buffer_count as usize);
        let mut cmd_bufs = vec![ptr::null_mut(); slot_count];
        let alloc_info = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: vk_dev.command_pool(),
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: slot_count as u32,
        };
        let alloc_res = unsafe {
            (dfns.allocate_command_buffers)(vk_dev.vk_device(), &alloc_info, cmd_bufs.as_mut_ptr())
        };
        if alloc_res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::wsi_presenter",
                format!("vkAllocateCommandBuffers(LiveVkSwapchain) failed: {alloc_res}"),
            ));
        }

        let mut slots = Vec::with_capacity(slot_count);
        for cmd in cmd_bufs {
            slots.push(FrameSyncSlot {
                cmd,
                image_available: create_semaphore(vk_dev)?,
                in_flight: create_fence(vk_dev, true)?,
            });
        }
        let slot_desc_pools = vec![0u64; slot_count];

        let logical = active_sc.as_ref().map_or((eff_w, eff_h), |sc| sc.extent);
        let last_client_extent = native_win.as_ref().map_or((0, 0), |w| w.client_extent());

        Ok(Self {
            native_win,
            #[cfg(target_os = "linux")]
            headless_hwnd_bridge,
            surface,
            surface_fns,
            sc_fns,
            blit_fns,
            cleanup,
            active_sc,
            quad_pipeline: None,
            slots,
            slot_desc_pools,
            slot_idx: 0,
            headless_image,
            headless_mem,
            headless_view,
            headless_extent,
            wsi_platform,
            is_headless_fallback,
            prefer_srgb,
            preferred_present_mode: cfg.preferred_present_mode,
            logical_w: logical.0,
            logical_h: logical.1,
            minimized: false,
            should_close: false,
            frames_presented: 0,
            swapchain_recreate_count: 0,
            out_of_date_or_suboptimal_count: 0,
            zero_extent_resize_survivals: 0,
            blit_count: 0,
            graphics_fallback_count: 0,
            last_sync_present_at: None,
            cleaned_up: false,
            last_client_extent,
        })
    }

    #[must_use]
    pub fn client_extent(&self) -> (u32, u32) {
        if let Some(ref win) = self.native_win {
            win.client_extent()
        } else {
            #[cfg(target_os = "linux")]
            if let Some((hwnd, ref bridge)) = self.headless_hwnd_bridge {
                if let Some(ext) = os_window::query_bridge_client_extent(hwnd, bridge) {
                    return ext;
                }
            }
            (self.logical_w, self.logical_h)
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn set_pointer_lock(&mut self, hwnd: u64, enabled: bool) {
        if let Some(win) = self.native_win.as_mut() {
            win.set_pointer_lock(hwnd, enabled);
        }
    }

    /// Polls any OS events attached to this swapchain (`(should_close, resized_to, minimized)`).
    pub fn poll_window_events(&mut self) -> (bool, Option<(u32, u32)>, bool) {
        let Some(ref mut win) = self.native_win else {
            return (self.should_close, None, self.minimized);
        };
        let ev = win.poll_events();
        if ev.should_close {
            self.should_close = true;
        }
        if ev.minimized {
            self.minimized = true;
        }
        (self.should_close, ev.resized_to, ev.minimized)
    }

    /// Resizes the attached OS window (when present) and immediately recreates the Vulkan swapchain.
    pub fn request_os_window_resize(
        &mut self,
        vk_dev: &VulkanDevice,
        width: u32,
        height: u32,
    ) -> Result<bool, AlError> {
        if width > 0 && height > 0 {
            if let Some(ref mut win) = self.native_win {
                win.request_resize(width, height);
            }
        }
        self.resize(vk_dev, width, height)
    }

    /// Handles `IDXGISwapChain::ResizeBuffers` (including `0x0` minimized survival -> clean recreate).
    pub fn resize(
        &mut self,
        vk_dev: &VulkanDevice,
        width: u32,
        height: u32,
    ) -> Result<bool, AlError> {
        if width == 0 || height == 0 {
            unsafe {
                let _ = (self.cleanup.device_wait_idle)(self.cleanup.vk_dev);
            }
            if let (Some(sc), Some(sc_api)) = (self.active_sc.take(), self.sc_fns.as_ref()) {
                let mut prev = sc;
                destroy_active_swapchain_views_and_sems(vk_dev, &mut prev);
                unsafe { (sc_api.destroy_swapchain)(vk_dev.vk_device(), prev.handle, ptr::null()) };
            }
            self.minimized = true;
            self.logical_w = 0;
            self.logical_h = 0;
            self.zero_extent_resize_survivals += 1;
            return Ok(false);
        }

        let target_w = width.max(1);
        let target_h = height.max(1);

        if self.is_headless_fallback {
            #[cfg(target_os = "linux")]
            if let Some((hwnd, ref bridge)) = self.headless_hwnd_bridge {
                let _ = os_window::take_virtual_hwnd_extent_if_dirty(hwnd, Some(bridge));
            }
            if !self.minimized
                && self.headless_extent == (target_w, target_h)
                && self.headless_image != VK_NULL_HANDLE
            {
                self.logical_w = target_w;
                self.logical_h = target_h;
                return Ok(false);
            }
            if self.headless_extent == (target_w, target_h) && self.headless_image != VK_NULL_HANDLE
            {
                self.minimized = false;
                self.logical_w = target_w;
                self.logical_h = target_h;
                return Ok(false);
            }
            unsafe {
                let _ = (self.cleanup.device_wait_idle)(self.cleanup.vk_dev);
            }
            self.destroy_headless_target();
            let headless_fmt = if self.prefer_srgb {
                VK_FORMAT_R8G8B8A8_SRGB
            } else {
                VK_FORMAT_R8G8B8A8_UNORM
            };
            let (img, mem) = match vk_dev.create_image_2d_with_format(
                target_w,
                target_h,
                headless_fmt,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                    | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                    | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    self.logical_w = 0;
                    self.logical_h = 0;
                    return Err(e);
                }
            };
            let view = match create_swapchain_image_view(vk_dev, img, headless_fmt) {
                Ok(v) => v,
                Err(e) => {
                    unsafe {
                        (self.cleanup.destroy_image)(self.cleanup.vk_dev, img, ptr::null());
                        (self.cleanup.free_memory)(self.cleanup.vk_dev, mem, ptr::null());
                    }
                    self.logical_w = 0;
                    self.logical_h = 0;
                    return Err(e);
                }
            };
            self.headless_image = img;
            self.headless_mem = mem;
            self.headless_view = view;
            self.headless_extent = (target_w, target_h);
            self.logical_w = target_w;
            self.logical_h = target_h;
            self.minimized = false;
            self.swapchain_recreate_count += 1;
            return Ok(true);
        }

        let sfns = self.surface_fns.as_ref().expect("surface fns");
        let sc_api = self.sc_fns.as_ref().expect("swapchain fns");
        if let Some(ref mut win) = self.native_win {
            win.sync_pending_resize();
        }
        let client = self
            .native_win
            .as_ref()
            .map_or((0, 0), |w| w.client_extent());
        let eff = if self.native_win.is_some() {
            effective_resize_extent(client, self.last_client_extent, (target_w, target_h))
        } else {
            (target_w, target_h)
        };
        self.last_client_extent = client;
        let prev = self.active_sc.take();
        let next = match create_or_recreate_swapchain(
            vk_dev,
            sfns,
            sc_api,
            self.surface,
            eff.0,
            eff.1,
            self.preferred_present_mode,
            self.prefer_srgb,
            prev,
        ) {
            Ok(sc) => sc,
            Err(e) => {
                self.logical_w = 0;
                self.logical_h = 0;
                return Err(e);
            }
        };
        self.logical_w = next.extent.0;
        self.logical_h = next.extent.1;
        self.active_sc = Some(next);
        self.minimized = false;
        self.swapchain_recreate_count += 1;
        Ok(true)
    }

    fn destroy_headless_target(&mut self) {
        unsafe {
            if self.headless_view != VK_NULL_HANDLE {
                (self.cleanup.destroy_image_view)(
                    self.cleanup.vk_dev,
                    self.headless_view,
                    ptr::null(),
                );
                self.headless_view = VK_NULL_HANDLE;
            }
            if self.headless_image != VK_NULL_HANDLE {
                (self.cleanup.destroy_image)(self.cleanup.vk_dev, self.headless_image, ptr::null());
                self.headless_image = VK_NULL_HANDLE;
            }
            if self.headless_mem != 0 {
                (self.cleanup.free_memory)(self.cleanup.vk_dev, self.headless_mem, ptr::null());
                self.headless_mem = 0;
            }
        }
        self.headless_extent = (0, 0);
    }

    fn can_blit_source_to_target(
        &self,
        vk_dev: &VulkanDevice,
        src: &LiveSwapchainSourceImage,
        target_supports_transfer_dst: bool,
        target_supports_blit_dst: bool,
    ) -> bool {
        if !target_supports_transfer_dst || !target_supports_blit_dst {
            return false;
        }
        let mut src_props = VkFormatProperties::default();
        unsafe {
            (self.blit_fns.get_format_props)(
                vk_dev.vk_physical_device(),
                src.vk_format,
                &mut src_props,
            );
        }
        (src_props.optimal_tiling_features & VK_FORMAT_FEATURE_BLIT_SRC_BIT) != 0
    }

    #[allow(clippy::too_many_arguments)]
    fn record_present_commands(
        &mut self,
        vk_dev: &VulkanDevice,
        cmd: VkCommandBuffer,
        dst_image: VkImage,
        dst_view: VkImageView,
        dst_format: u32,
        dst_extent: (u32, u32),
        dst_can_blit_dst: bool,
        dst_final_layout: u32,
        src: Option<&LiveSwapchainSourceImage>,
        rb_buffer: Option<VkBuffer>,
        slot_index: usize,
    ) -> Result<(), AlError> {
        let dfns = vk_dev.device_fns();
        let dev = vk_dev.vk_device();
        unsafe {
            let res = (dfns.reset_command_buffer)(cmd, 0);
            if res != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    format!("vkResetCommandBuffer(present) failed: {res}"),
                ));
            }
        }
        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_inheritance_info: ptr::null(),
        };
        let res = unsafe { (dfns.begin_command_buffer)(cmd, &begin_info) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::wsi_presenter",
                format!("vkBeginCommandBuffer(present) failed: {res}"),
            ));
        }

        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        let valid_src = src.filter(|s| {
            s.image != VK_NULL_HANDLE
                && s.width > 0
                && s.height > 0
                && s.current_layout != VK_IMAGE_LAYOUT_UNDEFINED
        });

        let dst_layout_after_write = if let Some(s) = valid_src {
            let can_blit = self.can_blit_source_to_target(vk_dev, s, true, dst_can_blit_dst);
            if can_blit {
                let (src_stage, src_access) = layout_barrier_params(s.current_layout);
                let barriers = [
                    VkImageMemoryBarrier {
                        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        p_next: ptr::null(),
                        src_access_mask: src_access,
                        dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                        old_layout: s.current_layout,
                        new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        image: s.image,
                        subresource_range: range,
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
                        image: dst_image,
                        subresource_range: range,
                    },
                ];
                unsafe {
                    (dfns.cmd_pipeline_barrier)(
                        cmd,
                        src_stage | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0,
                        0,
                        ptr::null(),
                        0,
                        ptr::null(),
                        2,
                        barriers.as_ptr(),
                    );
                }
                let blit = VkImageBlit {
                    src_subresource: VkImageSubresourceLayers {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    src_offsets: [
                        VkOffset3D { x: 0, y: 0, z: 0 },
                        VkOffset3D {
                            x: s.width as i32,
                            y: s.height as i32,
                            z: 1,
                        },
                    ],
                    dst_subresource: VkImageSubresourceLayers {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    dst_offsets: [
                        VkOffset3D { x: 0, y: 0, z: 0 },
                        VkOffset3D {
                            x: dst_extent.0 as i32,
                            y: dst_extent.1 as i32,
                            z: 1,
                        },
                    ],
                };
                unsafe {
                    (self.blit_fns.cmd_blit_image)(
                        cmd,
                        s.image,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        dst_image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        1,
                        &blit,
                        VK_FILTER_LINEAR,
                    );
                }
                let restore_src = VkImageMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                    dst_access_mask: src_access,
                    old_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    new_layout: s.current_layout,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    image: s.image,
                    subresource_range: range,
                };
                unsafe {
                    (dfns.cmd_pipeline_barrier)(
                        cmd,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        src_stage,
                        0,
                        0,
                        ptr::null(),
                        0,
                        ptr::null(),
                        1,
                        &restore_src,
                    );
                }
                self.blit_count += 1;
                (
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT,
                )
            } else {
                // Graphics textured-quad fallback when driver swapchain does not allow BLIT_DST.
                let recreate_quad = match &self.quad_pipeline {
                    None => true,
                    Some(p) => p.format != dst_format,
                };
                if recreate_quad {
                    if let Some(old_q) = self.quad_pipeline.take() {
                        old_q.destroy_raw(
                            dev,
                            dfns.destroy_pipeline,
                            dfns.destroy_pipeline_layout,
                            &self.blit_fns,
                        );
                    }
                    self.quad_pipeline = Some(BlitQuadPipeline::create(
                        vk_dev,
                        &self.blit_fns,
                        dst_format,
                    )?);
                }
                let qp = self.quad_pipeline.as_ref().expect("quad pipeline");
                let pool_size = VkDescriptorPoolSize {
                    ty: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    descriptor_count: 1,
                };
                let pool_info = VkDescriptorPoolCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    max_sets: 1,
                    pool_size_count: 1,
                    p_pool_sizes: &pool_size,
                };
                let mut pool = 0u64;
                let res = unsafe {
                    (self.blit_fns.create_desc_pool)(dev, &pool_info, ptr::null(), &mut pool)
                };
                if res != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::wsi_presenter",
                        format!("vkCreateDescriptorPool(blit fallback) failed: {res}"),
                    ));
                }
                self.slot_desc_pools[slot_index] = pool;
                let alloc_set = VkDescriptorSetAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    descriptor_pool: pool,
                    descriptor_set_count: 1,
                    p_set_layouts: &qp.desc_layout,
                };
                let mut dset = 0u64;
                let res = unsafe { (self.blit_fns.alloc_desc_sets)(dev, &alloc_set, &mut dset) };
                if res != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::wsi_presenter",
                        format!("vkAllocateDescriptorSets(blit fallback) failed: {res}"),
                    ));
                }
                let img_info = VkDescriptorImageInfo {
                    sampler: qp.sampler,
                    image_view: s.view,
                    image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                };
                let write = VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: dset,
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    p_image_info: &img_info,
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                };
                unsafe {
                    (self.blit_fns.update_desc_sets)(dev, 1, &write, 0, ptr::null());
                }

                let (src_stage, src_access) = layout_barrier_params(s.current_layout);
                let barriers = [
                    VkImageMemoryBarrier {
                        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        p_next: ptr::null(),
                        src_access_mask: src_access,
                        dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                        old_layout: s.current_layout,
                        new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        image: s.image,
                        subresource_range: range,
                    },
                    VkImageMemoryBarrier {
                        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        p_next: ptr::null(),
                        src_access_mask: 0,
                        dst_access_mask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                        old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                        new_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        image: dst_image,
                        subresource_range: range,
                    },
                ];
                unsafe {
                    (dfns.cmd_pipeline_barrier)(
                        cmd,
                        src_stage | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT_LOCAL
                            | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                        0,
                        0,
                        ptr::null(),
                        0,
                        ptr::null(),
                        2,
                        barriers.as_ptr(),
                    );
                }
                let att = VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: dst_view,
                    image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    resolve_mode: 0,
                    resolve_image_view: VK_NULL_HANDLE,
                    resolve_image_layout: 0,
                    load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: VkClearValue {
                        color: VkClearColorValue {
                            float32: [0.0, 0.0, 0.0, 1.0],
                        },
                    },
                };
                let ren = VkRenderingInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                    p_next: ptr::null(),
                    flags: 0,
                    render_area: VkRect2D {
                        offset: [0, 0],
                        extent: [dst_extent.0, dst_extent.1],
                    },
                    layer_count: 1,
                    view_mask: 0,
                    color_attachment_count: 1,
                    p_color_attachments: &att,
                    p_depth_attachment: ptr::null(),
                    p_stencil_attachment: ptr::null(),
                };
                let vp = VkViewport {
                    x: 0.0,
                    y: 0.0,
                    width: dst_extent.0 as f32,
                    height: dst_extent.1 as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                let sc = VkRect2D {
                    offset: [0, 0],
                    extent: [dst_extent.0, dst_extent.1],
                };
                unsafe {
                    (dfns.cmd_begin_rendering)(cmd, &ren);
                    (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, qp.pipeline);
                    (dfns.cmd_set_viewport)(cmd, 0, 1, &vp);
                    (dfns.cmd_set_scissor)(cmd, 0, 1, &sc);
                    (self.blit_fns.cmd_bind_desc_sets)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                        qp.layout,
                        0,
                        1,
                        &dset,
                        0,
                        ptr::null(),
                    );
                    (dfns.cmd_draw)(cmd, 3, 1, 0, 0);
                    (dfns.cmd_end_rendering)(cmd);
                }
                let restore_src = VkImageMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_SHADER_READ_BIT,
                    dst_access_mask: src_access,
                    old_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    new_layout: s.current_layout,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    image: s.image,
                    subresource_range: range,
                };
                unsafe {
                    (dfns.cmd_pipeline_barrier)(
                        cmd,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT_LOCAL,
                        src_stage,
                        0,
                        0,
                        ptr::null(),
                        0,
                        ptr::null(),
                        1,
                        &restore_src,
                    );
                }
                self.graphics_fallback_count += 1;
                (
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                )
            }
        } else {
            // No rendered frame attached yet (initial/uninitialized backbuffer): clean clear.
            let to_color = VkImageMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: 0,
                dst_access_mask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image: dst_image,
                subresource_range: range,
            };
            unsafe {
                (dfns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    1,
                    &to_color,
                );
            }
            let att = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: dst_view,
                image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                resolve_mode: 0,
                resolve_image_view: VK_NULL_HANDLE,
                resolve_image_layout: 0,
                load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                clear_value: VkClearValue {
                    color: VkClearColorValue {
                        float32: [0.04, 0.06, 0.11, 1.0],
                    },
                },
            };
            let ren = VkRenderingInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                render_area: VkRect2D {
                    offset: [0, 0],
                    extent: [dst_extent.0, dst_extent.1],
                },
                layer_count: 1,
                view_mask: 0,
                color_attachment_count: 1,
                p_color_attachments: &att,
                p_depth_attachment: ptr::null(),
                p_stencil_attachment: ptr::null(),
            };
            unsafe {
                (dfns.cmd_begin_rendering)(cmd, &ren);
                (dfns.cmd_end_rendering)(cmd);
            }
            (
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            )
        };

        let (cur_layout, cur_stage, cur_access) = dst_layout_after_write;
        if let Some(rb) = rb_buffer {
            if cur_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL {
                let to_src = VkImageMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: cur_access,
                    dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                    old_layout: cur_layout,
                    new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    image: dst_image,
                    subresource_range: range,
                };
                unsafe {
                    (dfns.cmd_pipeline_barrier)(
                        cmd,
                        cur_stage,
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
            }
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
                image_offset: [0, 0, 0],
                image_extent: [dst_extent.0, dst_extent.1, 1],
            };
            unsafe {
                (dfns.cmd_copy_image_to_buffer)(
                    cmd,
                    dst_image,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    rb,
                    1,
                    &region,
                );
            }
            let to_final = VkImageMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                old_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                new_layout: dst_final_layout,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image: dst_image,
                subresource_range: range,
            };
            let dst_stage = if dst_final_layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR {
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_HOST_BIT
            } else {
                VK_PIPELINE_STAGE_HOST_BIT
            };
            unsafe {
                (dfns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    dst_stage,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    1,
                    &to_final,
                );
            }
        } else if cur_layout != dst_final_layout {
            let to_final = VkImageMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: cur_access,
                dst_access_mask: 0,
                old_layout: cur_layout,
                new_layout: dst_final_layout,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image: dst_image,
                subresource_range: range,
            };
            unsafe {
                (dfns.cmd_pipeline_barrier)(
                    cmd,
                    cur_stage,
                    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                    0,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    1,
                    &to_final,
                );
            }
        }

        let res = unsafe { (dfns.end_command_buffer)(cmd) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::wsi_presenter",
                format!("vkEndCommandBuffer(present) failed: {res}"),
            ));
        }
        Ok(())
    }

    /// Blits (or clears if uninitialized) `src` onto the active Vulkan swapchain image and presents.
    pub fn present_vk_image(
        &mut self,
        vk_dev: &VulkanDevice,
        src: Option<LiveSwapchainSourceImage>,
        capture_rgba8: bool,
    ) -> Result<(SwapchainPresentOutcome, Option<CapturedSwapchainRgba8>), AlError> {
        let _ = self.poll_window_events();
        if self.is_headless_fallback {
            #[cfg(target_os = "linux")]
            if let Some((hwnd, ref bridge)) = self.headless_hwnd_bridge {
                if os_window::query_win32_client_extent(hwnd) == Some((0, 0)) {
                    self.minimized = true;
                    return Ok((SwapchainPresentOutcome::Minimized, None));
                }
                if let Some((w, h)) =
                    os_window::take_virtual_hwnd_extent_if_dirty(hwnd, Some(bridge))
                {
                    let _ = self.resize(vk_dev, w, h)?;
                }
            }
            if self.minimized || self.logical_w == 0 || self.logical_h == 0 {
                return Ok((SwapchainPresentOutcome::Minimized, None));
            }
        } else {
            if let Some(ref mut win) = self.native_win {
                win.sync_pending_resize();
            }
            if self.active_sc.is_none() || self.logical_w == 0 || self.logical_h == 0 {
                return Ok((SwapchainPresentOutcome::Minimized, None));
            }
            if let Some(ref win) = self.native_win {
                let (cw, ch) = win.client_extent();
                if cw == 0 || ch == 0 {
                    self.minimized = true;
                    return Ok((SwapchainPresentOutcome::Minimized, None));
                }
                self.minimized = false;
                if self
                    .active_sc
                    .as_ref()
                    .is_some_and(|sc| sc.extent != (cw, ch))
                {
                    let _ = self.resize(vk_dev, cw, ch)?;
                }
            } else if self.minimized {
                return Ok((SwapchainPresentOutcome::Minimized, None));
            }
        }

        let dfns = vk_dev.device_fns();
        let dev = vk_dev.vk_device();
        let slot_index = self.slot_idx;

        if self.is_headless_fallback {
            if self.headless_image == VK_NULL_HANDLE {
                let (w, h) = (self.logical_w.max(1), self.logical_h.max(1));
                let _ = self.resize(vk_dev, w, h)?;
            }
            let (w, h) = self.headless_extent;
            let in_flight = self.slots[slot_index].in_flight;
            let cmd = self.slots[slot_index].cmd;
            unsafe {
                let _ = (dfns.wait_for_fences)(dev, 1, &in_flight, VK_TRUE, u64::MAX);
                if self.slot_desc_pools[slot_index] != 0 {
                    (self.blit_fns.destroy_desc_pool)(
                        dev,
                        self.slot_desc_pools[slot_index],
                        ptr::null(),
                    );
                    self.slot_desc_pools[slot_index] = 0;
                }
            }
            let rb = if capture_rgba8 {
                let byte_len = u64::from(w) * u64::from(h) * 4;
                Some(vk_dev.create_buffer_with_memory(
                    byte_len,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                        | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                        | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                )?)
            } else {
                None
            };
            let headless_fmt = if self.prefer_srgb {
                VK_FORMAT_R8G8B8A8_SRGB
            } else {
                VK_FORMAT_R8G8B8A8_UNORM
            };
            if let Err(e) = self.record_present_commands(
                vk_dev,
                cmd,
                self.headless_image,
                self.headless_view,
                headless_fmt,
                (w, h),
                true,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                src.as_ref(),
                rb.map(|(b, _)| b),
                slot_index,
            ) {
                if let Some((rb_buf, rb_mem)) = rb {
                    unsafe {
                        (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
                        (dfns.free_memory)(dev, rb_mem, ptr::null());
                    }
                }
                return Err(e);
            }
            // Spec: reset fence only after all fallible allocation/recording succeeds so a
            // failed frame cannot leave `in_flight` unsignaled and deadlock the next frame.
            let rres = unsafe { (dfns.reset_fences)(dev, 1, &in_flight) };
            if rres != VK_SUCCESS {
                if let Some((rb_buf, rb_mem)) = rb {
                    unsafe {
                        (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
                        (dfns.free_memory)(dev, rb_mem, ptr::null());
                    }
                }
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    format!("vkResetFences(headless swapchain) failed: {rres}"),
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
            let sres =
                unsafe { (dfns.queue_submit)(vk_dev.graphics_queue(), 1, &submit, in_flight) };
            let cap = if let Some((rb_buf, rb_mem)) = rb {
                if sres == VK_SUCCESS {
                    unsafe {
                        let _ = (dfns.wait_for_fences)(dev, 1, &in_flight, VK_TRUE, u64::MAX);
                    }
                }
                let raw = unsafe { readback_host_vec(vk_dev, rb_mem, (w * h * 4) as usize) };
                unsafe {
                    (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
                    (dfns.free_memory)(dev, rb_mem, ptr::null());
                }
                if sres != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::wsi_presenter",
                        format!("vkQueueSubmit(headless swapchain) failed: {sres}"),
                    ));
                }
                Some((raw?, w, h))
            } else {
                if sres != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::wsi_presenter",
                        format!("vkQueueSubmit(headless swapchain) failed: {sres}"),
                    ));
                }
                None
            };
            self.frames_presented += 1;
            self.slot_idx = (self.slot_idx + 1) % self.slots.len();
            return Ok((SwapchainPresentOutcome::Presented, cap));
        }

        let mut recreated = false;
        for attempt in 0..3 {
            let in_flight = self.slots[slot_index].in_flight;
            let image_available = self.slots[slot_index].image_available;
            let cmd = self.slots[slot_index].cmd;
            unsafe {
                let wres = (dfns.wait_for_fences)(dev, 1, &in_flight, VK_TRUE, u64::MAX);
                if wres != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::wsi_presenter",
                        format!("vkWaitForFences(swapchain) failed: {wres}"),
                    ));
                }
                if self.slot_desc_pools[slot_index] != 0 {
                    (self.blit_fns.destroy_desc_pool)(
                        dev,
                        self.slot_desc_pools[slot_index],
                        ptr::null(),
                    );
                    self.slot_desc_pools[slot_index] = 0;
                }
            }

            let sc_handle = self
                .active_sc
                .as_ref()
                .ok_or_else(|| {
                    AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::wsi_presenter",
                        "swapchain is unavailable after failed resize",
                    )
                })?
                .handle;
            let acquire_fn = self
                .sc_fns
                .as_ref()
                .expect("swapchain fns")
                .acquire_next_image;
            let mut image_index = 0u32;
            let acq_res = unsafe {
                acquire_fn(
                    dev,
                    sc_handle,
                    u64::MAX,
                    image_available,
                    VK_NULL_HANDLE,
                    &mut image_index,
                )
            };
            if acq_res == VK_ERROR_OUT_OF_DATE_KHR && attempt < 2 {
                self.out_of_date_or_suboptimal_count += 1;
                if let Some(ref mut win) = self.native_win {
                    win.sync_pending_resize();
                }
                let (cw, ch) = self
                    .native_win
                    .as_ref()
                    .map(|w| w.client_extent())
                    .unwrap_or((self.logical_w, self.logical_h));
                if cw == 0 || ch == 0 {
                    let _ = self.resize(vk_dev, 0, 0)?;
                    return Ok((SwapchainPresentOutcome::Minimized, None));
                }
                let _ = self.resize(vk_dev, cw, ch)?;
                recreated = true;
                continue;
            }
            let acq_suboptimal = acq_res == VK_SUBOPTIMAL_KHR;
            if acq_suboptimal {
                self.out_of_date_or_suboptimal_count += 1;
            } else if acq_res != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    format!("vkAcquireNextImageKHR failed: {acq_res}"),
                ));
            }

            let (sc_image, sc_view, sc_fmt, sc_extent, sc_can_blit, sc_can_src, sc_sig_sem) = {
                let sc = self.active_sc.as_ref().ok_or_else(|| {
                    AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::wsi_presenter",
                        "swapchain is unavailable during acquire",
                    )
                })?;
                let idx = image_index as usize;
                (
                    sc.images[idx],
                    sc.views[idx],
                    sc.format,
                    sc.extent,
                    sc.supports_transfer_dst && sc.supports_blit_dst,
                    sc.supports_transfer_src,
                    sc.render_finished[idx],
                )
            };
            let rb = if capture_rgba8 && sc_can_src {
                let byte_len = u64::from(sc_extent.0) * u64::from(sc_extent.1) * 4;
                Some(vk_dev.create_buffer_with_memory(
                    byte_len,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                        | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                        | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                )?)
            } else {
                None
            };

            if let Err(e) = self.record_present_commands(
                vk_dev,
                cmd,
                sc_image,
                sc_view,
                sc_fmt,
                sc_extent,
                sc_can_blit,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                src.as_ref(),
                rb.map(|(b, _)| b),
                slot_index,
            ) {
                if let Some((rb_buf, rb_mem)) = rb {
                    unsafe {
                        (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
                        (dfns.free_memory)(dev, rb_mem, ptr::null());
                    }
                }
                return Err(e);
            }

            // Spec: reset fence immediately before vkQueueSubmit so failed allocation/recording
            // cannot leave `in_flight` unsignaled and deadlock the next present.
            let rres = unsafe { (dfns.reset_fences)(dev, 1, &in_flight) };
            if rres != VK_SUCCESS {
                if let Some((rb_buf, rb_mem)) = rb {
                    unsafe {
                        (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
                        (dfns.free_memory)(dev, rb_mem, ptr::null());
                    }
                }
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    format!("vkResetFences(swapchain) failed: {rres}"),
                ));
            }

            let wait_stage =
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            let submit = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: ptr::null(),
                wait_semaphore_count: 1,
                p_wait_semaphores: &image_available,
                p_wait_dst_stage_mask: &wait_stage,
                command_buffer_count: 1,
                p_command_buffers: &cmd,
                signal_semaphore_count: 1,
                p_signal_semaphores: &sc_sig_sem,
            };
            let sres =
                unsafe { (dfns.queue_submit)(vk_dev.graphics_queue(), 1, &submit, in_flight) };
            let cap = if let Some((rb_buf, rb_mem)) = rb {
                if sres == VK_SUCCESS {
                    unsafe {
                        let _ = (dfns.wait_for_fences)(dev, 1, &in_flight, VK_TRUE, u64::MAX);
                    }
                }
                let mut raw = unsafe {
                    readback_host_vec(vk_dev, rb_mem, (sc_extent.0 * sc_extent.1 * 4) as usize)
                };
                unsafe {
                    (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
                    (dfns.free_memory)(dev, rb_mem, ptr::null());
                }
                if sres != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::wsi_presenter",
                        format!("vkQueueSubmit(swapchain capture) failed: {sres}"),
                    ));
                }
                if let Ok(ref mut pixels) = raw {
                    convert_captured_to_rgba8(pixels, sc_fmt);
                }
                Some((raw?, sc_extent.0, sc_extent.1))
            } else {
                if sres != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::wsi_presenter",
                        format!("vkQueueSubmit(swapchain) failed: {sres}"),
                    ));
                }
                None
            };

            let present_fn = self.sc_fns.as_ref().expect("swapchain fns").queue_present;
            let present_info = VkPresentInfoKHR {
                s_type: VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                p_next: ptr::null(),
                wait_semaphore_count: 1,
                p_wait_semaphores: &sc_sig_sem,
                swapchain_count: 1,
                p_swapchains: &sc_handle,
                p_image_indices: &image_index,
                p_results: ptr::null_mut(),
            };
            let pres = unsafe { present_fn(vk_dev.graphics_queue(), &present_info) };
            let pres_needs_recreate = matches!(pres, VK_ERROR_OUT_OF_DATE_KHR | VK_SUBOPTIMAL_KHR);
            if pres_needs_recreate {
                self.out_of_date_or_suboptimal_count += 1;
            }
            if pres_needs_recreate || acq_suboptimal {
                if let Some(ref mut win) = self.native_win {
                    win.sync_pending_resize();
                }
                let (cw, ch) = self
                    .native_win
                    .as_ref()
                    .map(|w| w.client_extent())
                    .unwrap_or(sc_extent);
                if cw == 0 || ch == 0 {
                    let _ = self.resize(vk_dev, 0, 0)?;
                } else {
                    let _ = self.resize(vk_dev, cw, ch)?;
                    recreated = true;
                }
            } else if pres != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::wsi_presenter",
                    format!("vkQueuePresentKHR failed: {pres}"),
                ));
            }

            self.frames_presented += 1;
            self.slot_idx = (self.slot_idx + 1) % self.slots.len();
            return Ok((
                if recreated {
                    SwapchainPresentOutcome::Recreated
                } else {
                    SwapchainPresentOutcome::Presented
                },
                cap,
            ));
        }

        Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::wsi_presenter",
            "swapchain present exceeded retry budget after OUT_OF_DATE",
        ))
    }

    /// Computes the remaining DXGI `Present(sync_interval, flags)` vblank wait duration
    /// and advances the swapchain's pacing anchor.
    ///
    /// Per DXGI semantics:
    /// - `sync_interval == 0` disables vblank pacing and returns `Duration::ZERO`.
    /// - `sync_interval` in `1..=4` synchronizes to `sync_interval` 60 Hz vblanks
    ///   (`16.666667 ms` per interval).
    /// - If the underlying Vulkan present already blocked for at least the target
    ///   interval (for example hardware `VK_PRESENT_MODE_FIFO_KHR`), the remaining wait
    ///   is `Duration::ZERO`, avoiding double-waiting.
    ///
    /// Callers holding a mutex around `LiveVkSwapchain` should drop the lock before
    /// sleeping for the returned duration.
    pub fn compute_sync_interval_wait(&mut self, sync_interval: u32) -> Duration {
        self.compute_sync_interval_wait_at(sync_interval, Instant::now())
    }

    fn compute_sync_interval_wait_at(&mut self, sync_interval: u32, now: Instant) -> Duration {
        if sync_interval == 0 {
            self.last_sync_present_at = None;
            return Duration::ZERO;
        }
        let intervals = u64::from(sync_interval.min(4));
        let target = Duration::from_nanos(DXGI_VBLANK_PERIOD_NS.saturating_mul(intervals));
        match self.last_sync_present_at {
            None => {
                self.last_sync_present_at = Some(now);
                Duration::ZERO
            }
            Some(prev) => {
                let elapsed = now.saturating_duration_since(prev);
                if elapsed < target {
                    let wait = target - elapsed;
                    self.last_sync_present_at = Some(now + wait);
                    wait
                } else {
                    self.last_sync_present_at = Some(now);
                    Duration::ZERO
                }
            }
        }
    }

    #[must_use]
    pub fn metrics(&self) -> LiveSwapchainMetrics {
        LiveSwapchainMetrics {
            wsi_platform: self.wsi_platform,
            is_headless_fallback: self.is_headless_fallback,
            is_minimized: self.minimized,
            should_close: self.should_close,
            width: self.logical_w,
            height: self.logical_h,
            swapchain_format: self.active_sc.as_ref().map_or(
                if self.prefer_srgb {
                    VK_FORMAT_R8G8B8A8_SRGB
                } else {
                    VK_FORMAT_R8G8B8A8_UNORM
                },
                |sc| sc.format,
            ),
            present_mode: self
                .active_sc
                .as_ref()
                .map_or(PresentMode::Fifo, |sc| sc.present_mode),
            swapchain_image_count: self
                .active_sc
                .as_ref()
                .map_or(self.slots.len(), |sc| sc.images.len()),
            frames_presented: self.frames_presented,
            swapchain_recreate_count: self.swapchain_recreate_count,
            out_of_date_or_suboptimal_count: self.out_of_date_or_suboptimal_count,
            zero_extent_resize_survivals: self.zero_extent_resize_survivals,
            blit_count: self.blit_count,
            graphics_fallback_count: self.graphics_fallback_count,
        }
    }

    fn cleanup_all(&mut self) {
        if self.cleaned_up {
            return;
        }
        self.cleaned_up = true;
        let dev = self.cleanup.vk_dev;
        unsafe {
            let _ = (self.cleanup.device_wait_idle)(dev);
        }
        if let Some(qp) = self.quad_pipeline.take() {
            qp.destroy_raw(
                dev,
                self.cleanup.destroy_pipeline,
                self.cleanup.destroy_pipeline_layout,
                &self.blit_fns,
            );
        }
        for pool in self.slot_desc_pools.drain(..) {
            if pool != 0 {
                unsafe {
                    (self.blit_fns.destroy_desc_pool)(dev, pool, ptr::null());
                }
            }
        }
        for slot in self.slots.drain(..) {
            unsafe {
                if !slot.cmd.is_null() {
                    (self.cleanup.free_command_buffers)(dev, self.cleanup.cmd_pool, 1, &slot.cmd);
                }
                if slot.image_available != VK_NULL_HANDLE {
                    (self.cleanup.destroy_semaphore)(dev, slot.image_available, ptr::null());
                }
                if slot.in_flight != VK_NULL_HANDLE {
                    (self.cleanup.destroy_fence)(dev, slot.in_flight, ptr::null());
                }
            }
        }
        if let Some(mut sc) = self.active_sc.take() {
            for view in sc.views.drain(..) {
                if view != VK_NULL_HANDLE {
                    unsafe { (self.cleanup.destroy_image_view)(dev, view, ptr::null()) };
                }
            }
            for sem in sc.render_finished.drain(..) {
                if sem != VK_NULL_HANDLE {
                    unsafe { (self.cleanup.destroy_semaphore)(dev, sem, ptr::null()) };
                }
            }
            if let Some(ref sc_api) = self.sc_fns {
                if sc.handle != VK_NULL_HANDLE {
                    unsafe { (sc_api.destroy_swapchain)(dev, sc.handle, ptr::null()) };
                }
            }
        }
        self.destroy_headless_target();
        if self.surface != VK_NULL_HANDLE {
            if let Some(ref sfns) = self.surface_fns {
                unsafe { (sfns.destroy_surface)(self.cleanup.vk_inst, self.surface, ptr::null()) };
            }
            self.surface = VK_NULL_HANDLE;
        }
        // Destroy native display/window handles only after vkDestroySurfaceKHR completes.
        self.native_win = None;
    }

    pub fn destroy(&mut self) {
        self.cleanup_all();
    }
}

impl Drop for LiveVkSwapchain {
    fn drop(&mut self) {
        self.cleanup_all();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn resize_prefers_requested_extent_until_the_window_reacts() {
        use super::effective_resize_extent as pick;
        // Wayland: the client extent has not changed yet, so the requested size wins.
        assert_eq!(pick((512, 512), (512, 512), (800, 600)), (800, 600));
        // The compositor or user resized the window since the last recreate: the client extent wins.
        assert_eq!(pick((1024, 768), (512, 512), (800, 600)), (1024, 768));
        // The window already follows the request (X11, Win32, or the configure event arrived).
        assert_eq!(pick((800, 600), (512, 512), (800, 600)), (800, 600));
        // A zero client extent is never used.
        assert_eq!(pick((0, 0), (512, 512), (640, 480)), (640, 480));
    }

    #[test]
    fn pointer_events_become_win32_mouse_messages() {
        let mut m = super::MouseState::default();
        m.motion(100 << 8, (50 << 8) + 128);
        m.button(0x111, true);
        m.button(0x111, false);
        m.axis_discrete(0, -1);
        m.axis(0, -10 << 8);
        m.axis(0, 10 << 8);
        m.button(0x999, true);
        assert_eq!(
            m.pending,
            vec![
                (0x0200, 0, 100, 50),
                (0x0204, 2, 100, 50),
                (0x0205, 0, 100, 50),
                (0x020A, 120 << 16, 100, 50),
                (0x020A, 0xFF88 << 16, 100, 50),
            ]
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn wayland_scroll_preserves_key_and_pointer_order_in_one_dispatch() {
        let mut order = InputOrder::default();
        order.before_pointer(0, 0); // motion
        order.before_pointer(1, 1); // wheel after Ctrl-down
        order.before_pointer(1, 2); // paired axis, no new message
        order.before_pointer(2, 2); // wheel after Ctrl-up
        let mut delivered = Vec::new();
        order.dispatch(
            &["down", "up", "next"],
            &["motion", "wheel", "smooth"],
            |mouse, keys| {
                delivered.extend_from_slice(mouse);
                delivered.extend_from_slice(keys);
            },
        );
        assert_eq!(
            delivered,
            ["motion", "down", "wheel", "up", "smooth", "next"]
        );
    }

    #[test]
    fn wayland_scroll_pairs_discrete_events_on_each_axis() {
        let mut m = MouseState::default();
        m.set_position_px(37, 26);
        m.sync_buttons(MK_LBUTTON);
        m.axis_discrete(1, 2);
        m.axis_discrete(0, 1);
        m.axis(0, 10 << 8);
        m.axis(1, 20 << 8);
        m.axis_discrete(1, -1);
        m.axis(0, -5 << 8);
        m.axis(1, -10 << 8);
        assert_eq!(
            m.pending,
            [
                (0x020E, (240 << 16) | MK_LBUTTON, 37, 26),
                (0x020A, (0xFF88 << 16) | MK_LBUTTON, 37, 26),
                (0x020E, (0xFF88 << 16) | MK_LBUTTON, 37, 26),
                (0x020A, (60 << 16) | MK_LBUTTON, 37, 26),
            ]
        );
    }

    #[test]
    fn wayland_scroll_preserves_small_horizontal_deltas_and_ignores_unknown_axes() {
        let mut m = MouseState::default();
        m.axis_discrete(u32::MAX, 1);
        m.axis(u32::MAX, 10 << 8);
        m.axis_discrete(0, -1);
        m.axis(1, 5 << 8);
        m.axis(0, -10 << 8);
        for value in [16, 16, 16, 16, -16, -16, -16, -16] {
            m.axis(1, value);
        }
        let deltas: Vec<_> = m
            .pending()
            .iter()
            .map(|&(msg, wparam, _, _)| (msg, (wparam >> 16) as i16))
            .collect();
        assert_eq!(
            deltas,
            [
                (0x020A, 120),
                (0x020E, 60),
                (0x020E, 1),
                (0x020E, 1),
                (0x020E, 1),
                (0x020E, -1),
                (0x020E, -1),
                (0x020E, -1)
            ]
        );
    }

    #[test]
    fn wayland_scroll_combines_effective_modifiers_with_held_buttons() {
        let mut m = MouseState::default();
        m.sync_buttons(MK_LBUTTON);
        m.set_wayland_modifiers(4, 0, 0);
        m.axis_discrete(1, 1);
        m.axis(1, 10 << 8);
        m.set_wayland_modifiers(0, 1, 0);
        m.axis(1, -5 << 8);
        m.set_wayland_modifiers(2, 1, 4);
        m.axis(1, 5 << 8);
        m.set_wayland_modifiers(0, 0, 0);
        m.axis(1, 5 << 8);
        assert_eq!(
            m.pending,
            [
                (0x020E, (120 << 16) | MK_LBUTTON | MK_CONTROL, 0, 0),
                (0x020E, (0xFFC4 << 16) | MK_LBUTTON | MK_SHIFT, 0, 0),
                (
                    0x020E,
                    (60 << 16) | MK_LBUTTON | MK_SHIFT | MK_CONTROL,
                    0,
                    0
                ),
                (0x020E, (60 << 16) | MK_LBUTTON, 0, 0),
            ]
        );
    }

    #[test]
    fn wayland_scroll_splits_large_horizontal_motion_without_losing_notches() {
        for sign in [1, -1] {
            let mut m = MouseState::default();
            m.axis_discrete(1, sign * 274);
            m.axis(1, (sign * 2740) << 8);
            let deltas = |m: &mut MouseState| {
                m.take_pending()
                    .into_iter()
                    .map(|(message, wparam, _, _)| {
                        assert_eq!(message, 0x020E);
                        i32::from((wparam >> 16) as i16)
                    })
                    .collect::<Vec<_>>()
            };
            let steps = deltas(&mut m);
            assert_eq!(steps.len(), 2);
            assert!(steps.iter().all(|d| d % 120 == 0));
            assert_eq!(steps.iter().sum::<i32>(), sign * 274 * 120);
            m.axis(1, (sign * 2731) << 8);
            let motion = deltas(&mut m);
            assert_eq!(motion.len(), 2);
            assert_eq!(motion.iter().sum::<i32>(), sign * 2731 * 12);
        }
    }

    #[test]
    fn wayland_scroll_bounds_messages_for_extreme_horizontal_input() {
        for value in [i32::MIN, i32::MAX] {
            let mut m = MouseState::default();
            m.axis_discrete(1, value);
            m.axis(1, value);
            assert!((1..=16).contains(&m.take_pending().len()));
            m.axis(1, value);
            assert!((1..=16).contains(&m.take_pending().len()));
        }
    }

    use super::*;

    fn validate_spirv(words: &[u32]) {
        assert!(words.len() > 5);
        assert_eq!(words[0], 0x0723_0203);
        let mut idx = 5usize;
        while idx < words.len() {
            let wc = (words[idx] >> 16) as usize;
            assert!(wc >= 1, "zero word count at {idx}");
            assert!(idx + wc <= words.len(), "truncated instruction at {idx}");
            idx += wc;
        }
        assert_eq!(idx, words.len());
    }

    #[test]
    fn swapchain_demo_spirv_modules_have_valid_framing() {
        validate_spirv(&build_swapchain_demo_vert_spv());
        validate_spirv(&build_swapchain_demo_frag_spv());
    }

    #[test]
    fn swapchain_format_and_present_mode_negotiate_cleanly() {
        let fmts = [
            VkSurfaceFormatKHR {
                format: VK_FORMAT_B8G8R8A8_SRGB,
                color_space: 0,
            },
            VkSurfaceFormatKHR {
                format: VK_FORMAT_B8G8R8A8_UNORM,
                color_space: 0,
            },
        ];
        assert_eq!(
            choose_surface_format(&fmts).format,
            VK_FORMAT_B8G8R8A8_UNORM
        );
        assert_eq!(
            choose_surface_format_with_srgb(&fmts, true).format,
            VK_FORMAT_B8G8R8A8_SRGB
        );
        assert_eq!(
            choose_surface_format_with_srgb(&fmts, false).format,
            VK_FORMAT_B8G8R8A8_UNORM
        );
        let mut srgb_bgra = [0x10u8, 0x20, 0x80, 0xFF];
        convert_captured_to_rgba8(&mut srgb_bgra, VK_FORMAT_B8G8R8A8_SRGB);
        assert_eq!(srgb_bgra, [0x80, 0x20, 0x10, 0xFF]);
        assert_eq!(
            choose_present_mode(&[2, 1], PresentMode::Mailbox),
            PresentMode::Mailbox
        );
        assert_eq!(
            choose_present_mode(&[2], PresentMode::Mailbox),
            PresentMode::Fifo
        );
    }

    #[test]
    fn swapchain_headless_fallback_smoke_handles_resize_and_capture() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let out_png =
            std::env::temp_dir().join(format!("al_wsi_headless_test_{}.png", std::process::id()));
        let cfg = SwapchainDemoConfig {
            width: 320,
            height: 180,
            demo_frames: Some(6),
            target_fps: None,
            simulated_resize_sequence: vec![(2, 240, 135), (4, 320, 180)],
            capture_png_path: Some(out_png.clone()),
            force_headless: true,
            ..SwapchainDemoConfig::default()
        };
        let rep = run_swapchain_demo(&vk_dev, &cfg, None).expect("headless swapchain demo");
        assert!(rep.is_headless_fallback);
        assert_eq!(rep.frames_presented, 6);
        assert_eq!(rep.swapchain_recreate_count, 2);
        assert_eq!(rep.final_extent, (320, 180));
        assert!(rep.captured_non_black_pixels > 10_000);
        assert!(rep.gpu_frame_mean_us > 0.0 && rep.gpu_frame_p50_us > 0.0);
        assert!(rep.clean_shutdown);
        let _ = fs::remove_file(out_png);
    }

    #[test]
    fn timestamp_ticks_to_us_handles_wrap_and_non_unit_period() {
        // 1 ns period (e.g. NVIDIA): 75_000 ticks == 75.0 us.
        let nv = timestamp_ticks_to_us(100, 75_100, 64, 1.0).expect("valid 1ns period");
        assert!((nv - 75.0).abs() < 1e-6);

        // 83.333 ns period (e.g. Intel 12 MHz timestamp clock) with 36-bit wrap-around.
        let t0 = (1u64 << 36) - 10;
        let t1 = 110; // delta = 120 ticks
        let intel = timestamp_ticks_to_us(t0, t1, 36, 83.333).expect("valid 36-bit wrap");
        assert!((intel - 9.99996).abs() < 1e-3);

        // Invalid timestamp metadata cleanly triggers CPU-submit-only fallback.
        assert_eq!(timestamp_ticks_to_us(0, 100, 0, 1.0), None);
        assert_eq!(timestamp_ticks_to_us(0, 100, 64, 0.0), None);
        assert_eq!(timestamp_ticks_to_us(0, 100, 64, f32::NAN), None);
    }

    #[test]
    fn live_vk_swapchain_handles_blit_zero_extent_minimize_and_resize() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut live = LiveVkSwapchain::create(
            &vk_dev,
            &LiveSwapchainConfig {
                target: SwapchainSurfaceTarget::ManagedOsOrHeadless {
                    title: "LiveVkSwapchain Unit Smoke".to_owned(),
                    force_headless: true,
                },
                width: 160,
                height: 90,
                buffer_count: 3,
                preferred_present_mode: PresentMode::Fifo,
            },
        )
        .expect("create LiveVkSwapchain");
        let (out0, cap0) = live
            .present_vk_image(&vk_dev, None, true)
            .expect("present empty");
        assert_eq!(out0, SwapchainPresentOutcome::Presented);
        assert_eq!(cap0.as_ref().map(|c| (c.1, c.2)), Some((160, 90)));

        // Minimized 0x0 resize survival -> no crash and clean restore.
        let min_rec = live.resize(&vk_dev, 0, 0).expect("0x0 resize");
        assert!(!min_rec);
        let (out_min, _) = live
            .present_vk_image(&vk_dev, None, false)
            .expect("present while minimized");
        assert_eq!(out_min, SwapchainPresentOutcome::Minimized);

        let rec = live.resize(&vk_dev, 240, 135).expect("restore 240x135");
        assert!(rec);
        let (out1, cap1) = live
            .present_vk_image(&vk_dev, None, true)
            .expect("present after restore");
        assert_eq!(out1, SwapchainPresentOutcome::Presented);
        assert_eq!(cap1.as_ref().map(|c| (c.1, c.2)), Some((240, 135)));
        let m = live.metrics();
        assert_eq!(m.zero_extent_resize_survivals, 1);
        assert_eq!(m.frames_presented, 2);
        assert_eq!(m.swapchain_recreate_count, 1);
        live.destroy();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_virtual_hwnd_lifecycle_minimizes_syncs_title_and_dedups_close() {
        let hwnd = 0xff00_574c_9001;
        register_linux_virtual_hwnd(hwnd, "Initial Title", 640, 360, true);
        assert_eq!(query_external_hwnd_client_extent(hwnd), Some((640, 360)));

        update_linux_virtual_hwnd_title(hwnd, "Updated Title");
        assert_eq!(
            os_window::take_virtual_hwnd_title_if_dirty(hwnd, None),
            Some("Updated Title".to_owned())
        );
        assert_eq!(
            os_window::take_virtual_hwnd_title_if_dirty(hwnd, None),
            None
        );

        update_linux_virtual_hwnd_extent(hwnd, 0, 0);
        assert_eq!(query_external_hwnd_client_extent(hwnd), Some((0, 0)));

        post_close_to_linux_virtual_hwnd(hwnd);
        let evs = drain_linux_virtual_hwnd_events(hwnd);
        assert_eq!(evs, vec![VirtualWindowEvent::CloseRequested]);
        assert!(drain_linux_virtual_hwnd_events(hwnd).is_empty());

        unregister_linux_virtual_hwnd(hwnd);
        assert_eq!(query_external_hwnd_client_extent(hwnd), None);
    }

    #[test]
    fn live_vk_swapchain_external_hwnd_falls_back_cleanly_to_headless() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let synthetic_hwnd = 0xDEAD_BEEF_1740;
        let mut live = LiveVkSwapchain::create(
            &vk_dev,
            &LiveSwapchainConfig {
                target: SwapchainSurfaceTarget::ExternalWin32Hwnd(synthetic_hwnd),
                width: 192,
                height: 108,
                buffer_count: 3,
                preferred_present_mode: PresentMode::Fifo,
            },
        )
        .expect("external synthetic hwnd falls back cleanly to headless");
        let m0 = live.metrics();
        assert_eq!(m0.wsi_platform, WsiPlatform::Headless);
        assert!(m0.is_headless_fallback);
        assert_eq!((m0.width, m0.height), (192, 108));

        let (out0, cap0) = live
            .present_vk_image(&vk_dev, None, true)
            .expect("present headless external hwnd");
        assert_eq!(out0, SwapchainPresentOutcome::Presented);
        assert_eq!(cap0.as_ref().map(|c| (c.1, c.2)), Some((192, 108)));

        assert!(!live.resize(&vk_dev, 0, 0).expect("0x0 minimize"));
        assert_eq!(
            live.present_vk_image(&vk_dev, None, false)
                .expect("present while minimized")
                .0,
            SwapchainPresentOutcome::Minimized
        );
        assert!(live.resize(&vk_dev, 320, 180).expect("restore 320x180"));
        assert_eq!(
            live.present_vk_image(&vk_dev, None, true)
                .expect("present after restore")
                .1
                .as_ref()
                .map(|c| (c.1, c.2)),
            Some((320, 180))
        );
        live.destroy();
    }

    #[test]
    fn live_vk_swapchain_sync_interval_vblank_pacing() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut live = LiveVkSwapchain::create(
            &vk_dev,
            &LiveSwapchainConfig {
                target: SwapchainSurfaceTarget::ExternalWin32Hwnd(0xDEAD_BEEF_3680),
                width: 128,
                height: 72,
                buffer_count: 3,
                preferred_present_mode: PresentMode::Mailbox,
            },
        )
        .expect("create headless swapchain for sync_interval test");

        let t0 = Instant::now();
        let one_vblank = Duration::from_nanos(DXGI_VBLANK_PERIOD_NS);

        // sync_interval == 0 is uncapped and returns zero wait.
        assert_eq!(live.compute_sync_interval_wait_at(0, t0), Duration::ZERO);

        // First paced present establishes the vblank anchor with zero wait.
        assert_eq!(live.compute_sync_interval_wait_at(1, t0), Duration::ZERO);

        // Fast Mailbox/Lavapipe present (2 ms elapsed) sleeps the remaining ~14.67 ms.
        let t1 = t0 + Duration::from_millis(2);
        let w1 = live.compute_sync_interval_wait_at(1, t1);
        assert_eq!(w1, one_vblank - Duration::from_millis(2));

        // Hardware FIFO present that already blocked >= 1 vblank sleeps 0 ns (no double-wait).
        let t2 = t0 + one_vblank + Duration::from_millis(18);
        assert_eq!(live.compute_sync_interval_wait_at(1, t2), Duration::ZERO);

        // sync_interval == 2 targets 2 vblanks (~33.33 ms); > 4 clamps to 4 vblanks.
        let t3 = t2 + Duration::from_millis(3);
        assert_eq!(
            live.compute_sync_interval_wait_at(2, t3),
            Duration::from_nanos(DXGI_VBLANK_PERIOD_NS * 2) - Duration::from_millis(3)
        );
        let anchor3 = t2 + Duration::from_nanos(DXGI_VBLANK_PERIOD_NS * 2);
        let t4 = anchor3 + Duration::from_millis(5);
        assert_eq!(
            live.compute_sync_interval_wait_at(9, t4),
            Duration::from_nanos(DXGI_VBLANK_PERIOD_NS * 4) - Duration::from_millis(5)
        );

        // Switching back to sync_interval == 0 clears the anchor.
        assert_eq!(
            live.compute_sync_interval_wait_at(0, t4 + Duration::from_millis(1)),
            Duration::ZERO
        );
        assert_eq!(
            live.compute_sync_interval_wait_at(1, t4 + Duration::from_millis(2)),
            Duration::ZERO
        );

        live.destroy();
    }
}
