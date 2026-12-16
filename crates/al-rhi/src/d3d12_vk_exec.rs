//! Persistent multi-pass Vulkan 1.4 execution backend for D3D12 COM guests (`al-hle`).
//!
//! Manages persistent GPU-resident `VkBuffer` and `VkImage` resources, per-image live
//! `VkImageLayout` tracking, multi-mip uploads/readbacks, dynamic RTV/DSV `vkCmdBeginRendering`
//! passes, SM5->SPIR-V 1.5 descriptor set binding (`b#`/`t#`/`s#`/`u#`), graphics & compute
//! pipeline caching, indirect indexed draws, and timestamp query readback.

use crate::vulkan::{
    device_proc, VkBuffer, VkBufferCreateInfo, VkBufferImageCopy, VkClearColorValue, VkClearValue,
    VkCommandBuffer, VkCommandPool, VkCommandPoolCreateInfo, VkDevice, VkDeviceMemory,
    VkDeviceSize, VkFlags, VkGraphicsPipelineCreateInfo, VkImage, VkImageCreateInfo,
    VkImageMemoryBarrier, VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView,
    VkImageViewCreateInfo, VkMemoryAllocateInfo, VkMemoryRequirements, VkPipeline,
    VkPipelineColorBlendAttachmentState, VkPipelineColorBlendStateCreateInfo,
    VkPipelineDepthStencilStateCreateInfo, VkPipelineDynamicStateCreateInfo,
    VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VkPipelineMultisampleStateCreateInfo, VkPipelineRasterizationStateCreateInfo,
    VkPipelineRenderingCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPipelineVertexInputStateCreateInfo, VkPipelineViewportStateCreateInfo, VkRect2D,
    VkRenderingAttachmentInfo, VkRenderingInfo, VkResult, VkSemaphore, VkShaderModule,
    VkShaderModuleCreateInfo, VkStencilOpState, VkVertexInputAttributeDescription,
    VkVertexInputBindingDescription, VkViewport, VulkanDevice,
    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ATTACHMENT_STORE_OP_STORE, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_DYNAMIC_STATE_SCISSOR,
    VK_DYNAMIC_STATE_VIEWPORT, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
    VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL,
    VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_VIEW_TYPE_2D,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_PIPELINE_BIND_POINT_GRAPHICS,
    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_QUEUE_FAMILY_IGNORED,
    VK_SAMPLE_COUNT_1_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT,
    VK_SHARING_MODE_CONCURRENT, VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL, VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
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
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL, VK_SUCCESS, VK_VERTEX_INPUT_RATE_INSTANCE,
    VK_VERTEX_INPUT_RATE_VERTEX, VK_WHOLE_SIZE,
};
use crate::wsi_presenter::{
    CapturedSwapchainRgba8, LiveSwapchainConfig, LiveSwapchainMetrics, LiveSwapchainSourceImage,
    LiveVkSwapchain, SwapchainPresentOutcome,
};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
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
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO: u32 = 1_000_161_000;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;

const VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT: VkFlags = 0x0000_0002;
const VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT: VkFlags = 0x0000_0002;
const VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT: VkFlags = 0x0000_0001;
const VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT: VkFlags = 0x0000_0008;
const BINDLESS_DESCRIPTOR_ARRAY_CAPACITY: u32 = 128;

const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: u32 = 6;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;

const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
const VK_ATTACHMENT_LOAD_OP_LOAD: u32 = 0;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
const VK_SHADER_STAGE_ALL_GRAPHICS: VkFlags = 0x0000_001F;
const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: VkFlags = 0x0001_0000;
const VK_ACCESS_MEMORY_READ_BIT: VkFlags = 0x0000_8000;
const VK_ACCESS_MEMORY_WRITE_BIT: VkFlags = 0x0001_0000;
const VK_ACCESS_UNIFORM_READ_BIT: VkFlags = 0x0000_0008;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
const VK_ACCESS_COLOR_ATTACHMENT_READ_BIT: VkFlags = 0x0000_0080;
const VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT: VkFlags = 0x0000_0010;
const VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT: VkFlags = 0x0000_0100;

const VK_FORMAT_R32_UINT: u32 = 98;
const VK_FORMAT_R32_SFLOAT: u32 = 100;
const VK_FORMAT_R32G32B32_SFLOAT: u32 = 106;
const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;
const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;

const VK_INDEX_TYPE_UINT16: u32 = 0;
const VK_INDEX_TYPE_UINT32: u32 = 1;

const VK_POLYGON_MODE_FILL: u32 = 0;
const VK_POLYGON_MODE_LINE: u32 = 1;
const VK_CULL_MODE_NONE: VkFlags = 0;
const VK_CULL_MODE_FRONT_BIT: VkFlags = 1;
const VK_CULL_MODE_BACK_BIT: VkFlags = 2;
const VK_FRONT_FACE_COUNTER_CLOCKWISE: u32 = 0;
const VK_FRONT_FACE_CLOCKWISE: u32 = 1;

const VK_PRIMITIVE_TOPOLOGY_LINE_LIST: u32 = 1;
const VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: u32 = 2;
const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: u32 = 4;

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
struct VkDescriptorSetLayoutBindingFlagsCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    binding_count: u32,
    p_binding_flags: *const VkFlags,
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

#[repr(C)]
struct VkImageCopy {
    src_subresource: VkImageSubresourceLayers,
    src_offset: [i32; 3],
    dst_subresource: VkImageSubresourceLayers,
    dst_offset: [i32; 3],
    extent: [u32; 3],
}

#[repr(C)]
struct VkClearDepthStencilValue {
    depth: f32,
    stencil: u32,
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
type FnCmdCopyImage =
    unsafe extern "system" fn(VkCommandBuffer, VkImage, u32, VkImage, u32, u32, *const VkImageCopy);
type FnCmdClearDepthStencilImage = unsafe extern "system" fn(
    VkCommandBuffer,
    VkImage,
    u32,
    *const VkClearDepthStencilValue,
    u32,
    *const VkImageSubresourceRange,
);
type FnCmdDrawIndexedIndirect =
    unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32);
type FnCmdDrawIndirectCount = unsafe extern "system" fn(
    VkCommandBuffer,
    VkBuffer,
    VkDeviceSize,
    VkBuffer,
    VkDeviceSize,
    u32,
    u32,
);
type FnCmdDispatchIndirect = unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize);

struct D3d12VkFns {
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
    cmd_dispatch_indirect: FnCmdDispatchIndirect,
    cmd_copy_image: FnCmdCopyImage,
    cmd_clear_depth_stencil_image: FnCmdClearDepthStencilImage,
    cmd_draw_indirect: FnCmdDrawIndexedIndirect,
    cmd_draw_indexed_indirect: FnCmdDrawIndexedIndirect,
    cmd_draw_indirect_count: Option<FnCmdDrawIndirectCount>,
    cmd_draw_indexed_indirect_count: Option<FnCmdDrawIndirectCount>,
}

impl D3d12VkFns {
    unsafe fn load(vk_dev: &VulkanDevice) -> Result<Self, AlError> {
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;
        let dev = vk_dev.vk_device();
        let allow_count = vk_dev.supports_draw_indirect_count();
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
            cmd_dispatch_indirect: device_proc(gdpa, dev, b"vkCmdDispatchIndirect\0")?,
            cmd_copy_image: device_proc(gdpa, dev, b"vkCmdCopyImage\0")?,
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
        })
    }
}

/// Resource specification passed when creating/syncing a D3D12 resource inside Vulkan.
#[derive(Debug, Clone)]
pub enum D3d12ExecResourceKind {
    Buffer {
        size_bytes: u64,
        is_upload: bool,
        is_readback: bool,
    },
    Texture2D {
        width: u32,
        height: u32,
        mip_levels: u32,
        dxgi_format: u32,
        is_depth: bool,
        is_rtv: bool,
    },
}

/// `(should_close, resized_to, minimized)` tuple returned by swapchain event polling.
pub type SwapchainEventTuple = (bool, Option<(u32, u32)>, bool);

/// Execution queue family selection matching D3D12 `D3D12_COMMAND_LIST_TYPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum D3d12ExecQueueKind {
    #[default]
    Direct = 0,
    Compute = 2,
    Copy = 3,
}

/// D3D12 placed-resource heap specification (`ID3D12Device::CreateHeap`).
#[derive(Debug, Clone, Copy)]
pub struct D3d12ExecHeapSpec {
    pub id: u64,
    pub size_bytes: u64,
    pub host_visible: bool,
}

/// Resource metadata record paired with a guest D3D12 resource ID.
#[derive(Debug, Clone)]
pub struct D3d12ExecResourceSpec {
    pub id: u64,
    pub kind: D3d12ExecResourceKind,
    /// Optional placed-heap backing `(heap_id, heap_offset)` from `CreatePlacedResource`.
    pub placed_heap: Option<(u64, u64)>,
}

/// Detected shader container classification for D3D12 PSO lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D3d12ShaderContainerKind {
    DxbcSm5,
    DxilContainer,
    DxilRawBitcode,
}

/// Inspects raw D3D12 shader bytecode (`DXBC` SM5 vs `DXIL` chunk vs raw LLVM `BC\xc0\xde`).
pub fn detect_shader_container_kind(bytes: &[u8]) -> Result<D3d12ShaderContainerKind, AlError> {
    if bytes.len() >= 4 {
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic == al_shader::DXIL_LLVM_BITCODE_MAGIC {
            return Ok(D3d12ShaderContainerKind::DxilRawBitcode);
        }
    }
    if bytes.starts_with(b"DXBC") {
        let parsed = al_shader::parse_dxbc_container(bytes)?;
        if parsed.dxil_info.is_some() {
            return Ok(D3d12ShaderContainerKind::DxilContainer);
        }
        if parsed.sm5_program.is_some() {
            return Ok(D3d12ShaderContainerKind::DxbcSm5);
        }
        return Err(AlError::parse(
            "rhi::d3d12_vk_exec",
            "DXBC container has neither SHEX/SHDR nor DXIL chunk",
        ));
    }
    Err(AlError::parse(
        "rhi::d3d12_vk_exec",
        "unrecognized D3D12 shader bytecode (expected DXBC or LLVM DXIL bitcode)",
    ))
}

/// Automatically routes DXBC (`sm5_spirv`) vs DXIL (`al_shader::compile_dxil_to_spirv`)
/// into validated SPIR-V 1.5 with optional `ALSC v2` caching.
pub fn compile_shader_container_to_spirv(
    bytes: &[u8],
    shader_name: &str,
    wave_target: al_shader::WaveTarget,
    cache: Option<&al_shader::LocalShaderCache>,
    device_ids: (u32, u32, u32),
    recorder: Option<&FlightRecorder>,
) -> Result<
    (
        D3d12ShaderContainerKind,
        al_shader::CompiledDxbcShader,
        Option<al_shader::CachedShaderArtifact>,
    ),
    AlError,
> {
    let kind = detect_shader_container_kind(bytes)?;
    let (compiled, cached) = match kind {
        D3d12ShaderContainerKind::DxbcSm5 => al_shader::compile_dxbc_to_spirv(
            bytes,
            shader_name,
            wave_target,
            cache,
            device_ids,
            recorder,
        )?,
        D3d12ShaderContainerKind::DxilContainer | D3d12ShaderContainerKind::DxilRawBitcode => {
            al_shader::compile_dxil_to_spirv(
                bytes,
                shader_name,
                wave_target,
                cache,
                device_ids,
                recorder,
            )?
        }
    };
    Ok((kind, compiled, cached))
}

fn binding_kind_to_exec_code(kind: al_shader::DxbcBindingKind) -> u32 {
    match kind {
        al_shader::DxbcBindingKind::ConstantBuffer => 0,
        al_shader::DxbcBindingKind::TextureSrv => 1,
        al_shader::DxbcBindingKind::StructuredSrv => 2,
        al_shader::DxbcBindingKind::Sampler => 3,
        al_shader::DxbcBindingKind::StructuredUav => 4,
        al_shader::DxbcBindingKind::BindlessTextureArray => 5,
        al_shader::DxbcBindingKind::BindlessStorageBufferArray => 6,
        al_shader::DxbcBindingKind::BindlessSamplerArray => 7,
    }
}

/// Set 0 SPIR-V binding declaration extracted from compiled DXBC/DXIL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3d12ExecShaderBindingSpec {
    pub kind: u32, // 0=CBV, 1=TexSRV, 2=StructSRV, 3=Sampler, 4=StructUAV, 5=BindlessTexArr, 6=BindlessBufArr, 7=BindlessSamplerArr
    pub register: u32,
    pub spirv_binding: u32,
}

/// Input element layout extracted from `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
#[derive(Debug, Clone)]
pub struct D3d12ExecInputElement {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub dxgi_format: u32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    /// `0` = `D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA`,
    /// `1` = `D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA`.
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}

/// Complete graphics pipeline specification passed from `al-hle`.
#[derive(Debug, Clone)]
pub struct D3d12ExecGraphicsPsoSpec {
    pub id: u64,
    pub vs_spirv: Vec<u32>,
    pub ps_spirv: Option<Vec<u32>>,
    pub bindings: Vec<D3d12ExecShaderBindingSpec>,
    pub vs_inputs: Vec<(String, u32, u32)>,
    pub input_elements: Vec<D3d12ExecInputElement>,
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_ccw: bool,
    pub depth_bias: i32,
    pub slope_scaled_depth_bias: f32,
    pub depth_enable: bool,
    pub depth_write: bool,
    pub depth_func: u32,
    pub blend_enable: [bool; 8],
    pub src_blend: [u32; 8],
    pub dst_blend: [u32; 8],
    pub blend_op: [u32; 8],
    pub src_blend_alpha: [u32; 8],
    pub dst_blend_alpha: [u32; 8],
    pub blend_op_alpha: [u32; 8],
    pub write_mask: [u8; 8],
    pub num_rts: u32,
    pub rtv_formats: [u32; 8],
    pub dsv_format: u32,
}

/// Complete compute pipeline specification passed from `al-hle`.
#[derive(Debug, Clone)]
pub struct D3d12ExecComputePsoSpec {
    pub id: u64,
    pub cs_spirv: Vec<u32>,
    pub bindings: Vec<D3d12ExecShaderBindingSpec>,
}

impl D3d12ExecGraphicsPsoSpec {
    /// Builds a graphics PSO spec directly from raw DXBC/DXIL containers by auto-detecting
    /// SM5 vs SM6 DXIL and lowering each stage to validated SPIR-V 1.5.
    #[allow(clippy::too_many_arguments)]
    pub fn from_shader_containers(
        id: u64,
        vs_bytecode: &[u8],
        ps_bytecode: Option<&[u8]>,
        wave_target: al_shader::WaveTarget,
        input_elements: Vec<D3d12ExecInputElement>,
        fill_mode: u32,
        cull_mode: u32,
        front_ccw: bool,
        depth_bias: i32,
        slope_scaled_depth_bias: f32,
        depth_enable: bool,
        depth_write: bool,
        depth_func: u32,
        blend_enable: [bool; 8],
        src_blend: [u32; 8],
        dst_blend: [u32; 8],
        blend_op: [u32; 8],
        src_blend_alpha: [u32; 8],
        dst_blend_alpha: [u32; 8],
        blend_op_alpha: [u32; 8],
        write_mask: [u8; 8],
        num_rts: u32,
        rtv_formats: [u32; 8],
        dsv_format: u32,
        cache: Option<&al_shader::LocalShaderCache>,
        device_ids: (u32, u32, u32),
        recorder: Option<&FlightRecorder>,
    ) -> Result<
        (
            Self,
            D3d12ShaderContainerKind,
            Option<D3d12ShaderContainerKind>,
        ),
        AlError,
    > {
        let (vs_kind, vs, _) = compile_shader_container_to_spirv(
            vs_bytecode,
            &format!("gfx_pso_{id}_vs"),
            wave_target,
            cache,
            device_ids,
            recorder,
        )?;
        let mut bindings: Vec<D3d12ExecShaderBindingSpec> = vs
            .bindings
            .iter()
            .map(|b| D3d12ExecShaderBindingSpec {
                kind: binding_kind_to_exec_code(b.kind),
                register: b.register,
                spirv_binding: b.spirv_binding,
            })
            .collect();
        let (ps_spirv, ps_kind) = if let Some(ps_bytes) = ps_bytecode {
            let (pk, ps, _) = compile_shader_container_to_spirv(
                ps_bytes,
                &format!("gfx_pso_{id}_ps"),
                wave_target,
                cache,
                device_ids,
                recorder,
            )?;
            bindings.extend(ps.bindings.iter().map(|b| D3d12ExecShaderBindingSpec {
                kind: binding_kind_to_exec_code(b.kind),
                register: b.register,
                spirv_binding: b.spirv_binding,
            }));
            (Some(ps.spirv.words), Some(pk))
        } else {
            (None, None)
        };
        bindings.sort_by_key(|b| b.spirv_binding);
        bindings.dedup_by_key(|b| b.spirv_binding);
        let vs_inputs = vs
            .input_signature
            .iter()
            .map(|s| (s.semantic_name.clone(), s.semantic_index, s.register))
            .collect();
        Ok((
            Self {
                id,
                vs_spirv: vs.spirv.words,
                ps_spirv,
                bindings,
                vs_inputs,
                input_elements,
                fill_mode,
                cull_mode,
                front_ccw,
                depth_bias,
                slope_scaled_depth_bias,
                depth_enable,
                depth_write,
                depth_func,
                blend_enable,
                src_blend,
                dst_blend,
                blend_op,
                src_blend_alpha,
                dst_blend_alpha,
                blend_op_alpha,
                write_mask,
                num_rts,
                rtv_formats,
                dsv_format,
            },
            vs_kind,
            ps_kind,
        ))
    }
}

impl D3d12ExecComputePsoSpec {
    /// Builds a compute PSO spec directly from raw DXBC/DXIL bytecode by auto-routing SM5 vs DXIL.
    pub fn from_shader_container(
        id: u64,
        cs_bytecode: &[u8],
        wave_target: al_shader::WaveTarget,
        cache: Option<&al_shader::LocalShaderCache>,
        device_ids: (u32, u32, u32),
        recorder: Option<&FlightRecorder>,
    ) -> Result<(Self, D3d12ShaderContainerKind), AlError> {
        let (kind, cs, _) = compile_shader_container_to_spirv(
            cs_bytecode,
            &format!("cmp_pso_{id}_cs"),
            wave_target,
            cache,
            device_ids,
            recorder,
        )?;
        let bindings = cs
            .bindings
            .iter()
            .map(|b| D3d12ExecShaderBindingSpec {
                kind: binding_kind_to_exec_code(b.kind),
                register: b.register,
                spirv_binding: b.spirv_binding,
            })
            .collect();
        Ok((
            Self {
                id,
                cs_spirv: cs.spirv.words,
                bindings,
            },
            kind,
        ))
    }
}

/// Resolved binding payload ready for Vulkan descriptor set writes.
#[derive(Debug, Clone)]
pub enum D3d12ExecResolvedBinding {
    UniformBuffer {
        resource_id: u64,
        offset: u64,
        size: u64,
    },
    InlineConstants {
        words: Vec<u32>,
    },
    TextureSrv {
        resource_id: u64,
        most_detailed_mip: u32,
        mip_levels: u32,
    },
    StorageBuffer {
        resource_id: u64,
        offset: u64,
        size: u64,
    },
    Sampler {
        filter: u32,
        address_u: u32,
        address_v: u32,
        address_w: u32,
        mip_lod_bias: f32,
        max_anisotropy: u32,
        comparison_func: u32,
        min_lod: f32,
        max_lod: f32,
    },
    DescriptorArray(Vec<(u32, D3d12ExecResolvedBinding)>),
}

/// Pre-resolved binding entry for one Set 0 SPIR-V binding slot.
#[derive(Debug, Clone)]
pub struct D3d12ExecBoundSlot {
    pub spirv_binding: u32,
    pub kind: u32, // 0=CBV, 1=TexSRV, 2=StructSRV, 3=Sampler, 4=StructUAV, 5=BindlessTexArr, 6=BindlessBufArr, 7=BindlessSamplerArr
    pub stages: u32,
    pub payload: D3d12ExecResolvedBinding,
}

/// Lowered GPU command emitted by `D3D12ComBridge::execute_recorded_lists` into [`D3d12VkExecutor`].
#[derive(Debug, Clone)]
pub enum D3d12ExecCommand {
    ClearRtv {
        resource_id: u64,
        mip_slice: u32,
        color: [f32; 4],
    },
    ClearDsv {
        resource_id: u64,
        mip_slice: u32,
        depth: f32,
        stencil: u8,
    },
    CopyBufferRegion {
        dst_id: u64,
        dst_offset: u64,
        src_id: u64,
        src_offset: u64,
        num_bytes: u64,
    },
    CopyBufferToTexture {
        dst_tex_id: u64,
        dst_mip: u32,
        dst_x: u32,
        dst_y: u32,
        src_buf_id: u64,
        src_offset: u64,
        row_pitch: u32,
        width: u32,
        height: u32,
    },
    CopyTextureToBuffer {
        dst_buf_id: u64,
        dst_offset: u64,
        row_pitch: u32,
        width: u32,
        height: u32,
        src_tex_id: u64,
        src_mip: u32,
    },
    CopyTextureToTexture {
        dst_id: u64,
        src_id: u64,
        dst_mip: u32,
        src_mip: u32,
    },
    SetRenderTargets {
        rtvs: Vec<(u64, u32)>,
        dsv: Option<(u64, u32)>,
    },
    SetViewports(Vec<[f32; 6]>),
    SetScissors(Vec<[i32; 4]>),
    SetTopology(u32),
    SetVertexBuffers {
        start_slot: u32,
        views: Vec<(u64, u64, u32)>, // (res_id, offset, stride)
    },
    SetIndexBuffer(Option<(u64, u64, u32)>), // (res_id, offset, format)
    DrawInstanced {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexedInstanced {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    DrawIndirect {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        arg_buf_id: u64,
        arg_offset: u64,
        count_buf_id: Option<u64>,
        count_offset: u64,
        max_count: u32,
        stride: u32,
    },
    DrawIndexedIndirect {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        arg_buf_id: u64,
        arg_offset: u64,
        count_buf_id: Option<u64>,
        count_offset: u64,
        max_count: u32,
        stride: u32,
    },
    Dispatch {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchIndirect {
        pso_id: u64,
        bindings: Vec<D3d12ExecBoundSlot>,
        arg_buf_id: u64,
        arg_offset: u64,
    },
    AliasingBarrier {
        before_id: u64,
        after_id: u64,
    },
}

/// Readback result returned after GPU batch completion.
#[derive(Debug, Clone)]
pub struct D3d12ExecBatchResult {
    pub readback_buffers: Vec<(u64, Vec<u8>)>,
    pub draw_calls: usize,
    pub compute_dispatches: usize,
    pub vk_barriers: usize,
    pub exec_time_us: u64,
}

struct GpuBufferRes {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    memory_offset: u64,
    owns_memory: bool,
    size_bytes: u64,
    host_visible: bool,
}

struct GpuImageRes {
    image: VkImage,
    memory: VkDeviceMemory,
    owns_memory: bool,
    vk_format: u32,
    dxgi_format: u32,
    width: u32,
    height: u32,
    mip_levels: u32,
    is_depth: bool,
    current_layout: u32,
    views: BTreeMap<(u32, u32), VkImageView>, // (base_mip, level_count) -> VkImageView
}

struct GpuHeapRes {
    memory: VkDeviceMemory,
    size_bytes: u64,
    memory_type_index: u32,
    host_visible: bool,
}

fn queue_kind_slot(kind: D3d12ExecQueueKind) -> usize {
    match kind {
        D3d12ExecQueueKind::Direct => 0,
        D3d12ExecQueueKind::Compute => 1,
        D3d12ExecQueueKind::Copy => 2,
    }
}

struct PendingTimelineSubmit {
    queue_slot: usize,
    pool: VkCommandPool,
    cmd: VkCommandBuffer,
    desc_pool: VkDescriptorPool,
    inline_ubos: Vec<GpuBufferRes>,
    completion_val: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SamplerKey {
    filter: u32,
    address_u: u32,
    address_v: u32,
    address_w: u32,
    mip_lod_bias_bits: u32,
    max_anisotropy: u32,
    comparison_func: u32,
    min_lod_bits: u32,
    max_lod_bits: u32,
}

struct CompiledPsoSetLayout {
    set_layout: VkDescriptorSetLayout,
    pipe_layout: VkPipelineLayout,
    binding_defs: Vec<(u32, u32, u32)>, // (binding, vk_desc_type, stage_flags)
    descriptor_counts: [u32; 4],        // [ubo, ssbo, sampled_image, sampler]
    uses_update_after_bind: bool,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct BatchDescriptorPoolBudget {
    set_count: u32,
    ubo_cnt: u32,
    ssbo_cnt: u32,
    img_cnt: u32,
    samp_cnt: u32,
    needs_update_after_bind: bool,
}

impl BatchDescriptorPoolBudget {
    fn add_layout(&mut self, descriptor_counts: [u32; 4], uses_update_after_bind: bool) {
        if descriptor_counts.iter().any(|&c| c > 0) {
            self.set_count = self.set_count.saturating_add(1);
            self.ubo_cnt = self.ubo_cnt.saturating_add(descriptor_counts[0]);
            self.ssbo_cnt = self.ssbo_cnt.saturating_add(descriptor_counts[1]);
            self.img_cnt = self.img_cnt.saturating_add(descriptor_counts[2]);
            self.samp_cnt = self.samp_cnt.saturating_add(descriptor_counts[3]);
            self.needs_update_after_bind |= uses_update_after_bind;
        }
    }

    fn add_fallback_slots(&mut self, slots: &[D3d12ExecBoundSlot]) {
        self.set_count = self.set_count.saturating_add(1);
        for s in slots {
            match s.kind {
                0 => self.ubo_cnt = self.ubo_cnt.saturating_add(1),
                1 => self.img_cnt = self.img_cnt.saturating_add(1),
                2 | 4 => self.ssbo_cnt = self.ssbo_cnt.saturating_add(1),
                5 => {
                    self.needs_update_after_bind = true;
                    self.img_cnt = self
                        .img_cnt
                        .saturating_add(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY);
                }
                6 => {
                    self.needs_update_after_bind = true;
                    self.ssbo_cnt = self
                        .ssbo_cnt
                        .saturating_add(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY);
                }
                7 => {
                    self.needs_update_after_bind = true;
                    self.samp_cnt = self
                        .samp_cnt
                        .saturating_add(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY);
                }
                _ => self.samp_cnt = self.samp_cnt.saturating_add(1),
            }
        }
    }
}

fn for_each_srv_texture_id(bindings: &[D3d12ExecBoundSlot], mut f: impl FnMut(u64)) {
    fn visit(payload: &D3d12ExecResolvedBinding, f: &mut impl FnMut(u64)) {
        match payload {
            D3d12ExecResolvedBinding::TextureSrv { resource_id, .. } => f(*resource_id),
            D3d12ExecResolvedBinding::DescriptorArray(items) => {
                for (_, sub) in items {
                    visit(sub, f);
                }
            }
            _ => {}
        }
    }
    for slot in bindings {
        visit(&slot.payload, &mut f);
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct GfxPipelineKey {
    pso_id: u64,
    strides: Vec<(u32, u32)>,
    topology: u32,
    rt_formats: Vec<u32>,
    depth_format: u32,
}

struct CachedComputePipe {
    layout: CompiledPsoSetLayout,
    shader: VkShaderModule,
    pipeline: VkPipeline,
}

struct CachedGraphicsPsoData {
    spec: D3d12ExecGraphicsPsoSpec,
    layout: CompiledPsoSetLayout,
    vs_mod: VkShaderModule,
    ps_mod: Option<VkShaderModule>,
}

/// Persistent Vulkan 1.4 backend executing real multi-pass D3D12 command lists.
pub struct D3d12VkExecutor {
    vk_dev: VulkanDevice,
    fns: D3d12VkFns,
    queue_family_indices: Vec<u32>,
    transfer_command_pool: VkCommandPool,
    // Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkTimelineSemaphoreSubmitInfo.html
    // One timeline semaphore per queue kind (Direct=0, Compute=1, Copy=2) so out-of-order
    // cross-queue completions never retire in-flight resources from another queue or violate
    // VUID-vkQueueSubmit-pSignalSemaphores-03262.
    exec_tracker_sems: [VkSemaphore; 3],
    exec_tracker_seqs: [u64; 3],
    pending_submits: Vec<PendingTimelineSubmit>,
    heaps: BTreeMap<u64, GpuHeapRes>,
    /// Fence ID -> (VkSemaphore, highest submitted/signaled timeline value).
    fences: BTreeMap<u64, (VkSemaphore, u64)>,
    swapchains: BTreeMap<u64, LiveVkSwapchain>,
    placed_bound_count: u64,
    placed_fallback_count: u64,
    buffers: BTreeMap<u64, GpuBufferRes>,
    images: BTreeMap<u64, GpuImageRes>,
    samplers: BTreeMap<SamplerKey, VkSampler>,
    gfx_pso_data: BTreeMap<u64, CachedGraphicsPsoData>,
    gfx_pipelines: BTreeMap<GfxPipelineKey, VkPipeline>,
    cmp_pipelines: BTreeMap<u64, CachedComputePipe>,
    inline_ubo_bufs: Vec<GpuBufferRes>,
    dummy_buf: Option<GpuBufferRes>,
    dummy_tex: Option<GpuImageRes>,
    default_sampler: VkSampler,
}

// SAFETY: Managed strictly behind `Mutex` in `D3D12ComBridge`.
unsafe impl Send for D3d12VkExecutor {}
unsafe impl Sync for D3d12VkExecutor {}

type ResolvedGfxPipeline = (
    VkPipeline,
    VkPipelineLayout,
    VkDescriptorSetLayout,
    Vec<(u32, u32, u32)>,
);

/// Builds Vulkan vertex binding and attribute descriptions from D3D12 input elements,
/// preserving `PER_INSTANCE_DATA` vs `PER_VERTEX_DATA` input rates per slot.
fn build_vertex_input_descs(
    input_elements: &[D3d12ExecInputElement],
    vs_inputs: &[(String, u32, u32)],
    vb_strides: &BTreeMap<u32, u32>,
) -> (
    Vec<VkVertexInputBindingDescription>,
    Vec<VkVertexInputAttributeDescription>,
) {
    let mut running_offsets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut attr_descs = Vec::new();
    let mut used_slots = BTreeSet::new();
    let mut slot_per_instance: BTreeMap<u32, bool> = BTreeMap::new();
    for elem in input_elements {
        let offset = if elem.aligned_byte_offset == u32::MAX {
            *running_offsets.get(&elem.input_slot).unwrap_or(&0)
        } else {
            elem.aligned_byte_offset
        };
        let fmt_bytes = dxgi_format_byte_size(elem.dxgi_format).max(4);
        running_offsets.insert(elem.input_slot, offset + fmt_bytes);
        used_slots.insert(elem.input_slot);
        if elem.input_slot_class == 1 {
            slot_per_instance.insert(elem.input_slot, true);
        }
        let loc = vs_inputs
            .iter()
            .find(|(name, idx, _)| {
                name.eq_ignore_ascii_case(&elem.semantic_name) && *idx == elem.semantic_index
            })
            .map(|&(_, _, reg)| reg);
        if let Some(location) = loc {
            attr_descs.push(VkVertexInputAttributeDescription {
                location,
                binding: elem.input_slot,
                format: dxgi_to_vk_vertex_format(elem.dxgi_format),
                offset,
            });
        }
    }
    let mut binding_descs = Vec::new();
    for &slot in &used_slots {
        let stride = vb_strides
            .get(&slot)
            .copied()
            .unwrap_or_else(|| running_offsets.get(&slot).copied().unwrap_or(16));
        let input_rate = if slot_per_instance.get(&slot).copied().unwrap_or(false) {
            VK_VERTEX_INPUT_RATE_INSTANCE
        } else {
            VK_VERTEX_INPUT_RATE_VERTEX
        };
        binding_descs.push(VkVertexInputBindingDescription {
            binding: slot,
            stride,
            input_rate,
        });
    }
    (binding_descs, attr_descs)
}

impl D3d12VkExecutor {
    /// Initializes the Vulkan executor using an existing live [`VulkanDevice`].
    pub fn new(vk_dev: VulkanDevice) -> Result<Self, AlError> {
        let fns = unsafe { D3d12VkFns::load(&vk_dev)? };
        let mut queue_family_indices = vec![vk_dev.graphics_queue_family()];
        let cqf = vk_dev.async_compute_queue_family();
        if !queue_family_indices.contains(&cqf) {
            queue_family_indices.push(cqf);
        }
        let tqf = vk_dev.transfer_queue_family();
        let transfer_command_pool = if !queue_family_indices.contains(&tqf) {
            queue_family_indices.push(tqf);
            let cp_info = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index: tqf,
            };
            let mut pool: VkCommandPool = 0;
            let res = unsafe {
                (vk_dev.device_fns().create_command_pool)(
                    vk_dev.vk_device(),
                    &cp_info,
                    ptr::null(),
                    &mut pool,
                )
            };
            if res != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12_vk_exec",
                    format!("vkCreateCommandPool(transfer) failed: {res}"),
                ));
            }
            pool
        } else {
            0
        };
        let mut exec_tracker_sems = [VK_NULL_HANDLE; 3];
        for slot in &mut exec_tracker_sems {
            match vk_dev.create_timeline_semaphore(0) {
                Ok(sem) => *slot = sem,
                Err(e) => {
                    for &s in &exec_tracker_sems {
                        if s != VK_NULL_HANDLE {
                            vk_dev.destroy_semaphore_raw(s);
                        }
                    }
                    if transfer_command_pool != 0 {
                        unsafe {
                            (vk_dev.device_fns().destroy_command_pool)(
                                vk_dev.vk_device(),
                                transfer_command_pool,
                                ptr::null(),
                            );
                        }
                    }
                    return Err(e);
                }
            }
        }
        let mut exec = Self {
            vk_dev,
            fns,
            queue_family_indices,
            transfer_command_pool,
            exec_tracker_sems,
            exec_tracker_seqs: [0; 3],
            pending_submits: Vec::new(),
            heaps: BTreeMap::new(),
            fences: BTreeMap::new(),
            swapchains: BTreeMap::new(),
            placed_bound_count: 0,
            placed_fallback_count: 0,
            buffers: BTreeMap::new(),
            images: BTreeMap::new(),
            samplers: BTreeMap::new(),
            gfx_pso_data: BTreeMap::new(),
            gfx_pipelines: BTreeMap::new(),
            cmp_pipelines: BTreeMap::new(),
            inline_ubo_bufs: Vec::new(),
            dummy_buf: None,
            dummy_tex: None,
            default_sampler: VK_NULL_HANDLE,
        };
        exec.init_fallbacks()?;
        Ok(exec)
    }

    pub fn vulkan_device(&self) -> &VulkanDevice {
        &self.vk_dev
    }

    /// Compiles raw DXBC (`SM5`) or `DXIL` (`SM6`) bytecode using this adapter's wave target and device IDs.
    pub fn compile_shader_bytecode_to_spirv(
        &self,
        bytes: &[u8],
        shader_name: &str,
        cache: Option<&al_shader::LocalShaderCache>,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(D3d12ShaderContainerKind, al_shader::CompiledDxbcShader), AlError> {
        let info = self.vk_dev.adapter_info();
        let wave_target = if info.capabilities.supports_wave64() {
            al_shader::WaveTarget::Wave64
        } else {
            al_shader::WaveTarget::Wave32
        };
        let (kind, compiled, _) = compile_shader_container_to_spirv(
            bytes,
            shader_name,
            wave_target,
            cache,
            (info.vendor_id, info.device_id, info.driver_version),
            recorder,
        )?;
        Ok((kind, compiled))
    }

    #[must_use]
    pub fn placed_stats(&self) -> (u64, u64) {
        (self.placed_bound_count, self.placed_fallback_count)
    }

    fn init_fallbacks(&mut self) -> Result<(), AlError> {
        let usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
            | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
            | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        let props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let (buf, mem) = self
            .vk_dev
            .create_buffer_with_memory(256, usage, props, props)?;
        self.dummy_buf = Some(GpuBufferRes {
            buffer: buf,
            memory: mem,
            memory_offset: 0,
            owns_memory: true,
            size_bytes: 256,
            host_visible: true,
        });

        let img_usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let (img, img_mem) = self.vk_dev.create_image_2d_with_mips_and_format(
            1,
            1,
            1,
            VK_FORMAT_R8G8B8A8_UNORM,
            img_usage,
        )?;
        let mut img_res = GpuImageRes {
            image: img,
            memory: img_mem,
            owns_memory: true,
            vk_format: VK_FORMAT_R8G8B8A8_UNORM,
            dxgi_format: 28,
            width: 1,
            height: 1,
            mip_levels: 1,
            is_depth: false,
            current_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            views: BTreeMap::new(),
        };
        self.get_or_create_view(&mut img_res, 0, 1)?;
        let cmd = self.vk_dev.alloc_and_begin_cmd()?;
        let mut vb = 0usize;
        self.transition_image_layout(
            cmd,
            &mut img_res,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            &mut vb,
        );
        self.vk_dev.submit_and_wait(cmd)?;
        self.dummy_tex = Some(img_res);

        self.default_sampler = self.get_or_create_sampler(&D3d12ExecResolvedBinding::Sampler {
            filter: 0x15,
            address_u: 3,
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            min_lod: 0.0,
            max_lod: 1000.0,
        })?;
        Ok(())
    }

    fn resolve_queue(
        &self,
        kind: D3d12ExecQueueKind,
    ) -> (crate::vulkan::VkQueue, VkCommandPool, VkFlags) {
        match kind {
            D3d12ExecQueueKind::Direct => (
                self.vk_dev.graphics_queue(),
                self.vk_dev.command_pool(),
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            ),
            D3d12ExecQueueKind::Compute => (
                self.vk_dev.async_compute_queue(),
                self.vk_dev.compute_command_pool(),
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            ),
            D3d12ExecQueueKind::Copy => {
                let tq = self.vk_dev.async_transfer_queue();
                let tqf = self.vk_dev.transfer_queue_family();
                if !tq.is_null() {
                    let pool = if tqf == self.vk_dev.graphics_queue_family() {
                        self.vk_dev.command_pool()
                    } else if tqf == self.vk_dev.async_compute_queue_family() {
                        self.vk_dev.compute_command_pool()
                    } else if self.transfer_command_pool != 0 {
                        self.transfer_command_pool
                    } else {
                        self.vk_dev.command_pool()
                    };
                    (tq, pool, VK_PIPELINE_STAGE_TRANSFER_BIT)
                } else {
                    (
                        self.vk_dev.graphics_queue(),
                        self.vk_dev.command_pool(),
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                    )
                }
            }
        }
    }

    fn sharing_mode_params(&self) -> (u32, u32, *const u32) {
        if self.queue_family_indices.len() >= 2 {
            (
                VK_SHARING_MODE_CONCURRENT,
                self.queue_family_indices.len() as u32,
                self.queue_family_indices.as_ptr(),
            )
        } else {
            (VK_SHARING_MODE_EXCLUSIVE, 0, ptr::null())
        }
    }

    fn retire_completed_submissions(&mut self) {
        if self.pending_submits.is_empty() {
            return;
        }
        let completed = [
            self.vk_dev
                .timeline_semaphore_value(self.exec_tracker_sems[0])
                .unwrap_or(0),
            self.vk_dev
                .timeline_semaphore_value(self.exec_tracker_sems[1])
                .unwrap_or(0),
            self.vk_dev
                .timeline_semaphore_value(self.exec_tracker_sems[2])
                .unwrap_or(0),
        ];
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut remaining = Vec::with_capacity(self.pending_submits.len());
        for sub in self.pending_submits.drain(..) {
            if sub.completion_val <= completed[sub.queue_slot] {
                self.vk_dev.free_cmd_in_pool(sub.pool, sub.cmd);
                if sub.desc_pool != VK_NULL_HANDLE {
                    unsafe {
                        (self.fns.destroy_descriptor_pool)(dev, sub.desc_pool, ptr::null());
                    }
                }
                for b in sub.inline_ubos {
                    unsafe {
                        (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                        if b.owns_memory {
                            (dfns.free_memory)(dev, b.memory, ptr::null());
                        }
                    }
                }
            } else {
                remaining.push(sub);
            }
        }
        self.pending_submits = remaining;
    }

    pub fn wait_all_pending_submissions(&mut self) -> Result<(), AlError> {
        if !self.pending_submits.is_empty() {
            for slot in 0..3 {
                if self.exec_tracker_seqs[slot] > 0 {
                    self.vk_dev.wait_timeline_semaphore(
                        self.exec_tracker_sems[slot],
                        self.exec_tracker_seqs[slot],
                    )?;
                }
            }
            self.retire_completed_submissions();
        }
        Ok(())
    }

    fn alloc_raw_buffer(
        &self,
        size_bytes: u64,
    ) -> Result<(VkBuffer, VkMemoryRequirements), AlError> {
        let usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
            | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
            | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        let (sharing_mode, qf_count, qf_ptr) = self.sharing_mode_params();
        let ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: size_bytes.max(256),
            usage,
            sharing_mode,
            queue_family_index_count: qf_count,
            p_queue_family_indices: qf_ptr,
        };
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut buf: VkBuffer = VK_NULL_HANDLE;
        let res = unsafe { (dfns.create_buffer)(dev, &ci, ptr::null(), &mut buf) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkCreateBuffer failed: {res}"),
            ));
        }
        let mut reqs = VkMemoryRequirements {
            size: 0,
            alignment: 1,
            memory_type_bits: 0,
        };
        unsafe {
            (dfns.get_buffer_memory_requirements)(dev, buf, &mut reqs);
        }
        Ok((buf, reqs))
    }

    fn alloc_raw_image(
        &self,
        width: u32,
        height: u32,
        mip_levels: u32,
        dxgi_format: u32,
        is_depth: bool,
        is_rtv: bool,
    ) -> Result<(VkImage, u32, bool, VkMemoryRequirements), AlError> {
        let vk_format = dxgi_to_vk_image_format(dxgi_format, is_depth);
        let effective_depth = is_depth || vk_format == VK_FORMAT_D32_SFLOAT;
        let mut usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT
            | VK_IMAGE_USAGE_SAMPLED_BIT;
        if effective_depth {
            usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        } else if is_rtv || matches!(vk_format, 37 | 43 | 44 | 97 | 100 | 109) {
            usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        }
        let (sharing_mode, qf_count, qf_ptr) = self.sharing_mode_params();
        let ci = VkImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image_type: VK_IMAGE_TYPE_2D,
            format: vk_format,
            extent: [width.max(1), height.max(1), 1],
            mip_levels: mip_levels.max(1),
            array_layers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage,
            sharing_mode,
            queue_family_index_count: qf_count,
            p_queue_family_indices: qf_ptr,
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut img: VkImage = VK_NULL_HANDLE;
        let res = unsafe { (dfns.create_image)(dev, &ci, ptr::null(), &mut img) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkCreateImage failed: {res}"),
            ));
        }
        let mut reqs = VkMemoryRequirements {
            size: 0,
            alignment: 1,
            memory_type_bits: 0,
        };
        unsafe {
            (dfns.get_image_memory_requirements)(dev, img, &mut reqs);
        }
        Ok((img, vk_format, effective_depth, reqs))
    }

    /// Queries real Vulkan memory requirements (`(size_bytes, alignment)`) for a resource descriptor.
    pub fn query_resource_allocation_info(
        &self,
        kind: &D3d12ExecResourceKind,
    ) -> Result<(u64, u64), AlError> {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        match kind {
            D3d12ExecResourceKind::Buffer { size_bytes, .. } => {
                let (buf, reqs) = self.alloc_raw_buffer(*size_bytes)?;
                unsafe {
                    (dfns.destroy_buffer)(dev, buf, ptr::null());
                }
                Ok((
                    reqs.size.max((*size_bytes).max(65_536)),
                    reqs.alignment.max(65_536),
                ))
            }
            D3d12ExecResourceKind::Texture2D {
                width,
                height,
                mip_levels,
                dxgi_format,
                is_depth,
                is_rtv,
            } => {
                let (img, _, _, reqs) = self.alloc_raw_image(
                    *width,
                    *height,
                    *mip_levels,
                    *dxgi_format,
                    *is_depth,
                    *is_rtv,
                )?;
                unsafe {
                    (dfns.destroy_image)(dev, img, ptr::null());
                }
                Ok((reqs.size.max(4096), reqs.alignment.max(4096)))
            }
        }
    }

    /// Creates a real Vulkan `VkDeviceMemory` heap backing `ID3D12Device::CreateHeap` + placed resources.
    pub fn create_heap(&mut self, spec: D3d12ExecHeapSpec) -> Result<(), AlError> {
        if self.heaps.contains_key(&spec.id) {
            return Ok(());
        }
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let (probe_buf, buf_reqs) = self.alloc_raw_buffer(4096)?;
        let (probe_img, _, _, img_reqs) = self.alloc_raw_image(64, 64, 1, 28, false, true)?;
        unsafe {
            (dfns.destroy_buffer)(dev, probe_buf, ptr::null());
            (dfns.destroy_image)(dev, probe_img, ptr::null());
        }
        let (type_mask, req_flags, pref_flags) = if spec.host_visible {
            let f = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            (buf_reqs.memory_type_bits, f, f)
        } else {
            let both = buf_reqs.memory_type_bits & img_reqs.memory_type_bits;
            let mask = if both != 0 {
                both
            } else {
                img_reqs.memory_type_bits | buf_reqs.memory_type_bits
            };
            (
                mask,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            )
        };
        let memory_type_index = self
            .vk_dev
            .find_memory_type(type_mask, pref_flags, req_flags)
            .ok_or_else(|| {
                AlError::new(
                    ErrorKind::Unsupported,
                    "rhi::d3d12_vk_exec",
                    "no compatible Vulkan memory type for D3D12 heap",
                )
            })?;
        let alloc_size = spec.size_bytes.max(65_536);
        let ai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: alloc_size,
            memory_type_index,
        };
        let mut memory: VkDeviceMemory = 0;
        let res = unsafe { (dfns.allocate_memory)(dev, &ai, ptr::null(), &mut memory) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkAllocateMemory(heap) failed: {res}"),
            ));
        }
        self.heaps.insert(
            spec.id,
            GpuHeapRes {
                memory,
                size_bytes: alloc_size,
                memory_type_index,
                host_visible: spec.host_visible,
            },
        );
        Ok(())
    }

    pub fn destroy_heap(&mut self, heap_id: u64) {
        let _ = self.wait_all_pending_submissions();
        if let Some(h) = self.heaps.remove(&heap_id) {
            unsafe {
                (self.vk_dev.device_fns().free_memory)(
                    self.vk_dev.vk_device(),
                    h.memory,
                    ptr::null(),
                );
            }
        }
    }

    /// Returns the resource and heap IDs currently backed by Vulkan device memory.
    #[must_use]
    pub fn materialized_ids(
        &self,
    ) -> (
        std::collections::BTreeSet<u64>,
        std::collections::BTreeSet<u64>,
    ) {
        let mut res_ids = std::collections::BTreeSet::new();
        res_ids.extend(self.buffers.keys().copied());
        res_ids.extend(self.images.keys().copied());
        let heap_ids = self.heaps.keys().copied().collect();
        (res_ids, heap_ids)
    }

    pub fn create_fence(&mut self, fence_id: u64, initial_value: u64) -> Result<(), AlError> {
        if self.fences.contains_key(&fence_id) {
            return Ok(());
        }
        let sem = self.vk_dev.create_timeline_semaphore(initial_value)?;
        self.fences.insert(fence_id, (sem, initial_value));
        Ok(())
    }

    pub fn destroy_fence(&mut self, fence_id: u64) {
        let _ = self.wait_all_pending_submissions();
        if let Some((sem, _)) = self.fences.remove(&fence_id) {
            self.vk_dev.destroy_semaphore_raw(sem);
        }
    }

    pub fn fence_completed_value(&self, fence_id: u64) -> Result<u64, AlError> {
        let &(sem, _) = self.fences.get(&fence_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown fence {fence_id}"))
        })?;
        self.vk_dev.timeline_semaphore_value(sem)
    }

    pub fn fence_signal_cpu(&mut self, fence_id: u64, value: u64) -> Result<(), AlError> {
        let &(sem, last_submitted) = self.fences.get(&fence_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown fence {fence_id}"))
        })?;
        let cur = self
            .vk_dev
            .timeline_semaphore_value(sem)?
            .max(last_submitted);
        if value > cur {
            self.vk_dev.signal_timeline_semaphore(sem, value)?;
            if let Some(entry) = self.fences.get_mut(&fence_id) {
                entry.1 = value;
            }
        }
        self.retire_completed_submissions();
        Ok(())
    }

    pub fn fence_wait_cpu(&mut self, fence_id: u64, value: u64) -> Result<(), AlError> {
        let &(sem, _) = self.fences.get(&fence_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown fence {fence_id}"))
        })?;
        self.vk_dev.wait_timeline_semaphore(sem, value)?;
        self.retire_completed_submissions();
        Ok(())
    }

    pub fn queue_signal(
        &mut self,
        queue: D3d12ExecQueueKind,
        wait_fences: &[(u64, u64)],
        signal_fence_id: u64,
        signal_value: u64,
    ) -> Result<(), AlError> {
        self.retire_completed_submissions();
        let queue_slot = queue_kind_slot(queue);
        let (vk_queue, pool, wait_stage) = self.resolve_queue(queue);
        let &(sig_sem, sig_last_submitted) =
            self.fences.get(&signal_fence_id).ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown signal fence {signal_fence_id}"),
                )
            })?;
        let mut wait_pairs = Vec::with_capacity(wait_fences.len());
        for &(fid, val) in wait_fences {
            let &(sem, _) = self.fences.get(&fid).ok_or_else(|| {
                AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown wait fence {fid}"))
            })?;
            wait_pairs.push((sem, val, wait_stage));
        }

        let cmd = self.vk_dev.alloc_and_begin_cmd_in_pool(pool)?;
        let res = unsafe { (self.vk_dev.device_fns().end_command_buffer)(cmd) };
        if res != VK_SUCCESS {
            self.vk_dev.free_cmd_in_pool(pool, cmd);
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkEndCommandBuffer(queue_signal) failed: {res}"),
            ));
        }

        let tracker_val = self.exec_tracker_seqs[queue_slot] + 1;
        let mut signal_pairs = vec![(self.exec_tracker_sems[queue_slot], tracker_val)];
        let cur_fence = self
            .vk_dev
            .timeline_semaphore_value(sig_sem)
            .unwrap_or(0)
            .max(sig_last_submitted);
        let will_signal_user_fence = signal_value > cur_fence;
        if will_signal_user_fence {
            signal_pairs.push((sig_sem, signal_value));
        }

        if let Err(e) = self
            .vk_dev
            .submit_queue_timeline(vk_queue, cmd, &wait_pairs, &signal_pairs)
        {
            self.vk_dev.free_cmd_in_pool(pool, cmd);
            return Err(e);
        }
        self.exec_tracker_seqs[queue_slot] = tracker_val;
        if will_signal_user_fence {
            if let Some(entry) = self.fences.get_mut(&signal_fence_id) {
                entry.1 = signal_value;
            }
        }
        self.pending_submits.push(PendingTimelineSubmit {
            queue_slot,
            pool,
            cmd,
            desc_pool: VK_NULL_HANDLE,
            inline_ubos: Vec::new(),
            completion_val: tracker_val,
        });
        Ok(())
    }

    pub fn create_swapchain(
        &mut self,
        swapchain_id: u64,
        cfg: &LiveSwapchainConfig,
    ) -> Result<LiveSwapchainMetrics, AlError> {
        let sc = LiveVkSwapchain::create(&self.vk_dev, cfg)?;
        let metrics = sc.metrics();
        self.swapchains.insert(swapchain_id, sc);
        Ok(metrics)
    }

    pub fn resize_swapchain(
        &mut self,
        swapchain_id: u64,
        width: u32,
        height: u32,
    ) -> Result<bool, AlError> {
        let _ = self.wait_all_pending_submissions();
        let sc = self.swapchains.get_mut(&swapchain_id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("unknown swapchain {swapchain_id}"),
            )
        })?;
        sc.resize(&self.vk_dev, width, height)
    }

    pub fn request_swapchain_os_window_resize(
        &mut self,
        swapchain_id: u64,
        width: u32,
        height: u32,
    ) -> Result<bool, AlError> {
        let _ = self.wait_all_pending_submissions();
        let sc = self.swapchains.get_mut(&swapchain_id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("unknown swapchain {swapchain_id}"),
            )
        })?;
        sc.request_os_window_resize(&self.vk_dev, width, height)
    }

    pub fn poll_swapchain_events(&mut self, swapchain_id: u64) -> Option<SwapchainEventTuple> {
        self.swapchains
            .get_mut(&swapchain_id)
            .map(LiveVkSwapchain::poll_window_events)
    }

    #[must_use]
    pub fn swapchain_client_extent(&self, swapchain_id: u64) -> Option<(u32, u32)> {
        self.swapchains
            .get(&swapchain_id)
            .map(LiveVkSwapchain::client_extent)
    }

    pub fn present_swapchain(
        &mut self,
        swapchain_id: u64,
        backbuffer_res_id: u64,
        capture_rgba8: bool,
    ) -> Result<
        (
            SwapchainPresentOutcome,
            Option<CapturedSwapchainRgba8>,
            LiveSwapchainMetrics,
        ),
        AlError,
    > {
        self.wait_all_pending_submissions()?;
        let src = if backbuffer_res_id != 0 && self.images.contains_key(&backbuffer_res_id) {
            let view = self.get_or_create_view_for_id(backbuffer_res_id, 0, 1)?;
            let img = self.images.get(&backbuffer_res_id).expect("image present");
            Some(LiveSwapchainSourceImage {
                image: img.image,
                view,
                width: img.width,
                height: img.height,
                vk_format: img.vk_format,
                current_layout: img.current_layout,
            })
        } else {
            None
        };
        let sc = self.swapchains.get_mut(&swapchain_id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("unknown swapchain {swapchain_id}"),
            )
        })?;
        let (outcome, cap) = sc.present_vk_image(&self.vk_dev, src, capture_rgba8)?;
        let metrics = sc.metrics();
        Ok((outcome, cap, metrics))
    }

    #[must_use]
    pub fn swapchain_metrics(&self, swapchain_id: u64) -> Option<LiveSwapchainMetrics> {
        self.swapchains
            .get(&swapchain_id)
            .map(LiveVkSwapchain::metrics)
    }

    pub fn destroy_swapchain(&mut self, swapchain_id: u64) {
        let _ = self.wait_all_pending_submissions();
        if let Some(mut sc) = self.swapchains.remove(&swapchain_id) {
            sc.destroy();
        }
    }

    /// Frees Vulkan handles owned by a destroyed D3D12 resource ID.
    pub fn destroy_resource(&mut self, res_id: u64) {
        let _ = self.wait_all_pending_submissions();
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        if self.buffers.contains_key(&res_id) || self.images.contains_key(&res_id) {
            unsafe {
                (dfns.device_wait_idle)(dev);
            }
        }
        if let Some(b) = self.buffers.remove(&res_id) {
            unsafe {
                (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                if b.owns_memory {
                    (dfns.free_memory)(dev, b.memory, ptr::null());
                }
            }
        }
        if let Some(img) = self.images.remove(&res_id) {
            unsafe {
                for &v in img.views.values() {
                    (dfns.destroy_image_view)(dev, v, ptr::null());
                }
                (dfns.destroy_image)(dev, img.image, ptr::null());
                if img.owns_memory {
                    (dfns.free_memory)(dev, img.memory, ptr::null());
                }
            }
        }
    }

    fn ensure_resource(&mut self, spec: &D3d12ExecResourceSpec) -> Result<(), AlError> {
        match &spec.kind {
            D3d12ExecResourceKind::Buffer {
                size_bytes,
                is_upload,
                is_readback,
            } => {
                if self.buffers.contains_key(&spec.id) {
                    return Ok(());
                }
                let alloc_bytes = (*size_bytes).max(256);
                let mut host_visible = *is_upload || *is_readback;
                let dfns = self.vk_dev.device_fns();
                let dev = self.vk_dev.vk_device();
                if let Some((heap_id, heap_offset)) = spec.placed_heap {
                    if let Some(heap) = self.heaps.get(&heap_id) {
                        let (buf, reqs) = self.alloc_raw_buffer(alloc_bytes)?;
                        let compat = (reqs.memory_type_bits & (1u32 << heap.memory_type_index))
                            != 0
                            && (heap_offset % reqs.alignment.max(1) == 0)
                            && heap_offset.saturating_add(reqs.size) <= heap.size_bytes;
                        if compat
                            && unsafe {
                                (dfns.bind_buffer_memory)(dev, buf, heap.memory, heap_offset)
                            } == VK_SUCCESS
                        {
                            host_visible = heap.host_visible;
                            self.placed_bound_count += 1;
                            self.buffers.insert(
                                spec.id,
                                GpuBufferRes {
                                    buffer: buf,
                                    memory: heap.memory,
                                    memory_offset: heap_offset,
                                    owns_memory: false,
                                    size_bytes: alloc_bytes,
                                    host_visible,
                                },
                            );
                            return Ok(());
                        }
                        unsafe {
                            (dfns.destroy_buffer)(dev, buf, ptr::null());
                        }
                        self.placed_fallback_count += 1;
                    }
                }
                let (buf, reqs) = self.alloc_raw_buffer(alloc_bytes)?;
                let props = if host_visible {
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                } else {
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                };
                let mem_idx =
                    match self
                        .vk_dev
                        .find_memory_type(reqs.memory_type_bits, props, props)
                    {
                        Some(idx) => idx,
                        None => {
                            unsafe { (dfns.destroy_buffer)(dev, buf, ptr::null()) };
                            return Err(AlError::new(
                                ErrorKind::Unsupported,
                                "rhi::d3d12_vk_exec",
                                "no compatible Vulkan memory type for buffer",
                            ));
                        }
                    };
                let ai = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    allocation_size: reqs.size.max(alloc_bytes),
                    memory_type_index: mem_idx,
                };
                let mut memory: VkDeviceMemory = 0;
                if unsafe { (dfns.allocate_memory)(dev, &ai, ptr::null(), &mut memory) }
                    != VK_SUCCESS
                {
                    unsafe { (dfns.destroy_buffer)(dev, buf, ptr::null()) };
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12_vk_exec",
                        "vkAllocateMemory(buffer) failed",
                    ));
                }
                if unsafe { (dfns.bind_buffer_memory)(dev, buf, memory, 0) } != VK_SUCCESS {
                    unsafe {
                        (dfns.destroy_buffer)(dev, buf, ptr::null());
                        (dfns.free_memory)(dev, memory, ptr::null());
                    }
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12_vk_exec",
                        "vkBindBufferMemory failed",
                    ));
                }
                self.buffers.insert(
                    spec.id,
                    GpuBufferRes {
                        buffer: buf,
                        memory,
                        memory_offset: 0,
                        owns_memory: true,
                        size_bytes: alloc_bytes,
                        host_visible,
                    },
                );
            }
            D3d12ExecResourceKind::Texture2D {
                width,
                height,
                mip_levels,
                dxgi_format,
                is_depth,
                is_rtv,
            } => {
                let w = (*width).max(1);
                let h = (*height).max(1);
                let mips = (*mip_levels).max(1);
                if let Some(existing) = self.images.get(&spec.id) {
                    if existing.width == w
                        && existing.height == h
                        && existing.dxgi_format == *dxgi_format
                    {
                        return Ok(());
                    }
                    self.destroy_resource(spec.id);
                }
                let dfns = self.vk_dev.device_fns();
                let dev = self.vk_dev.vk_device();
                if let Some((heap_id, heap_offset)) = spec.placed_heap {
                    if let Some(heap) = self.heaps.get(&heap_id) {
                        let (img, vk_format, eff_depth, reqs) =
                            self.alloc_raw_image(w, h, mips, *dxgi_format, *is_depth, *is_rtv)?;
                        let compat = (reqs.memory_type_bits & (1u32 << heap.memory_type_index))
                            != 0
                            && (heap_offset % reqs.alignment.max(1) == 0)
                            && heap_offset.saturating_add(reqs.size) <= heap.size_bytes;
                        if compat
                            && unsafe {
                                (dfns.bind_image_memory)(dev, img, heap.memory, heap_offset)
                            } == VK_SUCCESS
                        {
                            self.placed_bound_count += 1;
                            self.images.insert(
                                spec.id,
                                GpuImageRes {
                                    image: img,
                                    memory: heap.memory,
                                    owns_memory: false,
                                    vk_format,
                                    dxgi_format: *dxgi_format,
                                    width: w,
                                    height: h,
                                    mip_levels: mips,
                                    is_depth: eff_depth,
                                    current_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                                    views: BTreeMap::new(),
                                },
                            );
                            return Ok(());
                        }
                        unsafe {
                            (dfns.destroy_image)(dev, img, ptr::null());
                        }
                        self.placed_fallback_count += 1;
                    }
                }
                let (img, vk_format, eff_depth, reqs) =
                    self.alloc_raw_image(w, h, mips, *dxgi_format, *is_depth, *is_rtv)?;
                let mem_idx = match self.vk_dev.find_memory_type(
                    reqs.memory_type_bits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                ) {
                    Some(idx) => idx,
                    None => {
                        unsafe { (dfns.destroy_image)(dev, img, ptr::null()) };
                        return Err(AlError::new(
                            ErrorKind::Unsupported,
                            "rhi::d3d12_vk_exec",
                            "no compatible Vulkan memory type for image",
                        ));
                    }
                };
                let ai = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    allocation_size: reqs.size,
                    memory_type_index: mem_idx,
                };
                let mut memory: VkDeviceMemory = 0;
                if unsafe { (dfns.allocate_memory)(dev, &ai, ptr::null(), &mut memory) }
                    != VK_SUCCESS
                {
                    unsafe { (dfns.destroy_image)(dev, img, ptr::null()) };
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12_vk_exec",
                        "vkAllocateMemory(image) failed",
                    ));
                }
                if unsafe { (dfns.bind_image_memory)(dev, img, memory, 0) } != VK_SUCCESS {
                    unsafe {
                        (dfns.destroy_image)(dev, img, ptr::null());
                        (dfns.free_memory)(dev, memory, ptr::null());
                    }
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12_vk_exec",
                        "vkBindImageMemory failed",
                    ));
                }
                self.images.insert(
                    spec.id,
                    GpuImageRes {
                        image: img,
                        memory,
                        owns_memory: true,
                        vk_format,
                        dxgi_format: *dxgi_format,
                        width: w,
                        height: h,
                        mip_levels: mips,
                        is_depth: eff_depth,
                        current_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                        views: BTreeMap::new(),
                    },
                );
            }
        }
        Ok(())
    }

    fn get_or_create_view(
        &self,
        img: &mut GpuImageRes,
        base_mip: u32,
        level_count: u32,
    ) -> Result<VkImageView, AlError> {
        let base = base_mip.min(img.mip_levels.saturating_sub(1));
        let max_avail = img.mip_levels.saturating_sub(base).max(1);
        let levels = if level_count == 0 || level_count == u32::MAX {
            max_avail
        } else {
            level_count.min(max_avail)
        };
        if let Some(&v) = img.views.get(&(base, levels)) {
            return Ok(v);
        }
        let aspect = if img.is_depth {
            VK_IMAGE_ASPECT_DEPTH_BIT
        } else {
            VK_IMAGE_ASPECT_COLOR_BIT
        };
        let ci = VkImageViewCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image: img.image,
            view_type: VK_IMAGE_VIEW_TYPE_2D,
            format: img.vk_format,
            components: [0, 0, 0, 0],
            subresource_range: VkImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: base,
                level_count: levels,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        let mut view: VkImageView = VK_NULL_HANDLE;
        if unsafe {
            (self.vk_dev.device_fns().create_image_view)(
                self.vk_dev.vk_device(),
                &ci,
                ptr::null(),
                &mut view,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateImageView failed",
            ));
        }
        img.views.insert((base, levels), view);
        Ok(view)
    }

    fn get_or_create_sampler(
        &mut self,
        samp: &D3d12ExecResolvedBinding,
    ) -> Result<VkSampler, AlError> {
        let D3d12ExecResolvedBinding::Sampler {
            filter,
            address_u,
            address_v,
            address_w,
            mip_lod_bias,
            max_anisotropy,
            comparison_func,
            min_lod,
            max_lod,
        } = *samp
        else {
            return Ok(self.default_sampler);
        };
        let key = SamplerKey {
            filter,
            address_u,
            address_v,
            address_w,
            mip_lod_bias_bits: mip_lod_bias.to_bits(),
            max_anisotropy,
            comparison_func,
            min_lod_bits: min_lod.to_bits(),
            max_lod_bits: max_lod.to_bits(),
        };
        if let Some(&s) = self.samplers.get(&key) {
            return Ok(s);
        }
        let mipmap_mode = u32::from((filter & 0x1) != 0);
        let mag_filter = u32::from(((filter >> 2) & 0x3) != 0);
        let min_filter = u32::from(((filter >> 4) & 0x3) != 0);
        let compare_enable = u32::from((filter & 0x80) != 0);
        let aniso_enable = u32::from((filter & 0x40) != 0 && max_anisotropy > 1);
        let ci = VkSamplerCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            mag_filter,
            min_filter,
            mipmap_mode,
            address_mode_u: d3d12_address_to_vk(address_u),
            address_mode_v: d3d12_address_to_vk(address_v),
            address_mode_w: d3d12_address_to_vk(address_w),
            mip_lod_bias,
            anisotropy_enable: aniso_enable,
            max_anisotropy: (max_anisotropy as f32).clamp(1.0, 16.0),
            compare_enable,
            compare_op: d3d12_cmp_to_vk(comparison_func),
            min_lod: min_lod.clamp(0.0, 1000.0),
            max_lod: max_lod.clamp(min_lod.clamp(0.0, 1000.0), 1000.0),
            border_color: 0,
            unnormalized_coordinates: 0,
        };
        let mut handle: VkSampler = VK_NULL_HANDLE;
        if unsafe {
            (self.fns.create_sampler)(self.vk_dev.vk_device(), &ci, ptr::null(), &mut handle)
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateSampler failed",
            ));
        }
        self.samplers.insert(key, handle);
        Ok(handle)
    }

    fn transition_image_layout(
        &self,
        cmd: VkCommandBuffer,
        img: &mut GpuImageRes,
        new_layout: u32,
        vk_barriers: &mut usize,
    ) {
        if img.current_layout == new_layout && new_layout != VK_IMAGE_LAYOUT_UNDEFINED {
            return;
        }
        let (src_stage, src_access) = layout_stage_access(img.current_layout);
        let (dst_stage, dst_access) = layout_stage_access(new_layout);
        let barrier = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: src_access,
            dst_access_mask: dst_access,
            old_layout: img.current_layout,
            new_layout,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image: img.image,
            subresource_range: VkImageSubresourceRange {
                aspect_mask: if img.is_depth {
                    VK_IMAGE_ASPECT_DEPTH_BIT
                } else {
                    VK_IMAGE_ASPECT_COLOR_BIT
                },
                base_mip_level: 0,
                level_count: img.mip_levels,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        unsafe {
            (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                cmd,
                src_stage,
                dst_stage,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &barrier,
            );
        }
        img.current_layout = new_layout;
        *vk_barriers += 1;
    }

    fn emit_global_rw_barrier_for_queue(
        &self,
        cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        vk_barriers: &mut usize,
    ) {
        #[repr(C)]
        struct VkMemoryBarrierRaw {
            s_type: u32,
            p_next: *const c_void,
            src_access: VkFlags,
            dst_access: VkFlags,
        }
        let (stage, src_access, dst_access) = match queue_kind {
            D3d12ExecQueueKind::Copy => (
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            ),
            D3d12ExecQueueKind::Compute => (
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_MEMORY_WRITE_BIT
                    | VK_ACCESS_SHADER_WRITE_BIT
                    | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_MEMORY_READ_BIT
                    | VK_ACCESS_MEMORY_WRITE_BIT
                    | VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_UNIFORM_READ_BIT
                    | VK_ACCESS_TRANSFER_READ_BIT
                    | VK_ACCESS_TRANSFER_WRITE_BIT,
            ),
            D3d12ExecQueueKind::Direct => (
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_ACCESS_MEMORY_WRITE_BIT
                    | VK_ACCESS_SHADER_WRITE_BIT
                    | VK_ACCESS_TRANSFER_WRITE_BIT
                    | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                    | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_MEMORY_READ_BIT
                    | VK_ACCESS_MEMORY_WRITE_BIT
                    | VK_ACCESS_SHADER_READ_BIT
                    | VK_ACCESS_UNIFORM_READ_BIT
                    | VK_ACCESS_TRANSFER_READ_BIT
                    | VK_ACCESS_TRANSFER_WRITE_BIT,
            ),
        };
        let mb = VkMemoryBarrierRaw {
            s_type: 46, // VK_STRUCTURE_TYPE_MEMORY_BARRIER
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

    fn create_shader_module(&self, words: &[u32]) -> Result<VkShaderModule, AlError> {
        let ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: std::mem::size_of_val(words),
            p_code: words.as_ptr(),
        };
        let mut sm: VkShaderModule = VK_NULL_HANDLE;
        if unsafe {
            (self.vk_dev.device_fns().create_shader_module)(
                self.vk_dev.vk_device(),
                &ci,
                ptr::null(),
                &mut sm,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateShaderModule failed",
            ));
        }
        Ok(sm)
    }

    fn build_layout_for_bindings(
        &self,
        bindings: &[D3d12ExecShaderBindingSpec],
        default_stages: u32,
    ) -> Result<CompiledPsoSetLayout, AlError> {
        let mut seen: BTreeMap<u32, (u32, u32, u32)> = BTreeMap::new();
        let mut any_bindless = false;
        let allow_bindless = self.vk_dev.adapter_info().capabilities.descriptor_indexing;
        for b in bindings {
            let (vk_ty, count) = match b.kind {
                0 => (VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1),
                1 => (VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1),
                2 | 4 => (VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1),
                3 => (VK_DESCRIPTOR_TYPE_SAMPLER, 1),
                5 => {
                    any_bindless = true;
                    (
                        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                        if allow_bindless {
                            BINDLESS_DESCRIPTOR_ARRAY_CAPACITY
                        } else {
                            1
                        },
                    )
                }
                6 => {
                    any_bindless = true;
                    (
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        if allow_bindless {
                            BINDLESS_DESCRIPTOR_ARRAY_CAPACITY
                        } else {
                            1
                        },
                    )
                }
                7 => {
                    any_bindless = true;
                    (
                        VK_DESCRIPTOR_TYPE_SAMPLER,
                        if allow_bindless {
                            BINDLESS_DESCRIPTOR_ARRAY_CAPACITY
                        } else {
                            1
                        },
                    )
                }
                _ => (VK_DESCRIPTOR_TYPE_SAMPLER, 1),
            };
            let entry = seen
                .entry(b.spirv_binding)
                .or_insert((vk_ty, default_stages, count));
            entry.1 |= default_stages;
            entry.2 = entry.2.max(count);
        }
        let dsl_bindings: Vec<VkDescriptorSetLayoutBinding> = seen
            .iter()
            .map(
                |(&binding, &(ty, stages, count))| VkDescriptorSetLayoutBinding {
                    binding,
                    descriptor_type: ty,
                    descriptor_count: count,
                    stage_flags: stages,
                    p_immutable_samplers: ptr::null(),
                },
            )
            .collect();
        let bind_flags: Vec<VkFlags> = seen
            .values()
            .map(|&(_, _, count)| {
                if count > 1 && allow_bindless {
                    let mut f = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
                    if self.vk_dev.adapter_info().capabilities.update_after_bind {
                        f |= VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
                    }
                    f
                } else {
                    0
                }
            })
            .collect();
        let use_update_after_bind_flags = any_bindless
            && allow_bindless
            && !bind_flags.is_empty()
            && self.vk_dev.adapter_info().capabilities.partially_bound;
        let flags_ci = VkDescriptorSetLayoutBindingFlagsCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
            p_next: ptr::null(),
            binding_count: bind_flags.len() as u32,
            p_binding_flags: bind_flags.as_ptr(),
        };
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: if use_update_after_bind_flags {
                (&raw const flags_ci).cast()
            } else {
                ptr::null()
            },
            flags: if use_update_after_bind_flags
                && self.vk_dev.adapter_info().capabilities.update_after_bind
            {
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT
            } else {
                0
            },
            binding_count: dsl_bindings.len() as u32,
            p_bindings: if dsl_bindings.is_empty() {
                ptr::null()
            } else {
                dsl_bindings.as_ptr()
            },
        };
        let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
        if unsafe {
            (self.fns.create_descriptor_set_layout)(
                self.vk_dev.vk_device(),
                &dsl_ci,
                ptr::null(),
                &mut set_layout,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateDescriptorSetLayout failed",
            ));
        }
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let mut pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
        if unsafe {
            (self.vk_dev.device_fns().create_pipeline_layout)(
                self.vk_dev.vk_device(),
                &pl_ci,
                ptr::null(),
                &mut pipe_layout,
            )
        } != VK_SUCCESS
        {
            unsafe {
                (self.fns.destroy_descriptor_set_layout)(
                    self.vk_dev.vk_device(),
                    set_layout,
                    ptr::null(),
                );
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreatePipelineLayout failed",
            ));
        }
        let uses_update_after_bind = use_update_after_bind_flags
            && self.vk_dev.adapter_info().capabilities.update_after_bind;
        let mut descriptor_counts = [0u32; 4];
        for &(_, ty, _, count) in &seen
            .iter()
            .map(|(&b, &(ty, st, c))| (b, ty, st, c))
            .collect::<Vec<_>>()
        {
            match ty {
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER => {
                    descriptor_counts[0] = descriptor_counts[0].saturating_add(count);
                }
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER => {
                    descriptor_counts[1] = descriptor_counts[1].saturating_add(count);
                }
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE => {
                    descriptor_counts[2] = descriptor_counts[2].saturating_add(count);
                }
                _ => {
                    descriptor_counts[3] = descriptor_counts[3].saturating_add(count);
                }
            }
        }
        let binding_defs = seen
            .into_iter()
            .map(|(b, (ty, st, _))| (b, ty, st))
            .collect();
        Ok(CompiledPsoSetLayout {
            set_layout,
            pipe_layout,
            binding_defs,
            descriptor_counts,
            uses_update_after_bind,
        })
    }

    fn ensure_compute_pso(&mut self, spec: &D3d12ExecComputePsoSpec) -> Result<(), AlError> {
        if self.cmp_pipelines.contains_key(&spec.id) {
            return Ok(());
        }
        let layout = self.build_layout_for_bindings(&spec.bindings, VK_SHADER_STAGE_COMPUTE_BIT)?;
        let shader = self.create_shader_module(&spec.cs_spirv)?;
        let entry = b"main\0";
        let ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: layout.pipe_layout,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = VK_NULL_HANDLE;
        if unsafe {
            (self.fns.create_compute_pipelines)(
                self.vk_dev.vk_device(),
                0,
                1,
                &ci,
                ptr::null(),
                &mut pipeline,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateComputePipelines failed",
            ));
        }
        self.cmp_pipelines.insert(
            spec.id,
            CachedComputePipe {
                layout,
                shader,
                pipeline,
            },
        );
        Ok(())
    }

    fn ensure_graphics_pso_data(&mut self, spec: &D3d12ExecGraphicsPsoSpec) -> Result<(), AlError> {
        if self.gfx_pso_data.contains_key(&spec.id) {
            return Ok(());
        }
        let layout =
            self.build_layout_for_bindings(&spec.bindings, VK_SHADER_STAGE_ALL_GRAPHICS)?;
        let vs_mod = self.create_shader_module(&spec.vs_spirv)?;
        let ps_mod = match &spec.ps_spirv {
            Some(words) => Some(self.create_shader_module(words)?),
            None => None,
        };
        self.gfx_pso_data.insert(
            spec.id,
            CachedGraphicsPsoData {
                spec: spec.clone(),
                layout,
                vs_mod,
                ps_mod,
            },
        );
        Ok(())
    }

    fn get_or_create_graphics_pipeline(
        &mut self,
        pso_id: u64,
        vb_strides: &BTreeMap<u32, u32>,
        d3d_topology: u32,
        rt_formats: &[u32],
        depth_format: u32,
    ) -> Result<ResolvedGfxPipeline, AlError> {
        let mut strides_vec: Vec<(u32, u32)> = vb_strides.iter().map(|(&k, &v)| (k, v)).collect();
        strides_vec.sort_by_key(|x| x.0);
        let key = GfxPipelineKey {
            pso_id,
            strides: strides_vec.clone(),
            topology: d3d_topology,
            rt_formats: rt_formats.to_vec(),
            depth_format,
        };
        let pso_data = self.gfx_pso_data.get(&pso_id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("missing graphics PSO {pso_id}"),
            )
        })?;
        let pipe_layout = pso_data.layout.pipe_layout;
        let set_layout = pso_data.layout.set_layout;
        let binding_defs = pso_data.layout.binding_defs.clone();
        if let Some(&pipe) = self.gfx_pipelines.get(&key) {
            return Ok((pipe, pipe_layout, set_layout, binding_defs));
        }

        let spec = &pso_data.spec;
        let entry = b"main\0";
        let mut stages = vec![VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_VERTEX_BIT,
            module: pso_data.vs_mod,
            p_name: entry.as_ptr(),
            p_specialization_info: ptr::null(),
        }];
        if let Some(ps) = pso_data.ps_mod {
            stages.push(VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: ps,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            });
        }

        let (binding_descs, attr_descs) =
            build_vertex_input_descs(&spec.input_elements, &spec.vs_inputs, vb_strides);

        let vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: binding_descs.len() as u32,
            p_vertex_binding_descriptions: if binding_descs.is_empty() {
                ptr::null()
            } else {
                binding_descs.as_ptr()
            },
            vertex_attribute_description_count: attr_descs.len() as u32,
            p_vertex_attribute_descriptions: if attr_descs.is_empty() {
                ptr::null()
            } else {
                attr_descs.as_ptr()
            },
        };
        let ia = VkPipelineInputAssemblyStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            topology: d3d12_topology_to_vk(d3d_topology),
            primitive_restart_enable: 0,
        };
        let vp = VkPipelineViewportStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            viewport_count: 1,
            p_viewports: ptr::null(),
            scissor_count: 1,
            p_scissors: ptr::null(),
        };
        let rs = VkPipelineRasterizationStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_clamp_enable: 0,
            rasterizer_discard_enable: 0,
            polygon_mode: if spec.fill_mode == 2 {
                VK_POLYGON_MODE_LINE
            } else {
                VK_POLYGON_MODE_FILL
            },
            cull_mode: match spec.cull_mode {
                1 => VK_CULL_MODE_NONE,
                2 => VK_CULL_MODE_FRONT_BIT,
                3 => VK_CULL_MODE_BACK_BIT,
                _ => VK_CULL_MODE_NONE,
            },
            front_face: if spec.front_ccw {
                VK_FRONT_FACE_COUNTER_CLOCKWISE
            } else {
                VK_FRONT_FACE_CLOCKWISE
            },
            depth_bias_enable: u32::from(
                spec.depth_bias != 0 || spec.slope_scaled_depth_bias != 0.0,
            ),
            depth_bias_constant_factor: spec.depth_bias as f32,
            depth_bias_clamp: 0.0,
            depth_bias_slope_factor: spec.slope_scaled_depth_bias,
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
        let ds = VkPipelineDepthStencilStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_test_enable: u32::from(spec.depth_enable && depth_format != 0),
            depth_write_enable: u32::from(spec.depth_write && depth_format != 0),
            depth_compare_op: d3d12_cmp_to_vk(spec.depth_func),
            depth_bounds_test_enable: 0,
            stencil_test_enable: 0,
            front: VkStencilOpState::default(),
            back: VkStencilOpState::default(),
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
        };

        let mut blend_atts = Vec::with_capacity(rt_formats.len());
        for i in 0..rt_formats.len() {
            let slot = i.min(7);
            let wm = if spec.write_mask[slot] == 0 && !spec.blend_enable[slot] {
                0xF
            } else {
                u32::from(spec.write_mask[slot] & 0xF)
            };
            blend_atts.push(VkPipelineColorBlendAttachmentState {
                blend_enable: u32::from(spec.blend_enable[slot]),
                src_color_blend_factor: d3d12_blend_to_vk(spec.src_blend[slot]),
                dst_color_blend_factor: d3d12_blend_to_vk(spec.dst_blend[slot]),
                color_blend_op: d3d12_blend_op_to_vk(spec.blend_op[slot]),
                src_alpha_blend_factor: d3d12_blend_to_vk(spec.src_blend_alpha[slot]),
                dst_alpha_blend_factor: d3d12_blend_to_vk(spec.dst_blend_alpha[slot]),
                alpha_blend_op: d3d12_blend_op_to_vk(spec.blend_op_alpha[slot]),
                color_write_mask: wm,
            });
        }
        let cb = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: 0,
            logic_op: 0,
            attachment_count: blend_atts.len() as u32,
            p_attachments: if blend_atts.is_empty() {
                ptr::null()
            } else {
                blend_atts.as_ptr()
            },
            blend_constants: [0.0; 4],
        };
        let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let dyn_ci = VkPipelineDynamicStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            dynamic_state_count: 2,
            p_dynamic_states: dyn_states.as_ptr(),
        };
        let rendering_ci = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: rt_formats.len() as u32,
            p_color_attachment_formats: if rt_formats.is_empty() {
                ptr::null()
            } else {
                rt_formats.as_ptr()
            },
            depth_attachment_format: depth_format,
            stencil_attachment_format: 0,
        };
        let gp_ci = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&rendering_ci as *const VkPipelineRenderingCreateInfo).cast::<c_void>(),
            flags: 0,
            stage_count: stages.len() as u32,
            p_stages: stages.as_ptr(),
            p_vertex_input_state: &vi,
            p_input_assembly_state: &ia,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp,
            p_rasterization_state: &rs,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&ds as *const VkPipelineDepthStencilStateCreateInfo)
                .cast::<c_void>(),
            p_color_blend_state: &cb,
            p_dynamic_state: &dyn_ci,
            layout: pipe_layout,
            render_pass: 0,
            subpass: 0,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = VK_NULL_HANDLE;
        if unsafe {
            (self.vk_dev.device_fns().create_graphics_pipelines)(
                self.vk_dev.vk_device(),
                0,
                1,
                &gp_ci,
                ptr::null(),
                &mut pipeline,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateGraphicsPipelines failed",
            ));
        }
        self.gfx_pipelines.insert(key, pipeline);
        Ok((pipeline, pipe_layout, set_layout, binding_defs))
    }

    fn upload_bytes_to_buffer(&self, res_id: u64, data: &[u8]) -> Result<(), AlError> {
        let Some(buf) = self.buffers.get(&res_id) else {
            return Ok(());
        };
        if !buf.host_visible || data.is_empty() {
            return Ok(());
        }
        let copy_len = data.len().min(buf.size_bytes as usize);
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut mapped: *mut c_void = ptr::null_mut();
        if unsafe {
            (dfns.map_memory)(
                dev,
                buf.memory,
                buf.memory_offset,
                copy_len as u64,
                0,
                &mut mapped,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkMapMemory(upload) failed",
            ));
        }
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), copy_len);
            (dfns.unmap_memory)(dev, buf.memory);
        }
        Ok(())
    }

    pub fn readback_buffer_bytes_wait(
        &mut self,
        res_id: u64,
        len: usize,
    ) -> Result<Vec<u8>, AlError> {
        self.wait_all_pending_submissions()?;
        self.readback_buffer_bytes(res_id, len)
    }

    fn readback_buffer_bytes(&self, res_id: u64, len: usize) -> Result<Vec<u8>, AlError> {
        let Some(buf) = self.buffers.get(&res_id) else {
            return Ok(Vec::new());
        };
        if !buf.host_visible || len == 0 {
            return Ok(Vec::new());
        }
        let read_len = len.min(buf.size_bytes as usize);
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut mapped: *mut c_void = ptr::null_mut();
        if unsafe {
            (dfns.map_memory)(
                dev,
                buf.memory,
                buf.memory_offset,
                read_len as u64,
                0,
                &mut mapped,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkMapMemory(readback) failed",
            ));
        }
        let mut out = vec![0u8; read_len];
        unsafe {
            ptr::copy_nonoverlapping(mapped.cast::<u8>(), out.as_mut_ptr(), read_len);
            (dfns.unmap_memory)(dev, buf.memory);
        }
        Ok(out)
    }

    fn alloc_inline_ubo(&mut self, words: &[u32]) -> Result<VkBuffer, AlError> {
        let needed = (words.len() * 4).max(256) as u64;
        let usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let (buf, mem) = self
            .vk_dev
            .create_buffer_with_memory(needed, usage, props, props)?;
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut mapped: *mut c_void = ptr::null_mut();
        let map_res = unsafe { (dfns.map_memory)(dev, mem, 0, needed, 0, &mut mapped) };
        if map_res != VK_SUCCESS {
            unsafe {
                (dfns.destroy_buffer)(dev, buf, ptr::null());
                (dfns.free_memory)(dev, mem, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkMapMemory(inline_ubo) failed: {map_res}"),
            ));
        }
        unsafe {
            ptr::write_bytes(mapped.cast::<u8>(), 0, needed as usize);
            if !words.is_empty() {
                ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    mapped.cast::<u8>(),
                    words.len() * 4,
                );
            }
            (dfns.unmap_memory)(dev, mem);
        }
        self.inline_ubo_bufs.push(GpuBufferRes {
            buffer: buf,
            memory: mem,
            memory_offset: 0,
            owns_memory: true,
            size_bytes: needed,
            host_visible: true,
        });
        Ok(buf)
    }

    /// Executes an entire batch of lowered D3D12 COM commands synchronously on the DIRECT queue.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_batch(
        &mut self,
        resources: &[D3d12ExecResourceSpec],
        upload_data: &[(u64, &[u8])],
        readback_targets: &[(u64, usize)],
        gfx_psos: &[D3d12ExecGraphicsPsoSpec],
        cmp_psos: &[D3d12ExecComputePsoSpec],
        commands: &[D3d12ExecCommand],
        recorder: Option<&FlightRecorder>,
    ) -> Result<D3d12ExecBatchResult, AlError> {
        self.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            resources,
            upload_data,
            readback_targets,
            gfx_psos,
            cmp_psos,
            commands,
            &[],
            &[],
            true,
            recorder,
        )
    }

    /// Executes a batch on `queue_kind` (`Direct` / `Compute` / `Copy`) with explicit Vulkan
    /// timeline semaphore waits/signals and optional synchronous completion (`sync_wait`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_batch_on_queue(
        &mut self,
        queue_kind: D3d12ExecQueueKind,
        resources: &[D3d12ExecResourceSpec],
        upload_data: &[(u64, &[u8])],
        readback_targets: &[(u64, usize)],
        gfx_psos: &[D3d12ExecGraphicsPsoSpec],
        cmp_psos: &[D3d12ExecComputePsoSpec],
        commands: &[D3d12ExecCommand],
        wait_fences: &[(u64, u64)],
        signal_fences: &[(u64, u64)],
        sync_wait: bool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<D3d12ExecBatchResult, AlError> {
        let t0 = Instant::now();
        self.retire_completed_submissions();
        for res in resources {
            self.ensure_resource(res)?;
        }
        if !upload_data.is_empty() {
            self.wait_all_pending_submissions()?;
            for &(res_id, bytes) in upload_data {
                self.upload_bytes_to_buffer(res_id, bytes)?;
            }
        }
        for p in gfx_psos {
            self.ensure_graphics_pso_data(p)?;
        }
        for p in cmp_psos {
            self.ensure_compute_pso(p)?;
        }

        // Pre-size transient descriptor pool from the exact PSO layouts referenced in this batch.
        let mut budget = BatchDescriptorPoolBudget::default();
        for cmd in commands {
            match cmd {
                D3d12ExecCommand::DrawInstanced {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DrawIndexedInstanced {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DrawIndirect {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DrawIndexedIndirect {
                    pso_id, bindings, ..
                } => {
                    if let Some(pso) = self.gfx_pso_data.get(pso_id) {
                        budget.add_layout(
                            pso.layout.descriptor_counts,
                            pso.layout.uses_update_after_bind,
                        );
                    } else {
                        budget.add_fallback_slots(bindings);
                    }
                }
                D3d12ExecCommand::Dispatch {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DispatchIndirect {
                    pso_id, bindings, ..
                } => {
                    if let Some(cp) = self.cmp_pipelines.get(pso_id) {
                        budget.add_layout(
                            cp.layout.descriptor_counts,
                            cp.layout.uses_update_after_bind,
                        );
                    } else {
                        budget.add_fallback_slots(bindings);
                    }
                }
                _ => {}
            }
        }
        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: budget.ubo_cnt.max(16),
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: budget.ssbo_cnt.max(16),
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: budget.img_cnt.max(16),
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: budget.samp_cnt.max(16),
            },
        ];
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: if budget.needs_update_after_bind
                && self.vk_dev.adapter_info().capabilities.descriptor_indexing
                && self.vk_dev.adapter_info().capabilities.update_after_bind
            {
                VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT
            } else {
                0
            },
            max_sets: budget.set_count.max(1).saturating_add(4),
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut batch_pool: VkDescriptorPool = VK_NULL_HANDLE;
        if unsafe {
            (self.fns.create_descriptor_pool)(
                self.vk_dev.vk_device(),
                &dp_ci,
                ptr::null(),
                &mut batch_pool,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateDescriptorPool failed",
            ));
        }

        let exec_result =
            self.record_and_submit(queue_kind, batch_pool, commands, wait_fences, signal_fences);
        let (draw_calls, compute_dispatches, vk_barriers) = match exec_result {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    (self.fns.destroy_descriptor_pool)(
                        self.vk_dev.vk_device(),
                        batch_pool,
                        ptr::null(),
                    );
                }
                self.clear_inline_ubos();
                return Err(e);
            }
        };

        if sync_wait || !readback_targets.is_empty() {
            self.wait_all_pending_submissions()?;
        }

        let mut readback_buffers = Vec::with_capacity(readback_targets.len());
        for &(res_id, len) in readback_targets {
            let bytes = self.readback_buffer_bytes(res_id, len)?;
            readback_buffers.push((res_id, bytes));
        }

        let exec_time_us = t0.elapsed().as_micros() as u64;
        if let Some(rec) = recorder {
            let mut fields = BTreeMap::new();
            fields.insert("draws".to_owned(), TelemetryValue::U64(draw_calls as u64));
            fields.insert(
                "dispatches".to_owned(),
                TelemetryValue::U64(compute_dispatches as u64),
            );
            fields.insert(
                "vk_barriers".to_owned(),
                TelemetryValue::U64(vk_barriers as u64),
            );
            fields.insert(
                "queue".to_owned(),
                TelemetryValue::Str(format!("{queue_kind:?}")),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "rhi.d3d12_vk_exec_batch",
                Some(exec_time_us),
                format!(
                    "D3d12VkExecutor({queue_kind:?}) batch: draws={draw_calls} dispatches={compute_dispatches} vk_barriers={vk_barriers}"
                ),
                fields,
            );
        }

        Ok(D3d12ExecBatchResult {
            readback_buffers,
            draw_calls,
            compute_dispatches,
            vk_barriers,
            exec_time_us,
        })
    }

    fn clear_inline_ubos(&mut self) {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        for b in self.inline_ubo_bufs.drain(..) {
            unsafe {
                (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                if b.owns_memory {
                    (dfns.free_memory)(dev, b.memory, ptr::null());
                }
            }
        }
    }

    fn record_and_submit(
        &mut self,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: VkDescriptorPool,
        commands: &[D3d12ExecCommand],
        wait_fences: &[(u64, u64)],
        signal_fences: &[(u64, u64)],
    ) -> Result<(usize, usize, usize), AlError> {
        let queue_slot = queue_kind_slot(queue_kind);
        let (vk_queue, pool, wait_stage) = self.resolve_queue(queue_kind);
        let mut wait_pairs = Vec::with_capacity(wait_fences.len());
        for &(fid, val) in wait_fences {
            let &(sem, _) = self.fences.get(&fid).ok_or_else(|| {
                AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown wait fence {fid}"))
            })?;
            wait_pairs.push((sem, val, wait_stage));
        }
        for &(fid, _) in signal_fences {
            if !self.fences.contains_key(&fid) {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown signal fence {fid}"),
                ));
            }
        }

        let vk_cmd = self.vk_dev.alloc_and_begin_cmd_in_pool(pool)?;
        let (draw_calls, compute_dispatches, vk_barriers) =
            match self.record_commands(vk_cmd, queue_kind, batch_pool, commands) {
                Ok(v) => v,
                Err(e) => {
                    self.vk_dev.free_cmd_in_pool(pool, vk_cmd);
                    return Err(e);
                }
            };
        let end_res = unsafe { (self.vk_dev.device_fns().end_command_buffer)(vk_cmd) };
        if end_res != VK_SUCCESS {
            self.vk_dev.free_cmd_in_pool(pool, vk_cmd);
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkEndCommandBuffer failed: {end_res}"),
            ));
        }

        let tracker_val = self.exec_tracker_seqs[queue_slot] + 1;
        let mut signal_pairs = vec![(self.exec_tracker_sems[queue_slot], tracker_val)];
        let mut signaled_user_fences: Vec<(u64, u64)> = Vec::new();
        for &(fid, val) in signal_fences {
            let &(sem, last_submitted) = self.fences.get(&fid).ok_or_else(|| {
                self.vk_dev.free_cmd_in_pool(pool, vk_cmd);
                AlError::invalid_input("rhi::d3d12_vk_exec", format!("unknown signal fence {fid}"))
            })?;
            let cur = self
                .vk_dev
                .timeline_semaphore_value(sem)
                .unwrap_or(0)
                .max(last_submitted);
            if val > cur {
                signal_pairs.push((sem, val));
                signaled_user_fences.push((fid, val));
            }
        }
        if let Err(e) =
            self.vk_dev
                .submit_queue_timeline(vk_queue, vk_cmd, &wait_pairs, &signal_pairs)
        {
            self.vk_dev.free_cmd_in_pool(pool, vk_cmd);
            return Err(e);
        }
        self.exec_tracker_seqs[queue_slot] = tracker_val;
        for (fid, val) in signaled_user_fences {
            if let Some(entry) = self.fences.get_mut(&fid) {
                entry.1 = entry.1.max(val);
            }
        }
        let inline_ubos = std::mem::take(&mut self.inline_ubo_bufs);
        self.pending_submits.push(PendingTimelineSubmit {
            queue_slot,
            pool,
            cmd: vk_cmd,
            desc_pool: batch_pool,
            inline_ubos,
            completion_val: tracker_val,
        });
        Ok((draw_calls, compute_dispatches, vk_barriers))
    }

    fn record_commands(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: VkDescriptorPool,
        commands: &[D3d12ExecCommand],
    ) -> Result<(usize, usize, usize), AlError> {
        let mut vk_barriers = 0usize;
        let mut draw_calls = 0usize;
        let mut compute_dispatches = 0usize;

        let mut cur_rtvs: Vec<(u64, u32)> = Vec::new();
        let mut cur_dsv: Option<(u64, u32)> = None;
        let mut in_render_pass = false;
        let mut cur_viewports: Vec<[f32; 6]> = Vec::new();
        let mut cur_scissors: Vec<[i32; 4]> = Vec::new();
        let mut cur_topology: u32 = 4; // TRIANGLELIST
        let mut cur_vbs: BTreeMap<u32, (u64, u64, u32)> = BTreeMap::new();
        let mut cur_ib: Option<(u64, u64, u32)> = None;

        for command in commands {
            match command {
                D3d12ExecCommand::SetRenderTargets { rtvs, dsv } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    cur_rtvs = rtvs.clone();
                    cur_dsv = *dsv;
                }
                D3d12ExecCommand::SetViewports(vps) => {
                    cur_viewports = vps.clone();
                }
                D3d12ExecCommand::SetScissors(scs) => {
                    cur_scissors = scs.clone();
                }
                D3d12ExecCommand::SetTopology(t) => {
                    cur_topology = *t;
                }
                D3d12ExecCommand::SetVertexBuffers { start_slot, views } => {
                    for (i, &(res_id, off, stride)) in views.iter().enumerate() {
                        cur_vbs.insert(*start_slot + i as u32, (res_id, off, stride));
                    }
                }
                D3d12ExecCommand::SetIndexBuffer(ib) => {
                    cur_ib = *ib;
                }
                D3d12ExecCommand::AliasingBarrier { after_id, .. } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    if *after_id != 0 {
                        if let Some(after_img) = self.images.get_mut(after_id) {
                            after_img.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                        }
                    }
                }
                D3d12ExecCommand::ClearRtv {
                    resource_id,
                    mip_slice,
                    color,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    if let Some(img) = self.images.get_mut(resource_id) {
                        let base = (*mip_slice).min(img.mip_levels.saturating_sub(1));
                        let img_handle = img.image;
                        let mut tmp_b = 0usize;
                        let new_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        // inline transition since `self` is borrowed mutably on `images`:
                        if img.current_layout != new_layout {
                            let (ss, sa) =
                                layout_stage_access_for_queue(img.current_layout, queue_kind);
                            let (ds, da) = layout_stage_access_for_queue(new_layout, queue_kind);
                            let b = VkImageMemoryBarrier {
                                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                p_next: ptr::null(),
                                src_access_mask: sa,
                                dst_access_mask: da,
                                old_layout: img.current_layout,
                                new_layout,
                                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                image: img_handle,
                                subresource_range: VkImageSubresourceRange {
                                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                                    base_mip_level: 0,
                                    level_count: img.mip_levels,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                },
                            };
                            unsafe {
                                (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                                    vk_cmd,
                                    ss,
                                    ds,
                                    0,
                                    0,
                                    ptr::null(),
                                    0,
                                    ptr::null(),
                                    1,
                                    &b,
                                );
                            }
                            img.current_layout = new_layout;
                            tmp_b += 1;
                        }
                        vk_barriers += tmp_b;
                        let range = VkImageSubresourceRange {
                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                            base_mip_level: base,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        };
                        let cv = VkClearColorValue { float32: *color };
                        unsafe {
                            (self.vk_dev.device_fns().cmd_clear_color_image)(
                                vk_cmd,
                                img_handle,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                &cv,
                                1,
                                &range,
                            );
                        }
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                }
                D3d12ExecCommand::ClearDsv {
                    resource_id,
                    mip_slice,
                    depth,
                    stencil,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    if let Some(img) = self.images.get_mut(resource_id) {
                        let base = (*mip_slice).min(img.mip_levels.saturating_sub(1));
                        let img_handle = img.image;
                        let new_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        if img.current_layout != new_layout {
                            let (ss, sa) =
                                layout_stage_access_for_queue(img.current_layout, queue_kind);
                            let (ds, da) = layout_stage_access_for_queue(new_layout, queue_kind);
                            let b = VkImageMemoryBarrier {
                                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                p_next: ptr::null(),
                                src_access_mask: sa,
                                dst_access_mask: da,
                                old_layout: img.current_layout,
                                new_layout,
                                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                image: img_handle,
                                subresource_range: VkImageSubresourceRange {
                                    aspect_mask: VK_IMAGE_ASPECT_DEPTH_BIT,
                                    base_mip_level: 0,
                                    level_count: img.mip_levels,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                },
                            };
                            unsafe {
                                (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                                    vk_cmd,
                                    ss,
                                    ds,
                                    0,
                                    0,
                                    ptr::null(),
                                    0,
                                    ptr::null(),
                                    1,
                                    &b,
                                );
                            }
                            img.current_layout = new_layout;
                            vk_barriers += 1;
                        }
                        let range = VkImageSubresourceRange {
                            aspect_mask: VK_IMAGE_ASPECT_DEPTH_BIT,
                            base_mip_level: base,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        };
                        let cd = VkClearDepthStencilValue {
                            depth: *depth,
                            stencil: u32::from(*stencil),
                        };
                        unsafe {
                            (self.fns.cmd_clear_depth_stencil_image)(
                                vk_cmd,
                                img_handle,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                &cd,
                                1,
                                &range,
                            );
                        }
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                }
                D3d12ExecCommand::CopyBufferRegion {
                    dst_id,
                    dst_offset,
                    src_id,
                    src_offset,
                    num_bytes,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    if let (Some(dst), Some(src)) =
                        (self.buffers.get(dst_id), self.buffers.get(src_id))
                    {
                        let avail_src = src.size_bytes.saturating_sub(*src_offset);
                        let avail_dst = dst.size_bytes.saturating_sub(*dst_offset);
                        let copy_sz = (*num_bytes).min(avail_src).min(avail_dst);
                        if copy_sz > 0 {
                            let region = [*src_offset, *dst_offset, copy_sz];
                            unsafe {
                                (self.vk_dev.device_fns().cmd_copy_buffer)(
                                    vk_cmd, src.buffer, dst.buffer, 1, &region,
                                );
                            }
                            self.emit_global_rw_barrier_for_queue(
                                vk_cmd,
                                queue_kind,
                                &mut vk_barriers,
                            );
                        }
                    }
                }
                D3d12ExecCommand::CopyBufferToTexture {
                    dst_tex_id,
                    dst_mip,
                    dst_x,
                    dst_y,
                    src_buf_id,
                    src_offset,
                    row_pitch,
                    width,
                    height,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    let src_buf = self
                        .buffers
                        .get(src_buf_id)
                        .map(|b| (b.buffer, b.size_bytes));
                    let dst_meta = self.images.get(dst_tex_id).map(|i| {
                        (
                            i.image,
                            i.dxgi_format,
                            i.width,
                            i.height,
                            i.mip_levels,
                            i.is_depth,
                        )
                    });
                    if let (Some((sb, s_sz)), Some((di, dxgi, iw, ih, imips, is_d))) =
                        (src_buf, dst_meta)
                    {
                        let img_ref = self.images.get_mut(dst_tex_id).unwrap();
                        if img_ref.current_layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL {
                            let (ss, sa) =
                                layout_stage_access_for_queue(img_ref.current_layout, queue_kind);
                            let (ds, da) = layout_stage_access_for_queue(
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                queue_kind,
                            );
                            let b = VkImageMemoryBarrier {
                                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                p_next: ptr::null(),
                                src_access_mask: sa,
                                dst_access_mask: da,
                                old_layout: img_ref.current_layout,
                                new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                image: di,
                                subresource_range: VkImageSubresourceRange {
                                    aspect_mask: if is_d {
                                        VK_IMAGE_ASPECT_DEPTH_BIT
                                    } else {
                                        VK_IMAGE_ASPECT_COLOR_BIT
                                    },
                                    base_mip_level: 0,
                                    level_count: imips,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                },
                            };
                            unsafe {
                                (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                                    vk_cmd,
                                    ss,
                                    ds,
                                    0,
                                    0,
                                    ptr::null(),
                                    0,
                                    ptr::null(),
                                    1,
                                    &b,
                                );
                            }
                            img_ref.current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                            vk_barriers += 1;
                        }
                        let mip = (*dst_mip).min(imips.saturating_sub(1));
                        let mw = (iw >> mip).max(1);
                        let mh = (ih >> mip).max(1);
                        let cw = (*width).max(1).min(mw.saturating_sub(*dst_x));
                        let ch = (*height).max(1).min(mh.saturating_sub(*dst_y));
                        let bpp = dxgi_format_byte_size(dxgi).max(4);
                        let row_len_texels = if *row_pitch >= cw * bpp && (*row_pitch % bpp) == 0 {
                            *row_pitch / bpp
                        } else {
                            cw
                        };
                        let row_stride_bytes = u64::from(row_len_texels) * u64::from(bpp);
                        let min_copy_bytes = if ch == 0 {
                            0
                        } else {
                            u64::from(ch - 1)
                                .saturating_mul(row_stride_bytes)
                                .saturating_add(u64::from(cw) * u64::from(bpp))
                        };
                        if cw > 0
                            && ch > 0
                            && *src_offset < s_sz
                            && src_offset.saturating_add(min_copy_bytes) <= s_sz
                        {
                            let bic = VkBufferImageCopy {
                                buffer_offset: *src_offset,
                                buffer_row_length: row_len_texels,
                                buffer_image_height: ch,
                                image_subresource: VkImageSubresourceLayers {
                                    aspect_mask: if is_d {
                                        VK_IMAGE_ASPECT_DEPTH_BIT
                                    } else {
                                        VK_IMAGE_ASPECT_COLOR_BIT
                                    },
                                    mip_level: mip,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                },
                                image_offset: [*dst_x as i32, *dst_y as i32, 0],
                                image_extent: [cw, ch, 1],
                            };
                            unsafe {
                                (self.vk_dev.device_fns().cmd_copy_buffer_to_image)(
                                    vk_cmd,
                                    sb,
                                    di,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    1,
                                    &bic,
                                );
                            }
                            self.emit_global_rw_barrier_for_queue(
                                vk_cmd,
                                queue_kind,
                                &mut vk_barriers,
                            );
                        }
                    }
                }
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id,
                    dst_offset,
                    row_pitch,
                    width,
                    height,
                    src_tex_id,
                    src_mip,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    let dst_buf = self
                        .buffers
                        .get(dst_buf_id)
                        .map(|b| (b.buffer, b.size_bytes));
                    let src_meta = self.images.get(src_tex_id).map(|i| {
                        (
                            i.image,
                            i.dxgi_format,
                            i.width,
                            i.height,
                            i.mip_levels,
                            i.is_depth,
                        )
                    });
                    if let (Some((db, d_sz)), Some((si, dxgi, iw, ih, imips, is_d))) =
                        (dst_buf, src_meta)
                    {
                        let img_ref = self.images.get_mut(src_tex_id).unwrap();
                        if img_ref.current_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL {
                            let (ss, sa) =
                                layout_stage_access_for_queue(img_ref.current_layout, queue_kind);
                            let (ds, da) = layout_stage_access_for_queue(
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                queue_kind,
                            );
                            let b = VkImageMemoryBarrier {
                                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                p_next: ptr::null(),
                                src_access_mask: sa,
                                dst_access_mask: da,
                                old_layout: img_ref.current_layout,
                                new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                image: si,
                                subresource_range: VkImageSubresourceRange {
                                    aspect_mask: if is_d {
                                        VK_IMAGE_ASPECT_DEPTH_BIT
                                    } else {
                                        VK_IMAGE_ASPECT_COLOR_BIT
                                    },
                                    base_mip_level: 0,
                                    level_count: imips,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                },
                            };
                            unsafe {
                                (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                                    vk_cmd,
                                    ss,
                                    ds,
                                    0,
                                    0,
                                    ptr::null(),
                                    0,
                                    ptr::null(),
                                    1,
                                    &b,
                                );
                            }
                            img_ref.current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                            vk_barriers += 1;
                        }
                        let mip = (*src_mip).min(imips.saturating_sub(1));
                        let mw = (iw >> mip).max(1);
                        let mh = (ih >> mip).max(1);
                        let cw = (*width).max(1).min(mw);
                        let ch = (*height).max(1).min(mh);
                        let bpp = dxgi_format_byte_size(dxgi).max(4);
                        let row_len_texels = if *row_pitch >= cw * bpp && (*row_pitch % bpp) == 0 {
                            *row_pitch / bpp
                        } else {
                            cw
                        };
                        if *dst_offset < d_sz {
                            let bic = VkBufferImageCopy {
                                buffer_offset: *dst_offset,
                                buffer_row_length: row_len_texels,
                                buffer_image_height: ch,
                                image_subresource: VkImageSubresourceLayers {
                                    aspect_mask: if is_d {
                                        VK_IMAGE_ASPECT_DEPTH_BIT
                                    } else {
                                        VK_IMAGE_ASPECT_COLOR_BIT
                                    },
                                    mip_level: mip,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                },
                                image_offset: [0, 0, 0],
                                image_extent: [cw, ch, 1],
                            };
                            unsafe {
                                (self.vk_dev.device_fns().cmd_copy_image_to_buffer)(
                                    vk_cmd,
                                    si,
                                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    db,
                                    1,
                                    &bic,
                                );
                            }
                            self.emit_global_rw_barrier_for_queue(
                                vk_cmd,
                                queue_kind,
                                &mut vk_barriers,
                            );
                        }
                    }
                }
                D3d12ExecCommand::CopyTextureToTexture {
                    dst_id,
                    src_id,
                    dst_mip,
                    src_mip,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    if dst_id != src_id
                        && self.images.contains_key(dst_id)
                        && self.images.contains_key(src_id)
                    {
                        let src_meta = {
                            let s = self.images.get_mut(src_id).unwrap();
                            let h = s.image;
                            let layout = s.current_layout;
                            if layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL {
                                let (ss, sa) = layout_stage_access_for_queue(layout, queue_kind);
                                let (ds, da) = layout_stage_access_for_queue(
                                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    queue_kind,
                                );
                                let b = VkImageMemoryBarrier {
                                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                    p_next: ptr::null(),
                                    src_access_mask: sa,
                                    dst_access_mask: da,
                                    old_layout: layout,
                                    new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                    image: h,
                                    subresource_range: VkImageSubresourceRange {
                                        aspect_mask: if s.is_depth {
                                            VK_IMAGE_ASPECT_DEPTH_BIT
                                        } else {
                                            VK_IMAGE_ASPECT_COLOR_BIT
                                        },
                                        base_mip_level: 0,
                                        level_count: s.mip_levels,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    },
                                };
                                unsafe {
                                    (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                                        vk_cmd,
                                        ss,
                                        ds,
                                        0,
                                        0,
                                        ptr::null(),
                                        0,
                                        ptr::null(),
                                        1,
                                        &b,
                                    );
                                }
                                s.current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                vk_barriers += 1;
                            }
                            (h, s.width, s.height, s.mip_levels, s.is_depth)
                        };
                        let dst_meta = {
                            let d = self.images.get_mut(dst_id).unwrap();
                            let h = d.image;
                            let layout = d.current_layout;
                            if layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL {
                                let (ss, sa) = layout_stage_access_for_queue(layout, queue_kind);
                                let (ds, da) = layout_stage_access_for_queue(
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    queue_kind,
                                );
                                let b = VkImageMemoryBarrier {
                                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                    p_next: ptr::null(),
                                    src_access_mask: sa,
                                    dst_access_mask: da,
                                    old_layout: layout,
                                    new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                    image: h,
                                    subresource_range: VkImageSubresourceRange {
                                        aspect_mask: if d.is_depth {
                                            VK_IMAGE_ASPECT_DEPTH_BIT
                                        } else {
                                            VK_IMAGE_ASPECT_COLOR_BIT
                                        },
                                        base_mip_level: 0,
                                        level_count: d.mip_levels,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    },
                                };
                                unsafe {
                                    (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                                        vk_cmd,
                                        ss,
                                        ds,
                                        0,
                                        0,
                                        ptr::null(),
                                        0,
                                        ptr::null(),
                                        1,
                                        &b,
                                    );
                                }
                                d.current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                vk_barriers += 1;
                            }
                            (h, d.width, d.height, d.mip_levels, d.is_depth)
                        };
                        let sm = (*src_mip).min(src_meta.3.saturating_sub(1));
                        let dm = (*dst_mip).min(dst_meta.3.saturating_sub(1));
                        let cw = (src_meta.1 >> sm).max(1).min((dst_meta.1 >> dm).max(1));
                        let ch = (src_meta.2 >> sm).max(1).min((dst_meta.2 >> dm).max(1));
                        let ic = VkImageCopy {
                            src_subresource: VkImageSubresourceLayers {
                                aspect_mask: if src_meta.4 {
                                    VK_IMAGE_ASPECT_DEPTH_BIT
                                } else {
                                    VK_IMAGE_ASPECT_COLOR_BIT
                                },
                                mip_level: sm,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                            src_offset: [0, 0, 0],
                            dst_subresource: VkImageSubresourceLayers {
                                aspect_mask: if dst_meta.4 {
                                    VK_IMAGE_ASPECT_DEPTH_BIT
                                } else {
                                    VK_IMAGE_ASPECT_COLOR_BIT
                                },
                                mip_level: dm,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                            dst_offset: [0, 0, 0],
                            extent: [cw, ch, 1],
                        };
                        unsafe {
                            (self.fns.cmd_copy_image)(
                                vk_cmd,
                                src_meta.0,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                dst_meta.0,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                1,
                                &ic,
                            );
                        }
                        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    }
                }
                D3d12ExecCommand::Dispatch {
                    pso_id,
                    bindings,
                    x,
                    y,
                    z,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    self.bind_compute_pso_and_descriptors(
                        vk_cmd,
                        queue_kind,
                        batch_pool,
                        *pso_id,
                        bindings,
                        &mut vk_barriers,
                    )?;
                    unsafe {
                        (self.fns.cmd_dispatch)(vk_cmd, (*x).max(1), (*y).max(1), (*z).max(1));
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    compute_dispatches += 1;
                }
                D3d12ExecCommand::DispatchIndirect {
                    pso_id,
                    bindings,
                    arg_buf_id,
                    arg_offset,
                } => {
                    if in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    self.bind_compute_pso_and_descriptors(
                        vk_cmd,
                        queue_kind,
                        batch_pool,
                        *pso_id,
                        bindings,
                        &mut vk_barriers,
                    )?;
                    if let Some(arg_b) = self.buffers.get(arg_buf_id) {
                        unsafe {
                            (self.fns.cmd_dispatch_indirect)(vk_cmd, arg_b.buffer, *arg_offset);
                        }
                    }
                    self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, &mut vk_barriers);
                    compute_dispatches += 1;
                }
                D3d12ExecCommand::DrawInstanced {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DrawIndexedInstanced {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DrawIndirect {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DrawIndexedIndirect {
                    pso_id, bindings, ..
                } => {
                    // Check if any top-level or bindless DescriptorArray TextureSrv needs layout transition -> must end active render pass before barriers.
                    let mut srv_ids = Vec::new();
                    for_each_srv_texture_id(bindings, |id| srv_ids.push(id));
                    let need_srv_transition = srv_ids.iter().any(|id| {
                        self.images.get(id).is_some_and(|i| {
                            i.current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                        })
                    });
                    if need_srv_transition && in_render_pass {
                        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
                        in_render_pass = false;
                    }
                    if !in_render_pass {
                        // Transition all TextureSrvs (including bindless DescriptorArray entries) BEFORE vkCmdBeginRendering.
                        self.transition_srv_textures_to_shader_read(
                            vk_cmd,
                            queue_kind,
                            &srv_ids,
                            &mut vk_barriers,
                        );
                    }

                    // Resolve current RT/DS formats, views, and area
                    let mut rt_formats = Vec::new();
                    let mut rt_infos = Vec::new();
                    let mut area_w = u32::MAX;
                    let mut area_h = u32::MAX;
                    for &(rtv_id, mip) in &cur_rtvs {
                        let (fmt, w, h) = {
                            let img = self.images.get_mut(&rtv_id).ok_or_else(|| {
                                AlError::invalid_input(
                                    "rhi::d3d12_vk_exec",
                                    format!("unknown RTV image {rtv_id}"),
                                )
                            })?;
                            if !in_render_pass
                                && img.current_layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                            {
                                let (ss, sa) =
                                    layout_stage_access_for_queue(img.current_layout, queue_kind);
                                let (ds, da) = layout_stage_access_for_queue(
                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                    queue_kind,
                                );
                                let b = VkImageMemoryBarrier {
                                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                    p_next: ptr::null(),
                                    src_access_mask: sa,
                                    dst_access_mask: da,
                                    old_layout: img.current_layout,
                                    new_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                    image: img.image,
                                    subresource_range: VkImageSubresourceRange {
                                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                                        base_mip_level: 0,
                                        level_count: img.mip_levels,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    },
                                };
                                unsafe {
                                    (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                                        vk_cmd,
                                        ss,
                                        ds,
                                        0,
                                        0,
                                        ptr::null(),
                                        0,
                                        ptr::null(),
                                        1,
                                        &b,
                                    );
                                }
                                img.current_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                vk_barriers += 1;
                            }
                            let mw =
                                (img.width >> mip.min(img.mip_levels.saturating_sub(1))).max(1);
                            let mh =
                                (img.height >> mip.min(img.mip_levels.saturating_sub(1))).max(1);
                            (img.vk_format, mw, mh)
                        };
                        let view = self.get_or_create_view_for_id(rtv_id, mip, 1)?;
                        area_w = area_w.min(w);
                        area_h = area_h.min(h);
                        rt_formats.push(fmt);
                        rt_infos.push(VkRenderingAttachmentInfo {
                            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                            p_next: ptr::null(),
                            image_view: view,
                            image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                            resolve_mode: 0,
                            resolve_image_view: 0,
                            resolve_image_layout: 0,
                            load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                            store_op: VK_ATTACHMENT_STORE_OP_STORE,
                            clear_value: VkClearValue {
                                color: VkClearColorValue { float32: [0.0; 4] },
                            },
                        });
                    }
                    let mut depth_format = 0u32;
                    let depth_att = if let Some((dsv_id, mip)) = cur_dsv {
                        let (fmt, w, h) = {
                            let img = self.images.get_mut(&dsv_id).ok_or_else(|| {
                                AlError::invalid_input(
                                    "rhi::d3d12_vk_exec",
                                    format!("unknown DSV image {dsv_id}"),
                                )
                            })?;
                            if !in_render_pass
                                && img.current_layout
                                    != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                            {
                                let (ss, sa) =
                                    layout_stage_access_for_queue(img.current_layout, queue_kind);
                                let (ds, da) = layout_stage_access_for_queue(
                                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                    queue_kind,
                                );
                                let b = VkImageMemoryBarrier {
                                    s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                    p_next: ptr::null(),
                                    src_access_mask: sa,
                                    dst_access_mask: da,
                                    old_layout: img.current_layout,
                                    new_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                                    image: img.image,
                                    subresource_range: VkImageSubresourceRange {
                                        aspect_mask: VK_IMAGE_ASPECT_DEPTH_BIT,
                                        base_mip_level: 0,
                                        level_count: img.mip_levels,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    },
                                };
                                unsafe {
                                    (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                                        vk_cmd,
                                        ss,
                                        ds,
                                        0,
                                        0,
                                        ptr::null(),
                                        0,
                                        ptr::null(),
                                        1,
                                        &b,
                                    );
                                }
                                img.current_layout =
                                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                                vk_barriers += 1;
                            }
                            let mw =
                                (img.width >> mip.min(img.mip_levels.saturating_sub(1))).max(1);
                            let mh =
                                (img.height >> mip.min(img.mip_levels.saturating_sub(1))).max(1);
                            (img.vk_format, mw, mh)
                        };
                        let view = self.get_or_create_view_for_id(dsv_id, mip, 1)?;
                        area_w = area_w.min(w);
                        area_h = area_h.min(h);
                        depth_format = fmt;
                        Some(VkRenderingAttachmentInfo {
                            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                            p_next: ptr::null(),
                            image_view: view,
                            image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            resolve_mode: 0,
                            resolve_image_view: 0,
                            resolve_image_layout: 0,
                            load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                            store_op: VK_ATTACHMENT_STORE_OP_STORE,
                            clear_value: VkClearValue {
                                depth_stencil: [1.0f32.to_bits(), 0],
                            },
                        })
                    } else {
                        None
                    };
                    if area_w == u32::MAX {
                        area_w = 1;
                        area_h = 1;
                    }

                    if !in_render_pass {
                        let ri = VkRenderingInfo {
                            s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                            p_next: ptr::null(),
                            flags: 0,
                            render_area: VkRect2D {
                                offset: [0, 0],
                                extent: [area_w, area_h],
                            },
                            layer_count: 1,
                            view_mask: 0,
                            color_attachment_count: rt_infos.len() as u32,
                            p_color_attachments: if rt_infos.is_empty() {
                                ptr::null()
                            } else {
                                rt_infos.as_ptr()
                            },
                            p_depth_attachment: depth_att.as_ref().map_or(ptr::null(), |d| {
                                (d as *const VkRenderingAttachmentInfo).cast::<c_void>()
                            }),
                            p_stencil_attachment: ptr::null(),
                        };
                        unsafe { (self.vk_dev.device_fns().cmd_begin_rendering)(vk_cmd, &ri) };
                        in_render_pass = true;
                    }

                    let mut vb_strides = BTreeMap::new();
                    for (&slot, &(_, _, stride)) in &cur_vbs {
                        vb_strides.insert(slot, stride);
                    }
                    let (pipe, pipe_layout, set_layout, binding_defs) = self
                        .get_or_create_graphics_pipeline(
                            *pso_id,
                            &vb_strides,
                            cur_topology,
                            &rt_formats,
                            depth_format,
                        )?;
                    let dset = self.allocate_and_write_descriptor_set(
                        batch_pool,
                        set_layout,
                        &binding_defs,
                        bindings,
                    )?;

                    let vp = cur_viewports.first().copied().unwrap_or([
                        0.0,
                        0.0,
                        area_w as f32,
                        area_h as f32,
                        0.0,
                        1.0,
                    ]);
                    // Negative viewport height aligns Vulkan screen Y (+Y down) with D3D12 clip-space (+Y up).
                    let vk_vp = VkViewport {
                        x: vp[0],
                        y: vp[1] + vp[3].max(1.0),
                        width: vp[2].max(1.0),
                        height: -vp[3].max(1.0),
                        min_depth: vp[4],
                        max_depth: vp[5],
                    };
                    let sc = cur_scissors.first().copied().unwrap_or([
                        0,
                        0,
                        area_w as i32,
                        area_h as i32,
                    ]);
                    let sx = sc[0].clamp(0, area_w as i32);
                    let sy = sc[1].clamp(0, area_h as i32);
                    let sw = (sc[2].saturating_sub(sx)).clamp(0, (area_w as i32) - sx) as u32;
                    let sh = (sc[3].saturating_sub(sy)).clamp(0, (area_h as i32) - sy) as u32;
                    let vk_sc = VkRect2D {
                        offset: [sx, sy],
                        extent: [sw, sh],
                    };

                    unsafe {
                        let d = self.vk_dev.device_fns();
                        (d.cmd_bind_pipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                        (d.cmd_set_viewport)(vk_cmd, 0, 1, &vk_vp);
                        (d.cmd_set_scissor)(vk_cmd, 0, 1, &vk_sc);
                        if dset != VK_NULL_HANDLE {
                            (self.fns.cmd_bind_descriptor_sets)(
                                vk_cmd,
                                VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipe_layout,
                                0,
                                1,
                                &dset,
                                0,
                                ptr::null(),
                            );
                        }
                    }

                    // Bind vertex buffers if declared on PSO
                    for (&slot, &(vb_id, vb_off, _)) in &cur_vbs {
                        if let Some(buf) = self.buffers.get(&vb_id) {
                            unsafe {
                                (self.vk_dev.device_fns().cmd_bind_vertex_buffers)(
                                    vk_cmd,
                                    slot,
                                    1,
                                    &buf.buffer,
                                    &vb_off,
                                );
                            }
                        }
                    }

                    match command {
                        D3d12ExecCommand::DrawInstanced {
                            vertex_count,
                            instance_count,
                            first_vertex,
                            first_instance,
                            ..
                        } => unsafe {
                            (self.vk_dev.device_fns().cmd_draw)(
                                vk_cmd,
                                *vertex_count,
                                (*instance_count).max(1),
                                *first_vertex,
                                *first_instance,
                            );
                        },
                        D3d12ExecCommand::DrawIndexedInstanced {
                            index_count,
                            instance_count,
                            first_index,
                            vertex_offset,
                            first_instance,
                            ..
                        } => {
                            if let Some((ib_id, ib_off, ib_fmt)) = cur_ib {
                                if let Some(buf) = self.buffers.get(&ib_id) {
                                    let idx_ty = if ib_fmt == 42 {
                                        VK_INDEX_TYPE_UINT32
                                    } else {
                                        VK_INDEX_TYPE_UINT16
                                    };
                                    unsafe {
                                        let d = self.vk_dev.device_fns();
                                        (d.cmd_bind_index_buffer)(
                                            vk_cmd, buf.buffer, ib_off, idx_ty,
                                        );
                                        (d.cmd_draw_indexed)(
                                            vk_cmd,
                                            *index_count,
                                            (*instance_count).max(1),
                                            *first_index,
                                            *vertex_offset,
                                            *first_instance,
                                        );
                                    }
                                }
                            }
                        }
                        D3d12ExecCommand::DrawIndirect {
                            arg_buf_id,
                            arg_offset,
                            count_buf_id,
                            count_offset,
                            max_count,
                            stride,
                            ..
                        } => {
                            if let Some(arg_b) = self.buffers.get(arg_buf_id) {
                                let eff_stride = (*stride).max(16);
                                if let (Some(cnt_id), Some(count_fn)) =
                                    (*count_buf_id, self.fns.cmd_draw_indirect_count)
                                {
                                    if let Some(cnt_b) = self.buffers.get(&cnt_id) {
                                        unsafe {
                                            count_fn(
                                                vk_cmd,
                                                arg_b.buffer,
                                                *arg_offset,
                                                cnt_b.buffer,
                                                *count_offset,
                                                (*max_count).max(1),
                                                eff_stride,
                                            );
                                        }
                                    } else {
                                        unsafe {
                                            (self.fns.cmd_draw_indirect)(
                                                vk_cmd,
                                                arg_b.buffer,
                                                *arg_offset,
                                                *max_count,
                                                eff_stride,
                                            );
                                        }
                                    }
                                } else {
                                    unsafe {
                                        (self.fns.cmd_draw_indirect)(
                                            vk_cmd,
                                            arg_b.buffer,
                                            *arg_offset,
                                            *max_count,
                                            eff_stride,
                                        );
                                    }
                                }
                            }
                        }
                        D3d12ExecCommand::DrawIndexedIndirect {
                            arg_buf_id,
                            arg_offset,
                            count_buf_id,
                            count_offset,
                            max_count,
                            stride,
                            ..
                        } => {
                            if let (Some((ib_id, ib_off, ib_fmt)), Some(arg_b)) =
                                (cur_ib, self.buffers.get(arg_buf_id))
                            {
                                if let Some(ib) = self.buffers.get(&ib_id) {
                                    let idx_ty = if ib_fmt == 42 {
                                        VK_INDEX_TYPE_UINT32
                                    } else {
                                        VK_INDEX_TYPE_UINT16
                                    };
                                    let eff_stride = (*stride).max(20);
                                    unsafe {
                                        (self.vk_dev.device_fns().cmd_bind_index_buffer)(
                                            vk_cmd, ib.buffer, ib_off, idx_ty,
                                        );
                                    }
                                    if let (Some(cnt_id), Some(count_fn)) =
                                        (*count_buf_id, self.fns.cmd_draw_indexed_indirect_count)
                                    {
                                        if let Some(cnt_b) = self.buffers.get(&cnt_id) {
                                            unsafe {
                                                count_fn(
                                                    vk_cmd,
                                                    arg_b.buffer,
                                                    *arg_offset,
                                                    cnt_b.buffer,
                                                    *count_offset,
                                                    (*max_count).max(1),
                                                    eff_stride,
                                                );
                                            }
                                        } else {
                                            unsafe {
                                                (self.fns.cmd_draw_indexed_indirect)(
                                                    vk_cmd,
                                                    arg_b.buffer,
                                                    *arg_offset,
                                                    *max_count,
                                                    eff_stride,
                                                );
                                            }
                                        }
                                    } else {
                                        unsafe {
                                            (self.fns.cmd_draw_indexed_indirect)(
                                                vk_cmd,
                                                arg_b.buffer,
                                                *arg_offset,
                                                *max_count,
                                                eff_stride,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                    draw_calls += 1;
                }
            }
        }

        if in_render_pass {
            unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
        }
        Ok((draw_calls, compute_dispatches, vk_barriers))
    }

    fn transition_srv_textures_to_shader_read(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        resource_ids: &[u64],
        vk_barriers: &mut usize,
    ) {
        for &resource_id in resource_ids {
            if let Some(img) = self.images.get_mut(&resource_id) {
                let ih = img.image;
                if img.current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL {
                    let (ss, sa) = layout_stage_access_for_queue(img.current_layout, queue_kind);
                    let (ds, da) = layout_stage_access_for_queue(
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        queue_kind,
                    );
                    let b = VkImageMemoryBarrier {
                        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        p_next: ptr::null(),
                        src_access_mask: sa,
                        dst_access_mask: da,
                        old_layout: img.current_layout,
                        new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        image: ih,
                        subresource_range: VkImageSubresourceRange {
                            aspect_mask: if img.is_depth {
                                VK_IMAGE_ASPECT_DEPTH_BIT
                            } else {
                                VK_IMAGE_ASPECT_COLOR_BIT
                            },
                            base_mip_level: 0,
                            level_count: img.mip_levels,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                    };
                    unsafe {
                        (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                            vk_cmd,
                            ss,
                            ds,
                            0,
                            0,
                            ptr::null(),
                            0,
                            ptr::null(),
                            1,
                            &b,
                        );
                    }
                    img.current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    *vk_barriers += 1;
                }
            }
        }
    }

    fn bind_compute_pso_and_descriptors(
        &mut self,
        vk_cmd: VkCommandBuffer,
        queue_kind: D3d12ExecQueueKind,
        batch_pool: VkDescriptorPool,
        pso_id: u64,
        bindings: &[D3d12ExecBoundSlot],
        vk_barriers: &mut usize,
    ) -> Result<(), AlError> {
        let mut srv_ids = Vec::new();
        for_each_srv_texture_id(bindings, |id| srv_ids.push(id));
        self.transition_srv_textures_to_shader_read(vk_cmd, queue_kind, &srv_ids, vk_barriers);
        self.emit_global_rw_barrier_for_queue(vk_cmd, queue_kind, vk_barriers);
        let (pipe, pipe_layout, set_layout, binding_defs) = {
            let cp = self.cmp_pipelines.get(&pso_id).ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown compute PSO {pso_id}"),
                )
            })?;
            (
                cp.pipeline,
                cp.layout.pipe_layout,
                cp.layout.set_layout,
                cp.layout.binding_defs.clone(),
            )
        };
        let dset = self.allocate_and_write_descriptor_set(
            batch_pool,
            set_layout,
            &binding_defs,
            bindings,
        )?;
        unsafe {
            (self.vk_dev.device_fns().cmd_bind_pipeline)(
                vk_cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe,
            );
            if dset != VK_NULL_HANDLE {
                (self.fns.cmd_bind_descriptor_sets)(
                    vk_cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe_layout,
                    0,
                    1,
                    &dset,
                    0,
                    ptr::null(),
                );
            }
        }
        Ok(())
    }

    fn get_or_create_view_for_id(
        &mut self,
        res_id: u64,
        base_mip: u32,
        level_count: u32,
    ) -> Result<VkImageView, AlError> {
        let img = self.images.get(&res_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("missing image {res_id}"))
        })?;
        let base = base_mip.min(img.mip_levels.saturating_sub(1));
        let max_avail = img.mip_levels.saturating_sub(base).max(1);
        let levels = if level_count == 0 || level_count == u32::MAX {
            max_avail
        } else {
            level_count.min(max_avail)
        };
        if let Some(&v) = img.views.get(&(base, levels)) {
            return Ok(v);
        }
        let ci = VkImageViewCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image: img.image,
            view_type: VK_IMAGE_VIEW_TYPE_2D,
            format: img.vk_format,
            components: [0, 0, 0, 0],
            subresource_range: VkImageSubresourceRange {
                aspect_mask: if img.is_depth {
                    VK_IMAGE_ASPECT_DEPTH_BIT
                } else {
                    VK_IMAGE_ASPECT_COLOR_BIT
                },
                base_mip_level: base,
                level_count: levels,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        let mut view: VkImageView = VK_NULL_HANDLE;
        if unsafe {
            (self.vk_dev.device_fns().create_image_view)(
                self.vk_dev.vk_device(),
                &ci,
                ptr::null(),
                &mut view,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateImageView failed",
            ));
        }
        self.images
            .get_mut(&res_id)
            .unwrap()
            .views
            .insert((base, levels), view);
        Ok(view)
    }

    fn allocate_and_write_descriptor_set(
        &mut self,
        pool: VkDescriptorPool,
        set_layout: VkDescriptorSetLayout,
        binding_defs: &[(u32, u32, u32)],
        provided: &[D3d12ExecBoundSlot],
    ) -> Result<VkDescriptorSet, AlError> {
        if binding_defs.is_empty() {
            return Ok(VK_NULL_HANDLE);
        }
        let alloc_ci = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: pool,
            descriptor_set_count: 1,
            p_set_layouts: &set_layout,
        };
        let mut dset: VkDescriptorSet = VK_NULL_HANDLE;
        let alloc_res = unsafe {
            (self.fns.allocate_descriptor_sets)(self.vk_dev.vk_device(), &alloc_ci, &mut dset)
        };
        if alloc_res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkAllocateDescriptorSets failed: {alloc_res}"),
            ));
        }

        // Pre-allocate storage so pointers in VkWriteDescriptorSet stay valid until update_descriptor_sets.
        enum InfoKind {
            Buf(VkDescriptorBufferInfo),
            Img(VkDescriptorImageInfo),
        }
        let mut infos: Vec<(u32, u32, u32, InfoKind)> = Vec::with_capacity(binding_defs.len());

        for &(binding, vk_ty, _) in binding_defs {
            let matched = provided.iter().find(|p| p.spirv_binding == binding);
            if let Some(D3d12ExecResolvedBinding::DescriptorArray(items)) =
                matched.map(|m| &m.payload)
            {
                let entries: &[(u32, D3d12ExecResolvedBinding)] = items.as_slice();
                if entries.is_empty() {
                    match vk_ty {
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER => {
                            let db = self.dummy_buf.as_ref().unwrap();
                            infos.push((
                                binding,
                                0,
                                vk_ty,
                                InfoKind::Buf(VkDescriptorBufferInfo {
                                    buffer: db.buffer,
                                    offset: 0,
                                    range: VK_WHOLE_SIZE,
                                }),
                            ));
                        }
                        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE => {
                            let dt = self.dummy_tex.as_ref().unwrap();
                            let view = *dt.views.values().next().unwrap();
                            infos.push((
                                binding,
                                0,
                                vk_ty,
                                InfoKind::Img(VkDescriptorImageInfo {
                                    sampler: 0,
                                    image_view: view,
                                    image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                }),
                            ));
                        }
                        _ => {
                            infos.push((
                                binding,
                                0,
                                VK_DESCRIPTOR_TYPE_SAMPLER,
                                InfoKind::Img(VkDescriptorImageInfo {
                                    sampler: self.default_sampler,
                                    image_view: 0,
                                    image_layout: 0,
                                }),
                            ));
                        }
                    }
                } else {
                    for (arr_idx, sub) in entries {
                        let dst_idx = (*arr_idx).min(BINDLESS_DESCRIPTOR_ARRAY_CAPACITY - 1);
                        match (vk_ty, sub) {
                            (
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                D3d12ExecResolvedBinding::StorageBuffer {
                                    resource_id,
                                    offset,
                                    size,
                                },
                            ) => {
                                let info = if let Some(b) = self.buffers.get(resource_id) {
                                    let off = (*offset).min(b.size_bytes.saturating_sub(4));
                                    let rng = if *size == 0 {
                                        VK_WHOLE_SIZE
                                    } else {
                                        (*size).min(b.size_bytes - off).max(4)
                                    };
                                    VkDescriptorBufferInfo {
                                        buffer: b.buffer,
                                        offset: off,
                                        range: rng,
                                    }
                                } else {
                                    let db = self.dummy_buf.as_ref().unwrap();
                                    VkDescriptorBufferInfo {
                                        buffer: db.buffer,
                                        offset: 0,
                                        range: VK_WHOLE_SIZE,
                                    }
                                };
                                infos.push((binding, dst_idx, vk_ty, InfoKind::Buf(info)));
                            }
                            (
                                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                D3d12ExecResolvedBinding::TextureSrv {
                                    resource_id,
                                    most_detailed_mip,
                                    mip_levels,
                                },
                            ) => {
                                let view = if self.images.contains_key(resource_id) {
                                    self.get_or_create_view_for_id(
                                        *resource_id,
                                        *most_detailed_mip,
                                        *mip_levels,
                                    )?
                                } else {
                                    let dt = self.dummy_tex.as_ref().unwrap();
                                    *dt.views.values().next().unwrap()
                                };
                                infos.push((
                                    binding,
                                    dst_idx,
                                    vk_ty,
                                    InfoKind::Img(VkDescriptorImageInfo {
                                        sampler: 0,
                                        image_view: view,
                                        image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    }),
                                ));
                            }
                            (VK_DESCRIPTOR_TYPE_SAMPLER, samp_binding) => {
                                let samp = self.get_or_create_sampler(samp_binding)?;
                                infos.push((
                                    binding,
                                    dst_idx,
                                    VK_DESCRIPTOR_TYPE_SAMPLER,
                                    InfoKind::Img(VkDescriptorImageInfo {
                                        sampler: samp,
                                        image_view: 0,
                                        image_layout: 0,
                                    }),
                                ));
                            }
                            _ => {}
                        }
                    }
                }
                continue;
            }
            match vk_ty {
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER => {
                    let info = match matched.map(|m| &m.payload) {
                        Some(D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id,
                            offset,
                            size,
                        }) => {
                            if let Some(b) = self.buffers.get(resource_id) {
                                let off = (*offset).min(b.size_bytes.saturating_sub(16));
                                let rng = if *size == 0 {
                                    b.size_bytes - off
                                } else {
                                    (*size).min(b.size_bytes - off).max(16)
                                };
                                VkDescriptorBufferInfo {
                                    buffer: b.buffer,
                                    offset: off,
                                    range: rng,
                                }
                            } else {
                                let db = self.dummy_buf.as_ref().unwrap();
                                VkDescriptorBufferInfo {
                                    buffer: db.buffer,
                                    offset: 0,
                                    range: db.size_bytes,
                                }
                            }
                        }
                        Some(D3d12ExecResolvedBinding::InlineConstants { words }) => {
                            let buf = self.alloc_inline_ubo(words)?;
                            VkDescriptorBufferInfo {
                                buffer: buf,
                                offset: 0,
                                range: (words.len() * 4).max(256) as u64,
                            }
                        }
                        _ => {
                            let db = self.dummy_buf.as_ref().unwrap();
                            VkDescriptorBufferInfo {
                                buffer: db.buffer,
                                offset: 0,
                                range: db.size_bytes,
                            }
                        }
                    };
                    infos.push((binding, 0, vk_ty, InfoKind::Buf(info)));
                }
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER => {
                    let info = match matched.map(|m| &m.payload) {
                        Some(D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id,
                            offset,
                            size,
                        }) => {
                            if let Some(b) = self.buffers.get(resource_id) {
                                let off = (*offset).min(b.size_bytes.saturating_sub(4));
                                let rng = if *size == 0 {
                                    VK_WHOLE_SIZE
                                } else {
                                    (*size).min(b.size_bytes - off).max(4)
                                };
                                VkDescriptorBufferInfo {
                                    buffer: b.buffer,
                                    offset: off,
                                    range: rng,
                                }
                            } else {
                                let db = self.dummy_buf.as_ref().unwrap();
                                VkDescriptorBufferInfo {
                                    buffer: db.buffer,
                                    offset: 0,
                                    range: VK_WHOLE_SIZE,
                                }
                            }
                        }
                        _ => {
                            let db = self.dummy_buf.as_ref().unwrap();
                            VkDescriptorBufferInfo {
                                buffer: db.buffer,
                                offset: 0,
                                range: VK_WHOLE_SIZE,
                            }
                        }
                    };
                    infos.push((binding, 0, vk_ty, InfoKind::Buf(info)));
                }
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE => {
                    let view = match matched.map(|m| &m.payload) {
                        Some(D3d12ExecResolvedBinding::TextureSrv {
                            resource_id,
                            most_detailed_mip,
                            mip_levels,
                        }) if self.images.contains_key(resource_id) => self
                            .get_or_create_view_for_id(
                                *resource_id,
                                *most_detailed_mip,
                                *mip_levels,
                            )?,
                        _ => {
                            let dt = self.dummy_tex.as_ref().unwrap();
                            *dt.views.values().next().unwrap()
                        }
                    };
                    infos.push((
                        binding,
                        0,
                        vk_ty,
                        InfoKind::Img(VkDescriptorImageInfo {
                            sampler: 0,
                            image_view: view,
                            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        }),
                    ));
                }
                _ => {
                    let samp = match matched {
                        Some(slot) => self.get_or_create_sampler(&slot.payload)?,
                        None => self.default_sampler,
                    };
                    infos.push((
                        binding,
                        0,
                        VK_DESCRIPTOR_TYPE_SAMPLER,
                        InfoKind::Img(VkDescriptorImageInfo {
                            sampler: samp,
                            image_view: 0,
                            image_layout: 0,
                        }),
                    ));
                }
            }
        }

        let mut writes = Vec::with_capacity(infos.len());
        for (binding, arr_idx, vk_ty, info) in &infos {
            match info {
                InfoKind::Buf(bi) => writes.push(VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: dset,
                    dst_binding: *binding,
                    dst_array_element: *arr_idx,
                    descriptor_count: 1,
                    descriptor_type: *vk_ty,
                    p_image_info: ptr::null(),
                    p_buffer_info: bi,
                    p_texel_buffer_view: ptr::null(),
                }),
                InfoKind::Img(ii) => writes.push(VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: dset,
                    dst_binding: *binding,
                    dst_array_element: *arr_idx,
                    descriptor_count: 1,
                    descriptor_type: *vk_ty,
                    p_image_info: ii,
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                }),
            }
        }
        unsafe {
            (self.fns.update_descriptor_sets)(
                self.vk_dev.vk_device(),
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
        }
        Ok(dset)
    }

    /// Ensures a resource exists in Vulkan and uploads updated CPU buffer contents when host-visible.
    pub fn sync_resource_buffer_bytes(
        &mut self,
        spec: &D3d12ExecResourceSpec,
        bytes: &[u8],
    ) -> Result<(), AlError> {
        self.ensure_resource(spec)?;
        self.upload_bytes_to_buffer(spec.id, bytes)
    }
}

impl Drop for D3d12VkExecutor {
    fn drop(&mut self) {
        let _ = self.wait_all_pending_submissions();
        let sc_ids: Vec<u64> = self.swapchains.keys().copied().collect();
        for sc_id in sc_ids {
            if let Some(mut sc) = self.swapchains.remove(&sc_id) {
                sc.destroy();
            }
        }
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        unsafe {
            (dfns.device_wait_idle)(dev);
            for sub in self.pending_submits.drain(..) {
                self.vk_dev.free_cmd_in_pool(sub.pool, sub.cmd);
                if sub.desc_pool != VK_NULL_HANDLE {
                    (self.fns.destroy_descriptor_pool)(dev, sub.desc_pool, ptr::null());
                }
                for b in sub.inline_ubos {
                    (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                    if b.owns_memory {
                        (dfns.free_memory)(dev, b.memory, ptr::null());
                    }
                }
            }
            for &p in self.gfx_pipelines.values() {
                (dfns.destroy_pipeline)(dev, p, ptr::null());
            }
            for pso in self.gfx_pso_data.values() {
                (dfns.destroy_shader_module)(dev, pso.vs_mod, ptr::null());
                if let Some(ps) = pso.ps_mod {
                    (dfns.destroy_shader_module)(dev, ps, ptr::null());
                }
                (dfns.destroy_pipeline_layout)(dev, pso.layout.pipe_layout, ptr::null());
                (self.fns.destroy_descriptor_set_layout)(dev, pso.layout.set_layout, ptr::null());
            }
            for cp in self.cmp_pipelines.values() {
                (dfns.destroy_pipeline)(dev, cp.pipeline, ptr::null());
                (dfns.destroy_shader_module)(dev, cp.shader, ptr::null());
                (dfns.destroy_pipeline_layout)(dev, cp.layout.pipe_layout, ptr::null());
                (self.fns.destroy_descriptor_set_layout)(dev, cp.layout.set_layout, ptr::null());
            }
            for &s in self.samplers.values() {
                (self.fns.destroy_sampler)(dev, s, ptr::null());
            }
            if let Some(dt) = self.dummy_tex.take() {
                for &v in dt.views.values() {
                    (dfns.destroy_image_view)(dev, v, ptr::null());
                }
                (dfns.destroy_image)(dev, dt.image, ptr::null());
                (dfns.free_memory)(dev, dt.memory, ptr::null());
            }
            if let Some(db) = self.dummy_buf.take() {
                (dfns.destroy_buffer)(dev, db.buffer, ptr::null());
                (dfns.free_memory)(dev, db.memory, ptr::null());
            }
            for b in self.buffers.values() {
                (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                if b.owns_memory {
                    (dfns.free_memory)(dev, b.memory, ptr::null());
                }
            }
            for img in self.images.values() {
                for &v in img.views.values() {
                    (dfns.destroy_image_view)(dev, v, ptr::null());
                }
                (dfns.destroy_image)(dev, img.image, ptr::null());
                if img.owns_memory {
                    (dfns.free_memory)(dev, img.memory, ptr::null());
                }
            }
            for h in self.heaps.values() {
                (dfns.free_memory)(dev, h.memory, ptr::null());
            }
            for &(sem, _) in self.fences.values() {
                self.vk_dev.destroy_semaphore_raw(sem);
            }
            for &sem in &self.exec_tracker_sems {
                if sem != VK_NULL_HANDLE {
                    self.vk_dev.destroy_semaphore_raw(sem);
                }
            }
            if self.transfer_command_pool != 0 {
                (dfns.destroy_command_pool)(dev, self.transfer_command_pool, ptr::null());
            }
        }
    }
}

fn layout_stage_access(layout: u32) -> (VkFlags, VkFlags) {
    layout_stage_access_for_queue(layout, D3d12ExecQueueKind::Direct)
}

fn layout_stage_access_for_queue(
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
        (D3d12ExecQueueKind::Copy, _) => (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0),
        (D3d12ExecQueueKind::Compute, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT)
        }
        (D3d12ExecQueueKind::Compute, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) => {
            (VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT)
        }
        (D3d12ExecQueueKind::Compute, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) => (
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT,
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
        (D3d12ExecQueueKind::Direct, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) => (
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT,
        ),
        (D3d12ExecQueueKind::Direct, _) => (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0),
    }
}

fn dxgi_to_vk_image_format(dxgi_format: u32, is_depth: bool) -> u32 {
    if is_depth && (dxgi_format == 39 || dxgi_format == 40) {
        return VK_FORMAT_D32_SFLOAT;
    }
    match dxgi_format {
        28 => VK_FORMAT_R8G8B8A8_UNORM,
        29 => VK_FORMAT_R8G8B8A8_SRGB,
        87 => VK_FORMAT_B8G8R8A8_UNORM,
        10 => VK_FORMAT_R16G16B16A16_SFLOAT,
        2 => VK_FORMAT_R32G32B32A32_SFLOAT,
        39 | 41 => VK_FORMAT_R32_SFLOAT,
        40 => VK_FORMAT_D32_SFLOAT,
        42 => VK_FORMAT_R32_UINT,
        _ => VK_FORMAT_R8G8B8A8_UNORM,
    }
}

fn dxgi_to_vk_vertex_format(dxgi_format: u32) -> u32 {
    match dxgi_format {
        2 => VK_FORMAT_R32G32B32A32_SFLOAT,
        6 => VK_FORMAT_R32G32B32_SFLOAT,
        16 => VK_FORMAT_R32G32_SFLOAT,
        41 => VK_FORMAT_R32_SFLOAT,
        42 => VK_FORMAT_R32_UINT,
        _ => VK_FORMAT_R32G32B32A32_SFLOAT,
    }
}

fn dxgi_format_byte_size(dxgi_format: u32) -> u32 {
    match dxgi_format {
        2 => 16,
        6 => 12,
        10 | 16 => 8,
        28 | 29 | 39 | 40 | 41 | 42 | 87 => 4,
        57 => 2,
        _ => 4,
    }
}

fn d3d12_address_to_vk(addr: u32) -> u32 {
    match addr {
        1 => 0, // WRAP -> REPEAT
        2 => 1, // MIRROR -> MIRRORED_REPEAT
        3 => 2, // CLAMP -> CLAMP_TO_EDGE
        4 => 3, // BORDER -> CLAMP_TO_BORDER
        5 => 4, // MIRROR_ONCE -> MIRROR_CLAMP_TO_EDGE
        _ => 2,
    }
}

fn d3d12_cmp_to_vk(func: u32) -> u32 {
    func.saturating_sub(1).min(7)
}

fn d3d12_blend_to_vk(blend: u32) -> u32 {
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

fn d3d12_blend_op_to_vk(op: u32) -> u32 {
    op.saturating_sub(1).min(4)
}

fn d3d12_topology_to_vk(topo: u32) -> u32 {
    match topo {
        2 => VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        3 => VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
        5 => VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
        _ => VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::swapchain::PresentMode;
    use crate::wsi_presenter::SwapchainSurfaceTarget;
    use al_shader::{
        build_m8_dxil_compute_dxbc, build_m8_dxil_pixel_dxbc, build_m8_dxil_vertex_dxbc,
        compile_dxbc_to_spirv, WaveTarget,
    };

    #[test]
    fn dxil_sm6_vertex_pixel_and_compute_execute_on_live_vulkan_1_4() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let (vs, _) = compile_dxbc_to_spirv(
            &build_m8_dxil_vertex_dxbc(),
            "dxil_vs_live",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile DXIL VS");
        let (ps, _) = compile_dxbc_to_spirv(
            &build_m8_dxil_pixel_dxbc(),
            "dxil_ps_live",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile DXIL PS");
        let (cs, _) = compile_dxbc_to_spirv(
            &build_m8_dxil_compute_dxbc(),
            "dxil_cs_live",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile DXIL CS");

        let to_spec = |b: &al_shader::DxbcSpirvBinding| D3d12ExecShaderBindingSpec {
            kind: binding_kind_to_exec_code(b.kind),
            register: b.register,
            spirv_binding: b.spirv_binding,
        };
        let mut gfx_bindings: Vec<D3d12ExecShaderBindingSpec> = vs
            .bindings
            .iter()
            .chain(ps.bindings.iter())
            .map(to_spec)
            .collect();
        gfx_bindings.sort_by_key(|b| b.spirv_binding);
        gfx_bindings.dedup_by_key(|b| b.spirv_binding);

        let cmp_bindings: Vec<D3d12ExecShaderBindingSpec> =
            cs.bindings.iter().map(to_spec).collect();

        // Prepare buffers/textures:
        // 1: CBV (scale=1.0), 2: VB (triangle), 3: SRV tex (4x4 orange), 4: RTV (64x64), 5: RB tex buf
        // 10: compute SRV in, 11: compute UAV out, 12: compute RB, 13: compute CBV (mul=3.0)
        let mut vb_bytes = Vec::new();
        for (px, py, u, v) in [
            (-0.8f32, -0.8f32, 0.25f32, 0.25f32),
            (0.8, -0.8, 0.75, 0.25),
            (0.0, 0.8, 0.5, 0.75),
        ] {
            for f in [px, py, 0.0, 1.0, u, v] {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        let mut cbv_bytes = Vec::new();
        for f in [1.0f32, 0.0, 0.0, 0.0] {
            cbv_bytes.extend_from_slice(&f.to_le_bytes());
        }
        let mut tex_src = Vec::new();
        for _ in 0..16 {
            tex_src.extend_from_slice(&[220u8, 120, 48, 255]);
        }
        let mut cmp_cbv = Vec::new();
        for f in [3.0f32, 0.0, 0.0, 0.0] {
            cmp_cbv.extend_from_slice(&f.to_le_bytes());
        }
        let mut cmp_in = Vec::new();
        for i in 0..8u32 {
            cmp_in.extend_from_slice(&(i as f32 + 2.0).to_le_bytes());
        }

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
                id: 3,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 4,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 64,
                    height: 64,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 5,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 64 * 64 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 10,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 11,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 12,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 13,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
        ];

        let mut rtfs = [0u32; 8];
        rtfs[0] = 28;
        let gfx_pso = D3d12ExecGraphicsPsoSpec {
            id: 100,
            vs_spirv: vs.spirv.words,
            ps_spirv: Some(ps.spirv.words),
            bindings: gfx_bindings,
            vs_inputs: vec![("POSITION".to_owned(), 0, 0), ("TEXCOORD".to_owned(), 0, 1)],
            input_elements: vec![
                D3d12ExecInputElement {
                    semantic_name: "POSITION".to_owned(),
                    semantic_index: 0,
                    dxgi_format: 2,
                    input_slot: 0,
                    aligned_byte_offset: 0,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
                D3d12ExecInputElement {
                    semantic_name: "TEXCOORD".to_owned(),
                    semantic_index: 0,
                    dxgi_format: 16,
                    input_slot: 0,
                    aligned_byte_offset: 16,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
            ],
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 2,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: rtfs,
            dsv_format: 0,
        };
        let cmp_pso = D3d12ExecComputePsoSpec {
            id: 200,
            cs_spirv: cs.spirv.words,
            bindings: cmp_bindings,
        };

        let cmds = vec![
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 3,
                dst_mip: 0,
                dst_x: 0,
                dst_y: 0,
                src_buf_id: 6,
                src_offset: 0,
                row_pitch: 16,
                width: 4,
                height: 4,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 4,
                mip_slice: 0,
                color: [0.02, 0.02, 0.04, 1.0],
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![(4, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 64, 64]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(2, 0, 24)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 100,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: 0,
                        kind: 0,
                        stages: VK_SHADER_STAGE_VERTEX_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: 1,
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 16,
                        kind: 1,
                        stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: 3,
                            most_detailed_mip: 0,
                            mip_levels: 1,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 48,
                        kind: 3,
                        stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::Sampler {
                            filter: 0x15,
                            address_u: 3,
                            address_v: 3,
                            address_w: 3,
                            mip_lod_bias: 0.0,
                            max_anisotropy: 1,
                            comparison_func: 1,
                            min_lod: 0.0,
                            max_lod: 1.0,
                        },
                    },
                ],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 5,
                dst_offset: 0,
                row_pitch: 64 * 4,
                width: 64,
                height: 64,
                src_tex_id: 4,
                src_mip: 0,
            },
            D3d12ExecCommand::Dispatch {
                pso_id: 200,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: 0,
                        kind: 0,
                        stages: VK_SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: 13,
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 16,
                        kind: 2,
                        stages: VK_SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: 10,
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 64,
                        kind: 4,
                        stages: VK_SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: 11,
                            offset: 0,
                            size: 256,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 12,
                dst_offset: 0,
                src_id: 11,
                src_offset: 0,
                num_bytes: 32,
            },
        ];

        let out = exec
            .execute_batch(
                &resources,
                &[
                    (1, &cbv_bytes),
                    (2, &vb_bytes),
                    (6, &tex_src),
                    (10, &cmp_in),
                    (13, &cmp_cbv),
                ],
                &[(5, 64 * 64 * 4), (12, 32)],
                &[gfx_pso],
                &[cmp_pso],
                &cmds,
                None,
            )
            .expect("live DXIL batch");
        assert_eq!(out.draw_calls, 1);
        assert_eq!(out.compute_dispatches, 1);
        let rt_bytes = &out.readback_buffers[0].1;
        let bright_pixels = rt_bytes
            .chunks_exact(4)
            .filter(|px| px[0] > 100 && px[1] > 50)
            .count();
        assert!(
            bright_pixels > 50,
            "expected DXIL VS+PS pixels, got {bright_pixels}"
        );

        let cmp_bytes = &out.readback_buffers[1].1;
        for i in 0..8usize {
            let got = f32::from_le_bytes(cmp_bytes[i * 4..i * 4 + 4].try_into().unwrap());
            let expected = (i as f32 + 2.0) * 3.0 + 1.0;
            assert!(
                (got - expected).abs() < 1e-4,
                "DXIL compute lane {i}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn placed_aliased_heap_and_cross_queue_timeline_fences_and_swapchain_work_live() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        exec.create_fence(1, 0).expect("fence");
        exec.create_heap(D3d12ExecHeapSpec {
            id: 50,
            size_bytes: 4 * 1024 * 1024,
            host_visible: false,
        })
        .expect("default heap");

        let (tex_sz, tex_align) = exec
            .query_resource_allocation_info(&D3d12ExecResourceKind::Texture2D {
                width: 64,
                height: 64,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            })
            .expect("query tex alloc info");
        assert!(tex_sz >= 4096 && tex_align >= 4096);

        let rt_offset = tex_align;
        let src_data: Vec<u8> = (0..64u8).cycle().take(256).collect();
        let copy_resources = vec![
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
                    size_bytes: 256,
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: Some((50, 0)),
            },
        ];
        // Step 1 on COPY queue: copy src upload -> placed GPU buffer @ offset 0, signal fence=1.
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &copy_resources,
            &[(1, &src_data)],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::CopyBufferRegion {
                dst_id: 2,
                dst_offset: 0,
                src_id: 1,
                src_offset: 0,
                num_bytes: 256,
            }],
            &[],
            &[(1, 1)],
            false,
            None,
        )
        .expect("COPY queue batch");

        // Step 2 on COMPUTE queue: wait fence=1, copy placed buffer -> placed alias buffer/rb, signal fence=2.
        let cmp_resources = vec![D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        }];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &cmp_resources,
            &[],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::CopyBufferRegion {
                dst_id: 3,
                dst_offset: 0,
                src_id: 2,
                src_offset: 0,
                num_bytes: 256,
            }],
            &[(1, 1)],
            &[(1, 2)],
            false,
            None,
        )
        .expect("COMPUTE queue batch");

        // Step 3 on DIRECT queue: aliased RT1 & RT2 at exact same `rt_offset`, wait fence=2, signal fence=3.
        let direct_resources = vec![
            D3d12ExecResourceSpec {
                id: 4,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 64,
                    height: 64,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: Some((50, rt_offset)),
            },
            D3d12ExecResourceSpec {
                id: 5,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 64,
                    height: 64,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: Some((50, rt_offset)),
            },
        ];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &direct_resources,
            &[],
            &[],
            &[],
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: 4,
                    mip_slice: 0,
                    color: [0.1, 0.2, 0.8, 1.0],
                },
                D3d12ExecCommand::AliasingBarrier {
                    before_id: 4,
                    after_id: 5,
                },
                D3d12ExecCommand::ClearRtv {
                    resource_id: 5,
                    mip_slice: 0,
                    color: [0.25, 0.85, 0.35, 1.0],
                },
            ],
            &[(1, 2)],
            &[(1, 3)],
            false,
            None,
        )
        .expect("DIRECT queue batch");

        exec.fence_wait_cpu(1, 3).expect("wait timeline fence=3");
        assert!(exec.fence_completed_value(1).expect("val") >= 3);
        let rb = exec
            .readback_buffer_bytes_wait(3, 256)
            .expect("readback copied placed bytes");
        assert_eq!(rb, src_data);
        let (bound, fallback) = exec.placed_stats();
        assert!(
            bound >= 3 && fallback == 0,
            "bound={bound} fallback={fallback}"
        );

        // LiveSwapchain integration inside D3d12VkExecutor presenting placed RT 5:
        exec.create_swapchain(
            900,
            &LiveSwapchainConfig {
                target: SwapchainSurfaceTarget::ManagedOsOrHeadless {
                    title: "Executor Swapchain Test".to_owned(),
                    force_headless: true,
                },
                width: 64,
                height: 64,
                buffer_count: 3,
                preferred_present_mode: PresentMode::Fifo,
            },
        )
        .expect("create executor swapchain");
        let (outcome, cap, metrics) = exec
            .present_swapchain(900, 5, true)
            .expect("present placed RT5");
        assert_eq!(outcome, SwapchainPresentOutcome::Presented);
        assert_eq!(metrics.frames_presented, 1);
        let (rgba, cw, ch) = cap.expect("captured rgba8");
        assert_eq!((cw, ch), (64, 64));
        assert!(
            rgba[1] > 180 && rgba[0] < 100,
            "expected green RT5 blit, got {:?}",
            &rgba[..4]
        );
        exec.destroy_swapchain(900);
        exec.destroy_heap(50);
        exec.destroy_fence(1);
    }

    #[test]
    fn cpu_auto_routes_dxbc_vs_dxil_containers_into_pso_specs() {
        let sm5_vs = al_shader::build_m8_3d_vertex_dxbc();
        let sm5_ps = al_shader::build_m8_3d_pixel_dxbc();
        let dxil_vs = build_m8_dxil_vertex_dxbc();
        let dxil_ps = build_m8_dxil_pixel_dxbc();
        let dxil_cs = build_m8_dxil_compute_dxbc();

        let (gfx_sm5, vk_sm5, pk_sm5) = D3d12ExecGraphicsPsoSpec::from_shader_containers(
            1,
            &sm5_vs,
            Some(&sm5_ps),
            WaveTarget::Wave32,
            Vec::new(),
            3,
            3,
            false,
            0,
            0.0,
            true,
            true,
            2,
            [false; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [0xF; 8],
            1,
            [28; 8],
            0,
            None,
            (0, 0, 0),
            None,
        )
        .expect("auto-route SM5 graphics PSO");
        assert_eq!(vk_sm5, D3d12ShaderContainerKind::DxbcSm5);
        assert_eq!(pk_sm5, Some(D3d12ShaderContainerKind::DxbcSm5));
        assert_eq!(gfx_sm5.vs_spirv.first().copied(), Some(0x0723_0203));

        let (gfx_dxil, vk_dxil, pk_dxil) = D3d12ExecGraphicsPsoSpec::from_shader_containers(
            2,
            &dxil_vs,
            Some(&dxil_ps),
            WaveTarget::Wave32,
            Vec::new(),
            3,
            3,
            false,
            0,
            0.0,
            true,
            true,
            2,
            [false; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [0xF; 8],
            1,
            [28; 8],
            0,
            None,
            (0, 0, 0),
            None,
        )
        .expect("auto-route DXIL graphics PSO");
        assert_eq!(vk_dxil, D3d12ShaderContainerKind::DxilContainer);
        assert_eq!(pk_dxil, Some(D3d12ShaderContainerKind::DxilContainer));
        assert_eq!(gfx_dxil.vs_spirv.first().copied(), Some(0x0723_0203));

        let (cmp_dxil, ck) = D3d12ExecComputePsoSpec::from_shader_container(
            3,
            &dxil_cs,
            WaveTarget::Wave64,
            None,
            (0, 0, 0),
            None,
        )
        .expect("auto-route DXIL compute PSO");
        assert_eq!(ck, D3d12ShaderContainerKind::DxilContainer);
        assert_eq!(cmp_dxil.cs_spirv.first().copied(), Some(0x0723_0203));
        assert!(detect_shader_container_kind(b"BAD!").is_err());
    }

    #[test]
    fn vertex_input_respects_per_instance_slot_class() {
        let elements = vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: 6, // R32G32B32_FLOAT
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 2,
                dxgi_format: 42, // R32_UINT
                input_slot: 1,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 1,
            },
        ];
        let vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("TEXCOORD".to_owned(), 2, 1)];
        let mut vb_strides = BTreeMap::new();
        vb_strides.insert(0, 64);
        vb_strides.insert(1, 4);
        let (bindings, attrs) = build_vertex_input_descs(&elements, &vs_inputs, &vb_strides);
        assert_eq!(bindings.len(), 2);
        assert_eq!(bindings[0].binding, 0);
        assert_eq!(bindings[0].stride, 64);
        assert_eq!(bindings[0].input_rate, VK_VERTEX_INPUT_RATE_VERTEX);
        assert_eq!(bindings[1].binding, 1);
        assert_eq!(bindings[1].stride, 4);
        assert_eq!(bindings[1].input_rate, VK_VERTEX_INPUT_RATE_INSTANCE);
        assert_eq!(attrs.len(), 2);
        assert_eq!(attrs[1].location, 1);
        assert_eq!(attrs[1].binding, 1);
    }

    #[test]
    fn per_queue_timeline_trackers_and_failed_submit_do_not_deadlock() {
        assert_eq!(queue_kind_slot(D3d12ExecQueueKind::Direct), 0);
        assert_eq!(queue_kind_slot(D3d12ExecQueueKind::Compute), 1);
        assert_eq!(queue_kind_slot(D3d12ExecQueueKind::Copy), 2);

        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
        exec.create_fence(10, 0).expect("fence 10");

        // Unknown signal fence must fail cleanly without advancing exec_tracker_seqs
        // (previously caused Drop / wait_all_pending_submissions to deadlock forever).
        let err = exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[(9999, 1)],
            false,
            None,
        );
        assert!(err.is_err());
        assert_eq!(exec.exec_tracker_seqs, [0, 0, 0]);

        // Duplicate / non-monotonic signal value across back-to-back submissions on
        // independent queues must be suppressed and never deadlock or violate Vulkan sync.
        exec.queue_signal(D3d12ExecQueueKind::Direct, &[], 10, 5)
            .expect("signal 5 on direct");
        exec.queue_signal(D3d12ExecQueueKind::Copy, &[], 10, 5)
            .expect("duplicate signal 5 on copy");
        exec.wait_all_pending_submissions()
            .expect("wait all 3 queue trackers");
        assert_eq!(exec.exec_tracker_seqs, [1, 0, 1]);
        assert!(exec.fence_completed_value(10).expect("val") >= 5);
        exec.destroy_fence(10);
    }

    #[test]
    fn batch_descriptor_pool_budget_accounts_for_bindless_compute_graphics_and_multi_binding_psos()
    {
        // 64 bindless compute dispatches (e.g., 1 CBV, 2 SSBO, 1 bindless sampled-image array = 128)
        let mut cmp_budget = BatchDescriptorPoolBudget::default();
        for _ in 0..64 {
            cmp_budget.add_layout([1, 2, BINDLESS_DESCRIPTOR_ARRAY_CAPACITY, 0], true);
        }
        assert_eq!(cmp_budget.set_count, 64);
        assert_eq!(cmp_budget.ubo_cnt, 64);
        assert_eq!(cmp_budget.ssbo_cnt, 128);
        assert_eq!(cmp_budget.img_cnt, 64 * BINDLESS_DESCRIPTOR_ARRAY_CAPACITY);
        assert_eq!(cmp_budget.samp_cnt, 0);
        assert!(cmp_budget.needs_update_after_bind);

        // 64 multi-binding PBR graphics draws (8 CBVs, 12 Texture SRVs, 4 Samplers)
        let mut gfx_budget = BatchDescriptorPoolBudget::default();
        for _ in 0..64 {
            gfx_budget.add_layout([8, 0, 12, 4], false);
        }
        assert_eq!(gfx_budget.set_count, 64);
        assert_eq!(gfx_budget.ubo_cnt, 512);
        assert_eq!(gfx_budget.img_cnt, 768);
        assert_eq!(gfx_budget.samp_cnt, 256);
        assert!(!gfx_budget.needs_update_after_bind);
    }

    #[test]
    fn for_each_srv_texture_id_visits_top_level_and_nested_descriptor_arrays() {
        let slots = vec![
            D3d12ExecBoundSlot {
                spirv_binding: 0,
                kind: 0,
                stages: 0x11,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 99,
                    offset: 0,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 16,
                kind: 1,
                stages: 0x10,
                payload: D3d12ExecResolvedBinding::TextureSrv {
                    resource_id: 3,
                    most_detailed_mip: 0,
                    mip_levels: 1,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 48,
                kind: 5,
                stages: 0x10,
                payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
                    (
                        0,
                        D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: 7,
                            most_detailed_mip: 0,
                            mip_levels: 1,
                        },
                    ),
                    (
                        1,
                        D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: 88,
                            offset: 0,
                            size: 64,
                        },
                    ),
                    (
                        2,
                        D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: 11,
                            most_detailed_mip: 0,
                            mip_levels: 1,
                        },
                    ),
                ]),
            },
        ];

        let mut visited = Vec::new();
        for_each_srv_texture_id(&slots, |id| visited.push(id));
        assert_eq!(visited, vec![3, 7, 11]);
    }
}
