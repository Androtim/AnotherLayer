//! Stage 7 (`M6`) 60-Frame Interactive Full-Pipeline Bring-Up (`rexs-rhi`).
//!
//! Unites live binary PM4 decoding (`pm4.rs`), `112 B` + `VK_KHR_buffer_device_address`
//! root-argument spilling (`root_spill.rs`), GPU compute indirect-draw safety pre-clamping,
//! bounded `PsoCache` + 3-slot `DescriptorPoolRing` (`pso_cache.rs`), and 3-pass
//! `RenderGraph` Synchronization2 execution (`Compute` -> `512x512` shadow map -> `1280x720`
//! lit 3D scene via `vkCmdDrawIndexedIndirect`) across continuous paced frames.

use crate::allocator::GpuResourceAllocator;
use crate::cmd_translate::{
    build_m5_pm4_preclamp_and_bda_comp_spv, GuestBufferDesc, GuestBufferId, GuestBufferRole,
    GuestImageDesc, GuestImageId, GuestImageRole, GuestPipelineDesc, GuestPipelineId,
    GuestPipelineKind, GuestResourceState,
};
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex, CullMode};
use crate::pm4::{
    decode_pm4_stream, Pm4EventKind, Pm4IndexType, Pm4ResourceTable, Pm4StreamEncoder,
    CTX_REG_BLEND_STATE, CTX_REG_CLEAR_COLOR_R, CTX_REG_COLOR_TARGET_ID, CTX_REG_DEPTH_STATE,
    CTX_REG_DEPTH_TARGET_ID, CTX_REG_PASS_CONTROL, CTX_REG_TARGET_WIDTH, PM4_SHADER_TYPE_COMPUTE,
    PM4_SHADER_TYPE_GRAPHICS, SH_REG_PIPELINE_ID, SH_REG_STORAGE_BASE, SH_REG_TEXTURE_BASE,
    SH_REG_USER_DATA_BASE, SH_REG_VERTEX_BUFFER_BASE,
};
use crate::pso_cache::{
    BlendMode, DescriptorPoolRing, DescriptorPoolRingStats, PsoCache, PsoCacheStats, PsoKey,
    DEFAULT_FRAMES_IN_FLIGHT,
};
use crate::render_graph::{
    build_m6_animated_scene_mesh, check_m5_depth_inversions, emit_compiled_graph_barriers,
    reference_m5_render_graph_scene_rgba8, DrawIndexedIndirectArgs, GraphAccessState,
    GraphLiveTargets, GraphVkFns, PassKind, PassResourceAccess, RenderGraph,
    VkBufferMemoryBarrier2, VkComputePipelineCreateInfo, VkDependencyInfo, VkDescriptorBufferInfo,
    VkDescriptorImageInfo, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo,
    VkSamplerCreateInfo, VkWriteDescriptorSet, M5_SHADOW_MAP_SIZE, VK_ACCESS_2_TRANSFER_READ_BIT,
    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
};
use crate::root_spill::{
    RootSpillRing, VulkanRootSpillRing, DEFAULT_ROOT_SPILL_RING_BYTES, PUSH_CONSTANT_BUDGET_BYTES,
};
use crate::vulkan::{
    VkBuffer, VkBufferImageCopy, VkClearColorValue, VkClearValue, VkDeviceMemory, VkFlags,
    VkGraphicsPipelineCreateInfo, VkImage, VkImageSubresourceLayers, VkImageSubresourceRange,
    VkImageView, VkImageViewCreateInfo, VkPipeline, VkPipelineColorBlendAttachmentState,
    VkPipelineColorBlendStateCreateInfo, VkPipelineDepthStencilStateCreateInfo,
    VkPipelineDynamicStateCreateInfo, VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineMultisampleStateCreateInfo,
    VkPipelineRasterizationStateCreateInfo, VkPipelineRenderingCreateInfo,
    VkPipelineShaderStageCreateInfo, VkPipelineVertexInputStateCreateInfo,
    VkPipelineViewportStateCreateInfo, VkPushConstantRange, VkRect2D, VkRenderingAttachmentInfo,
    VkRenderingInfo, VkShaderModule, VkShaderModuleCreateInfo, VkStencilOpState,
    VkVertexInputAttributeDescription, VkVertexInputBindingDescription, VkViewport, VulkanDevice,
    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL,
    VK_COMPARE_OP_LESS, VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT,
    VK_FALSE, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_VIEW_TYPE_2D, VK_INDEX_TYPE_UINT16,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE,
    VK_PIPELINE_BIND_POINT_GRAPHICS, VK_POLYGON_MODE_FILL, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    VK_QUEUE_FAMILY_IGNORED, VK_SAMPLE_COUNT_1_BIT, VK_SHADER_STAGE_FRAGMENT_BIT,
    VK_SHADER_STAGE_VERTEX_BIT, VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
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
    build_m4_3d_texture_rgba8, Vertex3d, M4_3D_HEIGHT, M4_3D_READBACK_CHUNK_ROWS, M4_3D_WIDTH,
};
use crate::vulkan_streaming::{VulkanSmallTextureHandle, VulkanStreamingEngine};
use rexs_core::{ErrorKind, FlightRecorder, RexsError};
use rexs_shader::{
    compile_m4_3d_vertex_shader, compile_m5_shadow_depth_vertex_shader,
    compile_m5_shadow_lit_fragment_shader, WaveTarget,
};
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

const VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT: VkFlags = 0x0000_0010;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO: u32 = 31;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;

const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: u32 = 6;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;

const VK_FILTER_NEAREST: u32 = 0;
const VK_SAMPLER_MIPMAP_MODE_NEAREST: u32 = 0;
const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: u32 = 2;

const VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT: u64 = 0x0000_0001;
const VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT: u64 = 0x0000_0004_0000_0000;

/// Builds the PM4 resource descriptor table matching the 3-pass `M6` boot scene.
#[must_use]
pub fn build_m6_pm4_resource_table(
    shadow_vertex_count: u32,
    shadow_index_count: u32,
    main_vertex_count: u32,
    main_index_count: u32,
) -> Pm4ResourceTable {
    let shadow_vb_bytes = u64::from(shadow_vertex_count) * (size_of::<Vertex3d>() as u64);
    let shadow_ib_bytes = u64::from(shadow_index_count) * 2;
    let main_vb_bytes = u64::from(main_vertex_count) * (size_of::<Vertex3d>() as u64);
    let main_ib_bytes = u64::from(main_index_count) * 2;
    let mut res = Pm4ResourceTable::new();
    res.register_buffer(
        GuestBufferId(1),
        GuestBufferDesc {
            size_bytes: main_vb_bytes,
            element_count: main_vertex_count,
            stride_bytes: size_of::<Vertex3d>() as u32,
            role: GuestBufferRole::Vertex,
            initial_state: GuestResourceState::VertexBuffer,
        },
    );
    res.register_buffer(
        GuestBufferId(2),
        GuestBufferDesc {
            size_bytes: main_ib_bytes,
            element_count: main_index_count,
            stride_bytes: 2,
            role: GuestBufferRole::Index,
            initial_state: GuestResourceState::IndexBuffer,
        },
    );
    res.register_buffer(
        GuestBufferId(3),
        GuestBufferDesc {
            size_bytes: 256,
            element_count: 3,
            stride_bytes: 20,
            role: GuestBufferRole::ComputeInput,
            initial_state: GuestResourceState::StorageReadWrite,
        },
    );
    res.register_buffer(
        GuestBufferId(4),
        GuestBufferDesc {
            size_bytes: 256,
            element_count: 3,
            stride_bytes: 20,
            role: GuestBufferRole::IndirectArgs,
            initial_state: GuestResourceState::StorageReadWrite,
        },
    );
    res.register_buffer(
        GuestBufferId(5),
        GuestBufferDesc {
            size_bytes: shadow_vb_bytes,
            element_count: shadow_vertex_count,
            stride_bytes: size_of::<Vertex3d>() as u32,
            role: GuestBufferRole::Vertex,
            initial_state: GuestResourceState::VertexBuffer,
        },
    );
    res.register_buffer(
        GuestBufferId(6),
        GuestBufferDesc {
            size_bytes: shadow_ib_bytes,
            element_count: shadow_index_count,
            stride_bytes: 2,
            role: GuestBufferRole::Index,
            initial_state: GuestResourceState::IndexBuffer,
        },
    );
    res.register_image(
        GuestImageId(10),
        GuestImageDesc {
            width: M4_3D_WIDTH,
            height: M4_3D_HEIGHT,
            role: GuestImageRole::ColorTarget,
            initial_state: GuestResourceState::Undefined,
        },
    );
    res.register_image(
        GuestImageId(11),
        GuestImageDesc {
            width: M5_SHADOW_MAP_SIZE,
            height: M5_SHADOW_MAP_SIZE,
            role: GuestImageRole::DepthTarget,
            initial_state: GuestResourceState::Undefined,
        },
    );
    res.register_image(
        GuestImageId(12),
        GuestImageDesc {
            width: M4_3D_WIDTH,
            height: M4_3D_HEIGHT,
            role: GuestImageRole::DepthTarget,
            initial_state: GuestResourceState::Undefined,
        },
    );
    res.register_image(
        GuestImageId(13),
        GuestImageDesc {
            width: M5_SHADOW_MAP_SIZE,
            height: M5_SHADOW_MAP_SIZE,
            role: GuestImageRole::ColorTarget,
            initial_state: GuestResourceState::Undefined,
        },
    );
    res.register_pipeline(
        GuestPipelineId(1),
        GuestPipelineDesc {
            kind: GuestPipelineKind::Compute,
        },
    );
    res.register_pipeline(
        GuestPipelineId(2),
        GuestPipelineDesc {
            kind: GuestPipelineKind::Graphics,
        },
    );
    res.register_pipeline(
        GuestPipelineId(3),
        GuestPipelineDesc {
            kind: GuestPipelineKind::Graphics,
        },
    );
    res
}

/// Encodes a per-frame binary PM4 Type-3 command stream covering Compute pre-clamp
/// (`256 B` root args), `512x512` directional shadow pass, and `1280x720` lit indirect 3D pass.
pub fn build_m6_frame_pm4_stream(
    frame_idx: u32,
    root_dwords: &[u32; 64],
    shadow_vertex_count: u32,
    shadow_index_count: u32,
    main_vertex_count: u32,
    main_index_count: u32,
) -> Result<Vec<u32>, RexsError> {
    let mut enc = Pm4StreamEncoder::new();
    enc.nop(&[0x4D36_0000 | frame_idx])?;
    enc.set_sh_reg(PM4_SHADER_TYPE_COMPUTE, SH_REG_USER_DATA_BASE, root_dwords)?;
    enc.set_sh_reg(PM4_SHADER_TYPE_COMPUTE, SH_REG_PIPELINE_ID, &[1])?;
    enc.set_sh_reg(
        PM4_SHADER_TYPE_COMPUTE,
        SH_REG_STORAGE_BASE,
        &[0, 3, 0, 0, 256, 0, 0],
    )?;
    enc.set_sh_reg(
        PM4_SHADER_TYPE_COMPUTE,
        SH_REG_STORAGE_BASE,
        &[1, 4, 0, 0, 256, 0, 1],
    )?;
    enc.dispatch_direct(1, 1, 1)?;
    enc.event_write(Pm4EventKind::CsDone, frame_idx)?;

    enc.acquire_mem_buffer(
        GuestBufferId(4),
        0,
        256,
        GuestResourceState::StorageReadWrite,
        GuestResourceState::IndirectBuffer,
    )?;
    enc.acquire_mem_image(
        GuestImageId(13),
        false,
        GuestResourceState::Undefined,
        GuestResourceState::ColorAttachment,
    )?;
    enc.acquire_mem_image(
        GuestImageId(11),
        true,
        GuestResourceState::Undefined,
        GuestResourceState::DepthAttachment,
    )?;

    // Pass 1: 512x512 Shadow Map
    enc.set_sh_reg(PM4_SHADER_TYPE_GRAPHICS, SH_REG_USER_DATA_BASE, root_dwords)?;
    enc.set_context_reg(CTX_REG_COLOR_TARGET_ID, &[13])?;
    enc.set_context_reg(CTX_REG_DEPTH_TARGET_ID, &[11])?;
    enc.set_context_reg(
        CTX_REG_TARGET_WIDTH,
        &[M5_SHADOW_MAP_SIZE, M5_SHADOW_MAP_SIZE],
    )?;
    enc.set_context_reg(CTX_REG_CLEAR_COLOR_R, &[0, 0, 0, 0, 1.0f32.to_bits()])?;
    enc.set_context_reg(CTX_REG_BLEND_STATE, &[0])?;
    enc.set_context_reg(CTX_REG_DEPTH_STATE, &[0b11])?;
    enc.set_context_reg(CTX_REG_PASS_CONTROL, &[1])?;
    enc.set_sh_reg(PM4_SHADER_TYPE_GRAPHICS, SH_REG_PIPELINE_ID, &[2])?;
    enc.set_viewport_scissor(
        0.0,
        0.0,
        M5_SHADOW_MAP_SIZE as f32,
        M5_SHADOW_MAP_SIZE as f32,
        0.0,
        1.0,
        0,
        0,
        M5_SHADOW_MAP_SIZE,
        M5_SHADOW_MAP_SIZE,
    )?;
    enc.set_sh_reg(
        PM4_SHADER_TYPE_GRAPHICS,
        SH_REG_VERTEX_BUFFER_BASE,
        &[5, 0, 0, shadow_vertex_count, size_of::<Vertex3d>() as u32],
    )?;
    enc.index_type(Pm4IndexType::U16)?;
    enc.index_base(GuestBufferId(6), 0, shadow_index_count)?;
    enc.draw_index_2(shadow_index_count, 1, 0, 0, 0)?;
    enc.set_context_reg(CTX_REG_PASS_CONTROL, &[0])?;

    // Transition shadow depth -> ShaderRead and init 1280x720 targets
    enc.acquire_mem_image(
        GuestImageId(11),
        true,
        GuestResourceState::DepthAttachment,
        GuestResourceState::ShaderRead,
    )?;
    enc.acquire_mem_image(
        GuestImageId(10),
        false,
        GuestResourceState::Undefined,
        GuestResourceState::ColorAttachment,
    )?;
    enc.acquire_mem_image(
        GuestImageId(12),
        true,
        GuestResourceState::Undefined,
        GuestResourceState::DepthAttachment,
    )?;

    // Pass 2: 1280x720 Lit 3D Scene via Indirect Multi-Draw
    enc.set_context_reg(CTX_REG_COLOR_TARGET_ID, &[10])?;
    enc.set_context_reg(CTX_REG_DEPTH_TARGET_ID, &[12])?;
    enc.set_context_reg(CTX_REG_TARGET_WIDTH, &[M4_3D_WIDTH, M4_3D_HEIGHT])?;
    enc.set_context_reg(
        CTX_REG_CLEAR_COLOR_R,
        &[
            0.10f32.to_bits(),
            0.14f32.to_bits(),
            0.22f32.to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
        ],
    )?;
    enc.set_context_reg(CTX_REG_PASS_CONTROL, &[1])?;
    enc.set_sh_reg(PM4_SHADER_TYPE_GRAPHICS, SH_REG_PIPELINE_ID, &[3])?;
    enc.set_viewport_scissor(
        0.0,
        0.0,
        M4_3D_WIDTH as f32,
        M4_3D_HEIGHT as f32,
        0.0,
        1.0,
        0,
        0,
        M4_3D_WIDTH,
        M4_3D_HEIGHT,
    )?;
    enc.set_sh_reg(
        PM4_SHADER_TYPE_GRAPHICS,
        SH_REG_VERTEX_BUFFER_BASE,
        &[1, 0, 0, main_vertex_count, size_of::<Vertex3d>() as u32],
    )?;
    enc.set_sh_reg(PM4_SHADER_TYPE_GRAPHICS, SH_REG_TEXTURE_BASE, &[0, 11])?;
    enc.index_base(GuestBufferId(2), 0, main_index_count)?;
    enc.draw_index_indirect_multi(GuestBufferId(4), 0, 3, 20)?;
    enc.set_context_reg(CTX_REG_PASS_CONTROL, &[0])?;
    enc.event_write(Pm4EventKind::PsDone, frame_idx)?;

    Ok(enc.into_words())
}

/// Per-frame GPU + visual telemetry returned by [`M6BootPipeline::render_frame`].
#[derive(Debug, Clone, PartialEq)]
pub struct M6BootFrameResult {
    pub frame_index: u32,
    pub pm4_packet_count: usize,
    pub pm4_dwords_consumed: usize,
    pub pm4_barriers_decoded: usize,
    pub pm4_render_graph_passes: usize,
    pub graph_raw_barriers: usize,
    pub graph_emitted_barriers: usize,
    pub graph_coalesced_barriers: usize,
    pub root_total_dwords: usize,
    pub root_inline_bytes: usize,
    pub root_spill_bytes: usize,
    pub root_spill_bda_addr: u64,
    pub root_diff_dwords: usize,
    pub indirect_raw_draws: u32,
    pub indirect_clamped_draws: u32,
    pub indirect_passed_draws: u32,
    pub pso_shadow_hit: bool,
    pub pso_main_hit: bool,
    pub pool_slot_index: usize,
    pub pool_was_reset: bool,
    pub gpu_exec_time_us: u64,
    pub readback_chunks: u32,
    pub framebuffer_rgba8: Option<Vec<u8>>,
    pub ssim: Option<f64>,
    pub diff_pixels: Option<usize>,
    pub max_channel_diff: Option<u8>,
    pub depth_occlusion_inversions: Option<usize>,
    pub shadowed_pixel_count: Option<usize>,
    pub lit_ground_pixel_count: Option<usize>,
    pub shadow_contrast_ratio: Option<f64>,
    pub fnv1a_64_hex: Option<String>,
    pub sha256_hex: Option<String>,
    pub ref_sha256_hex: Option<String>,
}

/// Stateful 60-frame Vulkan 1.4 multi-pass 3D pipeline uniting PM4 decoding, BDA root
/// spilling, compute indirect pre-clamping, `PsoCache`, `DescriptorPoolRing`, and `RenderGraph`.
pub struct M6BootPipeline<'a> {
    vk_dev: &'a VulkanDevice,
    vk_fns: GraphVkFns,
    bda_ring: VulkanRootSpillRing<'a>,
    pso_cache: PsoCache<VkPipeline>,
    pool_ring: DescriptorPoolRing,
    _small_tex: VulkanSmallTextureHandle,
    small_tex_saved_alignment_bytes: u64,
    gpu_placed: crate::allocator::PlacedResourceHandle,
    rb_handle: crate::allocator::DmaBufferHandle,

    shadow_img: VkImage,
    shadow_img_mem: VkDeviceMemory,
    shadow_view: VkImageView,
    color_img: VkImage,
    color_img_mem: VkDeviceMemory,
    color_view: VkImageView,
    main_depth_img: VkImage,
    main_depth_img_mem: VkDeviceMemory,
    main_depth_view: VkImageView,
    shadow_sampler: u64,

    shadow_vb_up: VkBuffer,
    shadow_vb_up_mem: VkDeviceMemory,
    shadow_vb_gpu: VkBuffer,
    shadow_vb_gpu_mem: VkDeviceMemory,
    shadow_ib_up: VkBuffer,
    shadow_ib_up_mem: VkDeviceMemory,
    shadow_ib_gpu: VkBuffer,
    shadow_ib_gpu_mem: VkDeviceMemory,

    main_vb_up: VkBuffer,
    main_vb_up_mem: VkDeviceMemory,
    main_vb_gpu: VkBuffer,
    main_vb_gpu_mem: VkDeviceMemory,
    main_ib_up: VkBuffer,
    main_ib_up_mem: VkDeviceMemory,
    main_ib_gpu: VkBuffer,
    main_ib_gpu_mem: VkDeviceMemory,

    raw_ind_up: VkBuffer,
    raw_ind_up_mem: VkDeviceMemory,
    raw_ind_gpu: VkBuffer,
    raw_ind_gpu_mem: VkDeviceMemory,
    clamped_ind_gpu: VkBuffer,
    clamped_ind_gpu_mem: VkDeviceMemory,
    stats_zero_up: VkBuffer,
    stats_zero_up_mem: VkDeviceMemory,
    stats_gpu: VkBuffer,
    stats_gpu_mem: VkDeviceMemory,
    stats_rb: VkBuffer,
    stats_rb_mem: VkDeviceMemory,
    bounds_ubo: VkBuffer,
    bounds_ubo_mem: VkDeviceMemory,
    root_out_gpu: VkBuffer,
    root_out_gpu_mem: VkDeviceMemory,
    root_out_rb: VkBuffer,
    root_out_rb_mem: VkDeviceMemory,
    rb_buf: VkBuffer,
    rb_mem: VkDeviceMemory,

    cmp_mod: VkShaderModule,
    shadow_vs_mod: VkShaderModule,
    main_vs_mod: VkShaderModule,
    main_fs_mod: VkShaderModule,
    cmp_dsl: u64,
    cmp_pl: VkPipelineLayout,
    shadow_pl: VkPipelineLayout,
    main_dsl: u64,
    main_pl: VkPipelineLayout,
    cmp_pipeline: VkPipeline,

    shadow_vs_hash: u64,
    main_vs_hash: u64,
    main_fs_hash: u64,
    shadow_vb_bytes: u64,
    shadow_ib_bytes: u64,
    main_vb_bytes: u64,
    main_ib_bytes: u64,
    shadow_indices: Vec<u16>,
    main_indices: Vec<u16>,
    ground_idx_count: u32,
    shadow_vertex_count: u32,
    main_vertex_count: u32,
    pm4_resources: Pm4ResourceTable,
    indices_uploaded: bool,
}

impl<'a> M6BootPipeline<'a> {
    /// Initializes persistent GPU resources, `VulkanRootSpillRing`, `PsoCache`, and 3-slot `DescriptorPoolRing`.
    pub fn new(
        vk_dev: &'a VulkanDevice,
        streaming: &mut VulkanStreamingEngine<'_>,
        allocator: &mut GpuResourceAllocator,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Self, RexsError> {
        if !vk_dev.dynamic_rendering_enabled() {
            return Err(RexsError::new(
                ErrorKind::Unsupported,
                "rhi::m6_boot",
                "dynamicRendering not supported on selected Vulkan device",
            ));
        }
        if !vk_dev.adapter_info().capabilities.buffer_device_address {
            return Err(RexsError::new(
                ErrorKind::Unsupported,
                "rhi::m6_boot",
                "VK_KHR_buffer_device_address not supported on selected Vulkan device",
            ));
        }

        let width = M4_3D_WIDTH;
        let height = M4_3D_HEIGHT;
        let shadow_size = M5_SHADOW_MAP_SIZE;

        let tex_rgba8 = build_m4_3d_texture_rgba8(32, 32);
        let (small_tex, upload_fence) =
            streaming.alloc_and_upload_small_texture(32, 32, &tex_rgba8, recorder)?;
        streaming.wait_fence(upload_fence)?;
        let small_tex_saved_alignment_bytes = streaming.stats().small_tex_saved_alignment_bytes;

        let (
            shadow_verts,
            shadow_indices,
            main_verts,
            main_indices,
            ground_idx_count,
            _occ_idx_count,
        ) = build_m6_animated_scene_mesh(width, height, 0.0, 0.0, 0.0);

        let shadow_vb_bytes = std::mem::size_of_val(shadow_verts.as_slice()) as u64;
        let shadow_ib_bytes = std::mem::size_of_val(shadow_indices.as_slice()) as u64;
        let main_vb_bytes = std::mem::size_of_val(main_verts.as_slice()) as u64;
        let main_ib_bytes = std::mem::size_of_val(main_indices.as_slice()) as u64;
        let pm4_resources = build_m6_pm4_resource_table(
            shadow_verts.len() as u32,
            shadow_indices.len() as u32,
            main_verts.len() as u32,
            main_indices.len() as u32,
        );

        let fb_bytes = u64::from(width) * u64::from(height) * 4;
        let chunk_bytes = u64::from(width) * u64::from(M4_3D_READBACK_CHUNK_ROWS) * 4;
        let gpu_placed = allocator.alloc_placed(
            rexs_core::TelemetryMemoryClass::DeviceLocal,
            fb_bytes,
            64 * 1024,
            recorder,
        )?;
        let rb_handle = allocator.alloc_readback_buffer(chunk_bytes, recorder)?;

        let vk_fns = unsafe { GraphVkFns::load(vk_dev)? };
        let bda_ring = VulkanRootSpillRing::new(vk_dev, DEFAULT_ROOT_SPILL_RING_BYTES)?;
        let pso_cache = PsoCache::new(16)?;

        let cmp_words = build_m5_pm4_preclamp_and_bda_comp_spv();
        let shadow_vs = compile_m5_shadow_depth_vertex_shader(WaveTarget::Wave32, recorder)?;
        let main_vs = compile_m4_3d_vertex_shader(WaveTarget::Wave32, recorder)?;
        let main_fs = compile_m5_shadow_lit_fragment_shader(WaveTarget::Wave32, recorder)?;

        let hash_words = |words: &[u32]| -> u64 {
            fnv1a_64(unsafe {
                std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4)
            })
        };
        let shadow_vs_hash = hash_words(&shadow_vs.spirv.words);
        let main_vs_hash = hash_words(&main_vs.spirv.words);
        let main_fs_hash = hash_words(&main_fs.spirv.words);

        let dfns = vk_dev.device_fns();
        let dev = vk_dev.vk_device();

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

        let host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let cached_flags = host_flags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        let dev_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

        let (shadow_vb_up, shadow_vb_up_mem) = vk_dev.create_buffer_with_memory(
            shadow_vb_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            host_flags,
            host_flags,
        )?;
        let (shadow_vb_gpu, shadow_vb_gpu_mem) = vk_dev.create_buffer_with_memory(
            shadow_vb_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            dev_flags,
            dev_flags,
        )?;
        let (shadow_ib_up, shadow_ib_up_mem) = vk_dev.create_buffer_with_memory(
            shadow_ib_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            host_flags,
            host_flags,
        )?;
        let (shadow_ib_gpu, shadow_ib_gpu_mem) = vk_dev.create_buffer_with_memory(
            shadow_ib_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            dev_flags,
            dev_flags,
        )?;
        let (main_vb_up, main_vb_up_mem) = vk_dev.create_buffer_with_memory(
            main_vb_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            host_flags,
            host_flags,
        )?;
        let (main_vb_gpu, main_vb_gpu_mem) = vk_dev.create_buffer_with_memory(
            main_vb_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            dev_flags,
            dev_flags,
        )?;
        let (main_ib_up, main_ib_up_mem) = vk_dev.create_buffer_with_memory(
            main_ib_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            host_flags,
            host_flags,
        )?;
        let (main_ib_gpu, main_ib_gpu_mem) = vk_dev.create_buffer_with_memory(
            main_ib_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            dev_flags,
            dev_flags,
        )?;

        let (raw_ind_up, raw_ind_up_mem) = vk_dev.create_buffer_with_memory(
            256,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            host_flags,
            host_flags,
        )?;
        let (raw_ind_gpu, raw_ind_gpu_mem) = vk_dev.create_buffer_with_memory(
            256,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            dev_flags,
            dev_flags,
        )?;
        let (clamped_ind_gpu, clamped_ind_gpu_mem) = vk_dev.create_buffer_with_memory(
            256,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
            dev_flags,
            dev_flags,
        )?;
        let (stats_zero_up, stats_zero_up_mem) = vk_dev.create_buffer_with_memory(
            64,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            host_flags,
            host_flags,
        )?;
        let (stats_gpu, stats_gpu_mem) = vk_dev.create_buffer_with_memory(
            64,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT
                | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            dev_flags,
            dev_flags,
        )?;
        let (stats_rb, stats_rb_mem) = vk_dev.create_buffer_with_memory(
            64,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            cached_flags,
            host_flags,
        )?;
        let (bounds_ubo, bounds_ubo_mem) = vk_dev.create_buffer_with_memory(
            64,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            host_flags,
            host_flags,
        )?;
        let (root_out_gpu, root_out_gpu_mem) = vk_dev.create_buffer_with_memory(
            256,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            dev_flags,
            dev_flags,
        )?;
        let (root_out_rb, root_out_rb_mem) = vk_dev.create_buffer_with_memory(
            256,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            cached_flags,
            host_flags,
        )?;
        let (rb_buf, rb_mem) = vk_dev.create_buffer_with_memory(
            chunk_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            cached_flags,
            host_flags,
        )?;

        let make_view =
            |image: VkImage, format: u32, aspect: u32| -> Result<VkImageView, RexsError> {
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
                    return Err(RexsError::new(
                        ErrorKind::BackendFailure,
                        "rhi::m6_boot",
                        "vkCreateImageView failed",
                    ));
                }
                Ok(view)
            };
        let shadow_view = make_view(shadow_img, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT)?;
        let color_view = make_view(
            color_img,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        let main_depth_view = make_view(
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
        let mut shadow_sampler = VK_NULL_HANDLE;
        if unsafe { (vk_fns.create_sampler)(dev, &samp_info, ptr::null(), &mut shadow_sampler) }
            != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::m6_boot",
                "vkCreateSampler failed",
            ));
        }

        let make_mod = |words: &[u32]| -> Result<VkShaderModule, RexsError> {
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
                return Err(RexsError::new(
                    ErrorKind::BackendFailure,
                    "rhi::m6_boot",
                    "vkCreateShaderModule failed",
                ));
            }
            Ok(m)
        };
        let cmp_mod = make_mod(&cmp_words)?;
        let shadow_vs_mod = make_mod(&shadow_vs.spirv.words)?;
        let main_vs_mod = make_mod(&main_vs.spirv.words)?;
        let main_fs_mod = make_mod(&main_fs.spirv.words)?;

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
            VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 3,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 4,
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
            binding_count: 5,
            p_bindings: cmp_bindings.as_ptr(),
        };
        let mut cmp_dsl = VK_NULL_HANDLE;
        if unsafe {
            (vk_fns.create_descriptor_set_layout)(dev, &cmp_dsl_info, ptr::null(), &mut cmp_dsl)
        } != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::m6_boot",
                "vkCreateDescriptorSetLayout(cmp) failed",
            ));
        }
        let cmp_pc_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: PUSH_CONSTANT_BUDGET_BYTES as u32,
        };
        let cmp_pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &cmp_dsl,
            push_constant_range_count: 1,
            p_push_constant_ranges: (&raw const cmp_pc_range).cast(),
        };
        let mut cmp_pl = VK_NULL_HANDLE;
        if unsafe { (dfns.create_pipeline_layout)(dev, &cmp_pl_info, ptr::null(), &mut cmp_pl) }
            != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::m6_boot",
                "vkCreatePipelineLayout(cmp) failed",
            ));
        }

        let shadow_pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 0,
            p_set_layouts: ptr::null(),
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let mut shadow_pl = VK_NULL_HANDLE;
        if unsafe {
            (dfns.create_pipeline_layout)(dev, &shadow_pl_info, ptr::null(), &mut shadow_pl)
        } != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::m6_boot",
                "vkCreatePipelineLayout(shadow) failed",
            ));
        }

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
        let mut main_dsl = VK_NULL_HANDLE;
        if unsafe {
            (vk_fns.create_descriptor_set_layout)(dev, &main_dsl_info, ptr::null(), &mut main_dsl)
        } != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::m6_boot",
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
        let mut main_pl = VK_NULL_HANDLE;
        if unsafe { (dfns.create_pipeline_layout)(dev, &main_pl_info, ptr::null(), &mut main_pl) }
            != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::m6_boot",
                "vkCreatePipelineLayout(main) failed",
            ));
        }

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
                p_name: c"main".as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            layout: cmp_pl,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut cmp_pipeline = VK_NULL_HANDLE;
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
                "rhi::m6_boot",
                "vkCreateComputePipelines failed",
            ));
        }

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 8,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 2,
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
        let mut pool_handles = Vec::with_capacity(DEFAULT_FRAMES_IN_FLIGHT);
        for _ in 0..DEFAULT_FRAMES_IN_FLIGHT {
            let p_info = VkDescriptorPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                max_sets: 4,
                pool_size_count: 4,
                p_pool_sizes: pool_sizes.as_ptr(),
            };
            let mut pool = VK_NULL_HANDLE;
            if unsafe { (vk_fns.create_descriptor_pool)(dev, &p_info, ptr::null(), &mut pool) }
                != VK_SUCCESS
            {
                for h in pool_handles {
                    unsafe { (vk_fns.destroy_descriptor_pool)(dev, h, ptr::null()) };
                }
                return Err(RexsError::new(
                    ErrorKind::BackendFailure,
                    "rhi::m6_boot",
                    "vkCreateDescriptorPool failed",
                ));
            }
            pool_handles.push(pool);
        }
        let pool_ring = DescriptorPoolRing::new(pool_handles, 4)?;

        let write_mem = |mem: VkDeviceMemory, src: &[u8], label: &str| -> Result<(), RexsError> {
            unsafe {
                let mut p: *mut c_void = ptr::null_mut();
                if (dfns.map_memory)(dev, mem, 0, src.len() as u64, 0, &mut p) != VK_SUCCESS {
                    return Err(RexsError::new(
                        ErrorKind::BackendFailure,
                        "rhi::m6_boot",
                        format!("vkMapMemory failed for {label}"),
                    ));
                }
                ptr::copy_nonoverlapping(src.as_ptr(), p.cast(), src.len());
                (dfns.unmap_memory)(dev, mem);
            }
            Ok(())
        };

        let shadow_ib_raw = unsafe {
            std::slice::from_raw_parts(
                shadow_indices.as_ptr().cast::<u8>(),
                shadow_ib_bytes as usize,
            )
        };
        let main_ib_raw = unsafe {
            std::slice::from_raw_parts(main_indices.as_ptr().cast::<u8>(), main_ib_bytes as usize)
        };
        let bounds_words = [3u32, 16u32, main_indices.len() as u32, 16u32];
        let bounds_raw = unsafe {
            std::slice::from_raw_parts(
                bounds_words.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&bounds_words),
            )
        };
        let zero_stats = [0u8; 64];
        write_mem(shadow_ib_up_mem, shadow_ib_raw, "shadow_ib")?;
        write_mem(main_ib_up_mem, main_ib_raw, "main_ib")?;
        write_mem(bounds_ubo_mem, bounds_raw, "bounds_ubo")?;
        write_mem(stats_zero_up_mem, &zero_stats, "stats_zero")?;

        Ok(Self {
            vk_dev,
            vk_fns,
            bda_ring,
            pso_cache,
            pool_ring,
            _small_tex: small_tex,
            small_tex_saved_alignment_bytes,
            gpu_placed,
            rb_handle,
            shadow_img,
            shadow_img_mem,
            shadow_view,
            color_img,
            color_img_mem,
            color_view,
            main_depth_img,
            main_depth_img_mem,
            main_depth_view,
            shadow_sampler,
            shadow_vb_up,
            shadow_vb_up_mem,
            shadow_vb_gpu,
            shadow_vb_gpu_mem,
            shadow_ib_up,
            shadow_ib_up_mem,
            shadow_ib_gpu,
            shadow_ib_gpu_mem,
            main_vb_up,
            main_vb_up_mem,
            main_vb_gpu,
            main_vb_gpu_mem,
            main_ib_up,
            main_ib_up_mem,
            main_ib_gpu,
            main_ib_gpu_mem,
            raw_ind_up,
            raw_ind_up_mem,
            raw_ind_gpu,
            raw_ind_gpu_mem,
            clamped_ind_gpu,
            clamped_ind_gpu_mem,
            stats_zero_up,
            stats_zero_up_mem,
            stats_gpu,
            stats_gpu_mem,
            stats_rb,
            stats_rb_mem,
            bounds_ubo,
            bounds_ubo_mem,
            root_out_gpu,
            root_out_gpu_mem,
            root_out_rb,
            root_out_rb_mem,
            rb_buf,
            rb_mem,
            cmp_mod,
            shadow_vs_mod,
            main_vs_mod,
            main_fs_mod,
            cmp_dsl,
            cmp_pl,
            shadow_pl,
            main_dsl,
            main_pl,
            cmp_pipeline,
            shadow_vs_hash,
            main_vs_hash,
            main_fs_hash,
            shadow_vb_bytes,
            shadow_ib_bytes,
            main_vb_bytes,
            main_ib_bytes,
            shadow_vertex_count: shadow_verts.len() as u32,
            main_vertex_count: main_verts.len() as u32,
            shadow_indices,
            main_indices,
            ground_idx_count,
            pm4_resources,
            indices_uploaded: false,
        })
    }

    #[must_use]
    pub fn pso_stats(&self) -> PsoCacheStats {
        self.pso_cache.stats()
    }

    #[must_use]
    pub fn pool_ring_stats(&self) -> DescriptorPoolRingStats {
        self.pool_ring.stats()
    }

    #[must_use]
    pub const fn bda_ring(&self) -> &RootSpillRing {
        self.bda_ring.ring()
    }

    #[must_use]
    pub const fn small_tex_saved_alignment_bytes(&self) -> u64 {
        self.small_tex_saved_alignment_bytes
    }

    fn compile_graphics_pso_fields(
        vk_dev: &VulkanDevice,
        shadow_vs_mod: VkShaderModule,
        main_vs_mod: VkShaderModule,
        main_fs_mod: VkShaderModule,
        shadow_pl: VkPipelineLayout,
        main_pl: VkPipelineLayout,
        is_shadow: bool,
    ) -> Result<VkPipeline, RexsError> {
        let dfns = vk_dev.device_fns();
        let dev = vk_dev.vk_device();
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

        let mut out_pipe = VK_NULL_HANDLE;
        if is_shadow {
            let stages = [VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: shadow_vs_mod,
                p_name: c"main".as_ptr().cast(),
                p_specialization_info: ptr::null(),
            }];
            let vi = VkPipelineVertexInputStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                vertex_binding_description_count: 1,
                p_vertex_binding_descriptions: &vb_bind,
                vertex_attribute_description_count: 1,
                p_vertex_attribute_descriptions: shadow_attrs.as_ptr(),
            };
            let cb = VkPipelineColorBlendStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                logic_op_enable: 0,
                logic_op: 0,
                attachment_count: 0,
                p_attachments: ptr::null(),
                blend_constants: [0.0; 4],
            };
            let dyn_ren = VkPipelineRenderingCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
                p_next: ptr::null(),
                view_mask: 0,
                color_attachment_count: 0,
                p_color_attachment_formats: ptr::null(),
                depth_attachment_format: VK_FORMAT_D32_SFLOAT,
                stencil_attachment_format: 0,
            };
            let gp_info = VkGraphicsPipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
                p_next: (&raw const dyn_ren).cast(),
                flags: 0,
                stage_count: 1,
                p_stages: stages.as_ptr(),
                p_vertex_input_state: &vi,
                p_input_assembly_state: &ia,
                p_tessellation_state: ptr::null(),
                p_viewport_state: &vp_state,
                p_rasterization_state: &rast,
                p_multisample_state: &ms,
                p_depth_stencil_state: (&raw const ds).cast(),
                p_color_blend_state: &cb,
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
                    &gp_info,
                    ptr::null(),
                    &mut out_pipe,
                )
            } != VK_SUCCESS
            {
                return Err(RexsError::new(
                    ErrorKind::BackendFailure,
                    "rhi::m6_boot",
                    "vkCreateGraphicsPipelines(shadow) failed",
                ));
            }
        } else {
            let stages = [
                VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_VERTEX_BIT,
                    module: main_vs_mod,
                    p_name: c"main".as_ptr().cast(),
                    p_specialization_info: ptr::null(),
                },
                VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                    module: main_fs_mod,
                    p_name: c"main".as_ptr().cast(),
                    p_specialization_info: ptr::null(),
                },
            ];
            let vi = VkPipelineVertexInputStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                vertex_binding_description_count: 1,
                p_vertex_binding_descriptions: &vb_bind,
                vertex_attribute_description_count: 3,
                p_vertex_attribute_descriptions: main_attrs.as_ptr(),
            };
            let blend_att = VkPipelineColorBlendAttachmentState {
                blend_enable: 0,
                src_color_blend_factor: 0,
                dst_color_blend_factor: 0,
                color_blend_op: 0,
                src_alpha_blend_factor: 0,
                dst_alpha_blend_factor: 0,
                alpha_blend_op: 0,
                color_write_mask: VK_COLOR_COMPONENT_ALL,
            };
            let cb = VkPipelineColorBlendStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                logic_op_enable: 0,
                logic_op: 0,
                attachment_count: 1,
                p_attachments: &blend_att,
                blend_constants: [0.0; 4],
            };
            let color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
            let dyn_ren = VkPipelineRenderingCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
                p_next: ptr::null(),
                view_mask: 0,
                color_attachment_count: 1,
                p_color_attachment_formats: &color_fmt,
                depth_attachment_format: VK_FORMAT_D32_SFLOAT,
                stencil_attachment_format: 0,
            };
            let gp_info = VkGraphicsPipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
                p_next: (&raw const dyn_ren).cast(),
                flags: 0,
                stage_count: 2,
                p_stages: stages.as_ptr(),
                p_vertex_input_state: &vi,
                p_input_assembly_state: &ia,
                p_tessellation_state: ptr::null(),
                p_viewport_state: &vp_state,
                p_rasterization_state: &rast,
                p_multisample_state: &ms,
                p_depth_stencil_state: (&raw const ds).cast(),
                p_color_blend_state: &cb,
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
                    &gp_info,
                    ptr::null(),
                    &mut out_pipe,
                )
            } != VK_SUCCESS
            {
                return Err(RexsError::new(
                    ErrorKind::BackendFailure,
                    "rhi::m6_boot",
                    "vkCreateGraphicsPipelines(main) failed",
                ));
            }
        }
        Ok(out_pipe)
    }

    /// Executes one full interactive 3-pass frame from a live binary PM4 stream + `256 B` BDA root spill.
    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        allocator: &mut GpuResourceAllocator,
        frame_idx: u32,
        yaw_rad: f32,
        orbit_x: f32,
        orbit_z: f32,
        root_dwords: &[u32; 64],
        readback_framebuffer: bool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<M6BootFrameResult, RexsError> {
        let width = M4_3D_WIDTH;
        let height = M4_3D_HEIGHT;
        let shadow_size = M5_SHADOW_MAP_SIZE;
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();

        // 1. Encode & decode live binary PM4 stream for this frame.
        let pm4_words = build_m6_frame_pm4_stream(
            frame_idx,
            root_dwords,
            self.shadow_vertex_count,
            self.shadow_indices.len() as u32,
            self.main_vertex_count,
            self.main_indices.len() as u32,
        )?;
        let decoded_pm4 = decode_pm4_stream(&pm4_words, &self.pm4_resources)?;

        // 2. Stage 256 B root arguments through VulkanRootSpillRing (112 B inline + 144 B BDA).
        let root_alloc = self.bda_ring.stage(&decoded_pm4.graphics_user_data)?;
        if !root_alloc.is_spilled || root_alloc.spill_bda_addr == 0 {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::m6_boot",
                "expected 256 B root arguments to spill into BDA ring",
            ));
        }

        // 3. Build declarative 3-pass RenderGraph with intentional duplicate shadow read to prove coalescing.
        let mut graph = RenderGraph::new();
        let r_indirect = graph.add_buffer("clamped_indirect_args", 256);
        let r_shadow_depth = graph.add_depth_image("shadow_map_d32", shadow_size, shadow_size);
        let r_color = graph.add_color_image("main_color_rgba8", width, height);
        let r_main_depth = graph.add_depth_image("main_depth_d32", width, height);

        let p0 = graph.add_pass(
            "pass0_compute_preclamp_bda",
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
        if readback_framebuffer {
            graph.mark_export(r_color, GraphAccessState::TransferSrc);
        }
        let compiled_graph = graph.compile()?;

        // 4. Lookup / warm-hit graphics PSOs in PsoCache.
        let shadow_key = PsoKey {
            vs_hash: self.shadow_vs_hash,
            fs_hash: 0,
            cull_mode: CullMode::Back,
            depth_test: true,
            depth_write: true,
            blend_mode: BlendMode::Opaque,
            color_format: 0,
            depth_format: VK_FORMAT_D32_SFLOAT,
        };
        let main_key = PsoKey {
            vs_hash: self.main_vs_hash,
            fs_hash: self.main_fs_hash,
            cull_mode: CullMode::Back,
            depth_test: true,
            depth_write: true,
            blend_mode: BlendMode::Opaque,
            color_format: VK_FORMAT_R8G8B8A8_UNORM,
            depth_format: VK_FORMAT_D32_SFLOAT,
        };

        let vk_dev = self.vk_dev;
        let shadow_vs_mod = self.shadow_vs_mod;
        let main_vs_mod = self.main_vs_mod;
        let main_fs_mod = self.main_fs_mod;
        let shadow_pl = self.shadow_pl;
        let main_pl = self.main_pl;

        let (&shadow_pso, pso_shadow_hit) = self.pso_cache.get_or_compile_with(
            shadow_key,
            |_| {
                Self::compile_graphics_pso_fields(
                    vk_dev,
                    shadow_vs_mod,
                    main_vs_mod,
                    main_fs_mod,
                    shadow_pl,
                    main_pl,
                    true,
                )
            },
            |_k, evicted| unsafe { (dfns.destroy_pipeline)(dev, evicted, ptr::null()) },
        )?;
        let (&main_pso, pso_main_hit) = self.pso_cache.get_or_compile_with(
            main_key,
            |_| {
                Self::compile_graphics_pso_fields(
                    vk_dev,
                    shadow_vs_mod,
                    main_vs_mod,
                    main_fs_mod,
                    shadow_pl,
                    main_pl,
                    false,
                )
            },
            |_k, evicted| unsafe { (dfns.destroy_pipeline)(dev, evicted, ptr::null()) },
        )?;

        // 5. Rotate DescriptorPoolRing across 3 frames-in-flight & reset reused slot.
        let (pool_slot_index, desc_pool, pool_was_reset) =
            self.pool_ring.begin_frame(u64::from(frame_idx));
        if pool_was_reset
            && unsafe { (self.vk_fns.reset_descriptor_pool)(dev, desc_pool, 0) } != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::m6_boot",
                "vkResetDescriptorPool failed",
            ));
        }
        let _ = self.pool_ring.allocate_from_active(2)?;
        let layouts = [self.cmp_dsl, self.main_dsl];
        let alloc_info = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 2,
            p_set_layouts: layouts.as_ptr(),
        };
        let mut sets = [VK_NULL_HANDLE; 2];
        if unsafe { (self.vk_fns.allocate_descriptor_sets)(dev, &alloc_info, sets.as_mut_ptr()) }
            != VK_SUCCESS
        {
            return Err(RexsError::new(
                ErrorKind::BackendFailure,
                "rhi::m6_boot",
                "vkAllocateDescriptorSets failed",
            ));
        }
        let cmp_set = sets[0];
        let main_set = sets[1];

        let raw_bi = VkDescriptorBufferInfo {
            buffer: self.raw_ind_gpu,
            offset: 0,
            range: 256,
        };
        let clamped_bi = VkDescriptorBufferInfo {
            buffer: self.clamped_ind_gpu,
            offset: 0,
            range: 256,
        };
        let stats_bi = VkDescriptorBufferInfo {
            buffer: self.stats_gpu,
            offset: 0,
            range: 64,
        };
        let bounds_bi = VkDescriptorBufferInfo {
            buffer: self.bounds_ubo,
            offset: 0,
            range: 64,
        };
        let root_out_bi = VkDescriptorBufferInfo {
            buffer: self.root_out_gpu,
            offset: 0,
            range: 256,
        };
        let shadow_img_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: self.shadow_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let shadow_samp_ii = VkDescriptorImageInfo {
            sampler: self.shadow_sampler,
            image_view: VK_NULL_HANDLE,
            image_layout: 0,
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
                p_buffer_info: &raw_bi,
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
                p_buffer_info: &clamped_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_set,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &stats_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_set,
                dst_binding: 3,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &bounds_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: cmp_set,
                dst_binding: 4,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &root_out_bi,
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
        unsafe { (self.vk_fns.update_descriptor_sets)(dev, 7, writes.as_ptr(), 0, ptr::null()) };

        // 6. Build animated scene vertices + hostile/valid indirect draw commands.
        let (shadow_verts, _si, main_verts, _mi, ground_idx_count, occ_idx_count) =
            build_m6_animated_scene_mesh(width, height, yaw_rad, orbit_x, orbit_z);
        let raw_indirect_args = [
            DrawIndexedIndirectArgs {
                index_count: 0xFFFF_FFFF,
                instance_count: 500_000,
                first_index: 0,
                vertex_offset: 0,
                first_instance: 0,
            },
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

        let write_mem = |mem: VkDeviceMemory, src: &[u8], label: &str| -> Result<(), RexsError> {
            unsafe {
                let mut p: *mut c_void = ptr::null_mut();
                if (dfns.map_memory)(dev, mem, 0, src.len() as u64, 0, &mut p) != VK_SUCCESS {
                    return Err(RexsError::new(
                        ErrorKind::BackendFailure,
                        "rhi::m6_boot",
                        format!("vkMapMemory failed for {label}"),
                    ));
                }
                ptr::copy_nonoverlapping(src.as_ptr(), p.cast(), src.len());
                (dfns.unmap_memory)(dev, mem);
            }
            Ok(())
        };
        let shadow_vb_raw = unsafe {
            std::slice::from_raw_parts(
                shadow_verts.as_ptr().cast::<u8>(),
                self.shadow_vb_bytes as usize,
            )
        };
        let main_vb_raw = unsafe {
            std::slice::from_raw_parts(
                main_verts.as_ptr().cast::<u8>(),
                self.main_vb_bytes as usize,
            )
        };
        let raw_ind_bytes = unsafe {
            std::slice::from_raw_parts(
                raw_indirect_args.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&raw_indirect_args),
            )
        };
        write_mem(self.shadow_vb_up_mem, shadow_vb_raw, "shadow_vb")?;
        write_mem(self.main_vb_up_mem, main_vb_raw, "main_vb")?;
        write_mem(self.raw_ind_up_mem, raw_ind_bytes, "raw_ind")?;

        // 7. Record staging + 3-pass RenderGraph + stats/root readbacks.
        let cmd = self.vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(
                cmd,
                self.shadow_vb_up,
                self.shadow_vb_gpu,
                1,
                &[0, 0, self.shadow_vb_bytes],
            );
            (dfns.cmd_copy_buffer)(
                cmd,
                self.main_vb_up,
                self.main_vb_gpu,
                1,
                &[0, 0, self.main_vb_bytes],
            );
            (dfns.cmd_copy_buffer)(cmd, self.raw_ind_up, self.raw_ind_gpu, 1, &[0, 0, 60]);
            (dfns.cmd_copy_buffer)(cmd, self.stats_zero_up, self.stats_gpu, 1, &[0, 0, 64]);
            if !self.indices_uploaded {
                (dfns.cmd_copy_buffer)(
                    cmd,
                    self.shadow_ib_up,
                    self.shadow_ib_gpu,
                    1,
                    &[0, 0, self.shadow_ib_bytes],
                );
                (dfns.cmd_copy_buffer)(
                    cmd,
                    self.main_ib_up,
                    self.main_ib_gpu,
                    1,
                    &[0, 0, self.main_ib_bytes],
                );
                self.indices_uploaded = true;
            }
        }

        let staging_barriers = [
            VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VK_PIPELINE_STAGE_2_COPY_BIT,
                src_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dst_stage_mask: 0x0000_0004 | 0x0000_0008,
                dst_access_mask: 0x0000_0002 | 0x0000_0004,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: self.shadow_vb_gpu,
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
                buffer: self.main_vb_gpu,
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
                buffer: self.shadow_ib_gpu,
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
                buffer: self.main_ib_gpu,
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
                buffer: self.raw_ind_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            },
            VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VK_PIPELINE_STAGE_2_COPY_BIT,
                src_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dst_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                dst_access_mask: 0x0000_0002_0000_0000 | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: self.stats_gpu,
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
        unsafe { (self.vk_fns.cmd_pipeline_barrier2)(cmd, &staging_dep) };

        let live_targets = GraphLiveTargets {
            indirect_buf: self.clamped_ind_gpu,
            shadow_img: self.shadow_img,
            color_img: self.color_img,
            main_depth_img: self.main_depth_img,
            indirect_rid: r_indirect,
            shadow_rid: r_shadow_depth,
            color_rid: r_color,
            main_depth_rid: r_main_depth,
        };

        for sched_pass in &compiled_graph.passes {
            emit_compiled_graph_barriers(
                &self.vk_fns,
                cmd,
                &sched_pass.pre_barriers,
                &live_targets,
            );
            match sched_pass.name.as_str() {
                "pass0_compute_preclamp_bda" => unsafe {
                    (dfns.cmd_bind_pipeline)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        self.cmp_pipeline,
                    );
                    (self.vk_fns.cmd_bind_descriptor_sets)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        self.cmp_pl,
                        0,
                        1,
                        &cmp_set,
                        0,
                        ptr::null(),
                    );
                    (dfns.cmd_push_constants)(
                        cmd,
                        self.cmp_pl,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        PUSH_CONSTANT_BUDGET_BYTES as u32,
                        root_alloc.push_constant_bytes.as_ptr().cast(),
                    );
                    (self.vk_fns.cmd_dispatch)(cmd, 1, 1, 1);
                },
                "pass1_shadow_map_depth" => unsafe {
                    let depth_att = VkRenderingAttachmentInfo {
                        s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                        p_next: ptr::null(),
                        image_view: self.shadow_view,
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
                    (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pso);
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
                    (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &self.shadow_vb_gpu, &zero_off);
                    (dfns.cmd_bind_index_buffer)(cmd, self.shadow_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
                    (dfns.cmd_draw_indexed)(cmd, self.shadow_indices.len() as u32, 1, 0, 0, 0);
                    (dfns.cmd_end_rendering)(cmd);
                },
                "pass2_main_lit_indirect" => unsafe {
                    let color_att = VkRenderingAttachmentInfo {
                        s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                        p_next: ptr::null(),
                        image_view: self.color_view,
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
                        image_view: self.main_depth_view,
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
                    (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, main_pso);
                    (self.vk_fns.cmd_bind_descriptor_sets)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                        self.main_pl,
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
                    (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &self.main_vb_gpu, &zero_off);
                    (dfns.cmd_bind_index_buffer)(cmd, self.main_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
                    // Execute all 3 indirect slots (Slot 0 clamped safely to 0, Slots 1 & 2 render!)
                    (self.vk_fns.cmd_draw_indexed_indirect)(cmd, self.clamped_ind_gpu, 0, 3, 20);
                    (dfns.cmd_end_rendering)(cmd);
                },
                other => {
                    return Err(RexsError::invalid_input(
                        "rhi::m6_boot",
                        format!("unexpected pass `{other}`"),
                    ));
                }
            }
        }

        emit_compiled_graph_barriers(
            &self.vk_fns,
            cmd,
            &compiled_graph.post_barriers,
            &live_targets,
        );

        let post_buf_barriers = [
            VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                    | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                src_access_mask: VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                    | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                dst_stage_mask: VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                dst_access_mask: VK_ACCESS_2_TRANSFER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: self.stats_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            },
            VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                src_access_mask: VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                dst_stage_mask: VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                dst_access_mask: VK_ACCESS_2_TRANSFER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: self.root_out_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            },
        ];
        let post_dep = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 0,
            p_memory_barriers: ptr::null(),
            buffer_memory_barrier_count: 2,
            p_buffer_memory_barriers: post_buf_barriers.as_ptr(),
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe {
            (self.vk_fns.cmd_pipeline_barrier2)(cmd, &post_dep);
            (dfns.cmd_copy_buffer)(cmd, self.stats_gpu, self.stats_rb, 1, &[0, 0, 64]);
            (dfns.cmd_copy_buffer)(cmd, self.root_out_gpu, self.root_out_rb, 1, &[0, 0, 256]);
        }

        let gpu_start = Instant::now();
        let sub_res = self.vk_dev.submit_and_wait(cmd);
        unsafe { (dfns.free_command_buffers)(dev, self.vk_dev.command_pool(), 1, &cmd) };
        sub_res?;
        let gpu_exec_time_us = gpu_start.elapsed().as_micros().max(1) as u64;

        // Read back pre-clamp stats & 256 B BDA root verification buffer
        let mut stats_words = [0u32; 4];
        let mut root_out_words = [0u32; 64];
        unsafe {
            let mut p: *mut c_void = ptr::null_mut();
            if (dfns.map_memory)(dev, self.stats_rb_mem, 0, 16, 0, &mut p) != VK_SUCCESS {
                return Err(RexsError::new(
                    ErrorKind::BackendFailure,
                    "rhi::m6_boot",
                    "vkMapMemory(stats_rb) failed",
                ));
            }
            ptr::copy_nonoverlapping(p.cast::<u8>(), stats_words.as_mut_ptr().cast::<u8>(), 16);
            (dfns.unmap_memory)(dev, self.stats_rb_mem);

            let mut rp: *mut c_void = ptr::null_mut();
            if (dfns.map_memory)(dev, self.root_out_rb_mem, 0, 256, 0, &mut rp) != VK_SUCCESS {
                return Err(RexsError::new(
                    ErrorKind::BackendFailure,
                    "rhi::m6_boot",
                    "vkMapMemory(root_out_rb) failed",
                ));
            }
            ptr::copy_nonoverlapping(
                rp.cast::<u8>(),
                root_out_words.as_mut_ptr().cast::<u8>(),
                256,
            );
            (dfns.unmap_memory)(dev, self.root_out_rb_mem);
        }

        let root_diff_dwords = decoded_pm4
            .graphics_user_data
            .iter()
            .zip(root_out_words.iter())
            .filter(|(a, b)| a != b)
            .count();

        let mut readback_chunks = 0u32;
        let mut framebuffer_rgba8: Option<Vec<u8>> = None;
        let mut ssim: Option<f64> = None;
        let mut diff_pixels: Option<usize> = None;
        let mut max_channel_diff: Option<u8> = None;
        let mut depth_occlusion_inversions: Option<usize> = None;
        let mut shadowed_pixel_count: Option<usize> = None;
        let mut lit_ground_pixel_count: Option<usize> = None;
        let mut shadow_contrast_ratio: Option<f64> = None;
        let mut fnv1a_64_hex: Option<String> = None;
        let mut sha256_hex_opt: Option<String> = None;
        let mut ref_sha256_hex: Option<String> = None;

        if readback_framebuffer {
            let mut fb = vec![0u8; (width as usize) * (height as usize) * 4];
            let mut y_off = 0u32;
            while y_off < height {
                let rows = M4_3D_READBACK_CHUNK_ROWS.min(height - y_off);
                let copy_bytes = u64::from(width) * u64::from(rows) * 4;
                allocator.begin_frame();
                allocator.submit_readback(
                    &self.gpu_placed,
                    &self.rb_handle,
                    copy_bytes,
                    recorder,
                )?;

                let rb_cmd = self.vk_dev.alloc_and_begin_cmd()?;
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
                unsafe {
                    (dfns.cmd_copy_image_to_buffer)(
                        rb_cmd,
                        self.color_img,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        self.rb_buf,
                        1,
                        &region,
                    );
                }
                let rb_sub = self.vk_dev.submit_and_wait(rb_cmd);
                unsafe { (dfns.free_command_buffers)(dev, self.vk_dev.command_pool(), 1, &rb_cmd) };
                rb_sub?;

                unsafe {
                    let mut p: *mut c_void = ptr::null_mut();
                    if (dfns.map_memory)(dev, self.rb_mem, 0, copy_bytes, 0, &mut p) != VK_SUCCESS {
                        return Err(RexsError::new(
                            ErrorKind::BackendFailure,
                            "rhi::m6_boot",
                            "vkMapMemory(rb_buf) failed",
                        ));
                    }
                    let dst_off = (y_off as usize) * (width as usize) * 4;
                    ptr::copy_nonoverlapping(
                        p.cast::<u8>(),
                        fb[dst_off..dst_off + copy_bytes as usize].as_mut_ptr(),
                        copy_bytes as usize,
                    );
                    (dfns.unmap_memory)(dev, self.rb_mem);
                }
                y_off += rows;
                readback_chunks += 1;
            }

            let (ref_fb, _ref_z, _cov, in_shadow_mask, lit_ground_mask) =
                reference_m5_render_graph_scene_rgba8(
                    width,
                    height,
                    shadow_size,
                    &shadow_verts,
                    &self.shadow_indices,
                    &main_verts,
                    &self.main_indices,
                    self.ground_idx_count,
                );

            let (diff_px, max_ch) = diff_rgba8(&fb, &ref_fb);
            let ssim_val = compute_ssim_rgba8(&fb, &ref_fb, width, height);
            let inversions = check_m5_depth_inversions(&fb, &ref_fb, width, height);

            let mean_luma = |mask: &[bool]| -> (usize, f64) {
                let mut count = 0usize;
                let mut sum = 0.0f64;
                for (idx, &m) in mask.iter().enumerate() {
                    if m {
                        let off = idx * 4;
                        let r = f64::from(fb[off]);
                        let g = f64::from(fb[off + 1]);
                        let b = f64::from(fb[off + 2]);
                        sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        count += 1;
                    }
                }
                (count, if count > 0 { sum / (count as f64) } else { 0.0 })
            };
            let (sh_cnt, sh_luma) = mean_luma(&in_shadow_mask);
            let (lit_cnt, lit_luma) = mean_luma(&lit_ground_mask);
            let contrast = if sh_luma > 0.0 {
                lit_luma / sh_luma
            } else {
                0.0
            };

            fnv1a_64_hex = Some(format!("0x{:016x}", fnv1a_64(&fb)));
            sha256_hex_opt = Some(sha256_hex(&fb));
            ref_sha256_hex = Some(sha256_hex(&ref_fb));
            framebuffer_rgba8 = Some(fb);
            ssim = Some(ssim_val);
            diff_pixels = Some(diff_px);
            max_channel_diff = Some(max_ch);
            depth_occlusion_inversions = Some(inversions);
            shadowed_pixel_count = Some(sh_cnt);
            lit_ground_pixel_count = Some(lit_cnt);
            shadow_contrast_ratio = Some(contrast);
        }

        Ok(M6BootFrameResult {
            frame_index: frame_idx,
            pm4_packet_count: decoded_pm4.packet_count,
            pm4_dwords_consumed: decoded_pm4.dwords_consumed,
            pm4_barriers_decoded: decoded_pm4.barriers_decoded,
            pm4_render_graph_passes: decoded_pm4.compiled_graph.passes.len(),
            graph_raw_barriers: compiled_graph.raw_barrier_count,
            graph_emitted_barriers: compiled_graph.emitted_barrier_count,
            graph_coalesced_barriers: compiled_graph.coalesced_barrier_count,
            root_total_dwords: decoded_pm4.graphics_user_data.len(),
            root_inline_bytes: root_alloc.inline_bytes,
            root_spill_bytes: root_alloc.spill_dword_count as usize * 4,
            root_spill_bda_addr: root_alloc.spill_bda_addr,
            root_diff_dwords,
            indirect_raw_draws: 3,
            indirect_clamped_draws: stats_words[0],
            indirect_passed_draws: stats_words[1],
            pso_shadow_hit,
            pso_main_hit,
            pool_slot_index,
            pool_was_reset,
            gpu_exec_time_us,
            readback_chunks,
            framebuffer_rgba8,
            ssim,
            diff_pixels,
            max_channel_diff,
            depth_occlusion_inversions,
            shadowed_pixel_count,
            lit_ground_pixel_count,
            shadow_contrast_ratio,
            fnv1a_64_hex,
            sha256_hex: sha256_hex_opt,
            ref_sha256_hex,
        })
    }
}

impl Drop for M6BootPipeline<'_> {
    fn drop(&mut self) {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        unsafe {
            let _ = (dfns.device_wait_idle)(dev);
            self.pso_cache
                .clear_with(|_, p| (dfns.destroy_pipeline)(dev, p, ptr::null()));
            if self.cmp_pipeline != VK_NULL_HANDLE {
                (dfns.destroy_pipeline)(dev, self.cmp_pipeline, ptr::null());
            }
            for pool in self.pool_ring.pool_handles() {
                if pool != VK_NULL_HANDLE {
                    (self.vk_fns.destroy_descriptor_pool)(dev, pool, ptr::null());
                }
            }
            for pl in [self.cmp_pl, self.shadow_pl, self.main_pl] {
                if pl != VK_NULL_HANDLE {
                    (dfns.destroy_pipeline_layout)(dev, pl, ptr::null());
                }
            }
            for dsl in [self.cmp_dsl, self.main_dsl] {
                if dsl != VK_NULL_HANDLE {
                    (self.vk_fns.destroy_descriptor_set_layout)(dev, dsl, ptr::null());
                }
            }
            for sm in [
                self.cmp_mod,
                self.shadow_vs_mod,
                self.main_vs_mod,
                self.main_fs_mod,
            ] {
                if sm != VK_NULL_HANDLE {
                    (dfns.destroy_shader_module)(dev, sm, ptr::null());
                }
            }
            if self.shadow_sampler != VK_NULL_HANDLE {
                (self.vk_fns.destroy_sampler)(dev, self.shadow_sampler, ptr::null());
            }
            for v in [self.shadow_view, self.color_view, self.main_depth_view] {
                if v != VK_NULL_HANDLE {
                    (dfns.destroy_image_view)(dev, v, ptr::null());
                }
            }
            for (img, mem) in [
                (self.shadow_img, self.shadow_img_mem),
                (self.color_img, self.color_img_mem),
                (self.main_depth_img, self.main_depth_img_mem),
            ] {
                if img != VK_NULL_HANDLE {
                    (dfns.destroy_image)(dev, img, ptr::null());
                }
                if mem != VK_NULL_HANDLE {
                    (dfns.free_memory)(dev, mem, ptr::null());
                }
            }
            for (buf, mem) in [
                (self.shadow_vb_up, self.shadow_vb_up_mem),
                (self.shadow_vb_gpu, self.shadow_vb_gpu_mem),
                (self.shadow_ib_up, self.shadow_ib_up_mem),
                (self.shadow_ib_gpu, self.shadow_ib_gpu_mem),
                (self.main_vb_up, self.main_vb_up_mem),
                (self.main_vb_gpu, self.main_vb_gpu_mem),
                (self.main_ib_up, self.main_ib_up_mem),
                (self.main_ib_gpu, self.main_ib_gpu_mem),
                (self.raw_ind_up, self.raw_ind_up_mem),
                (self.raw_ind_gpu, self.raw_ind_gpu_mem),
                (self.clamped_ind_gpu, self.clamped_ind_gpu_mem),
                (self.stats_zero_up, self.stats_zero_up_mem),
                (self.stats_gpu, self.stats_gpu_mem),
                (self.stats_rb, self.stats_rb_mem),
                (self.bounds_ubo, self.bounds_ubo_mem),
                (self.root_out_gpu, self.root_out_gpu_mem),
                (self.root_out_rb, self.root_out_rb_mem),
                (self.rb_buf, self.rb_mem),
            ] {
                if buf != VK_NULL_HANDLE {
                    (dfns.destroy_buffer)(dev, buf, ptr::null());
                }
                if mem != VK_NULL_HANDLE {
                    (dfns.free_memory)(dev, mem, ptr::null());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn animated_m6_scene_and_pm4_stream_decode_into_3_passes() {
        let (sv0, si0, mv0, mi0, ground_cnt, occ_cnt) =
            build_m6_animated_scene_mesh(M4_3D_WIDTH, M4_3D_HEIGHT, 0.0, 0.0, 0.0);
        let (sv1, _, mv1, _, _, _) =
            build_m6_animated_scene_mesh(M4_3D_WIDTH, M4_3D_HEIGHT, 1.2, 0.35, 0.15);
        assert_ne!(sv0[0].clip_pos, sv1[0].clip_pos);
        assert_ne!(mv0[mv0.len() - 1].clip_pos, mv1[mv1.len() - 1].clip_pos);
        assert_eq!(ground_cnt + occ_cnt, mi0.len() as u32);

        let res = build_m6_pm4_resource_table(
            sv0.len() as u32,
            si0.len() as u32,
            mv0.len() as u32,
            mi0.len() as u32,
        );
        let mut root_dwords = [0u32; 64];
        for (i, dw) in root_dwords.iter_mut().enumerate() {
            *dw = 0x5A00_0000 | (i as u32);
        }
        let words = build_m6_frame_pm4_stream(
            7,
            &root_dwords,
            sv0.len() as u32,
            si0.len() as u32,
            mv0.len() as u32,
            mi0.len() as u32,
        )
        .expect("encode M6 PM4 stream");
        let decoded = decode_pm4_stream(&words, &res).expect("decode M6 PM4 stream");
        assert_eq!(decoded.compiled_graph.passes.len(), 3);
        assert_eq!(decoded.graphics_user_data.as_slice(), &root_dwords);
        assert_eq!(decoded.indirect_draws.len(), 1);
        assert_eq!(decoded.indirect_draws[0].draw_count, 3);
        assert!(decoded.barriers_decoded >= 6);
    }
}
