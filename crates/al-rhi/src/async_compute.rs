//! Stage 7 (`M6`) Multi-Queue Async Compute + Graphics Overlap via `VK_KHR_timeline_semaphore`.
//!
//! - Discovers a dedicated `VK_QUEUE_COMPUTE_BIT` family (without `VK_QUEUE_GRAPHICS_BIT`)
//!   with deterministic fallback to a secondary queue in the graphics family or a shared queue.
//! - Synchronizes `Async Compute -> Graphics` and `Graphics -> Async Compute` slot reuse purely
//!   on the GPU using `VK_KHR_timeline_semaphore` (`VkTimelineSemaphoreSubmitInfo`), allowing
//!   up to `3` pipelined frames in flight without per-frame host stalls.
//! - Zero external crate dependencies; compiles and passes unit tests on headless CI runners.

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_timeline_semaphore.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkTimelineSemaphoreSubmitInfo.html

use crate::deferred_mrt::{
    build_m6_mipmapped_albedo_rgba8, create_shader_mod, create_view_2d,
    deferred_lighting_ubo_vec4s, readback_host_vec, reference_m6_deferred_scene_rgba8,
    upload_host_slice, VertexMrt3d, VertexStreamRing, M6_VERTEX_RING_SLOTS,
};
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::render_graph::{
    GraphVkFns, VkBufferMemoryBarrier2, VkComputePipelineCreateInfo, VkDependencyInfo,
    VkDescriptorBufferInfo, VkDescriptorImageInfo, VkDescriptorPool, VkDescriptorPoolCreateInfo,
    VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkImageMemoryBarrier2,
    VkSampler, VkSamplerCreateInfo, VkWriteDescriptorSet, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_FILTER_NEAREST,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use crate::vulkan::{
    device_proc, VkBuffer, VkBufferImageCopy, VkClearColorValue, VkClearValue, VkCommandBuffer,
    VkCommandBufferBeginInfo, VkDeviceMemory, VkGraphicsPipelineCreateInfo, VkImage,
    VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView, VkPipeline,
    VkPipelineColorBlendAttachmentState, VkPipelineColorBlendStateCreateInfo,
    VkPipelineDepthStencilStateCreateInfo, VkPipelineDynamicStateCreateInfo,
    VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VkPipelineMultisampleStateCreateInfo, VkPipelineRasterizationStateCreateInfo,
    VkPipelineRenderingCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPipelineVertexInputStateCreateInfo, VkPipelineViewportStateCreateInfo, VkRect2D,
    VkRenderingAttachmentInfo, VkRenderingInfo, VkSemaphore, VkShaderModule, VkStencilOpState,
    VkVertexInputAttributeDescription, VkVertexInputBindingDescription, VkViewport, VulkanDevice,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, VK_COMPARE_OP_LESS, VK_CULL_MODE_BACK_BIT,
    VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT, VK_FALSE, VK_FORMAT_D32_SFLOAT,
    VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE,
    VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
    VK_POLYGON_MODE_FILL, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_QUEUE_COMPUTE_BIT,
    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_GRAPHICS_BIT, VK_SAMPLE_COUNT_1_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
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
use crate::vulkan_3d::{check_depth_occlusion_inversions, M4_3D_READBACK_CHUNK_ROWS};
use al_core::{AlError, ErrorKind};
use al_shader::{reference_m6_visibility_med3, CompiledRdna2Shader};
use std::collections::BTreeSet;
use std::mem::size_of;
use std::ptr;

/// Number of pipelined frames in flight overlapping Async Compute and Graphics queues.
pub const ASYNC_FRAMES_IN_FLIGHT: usize = 3;

/// Queue topology chosen for Async Compute work on the physical Vulkan adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncComputeTopology {
    /// Separate queue family advertising `VK_QUEUE_COMPUTE_BIT` without `VK_QUEUE_GRAPHICS_BIT`.
    DedicatedFamily,
    /// Secondary queue (`queue_index = 1`) within the graphics+compute family.
    SecondaryInGraphicsFamily,
    /// Single shared graphics+compute queue (`queue_index = 0`).
    SharedGraphicsQueue,
}

impl AsyncComputeTopology {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DedicatedFamily => "dedicated_async_compute_family",
            Self::SecondaryInGraphicsFamily => "secondary_queue_in_graphics_family",
            Self::SharedGraphicsQueue => "shared_graphics_queue",
        }
    }
}

/// Queue family descriptor used by `select_async_compute_queue`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueFamilyProps {
    pub index: u32,
    pub queue_flags: u32,
    pub queue_count: u32,
}

/// Result of selecting an Async Compute queue from enumerated Vulkan queue families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueSelection {
    pub topology: AsyncComputeTopology,
    pub compute_family: u32,
    pub compute_queue_index: u32,
}

/// Selects the best Async Compute queue family + index for the physical adapter:
/// 1. Prefer a distinct `VK_QUEUE_COMPUTE_BIT` family without `VK_QUEUE_GRAPHICS_BIT`.
/// 2. Fall back to a secondary queue (`index = 1`) in `graphics_family` if `queue_count >= 2`.
/// 3. Fall back to sharing `(graphics_family, 0)` on single-queue topologies.
#[must_use]
pub fn select_async_compute_queue(
    families: &[QueueFamilyProps],
    graphics_family: u32,
) -> QueueSelection {
    if let Some(dedicated) = families.iter().find(|q| {
        q.queue_count > 0
            && (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0
            && (q.queue_flags & VK_QUEUE_GRAPHICS_BIT) == 0
    }) {
        return QueueSelection {
            topology: AsyncComputeTopology::DedicatedFamily,
            compute_family: dedicated.index,
            compute_queue_index: 0,
        };
    }

    if let Some(gfx) = families.iter().find(|q| q.index == graphics_family) {
        if (gfx.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 && gfx.queue_count >= 2 {
            return QueueSelection {
                topology: AsyncComputeTopology::SecondaryInGraphicsFamily,
                compute_family: graphics_family,
                compute_queue_index: 1,
            };
        }
    }

    QueueSelection {
        topology: AsyncComputeTopology::SharedGraphicsQueue,
        compute_family: graphics_family,
        compute_queue_index: 0,
    }
}

/// Per-frame cross-queue synchronization plan emitted by [`TimelineDependencyTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameTimelinePlan {
    pub frame_index: u64,
    pub slot: usize,
    pub host_wait_graphics_value: Option<u64>,
    pub compute_wait_graphics_value: Option<u64>,
    pub compute_signal_value: u64,
    pub graphics_wait_compute_value: u64,
    pub graphics_signal_value: u64,
}

/// Summary counters from [`TimelineDependencyTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimelineDependencyStats {
    pub frames_scheduled: u64,
    pub compute_timeline_value: u64,
    pub graphics_timeline_value: u64,
    pub completed_timeline_value: u64,
    pub compute_to_graphics_waits: u64,
    pub graphics_to_compute_waits: u64,
    pub max_in_flight_depth: u64,
}

/// Tracks monotonic `VK_KHR_timeline_semaphore` dependency chains across Async Compute
/// and Graphics queues without per-frame host stalls.
#[derive(Debug, Clone)]
pub struct TimelineDependencyTracker {
    in_flight_frames: usize,
    next_expected_frame: u64,
    compute_timeline_value: u64,
    graphics_timeline_value: u64,
    completed_timeline_value: u64,
    compute_to_graphics_waits: u64,
    graphics_to_compute_waits: u64,
    max_in_flight_depth: u64,
}

impl TimelineDependencyTracker {
    /// Creates a tracker configured for `in_flight_frames` overlapping slots.
    pub fn new(in_flight_frames: usize) -> Result<Self, AlError> {
        if in_flight_frames == 0 {
            return Err(AlError::invalid_input(
                "rhi::async_compute",
                "in_flight_frames must be >= 1",
            ));
        }
        Ok(Self {
            in_flight_frames,
            next_expected_frame: 0,
            compute_timeline_value: 0,
            graphics_timeline_value: 0,
            completed_timeline_value: 0,
            compute_to_graphics_waits: 0,
            graphics_to_compute_waits: 0,
            max_in_flight_depth: 0,
        })
    }

    /// Plans monotonic compute and graphics timeline signal/wait values for `frame_index`.
    pub fn schedule_frame(&mut self, frame_index: u64) -> Result<FrameTimelinePlan, AlError> {
        if frame_index != self.next_expected_frame {
            return Err(AlError::invalid_input(
                "rhi::async_compute",
                format!(
                    "non-monotonic frame_index {frame_index} (expected {})",
                    self.next_expected_frame
                ),
            ));
        }
        let val = frame_index.checked_add(1).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::async_compute",
                "timeline semaphore frame_index overflowed u64::MAX",
            )
        })?;
        if val <= self.compute_timeline_value || val <= self.graphics_timeline_value {
            return Err(AlError::invalid_input(
                "rhi::async_compute",
                "timeline semaphore signal value must advance strictly monotonically",
            ));
        }

        let depth = self.in_flight_frames as u64;
        let reuse_wait = if frame_index >= depth {
            Some(val - depth)
        } else {
            None
        };
        if reuse_wait.is_some() {
            self.graphics_to_compute_waits += 1;
        }
        self.compute_to_graphics_waits += 1;
        self.compute_timeline_value = val;
        self.graphics_timeline_value = val;
        self.next_expected_frame = frame_index + 1;

        let effective_completed = self.completed_timeline_value.max(reuse_wait.unwrap_or(0));
        let live_depth = self
            .graphics_timeline_value
            .saturating_sub(effective_completed);
        self.max_in_flight_depth = self.max_in_flight_depth.max(live_depth);

        Ok(FrameTimelinePlan {
            frame_index,
            slot: (frame_index as usize) % self.in_flight_frames,
            host_wait_graphics_value: reuse_wait,
            compute_wait_graphics_value: reuse_wait,
            compute_signal_value: val,
            graphics_wait_compute_value: val,
            graphics_signal_value: val,
        })
    }

    /// Advances the host-observed completed graphics timeline counter monotonically.
    pub fn mark_completed(&mut self, completed_value: u64) -> Result<(), AlError> {
        if completed_value < self.completed_timeline_value {
            return Err(AlError::invalid_input(
                "rhi::async_compute",
                "completed timeline value regressed",
            ));
        }
        if completed_value > self.graphics_timeline_value {
            return Err(AlError::invalid_input(
                "rhi::async_compute",
                "completed timeline value exceeds last submitted graphics value",
            ));
        }
        self.completed_timeline_value = completed_value;
        Ok(())
    }

    #[must_use]
    pub const fn stats(&self) -> TimelineDependencyStats {
        TimelineDependencyStats {
            frames_scheduled: self.next_expected_frame,
            compute_timeline_value: self.compute_timeline_value,
            graphics_timeline_value: self.graphics_timeline_value,
            completed_timeline_value: self.completed_timeline_value,
            compute_to_graphics_waits: self.compute_to_graphics_waits,
            graphics_to_compute_waits: self.graphics_to_compute_waits,
            max_in_flight_depth: self.max_in_flight_depth,
        }
    }
}

/// Shader modules required by [`AsyncComputeEnduranceEngine`].
pub struct AsyncComputeShaders<'a> {
    pub visibility_cs: &'a CompiledRdna2Shader,
    pub gbuffer_vs: &'a CompiledRdna2Shader,
    pub gbuffer_fs: &'a CompiledRdna2Shader,
    pub lighting_vs: &'a CompiledRdna2Shader,
    pub lighting_fs: &'a CompiledRdna2Shader,
}

/// Final visual + compute verification summary returned at the end of an endurance run.
#[derive(Debug, Clone)]
pub struct AsyncComputeVerifyReport {
    pub frames_rendered: u64,
    pub timeline_stats: TimelineDependencyStats,
    pub atomic_counter_actual: u32,
    pub atomic_tickets_unique: usize,
    pub med3_max_abs_diff: f32,
    pub ssim: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub depth_occlusion_inversions: usize,
    pub fb_fnv1a_64: String,
    pub fb_sha256: String,
    pub final_framebuffer_rgba8: Vec<u8>,
}

type FnCmdDraw = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, u32);

#[repr(C)]
#[derive(Clone, Copy)]
struct FullscreenVert {
    clip_pos: [f32; 4],
    uv: [f32; 2],
}

/// Live Vulkan 1.3/1.4 Multi-Queue Async Compute + Graphics Endurance Engine.
///
/// Runs the RDNA2 compute visibility pass on `async_compute_queue` and the 1280x720
/// MRT Deferred G-Buffer + 2-Light PBR Lighting passes on `graphics_queue`, chained
/// strictly through `VK_KHR_timeline_semaphore`.
pub struct AsyncComputeEnduranceEngine<'dev> {
    vk_dev: &'dev VulkanDevice,
    fns: GraphVkFns,
    cmd_draw: FnCmdDraw,
    width: u32,
    height: u32,
    tracker: TimelineDependencyTracker,
    compute_timeline: VkSemaphore,
    graphics_timeline: VkSemaphore,
    compute_cmds: [VkCommandBuffer; ASYNC_FRAMES_IN_FLIGHT],
    graphics_cmds: [VkCommandBuffer; ASYNC_FRAMES_IN_FLIGHT],
    vertex_ring: Option<VertexStreamRing>,
    fs_vb: VkBuffer,
    fs_vb_mem: VkDeviceMemory,
    tex_up: VkBuffer,
    tex_up_mem: VkDeviceMemory,
    albedo_img: VkImage,
    albedo_mem: VkDeviceMemory,
    albedo_view: VkImageView,
    mip0_bytes: Vec<u8>,
    mip1_bytes: Vec<u8>,
    rt0_img: VkImage,
    rt0_mem: VkDeviceMemory,
    rt0_view: VkImageView,
    rt1_img: VkImage,
    rt1_mem: VkDeviceMemory,
    rt1_view: VkImageView,
    depth_img: VkImage,
    depth_mem: VkDeviceMemory,
    depth_view: VkImageView,
    lit_img: VkImage,
    lit_mem: VkDeviceMemory,
    lit_view: VkImageView,
    light_ubo: VkBuffer,
    light_ubo_mem: VkDeviceMemory,
    atomic_zero: VkBuffer,
    atomic_zero_mem: VkDeviceMemory,
    vis_ubo: [VkBuffer; ASYNC_FRAMES_IN_FLIGHT],
    vis_ubo_mem: [VkDeviceMemory; ASYNC_FRAMES_IN_FLIGHT],
    vis_med3_gpu: [VkBuffer; ASYNC_FRAMES_IN_FLIGHT],
    vis_med3_mem: [VkDeviceMemory; ASYNC_FRAMES_IN_FLIGHT],
    atomic_cnt_gpu: [VkBuffer; ASYNC_FRAMES_IN_FLIGHT],
    atomic_cnt_mem: [VkDeviceMemory; ASYNC_FRAMES_IN_FLIGHT],
    tickets_gpu: [VkBuffer; ASYNC_FRAMES_IN_FLIGHT],
    tickets_mem: [VkDeviceMemory; ASYNC_FRAMES_IN_FLIGHT],
    vis_med3_rb: VkBuffer,
    vis_med3_rb_mem: VkDeviceMemory,
    atomic_cnt_rb: VkBuffer,
    atomic_cnt_rb_mem: VkDeviceMemory,
    tickets_rb: VkBuffer,
    tickets_rb_mem: VkDeviceMemory,
    fb_rb: VkBuffer,
    fb_rb_mem: VkDeviceMemory,
    mip_sampler: VkSampler,
    gbuf_sampler: VkSampler,
    vis_mod: VkShaderModule,
    gbuf_vs_mod: VkShaderModule,
    gbuf_fs_mod: VkShaderModule,
    lit_vs_mod: VkShaderModule,
    lit_fs_mod: VkShaderModule,
    vis_dsl: VkDescriptorSetLayout,
    gbuf_dsl: VkDescriptorSetLayout,
    lit_dsl: VkDescriptorSetLayout,
    vis_pl: VkPipelineLayout,
    gbuf_pl: VkPipelineLayout,
    lit_pl: VkPipelineLayout,
    desc_pool: VkDescriptorPool,
    vis_ds: [VkDescriptorSet; ASYNC_FRAMES_IN_FLIGHT],
    gbuf_ds: VkDescriptorSet,
    lit_ds: VkDescriptorSet,
    vis_pipe: VkPipeline,
    gbuf_pipe: VkPipeline,
    lit_pipe: VkPipeline,
    last_vis_ubo_data: [f32; 8],
    last_slot: usize,
    frames_submitted: u64,
}

impl<'dev> AsyncComputeEnduranceEngine<'dev> {
    /// Initializes all multi-queue command buffers, timeline semaphores, shared buffers,
    /// MRT render targets, and RDNA2 compute + graphics pipelines.
    pub fn new(
        vk_dev: &'dev VulkanDevice,
        width: u32,
        height: u32,
        vertex_count_per_frame: usize,
        shaders: AsyncComputeShaders<'_>,
    ) -> Result<Self, AlError> {
        if !vk_dev.dynamic_rendering_enabled() {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::async_compute",
                "VK_KHR_dynamic_rendering required for M6 Async Compute Endurance",
            ));
        }

        let fns = unsafe { GraphVkFns::load(vk_dev)? };
        let cmd_draw: FnCmdDraw = unsafe {
            device_proc(
                vk_dev.instance_fns().get_device_proc_addr,
                vk_dev.vk_device(),
                b"vkCmdDraw\0",
            )?
        };
        let dev = vk_dev.vk_device();
        let tracker = TimelineDependencyTracker::new(ASYNC_FRAMES_IN_FLIGHT)?;
        let compute_timeline = vk_dev.create_timeline_semaphore(0)?;
        let graphics_timeline = vk_dev.create_timeline_semaphore(0)?;

        let mut compute_cmds = [ptr::null_mut(); ASYNC_FRAMES_IN_FLIGHT];
        let mut graphics_cmds = [ptr::null_mut(); ASYNC_FRAMES_IN_FLIGHT];
        for i in 0..ASYNC_FRAMES_IN_FLIGHT {
            let c = vk_dev.alloc_and_begin_cmd_in_pool(vk_dev.compute_command_pool())?;
            unsafe { (vk_dev.device_fns().end_command_buffer)(c) };
            compute_cmds[i] = c;
            let g = vk_dev.alloc_and_begin_cmd_in_pool(vk_dev.command_pool())?;
            unsafe { (vk_dev.device_fns().end_command_buffer)(g) };
            graphics_cmds[i] = g;
        }

        let vertex_ring =
            VertexStreamRing::new(vk_dev, M6_VERTEX_RING_SLOTS, vertex_count_per_frame)?;

        let fs_verts: [FullscreenVert; 6] = [
            FullscreenVert {
                clip_pos: [-1.0, -1.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            FullscreenVert {
                clip_pos: [-1.0, 1.0, 0.0, 1.0],
                uv: [0.0, 1.0],
            },
            FullscreenVert {
                clip_pos: [1.0, 1.0, 0.0, 1.0],
                uv: [1.0, 1.0],
            },
            FullscreenVert {
                clip_pos: [-1.0, -1.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            FullscreenVert {
                clip_pos: [1.0, 1.0, 0.0, 1.0],
                uv: [1.0, 1.0],
            },
            FullscreenVert {
                clip_pos: [1.0, -1.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
        ];
        let (fs_vb, fs_vb_mem) = vk_dev.create_buffer_with_memory(
            std::mem::size_of_val(&fs_verts) as u64,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        unsafe { upload_host_slice(vk_dev, fs_vb_mem, &fs_verts)? };

        let (mip0_bytes, mip1_bytes) = build_m6_mipmapped_albedo_rgba8();
        let tex_up_bytes = (mip0_bytes.len() + mip1_bytes.len()) as u64;
        let (tex_up, tex_up_mem) = vk_dev.create_buffer_with_memory(
            tex_up_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let mut combined_mips = Vec::with_capacity(tex_up_bytes as usize);
        combined_mips.extend_from_slice(&mip0_bytes);
        combined_mips.extend_from_slice(&mip1_bytes);
        unsafe { upload_host_slice(vk_dev, tex_up_mem, &combined_mips)? };

        let (albedo_img, albedo_mem) = vk_dev.create_image_2d_with_mips_and_format(
            64,
            64,
            2,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        )?;
        let albedo_view = unsafe {
            create_view_2d(
                vk_dev,
                albedo_img,
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_ASPECT_COLOR_BIT,
                2,
            )?
        };

        let (rt0_img, rt0_mem) = vk_dev.create_image_2d_with_format(
            width,
            height,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        )?;
        let rt0_view = unsafe {
            create_view_2d(
                vk_dev,
                rt0_img,
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
            )?
        };

        let (rt1_img, rt1_mem) = vk_dev.create_image_2d_with_format(
            width,
            height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        )?;
        let rt1_view = unsafe {
            create_view_2d(
                vk_dev,
                rt1_img,
                VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
            )?
        };

        let (depth_img, depth_mem) = vk_dev.create_image_2d_with_format(
            width,
            height,
            VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        )?;
        let depth_view = unsafe {
            create_view_2d(
                vk_dev,
                depth_img,
                VK_FORMAT_D32_SFLOAT,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                1,
            )?
        };

        let (lit_img, lit_mem) = vk_dev.create_image_2d_with_format(
            width,
            height,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        )?;
        let lit_view = unsafe {
            create_view_2d(
                vk_dev,
                lit_img,
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
            )?
        };

        let light_ubo_data = deferred_lighting_ubo_vec4s();
        let (light_ubo, light_ubo_mem) = vk_dev.create_buffer_with_memory(
            64,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        unsafe { upload_host_slice(vk_dev, light_ubo_mem, &light_ubo_data)? };

        let shared_families: Vec<u32> =
            if vk_dev.async_compute_queue_family() != vk_dev.graphics_queue_family() {
                vec![
                    vk_dev.graphics_queue_family(),
                    vk_dev.async_compute_queue_family(),
                ]
            } else {
                vec![vk_dev.graphics_queue_family()]
            };

        let (atomic_zero, atomic_zero_mem) = vk_dev.create_buffer_with_sharing(
            4,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            &shared_families,
        )?;
        unsafe { upload_host_slice(vk_dev, atomic_zero_mem, &[0u32])? };

        let mut vis_ubo = [VK_NULL_HANDLE; ASYNC_FRAMES_IN_FLIGHT];
        let mut vis_ubo_mem = [VK_NULL_HANDLE; ASYNC_FRAMES_IN_FLIGHT];
        let mut vis_med3_gpu = [VK_NULL_HANDLE; ASYNC_FRAMES_IN_FLIGHT];
        let mut vis_med3_mem = [VK_NULL_HANDLE; ASYNC_FRAMES_IN_FLIGHT];
        let mut atomic_cnt_gpu = [VK_NULL_HANDLE; ASYNC_FRAMES_IN_FLIGHT];
        let mut atomic_cnt_mem = [VK_NULL_HANDLE; ASYNC_FRAMES_IN_FLIGHT];
        let mut tickets_gpu = [VK_NULL_HANDLE; ASYNC_FRAMES_IN_FLIGHT];
        let mut tickets_mem = [VK_NULL_HANDLE; ASYNC_FRAMES_IN_FLIGHT];

        for i in 0..ASYNC_FRAMES_IN_FLIGHT {
            let (u, um) = vk_dev.create_buffer_with_sharing(
                32,
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                &shared_families,
            )?;
            vis_ubo[i] = u;
            vis_ubo_mem[i] = um;

            let (m, mm) = vk_dev.create_buffer_with_sharing(
                64 * 4,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                &shared_families,
            )?;
            vis_med3_gpu[i] = m;
            vis_med3_mem[i] = mm;

            let (a, am) = vk_dev.create_buffer_with_sharing(
                4,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                    | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                &shared_families,
            )?;
            atomic_cnt_gpu[i] = a;
            atomic_cnt_mem[i] = am;

            let (t, tm) = vk_dev.create_buffer_with_sharing(
                64 * 4,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                &shared_families,
            )?;
            tickets_gpu[i] = t;
            tickets_mem[i] = tm;
        }

        let (vis_med3_rb, vis_med3_rb_mem) = vk_dev.create_buffer_with_memory(
            64 * 4,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let (atomic_cnt_rb, atomic_cnt_rb_mem) = vk_dev.create_buffer_with_memory(
            4,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let (tickets_rb, tickets_rb_mem) = vk_dev.create_buffer_with_memory(
            64 * 4,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;

        let chunk_bytes = u64::from(width) * u64::from(M4_3D_READBACK_CHUNK_ROWS) * 4;
        let (fb_rb, fb_rb_mem) = vk_dev.create_buffer_with_memory(
            chunk_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;

        let mut mip_sampler: VkSampler = VK_NULL_HANDLE;
        let mut gbuf_sampler: VkSampler = VK_NULL_HANDLE;
        let mip_samp_ci = VkSamplerCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            mag_filter: VK_FILTER_NEAREST,
            min_filter: VK_FILTER_NEAREST,
            mipmap_mode: VK_SAMPLER_MIPMAP_MODE_NEAREST,
            address_mode_u: 0,
            address_mode_v: 0,
            address_mode_w: 0,
            mip_lod_bias: 0.0,
            anisotropy_enable: 0,
            max_anisotropy: 1.0,
            compare_enable: 0,
            compare_op: 0,
            min_lod: 0.0,
            max_lod: 4.0,
            border_color: 0,
            unnormalized_coordinates: 0,
        };
        let gbuf_samp_ci = VkSamplerCreateInfo {
            address_mode_u: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            address_mode_v: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            address_mode_w: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            max_lod: 0.0,
            ..mip_samp_ci
        };
        unsafe {
            if (fns.create_sampler)(dev, &mip_samp_ci, ptr::null(), &mut mip_sampler) != VK_SUCCESS
                || (fns.create_sampler)(dev, &gbuf_samp_ci, ptr::null(), &mut gbuf_sampler)
                    != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::async_compute",
                    "vkCreateSampler failed",
                ));
            }
        }

        let vis_mod = unsafe { create_shader_mod(vk_dev, &shaders.visibility_cs.spirv.words)? };
        let gbuf_vs_mod = unsafe { create_shader_mod(vk_dev, &shaders.gbuffer_vs.spirv.words)? };
        let gbuf_fs_mod = unsafe { create_shader_mod(vk_dev, &shaders.gbuffer_fs.spirv.words)? };
        let lit_vs_mod = unsafe { create_shader_mod(vk_dev, &shaders.lighting_vs.spirv.words)? };
        let lit_fs_mod = unsafe { create_shader_mod(vk_dev, &shaders.lighting_fs.spirv.words)? };

        let create_dsl =
            |bindings: &[VkDescriptorSetLayoutBinding]| -> Result<VkDescriptorSetLayout, AlError> {
                let info = VkDescriptorSetLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    binding_count: bindings.len() as u32,
                    p_bindings: bindings.as_ptr(),
                };
                let mut dsl: VkDescriptorSetLayout = VK_NULL_HANDLE;
                if unsafe { (fns.create_descriptor_set_layout)(dev, &info, ptr::null(), &mut dsl) }
                    != VK_SUCCESS
                {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::async_compute",
                        "vkCreateDescriptorSetLayout failed",
                    ));
                }
                Ok(dsl)
            };

        let vis_bindings = [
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
            VkDescriptorSetLayoutBinding {
                binding: 3,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ];
        let gbuf_bindings = [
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
        let lit_bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 3,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 4,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ];

        let vis_dsl = create_dsl(&vis_bindings)?;
        let gbuf_dsl = create_dsl(&gbuf_bindings)?;
        let lit_dsl = create_dsl(&lit_bindings)?;

        let create_pl = |dsl: VkDescriptorSetLayout| -> Result<VkPipelineLayout, AlError> {
            let info = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &dsl,
                push_constant_range_count: 0,
                p_push_constant_ranges: ptr::null(),
            };
            let mut pl: VkPipelineLayout = VK_NULL_HANDLE;
            if unsafe {
                (vk_dev.device_fns().create_pipeline_layout)(dev, &info, ptr::null(), &mut pl)
            } != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::async_compute",
                    "vkCreatePipelineLayout failed",
                ));
            }
            Ok(pl)
        };
        let vis_pl = create_pl(vis_dsl)?;
        let gbuf_pl = create_pl(gbuf_dsl)?;
        let lit_pl = create_pl(lit_dsl)?;

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: (ASYNC_FRAMES_IN_FLIGHT as u32) + 2,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: (ASYNC_FRAMES_IN_FLIGHT as u32) * 3,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 6,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 4,
            },
        ];
        let pool_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: (ASYNC_FRAMES_IN_FLIGHT as u32) + 2,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
        if unsafe { (fns.create_descriptor_pool)(dev, &pool_ci, ptr::null(), &mut desc_pool) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::async_compute",
                "vkCreateDescriptorPool failed",
            ));
        }

        let dsls = [vis_dsl, vis_dsl, vis_dsl, gbuf_dsl, lit_dsl];
        let mut allocated_sets = [VK_NULL_HANDLE; ASYNC_FRAMES_IN_FLIGHT + 2];
        let alloc_info = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: dsls.len() as u32,
            p_set_layouts: dsls.as_ptr(),
        };
        if unsafe { (fns.allocate_descriptor_sets)(dev, &alloc_info, allocated_sets.as_mut_ptr()) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::async_compute",
                "vkAllocateDescriptorSets failed",
            ));
        }
        let vis_ds = [allocated_sets[0], allocated_sets[1], allocated_sets[2]];
        let gbuf_ds = allocated_sets[3];
        let lit_ds = allocated_sets[4];

        let ubo_infos: [VkDescriptorBufferInfo; ASYNC_FRAMES_IN_FLIGHT] =
            std::array::from_fn(|i| VkDescriptorBufferInfo {
                buffer: vis_ubo[i],
                offset: 0,
                range: VK_WHOLE_SIZE,
            });
        let med3_infos: [VkDescriptorBufferInfo; ASYNC_FRAMES_IN_FLIGHT] =
            std::array::from_fn(|i| VkDescriptorBufferInfo {
                buffer: vis_med3_gpu[i],
                offset: 0,
                range: VK_WHOLE_SIZE,
            });
        let cnt_infos: [VkDescriptorBufferInfo; ASYNC_FRAMES_IN_FLIGHT] =
            std::array::from_fn(|i| VkDescriptorBufferInfo {
                buffer: atomic_cnt_gpu[i],
                offset: 0,
                range: VK_WHOLE_SIZE,
            });
        let tkt_infos: [VkDescriptorBufferInfo; ASYNC_FRAMES_IN_FLIGHT] =
            std::array::from_fn(|i| VkDescriptorBufferInfo {
                buffer: tickets_gpu[i],
                offset: 0,
                range: VK_WHOLE_SIZE,
            });

        let albedo_img_i = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: albedo_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let mip_samp_i = VkDescriptorImageInfo {
            sampler: mip_sampler,
            image_view: VK_NULL_HANDLE,
            image_layout: 0,
        };
        let rt0_img_i = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: rt0_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let rt1_img_i = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: rt1_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let depth_img_i = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: depth_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let gbuf_samp_i = VkDescriptorImageInfo {
            sampler: gbuf_sampler,
            image_view: VK_NULL_HANDLE,
            image_layout: 0,
        };
        let light_ubo_i = VkDescriptorBufferInfo {
            buffer: light_ubo,
            offset: 0,
            range: VK_WHOLE_SIZE,
        };

        let mut writes = Vec::with_capacity(ASYNC_FRAMES_IN_FLIGHT * 4 + 7);
        for i in 0..ASYNC_FRAMES_IN_FLIGHT {
            writes.push(VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: vis_ds[i],
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &ubo_infos[i],
                p_texel_buffer_view: ptr::null(),
            });
            writes.push(VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: vis_ds[i],
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &med3_infos[i],
                p_texel_buffer_view: ptr::null(),
            });
            writes.push(VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: vis_ds[i],
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &cnt_infos[i],
                p_texel_buffer_view: ptr::null(),
            });
            writes.push(VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: vis_ds[i],
                dst_binding: 3,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &tkt_infos[i],
                p_texel_buffer_view: ptr::null(),
            });
        }
        for w in [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: gbuf_ds,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: &albedo_img_i,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: gbuf_ds,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                p_image_info: &mip_samp_i,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: lit_ds,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: &rt0_img_i,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: lit_ds,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: &rt1_img_i,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: lit_ds,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: &depth_img_i,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: lit_ds,
                dst_binding: 3,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                p_image_info: &gbuf_samp_i,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: lit_ds,
                dst_binding: 4,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &light_ubo_i,
                p_texel_buffer_view: ptr::null(),
            },
        ] {
            writes.push(w);
        }
        unsafe {
            (fns.update_descriptor_sets)(dev, writes.len() as u32, writes.as_ptr(), 0, ptr::null())
        };

        let entry_name = b"main\0";
        let vis_pipe_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: vis_mod,
                p_name: entry_name.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            layout: vis_pl,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut vis_pipe: VkPipeline = VK_NULL_HANDLE;
        if unsafe {
            (fns.create_compute_pipelines)(dev, 0, 1, &vis_pipe_ci, ptr::null(), &mut vis_pipe)
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::async_compute",
                "vkCreateComputePipelines failed",
            ));
        }

        let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let dyn_state = VkPipelineDynamicStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            dynamic_state_count: 2,
            p_dynamic_states: dyn_states.as_ptr(),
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
        let ia_state = VkPipelineInputAssemblyStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart_enable: VK_FALSE,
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
        let make_blend = || VkPipelineColorBlendAttachmentState {
            blend_enable: VK_FALSE,
            src_color_blend_factor: 1,
            dst_color_blend_factor: 0,
            color_blend_op: 0,
            src_alpha_blend_factor: 1,
            dst_alpha_blend_factor: 0,
            alpha_blend_op: 0,
            color_write_mask: VK_COLOR_COMPONENT_ALL,
        };
        let noop_stencil = VkStencilOpState {
            fail_op: 0,
            pass_op: 0,
            depth_fail_op: 0,
            compare_op: 0,
            compare_mask: 0,
            write_mask: 0,
            reference: 0,
        };

        let gbuf_binding_desc = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<VertexMrt3d>() as u32,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let gbuf_attrs = [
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
            VkVertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: VK_FORMAT_R32G32_SFLOAT,
                offset: 32,
            },
        ];
        let gbuf_vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &gbuf_binding_desc,
            vertex_attribute_description_count: 3,
            p_vertex_attribute_descriptions: gbuf_attrs.as_ptr(),
        };
        let gbuf_rast = VkPipelineRasterizationStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_clamp_enable: VK_FALSE,
            rasterizer_discard_enable: VK_FALSE,
            polygon_mode: VK_POLYGON_MODE_FILL,
            cull_mode: VK_CULL_MODE_BACK_BIT,
            front_face: VK_FRONT_FACE_COUNTER_CLOCKWISE,
            depth_bias_enable: VK_FALSE,
            depth_bias_constant_factor: 0.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope_factor: 0.0,
            line_width: 1.0,
        };
        let gbuf_depth = VkPipelineDepthStencilStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_test_enable: VK_TRUE,
            depth_write_enable: VK_TRUE,
            depth_compare_op: VK_COMPARE_OP_LESS,
            depth_bounds_test_enable: VK_FALSE,
            stencil_test_enable: VK_FALSE,
            front: noop_stencil,
            back: noop_stencil,
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
        };
        let gbuf_blends = [make_blend(), make_blend()];
        let gbuf_cb = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: VK_FALSE,
            logic_op: 0,
            attachment_count: 2,
            p_attachments: gbuf_blends.as_ptr(),
            blend_constants: [0.0; 4],
        };
        let gbuf_fmts = [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT];
        let gbuf_ren_ci = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 2,
            p_color_attachment_formats: gbuf_fmts.as_ptr(),
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let gbuf_stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: gbuf_vs_mod,
                p_name: entry_name.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: gbuf_fs_mod,
                p_name: entry_name.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
        ];
        let gbuf_pipe_ci = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const gbuf_ren_ci).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: gbuf_stages.as_ptr(),
            p_vertex_input_state: &gbuf_vi,
            p_input_assembly_state: &ia_state,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &gbuf_rast,
            p_multisample_state: &ms_state,
            p_depth_stencil_state: (&raw const gbuf_depth).cast(),
            p_color_blend_state: &gbuf_cb,
            p_dynamic_state: &dyn_state,
            layout: gbuf_pl,
            render_pass: 0,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut gbuf_pipe: VkPipeline = VK_NULL_HANDLE;
        if unsafe {
            (vk_dev.device_fns().create_graphics_pipelines)(
                dev,
                0,
                1,
                &gbuf_pipe_ci,
                ptr::null(),
                &mut gbuf_pipe,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::async_compute",
                "vkCreateGraphicsPipelines (G-Buffer) failed",
            ));
        }

        let lit_binding_desc = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<FullscreenVert>() as u32,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let lit_attrs = [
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
        ];
        let lit_vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &lit_binding_desc,
            vertex_attribute_description_count: 2,
            p_vertex_attribute_descriptions: lit_attrs.as_ptr(),
        };
        let lit_rast = VkPipelineRasterizationStateCreateInfo {
            cull_mode: 0,
            ..gbuf_rast
        };
        let lit_depth = VkPipelineDepthStencilStateCreateInfo {
            depth_test_enable: VK_FALSE,
            depth_write_enable: VK_FALSE,
            ..gbuf_depth
        };
        let lit_blend = make_blend();
        let lit_cb = VkPipelineColorBlendStateCreateInfo {
            attachment_count: 1,
            p_attachments: &lit_blend,
            ..gbuf_cb
        };
        let lit_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        let lit_ren_ci = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachment_formats: &lit_fmt,
            depth_attachment_format: 0,
            stencil_attachment_format: 0,
        };
        let lit_stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: lit_vs_mod,
                p_name: entry_name.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: lit_fs_mod,
                p_name: entry_name.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
        ];
        let lit_pipe_ci = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const lit_ren_ci).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: lit_stages.as_ptr(),
            p_vertex_input_state: &lit_vi,
            p_input_assembly_state: &ia_state,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &lit_rast,
            p_multisample_state: &ms_state,
            p_depth_stencil_state: (&raw const lit_depth).cast(),
            p_color_blend_state: &lit_cb,
            p_dynamic_state: &dyn_state,
            layout: lit_pl,
            render_pass: 0,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut lit_pipe: VkPipeline = VK_NULL_HANDLE;
        if unsafe {
            (vk_dev.device_fns().create_graphics_pipelines)(
                dev,
                0,
                1,
                &lit_pipe_ci,
                ptr::null(),
                &mut lit_pipe,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::async_compute",
                "vkCreateGraphicsPipelines (Lighting) failed",
            ));
        }

        // Upload the 2-mip albedo texture once on the graphics queue.
        {
            let cmd = vk_dev.alloc_and_begin_cmd()?;
            let to_dst = VkImageMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                src_access_mask: 0,
                dst_stage_mask: VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                dst_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
                old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image: albedo_img,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: 2,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            };
            let dep0 = VkDependencyInfo {
                s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                p_next: ptr::null(),
                dependency_flags: 0,
                memory_barrier_count: 0,
                p_memory_barriers: ptr::null(),
                buffer_memory_barrier_count: 0,
                p_buffer_memory_barriers: ptr::null(),
                image_memory_barrier_count: 1,
                p_image_memory_barriers: &to_dst,
            };
            unsafe { (fns.cmd_pipeline_barrier2)(cmd, &dep0) };
            let mip_copies = [
                VkBufferImageCopy {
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
                    image_extent: [64, 64, 1],
                },
                VkBufferImageCopy {
                    buffer_offset: mip0_bytes.len() as u64,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: VkImageSubresourceLayers {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        mip_level: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: [0, 0, 0],
                    image_extent: [32, 32, 1],
                },
            ];
            unsafe {
                (vk_dev.device_fns().cmd_copy_buffer_to_image)(
                    cmd,
                    tex_up,
                    albedo_img,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    2,
                    mip_copies.as_ptr(),
                );
            }
            let to_read = VkImageMemoryBarrier2 {
                src_stage_mask: VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                src_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dst_stage_mask: VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                dst_access_mask: VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                ..to_dst
            };
            let dep1 = VkDependencyInfo {
                p_image_memory_barriers: &to_read,
                ..dep0
            };
            unsafe { (fns.cmd_pipeline_barrier2)(cmd, &dep1) };
            vk_dev.submit_and_wait(cmd)?;
        }

        Ok(Self {
            vk_dev,
            fns,
            cmd_draw,
            width,
            height,
            tracker,
            compute_timeline,
            graphics_timeline,
            compute_cmds,
            graphics_cmds,
            vertex_ring: Some(vertex_ring),
            fs_vb,
            fs_vb_mem,
            tex_up,
            tex_up_mem,
            albedo_img,
            albedo_mem,
            albedo_view,
            mip0_bytes,
            mip1_bytes,
            rt0_img,
            rt0_mem,
            rt0_view,
            rt1_img,
            rt1_mem,
            rt1_view,
            depth_img,
            depth_mem,
            depth_view,
            lit_img,
            lit_mem,
            lit_view,
            light_ubo,
            light_ubo_mem,
            atomic_zero,
            atomic_zero_mem,
            vis_ubo,
            vis_ubo_mem,
            vis_med3_gpu,
            vis_med3_mem,
            atomic_cnt_gpu,
            atomic_cnt_mem,
            tickets_gpu,
            tickets_mem,
            vis_med3_rb,
            vis_med3_rb_mem,
            atomic_cnt_rb,
            atomic_cnt_rb_mem,
            tickets_rb,
            tickets_rb_mem,
            fb_rb,
            fb_rb_mem,
            mip_sampler,
            gbuf_sampler,
            vis_mod,
            gbuf_vs_mod,
            gbuf_fs_mod,
            lit_vs_mod,
            lit_fs_mod,
            vis_dsl,
            gbuf_dsl,
            lit_dsl,
            vis_pl,
            gbuf_pl,
            lit_pl,
            desc_pool,
            vis_ds,
            gbuf_ds,
            lit_ds,
            vis_pipe,
            gbuf_pipe,
            lit_pipe,
            last_vis_ubo_data: [0.0; 8],
            last_slot: 0,
            frames_submitted: 0,
        })
    }

    #[must_use]
    pub fn mip0_bytes(&self) -> &[u8] {
        &self.mip0_bytes
    }

    #[must_use]
    pub fn mip1_bytes(&self) -> &[u8] {
        &self.mip1_bytes
    }

    #[must_use]
    pub const fn tracker_stats(&self) -> TimelineDependencyStats {
        self.tracker.stats()
    }

    #[must_use]
    pub fn vertex_ring_stats(&self) -> crate::deferred_mrt::VertexStreamRingStats {
        self.vertex_ring
            .as_ref()
            .expect("vertex_ring valid before Drop")
            .stats()
    }

    /// Submits one pipelined frame across the Async Compute Queue and Graphics Queue,
    /// synchronized strictly via `VK_KHR_timeline_semaphore`.
    pub fn submit_frame(&mut self, frame_idx: u64, verts: &[VertexMrt3d]) -> Result<(), AlError> {
        let plan = self.tracker.schedule_frame(frame_idx)?;
        if let Some(wait_val) = plan.host_wait_graphics_value {
            self.vk_dev
                .wait_timeline_semaphore(self.graphics_timeline, wait_val)?;
            self.tracker.mark_completed(wait_val)?;
        }

        let slot = plan.slot;
        let phase = ((frame_idx % 60) as f32) / 60.0;
        let vis_ubo_data: [f32; 8] = [
            0.10,
            0.25 + phase * 0.15,
            0.70,
            0.95 - phase * 0.10,
            phase * 0.25,
            0.0,
            0.0,
            0.0,
        ];
        unsafe { upload_host_slice(self.vk_dev, self.vis_ubo_mem[slot], &vis_ubo_data)? };

        let (ring_buf, ring_off) = self
            .vertex_ring
            .as_mut()
            .expect("vertex_ring valid before Drop")
            .write_frame_vertices(frame_idx as usize, verts)?;

        // 1. Record Async Compute Queue submission (atomic zero + RDNA2 visibility compute)
        let c_cmd = self.compute_cmds[slot];
        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        let res = unsafe { (self.vk_dev.device_fns().begin_command_buffer)(c_cmd, &begin_info) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::async_compute",
                format!("vkBeginCommandBuffer(compute) failed: {res}"),
            ));
        }

        let buf_barrier = |buffer: VkBuffer,
                           size: u64,
                           src_stage: u64,
                           src_access: u64,
                           dst_stage: u64,
                           dst_access: u64| VkBufferMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: src_stage,
            src_access_mask: src_access,
            dst_stage_mask: dst_stage,
            dst_access_mask: dst_access,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            buffer,
            offset: 0,
            size,
        };
        let sync2_barrier = |cmd: VkCommandBuffer,
                             bufs: &[VkBufferMemoryBarrier2],
                             imgs: &[VkImageMemoryBarrier2]| {
            let dep = VkDependencyInfo {
                s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                p_next: ptr::null(),
                dependency_flags: 0,
                memory_barrier_count: 0,
                p_memory_barriers: ptr::null(),
                buffer_memory_barrier_count: bufs.len() as u32,
                p_buffer_memory_barriers: bufs.as_ptr(),
                image_memory_barrier_count: imgs.len() as u32,
                p_image_memory_barriers: imgs.as_ptr(),
            };
            unsafe { (self.fns.cmd_pipeline_barrier2)(cmd, &dep) };
        };

        let pre_zero = [buf_barrier(
            self.atomic_cnt_gpu[slot],
            4,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
        )];
        sync2_barrier(c_cmd, &pre_zero, &[]);
        unsafe {
            (self.vk_dev.device_fns().cmd_copy_buffer)(
                c_cmd,
                self.atomic_zero,
                self.atomic_cnt_gpu[slot],
                1,
                &[0u64, 0u64, 4u64],
            );
        }
        let pre_dispatch = [buf_barrier(
            self.atomic_cnt_gpu[slot],
            4,
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        )];
        sync2_barrier(c_cmd, &pre_dispatch, &[]);
        unsafe {
            (self.vk_dev.device_fns().cmd_bind_pipeline)(
                c_cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.vis_pipe,
            );
            (self.fns.cmd_bind_descriptor_sets)(
                c_cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.vis_pl,
                0,
                1,
                &self.vis_ds[slot],
                0,
                ptr::null(),
            );
            (self.fns.cmd_dispatch)(c_cmd, 1, 1, 1);
        }
        let end_res = unsafe { (self.vk_dev.device_fns().end_command_buffer)(c_cmd) };
        if end_res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::async_compute",
                format!("vkEndCommandBuffer(compute) failed: {end_res}"),
            ));
        }

        let compute_wait: Vec<(VkSemaphore, u64, u32)> = plan
            .compute_wait_graphics_value
            .into_iter()
            .map(|v| {
                (
                    self.graphics_timeline,
                    v,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                )
            })
            .collect();
        self.vk_dev.submit_queue_timeline(
            self.vk_dev.async_compute_queue(),
            c_cmd,
            &compute_wait,
            &[(self.compute_timeline, plan.compute_signal_value)],
        )?;

        // 2. Record Graphics Queue submission (MRT G-Buffer + Deferred 2-Light PBR)
        let g_cmd = self.graphics_cmds[slot];
        let res = unsafe { (self.vk_dev.device_fns().begin_command_buffer)(g_cmd, &begin_info) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::async_compute",
                format!("vkBeginCommandBuffer(graphics) failed: {res}"),
            ));
        }

        let img_barrier = |image: VkImage,
                           aspect: u32,
                           old_layout: u32,
                           new_layout: u32,
                           src_stage: u64,
                           src_access: u64,
                           dst_stage: u64,
                           dst_access: u64| VkImageMemoryBarrier2 {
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

        sync2_barrier(
            g_cmd,
            &[],
            &[
                img_barrier(
                    self.rt0_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                ),
                img_barrier(
                    self.rt1_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                ),
                img_barrier(
                    self.depth_img,
                    VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                        | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                ),
                img_barrier(
                    self.lit_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                ),
            ],
        );

        let vp = VkViewport {
            x: 0.0,
            y: 0.0,
            width: self.width as f32,
            height: self.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let make_sc = || VkRect2D {
            offset: [0, 0],
            extent: [self.width, self.height],
        };
        let sc = make_sc();

        let gbuf_color_atts = [
            VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: self.rt0_view,
                image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                resolve_mode: 0,
                resolve_image_view: VK_NULL_HANDLE,
                resolve_image_layout: 0,
                load_op: 1,
                store_op: 0,
                clear_value: VkClearValue {
                    color: VkClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                },
            },
            VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: self.rt1_view,
                image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                resolve_mode: 0,
                resolve_image_view: VK_NULL_HANDLE,
                resolve_image_layout: 0,
                load_op: 1,
                store_op: 0,
                clear_value: VkClearValue {
                    color: VkClearColorValue {
                        float32: [0.5, 0.5, 1.0, 1.0],
                    },
                },
            },
        ];
        let gbuf_depth_att = VkRenderingAttachmentInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
            p_next: ptr::null(),
            image_view: self.depth_view,
            image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            resolve_mode: 0,
            resolve_image_view: VK_NULL_HANDLE,
            resolve_image_layout: 0,
            load_op: 1,
            store_op: 0,
            clear_value: VkClearValue {
                depth_stencil: [1.0f32.to_bits(), 0],
            },
        };
        let gbuf_ren = VkRenderingInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            render_area: make_sc(),
            layer_count: 1,
            view_mask: 0,
            color_attachment_count: 2,
            p_color_attachments: gbuf_color_atts.as_ptr(),
            p_depth_attachment: (&raw const gbuf_depth_att).cast(),
            p_stencil_attachment: ptr::null(),
        };
        unsafe {
            (self.vk_dev.device_fns().cmd_begin_rendering)(g_cmd, &gbuf_ren);
            (self.vk_dev.device_fns().cmd_bind_pipeline)(
                g_cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.gbuf_pipe,
            );
            (self.vk_dev.device_fns().cmd_set_viewport)(g_cmd, 0, 1, &vp);
            (self.vk_dev.device_fns().cmd_set_scissor)(g_cmd, 0, 1, &sc);
            (self.fns.cmd_bind_descriptor_sets)(
                g_cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.gbuf_pl,
                0,
                1,
                &self.gbuf_ds,
                0,
                ptr::null(),
            );
            (self.vk_dev.device_fns().cmd_bind_vertex_buffers)(g_cmd, 0, 1, &ring_buf, &ring_off);
            (self.cmd_draw)(g_cmd, verts.len() as u32, 1, 0, 0);
            (self.vk_dev.device_fns().cmd_end_rendering)(g_cmd);
        }

        sync2_barrier(
            g_cmd,
            &[],
            &[
                img_barrier(
                    self.rt0_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                ),
                img_barrier(
                    self.rt1_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                ),
                img_barrier(
                    self.depth_img,
                    VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                        | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                ),
            ],
        );

        let lit_att = VkRenderingAttachmentInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
            p_next: ptr::null(),
            image_view: self.lit_view,
            image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            resolve_mode: 0,
            resolve_image_view: VK_NULL_HANDLE,
            resolve_image_layout: 0,
            load_op: 1,
            store_op: 0,
            clear_value: VkClearValue {
                color: VkClearColorValue {
                    float32: [0.04, 0.06, 0.11, 1.0],
                },
            },
        };
        let lit_ren = VkRenderingInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            render_area: make_sc(),
            layer_count: 1,
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachments: &lit_att,
            p_depth_attachment: ptr::null(),
            p_stencil_attachment: ptr::null(),
        };
        let zero_off = 0u64;
        unsafe {
            (self.vk_dev.device_fns().cmd_begin_rendering)(g_cmd, &lit_ren);
            (self.vk_dev.device_fns().cmd_bind_pipeline)(
                g_cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.lit_pipe,
            );
            (self.vk_dev.device_fns().cmd_set_viewport)(g_cmd, 0, 1, &vp);
            (self.vk_dev.device_fns().cmd_set_scissor)(g_cmd, 0, 1, &sc);
            (self.fns.cmd_bind_descriptor_sets)(
                g_cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.lit_pl,
                0,
                1,
                &self.lit_ds,
                0,
                ptr::null(),
            );
            (self.vk_dev.device_fns().cmd_bind_vertex_buffers)(g_cmd, 0, 1, &self.fs_vb, &zero_off);
            (self.cmd_draw)(g_cmd, 6, 1, 0, 0);
            (self.vk_dev.device_fns().cmd_end_rendering)(g_cmd);
        }

        sync2_barrier(
            g_cmd,
            &[],
            &[img_barrier(
                self.lit_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            )],
        );
        let end_res = unsafe { (self.vk_dev.device_fns().end_command_buffer)(g_cmd) };
        if end_res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::async_compute",
                format!("vkEndCommandBuffer(graphics) failed: {end_res}"),
            ));
        }

        let gfx_wait = [(
            self.compute_timeline,
            plan.graphics_wait_compute_value,
            VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        )];
        self.vk_dev.submit_queue_timeline(
            self.vk_dev.graphics_queue(),
            g_cmd,
            &gfx_wait,
            &[(self.graphics_timeline, plan.graphics_signal_value)],
        )?;

        self.last_vis_ubo_data = vis_ubo_data;
        self.last_slot = slot;
        self.frames_submitted += 1;
        Ok(())
    }

    /// Waits for all in-flight Async Compute + Graphics timeline submissions to finish,
    /// verifies the final compute SSBO + `1280x720` framebuffer against pure-Rust references,
    /// and returns visual + compute parity metrics.
    pub fn finish_and_verify(
        &mut self,
        last_verts: &[VertexMrt3d],
    ) -> Result<AsyncComputeVerifyReport, AlError> {
        let stats_before = self.tracker.stats();
        if stats_before.graphics_timeline_value > 0 {
            self.vk_dev.wait_timeline_semaphore(
                self.graphics_timeline,
                stats_before.graphics_timeline_value,
            )?;
            self.tracker
                .mark_completed(stats_before.graphics_timeline_value)?;
        }

        // Read back the final Async Compute visibility + atomic buffers
        let slot = self.last_slot;
        {
            let cmd = self.vk_dev.alloc_and_begin_cmd()?;
            let copy_barriers = [
                VkBufferMemoryBarrier2 {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                    p_next: ptr::null(),
                    src_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    src_access_mask: VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    dst_stage_mask: VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    dst_access_mask: VK_ACCESS_2_TRANSFER_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: self.vis_med3_gpu[slot],
                    offset: 0,
                    size: 64 * 4,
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
                    buffer: self.atomic_cnt_gpu[slot],
                    offset: 0,
                    size: 4,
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
                    buffer: self.tickets_gpu[slot],
                    offset: 0,
                    size: 64 * 4,
                },
            ];
            let dep = VkDependencyInfo {
                s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                p_next: ptr::null(),
                dependency_flags: 0,
                memory_barrier_count: 0,
                p_memory_barriers: ptr::null(),
                buffer_memory_barrier_count: copy_barriers.len() as u32,
                p_buffer_memory_barriers: copy_barriers.as_ptr(),
                image_memory_barrier_count: 0,
                p_image_memory_barriers: ptr::null(),
            };
            unsafe {
                (self.fns.cmd_pipeline_barrier2)(cmd, &dep);
                (self.vk_dev.device_fns().cmd_copy_buffer)(
                    cmd,
                    self.vis_med3_gpu[slot],
                    self.vis_med3_rb,
                    1,
                    &[0u64, 0u64, 64 * 4],
                );
                (self.vk_dev.device_fns().cmd_copy_buffer)(
                    cmd,
                    self.atomic_cnt_gpu[slot],
                    self.atomic_cnt_rb,
                    1,
                    &[0u64, 0u64, 4],
                );
                (self.vk_dev.device_fns().cmd_copy_buffer)(
                    cmd,
                    self.tickets_gpu[slot],
                    self.tickets_rb,
                    1,
                    &[0u64, 0u64, 64 * 4],
                );
            }
            self.vk_dev.submit_and_wait(cmd)?;
        }

        let atomic_counter_actual =
            unsafe { readback_host_vec::<u32>(self.vk_dev, self.atomic_cnt_rb_mem, 1)? }[0];
        let tickets_out =
            unsafe { readback_host_vec::<u32>(self.vk_dev, self.tickets_rb_mem, 64)? };
        let atomic_tickets_unique = tickets_out.iter().copied().collect::<BTreeSet<_>>().len();
        let med3_gpu_out =
            unsafe { readback_host_vec::<f32>(self.vk_dev, self.vis_med3_rb_mem, 64)? };
        let med3_ref = reference_m6_visibility_med3(64, &self.last_vis_ubo_data);
        let med3_max_abs_diff = med3_gpu_out
            .iter()
            .zip(med3_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        // Read back final 1280x720 framebuffer in <= 4 MiB chunks
        let fb_bytes = usize::try_from(self.width)
            .ok()
            .and_then(|w| {
                usize::try_from(self.height)
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            })
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::async_compute",
                    "framebuffer readback byte size overflow",
                )
            })?;
        let mut fb = Vec::with_capacity(fb_bytes);
        let mut row = 0u32;
        while row < self.height {
            let rows = (self.height - row).min(M4_3D_READBACK_CHUNK_ROWS);
            let cmd = self.vk_dev.alloc_and_begin_cmd()?;
            let copy = VkBufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: [0, row as i32, 0],
                image_extent: [self.width, rows, 1],
            };
            unsafe {
                (self.vk_dev.device_fns().cmd_copy_image_to_buffer)(
                    cmd,
                    self.lit_img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    self.fb_rb,
                    1,
                    &copy,
                );
            }
            self.vk_dev.submit_and_wait(cmd)?;
            let slice_bytes = usize::try_from(self.width)
                .ok()
                .and_then(|w| usize::try_from(rows).ok().and_then(|r| w.checked_mul(r)))
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| {
                    AlError::invalid_input(
                        "rhi::async_compute",
                        "framebuffer readback chunk byte size overflow",
                    )
                })?;
            let chunk =
                unsafe { readback_host_vec::<u8>(self.vk_dev, self.fb_rb_mem, slice_bytes)? };
            fb.extend_from_slice(&chunk);
            row += rows;
        }

        let (ref_fb, _ref_z, _covered) = reference_m6_deferred_scene_rgba8(
            self.width,
            self.height,
            last_verts,
            &self.mip0_bytes,
            &self.mip1_bytes,
        );
        let ssim = compute_ssim_rgba8(&fb, &ref_fb, self.width, self.height);
        let (diff_pixels, max_channel_diff) = diff_rgba8(&fb, &ref_fb);
        let depth_occlusion_inversions =
            check_depth_occlusion_inversions(&fb, &ref_fb, self.width, self.height);

        Ok(AsyncComputeVerifyReport {
            frames_rendered: self.frames_submitted,
            timeline_stats: self.tracker.stats(),
            atomic_counter_actual,
            atomic_tickets_unique,
            med3_max_abs_diff,
            ssim,
            diff_pixels,
            max_channel_diff,
            depth_occlusion_inversions,
            fb_fnv1a_64: format!("0x{:016x}", fnv1a_64(&fb)),
            fb_sha256: sha256_hex(&fb),
            final_framebuffer_rgba8: fb,
        })
    }
}

impl Drop for AsyncComputeEnduranceEngine<'_> {
    fn drop(&mut self) {
        let dev = self.vk_dev.vk_device();
        unsafe {
            let _ = (self.vk_dev.device_fns().device_wait_idle)(dev);
            for cmd in self.compute_cmds {
                if !cmd.is_null() {
                    self.vk_dev
                        .free_cmd_in_pool(self.vk_dev.compute_command_pool(), cmd);
                }
            }
            for cmd in self.graphics_cmds {
                if !cmd.is_null() {
                    self.vk_dev
                        .free_cmd_in_pool(self.vk_dev.command_pool(), cmd);
                }
            }
            self.vk_dev.destroy_semaphore_raw(self.compute_timeline);
            self.vk_dev.destroy_semaphore_raw(self.graphics_timeline);

            for pipe in [self.vis_pipe, self.gbuf_pipe, self.lit_pipe] {
                if pipe != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().destroy_pipeline)(dev, pipe, ptr::null());
                }
            }
            if self.desc_pool != VK_NULL_HANDLE {
                (self.fns.destroy_descriptor_pool)(dev, self.desc_pool, ptr::null());
            }
            for pl in [self.vis_pl, self.gbuf_pl, self.lit_pl] {
                if pl != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().destroy_pipeline_layout)(dev, pl, ptr::null());
                }
            }
            for dsl in [self.vis_dsl, self.gbuf_dsl, self.lit_dsl] {
                if dsl != VK_NULL_HANDLE {
                    (self.fns.destroy_descriptor_set_layout)(dev, dsl, ptr::null());
                }
            }
            for m in [
                self.vis_mod,
                self.gbuf_vs_mod,
                self.gbuf_fs_mod,
                self.lit_vs_mod,
                self.lit_fs_mod,
            ] {
                if m != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().destroy_shader_module)(dev, m, ptr::null());
                }
            }
            for s in [self.mip_sampler, self.gbuf_sampler] {
                if s != VK_NULL_HANDLE {
                    (self.fns.destroy_sampler)(dev, s, ptr::null());
                }
            }
            for v in [
                self.albedo_view,
                self.rt0_view,
                self.rt1_view,
                self.depth_view,
                self.lit_view,
            ] {
                if v != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().destroy_image_view)(dev, v, ptr::null());
                }
            }
            for (img, mem) in [
                (self.albedo_img, self.albedo_mem),
                (self.rt0_img, self.rt0_mem),
                (self.rt1_img, self.rt1_mem),
                (self.depth_img, self.depth_mem),
                (self.lit_img, self.lit_mem),
            ] {
                if img != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().destroy_image)(dev, img, ptr::null());
                }
                if mem != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().free_memory)(dev, mem, ptr::null());
                }
            }

            let mut bufs: Vec<(VkBuffer, VkDeviceMemory)> = vec![
                (self.fs_vb, self.fs_vb_mem),
                (self.tex_up, self.tex_up_mem),
                (self.light_ubo, self.light_ubo_mem),
                (self.atomic_zero, self.atomic_zero_mem),
                (self.vis_med3_rb, self.vis_med3_rb_mem),
                (self.atomic_cnt_rb, self.atomic_cnt_rb_mem),
                (self.tickets_rb, self.tickets_rb_mem),
                (self.fb_rb, self.fb_rb_mem),
            ];
            for i in 0..ASYNC_FRAMES_IN_FLIGHT {
                bufs.push((self.vis_ubo[i], self.vis_ubo_mem[i]));
                bufs.push((self.vis_med3_gpu[i], self.vis_med3_mem[i]));
                bufs.push((self.atomic_cnt_gpu[i], self.atomic_cnt_mem[i]));
                bufs.push((self.tickets_gpu[i], self.tickets_mem[i]));
            }
            for (buf, mem) in bufs {
                if buf != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().destroy_buffer)(dev, buf, ptr::null());
                }
                if mem != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().free_memory)(dev, mem, ptr::null());
                }
            }
        }
        if let Some(ring) = self.vertex_ring.take() {
            ring.destroy(self.vk_dev);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_selection_prefers_dedicated_compute_family() {
        let families = [
            QueueFamilyProps {
                index: 0,
                queue_flags: VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | 0x4,
                queue_count: 16,
            },
            QueueFamilyProps {
                index: 1,
                queue_flags: 0x4,
                queue_count: 2,
            },
            QueueFamilyProps {
                index: 2,
                queue_flags: VK_QUEUE_COMPUTE_BIT | 0x4,
                queue_count: 8,
            },
        ];
        let sel = select_async_compute_queue(&families, 0);
        assert_eq!(sel.topology, AsyncComputeTopology::DedicatedFamily);
        assert_eq!(sel.compute_family, 2);
        assert_eq!(sel.compute_queue_index, 0);
    }

    #[test]
    fn queue_selection_falls_back_to_secondary_and_shared_queue() {
        let multi_queue_single_family = [QueueFamilyProps {
            index: 0,
            queue_flags: VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT,
            queue_count: 2,
        }];
        let sel = select_async_compute_queue(&multi_queue_single_family, 0);
        assert_eq!(
            sel.topology,
            AsyncComputeTopology::SecondaryInGraphicsFamily
        );
        assert_eq!(sel.compute_family, 0);
        assert_eq!(sel.compute_queue_index, 1);

        let single_queue = [QueueFamilyProps {
            index: 0,
            queue_flags: VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT,
            queue_count: 1,
        }];
        let sel2 = select_async_compute_queue(&single_queue, 0);
        assert_eq!(sel2.topology, AsyncComputeTopology::SharedGraphicsQueue);
        assert_eq!(sel2.compute_family, 0);
        assert_eq!(sel2.compute_queue_index, 0);
    }

    #[test]
    fn timeline_dependency_tracker_monotonic_and_overlap() {
        let mut tracker = TimelineDependencyTracker::new(3).unwrap();
        let mut prev_sig = 0u64;
        for f in 0..10u64 {
            let plan = tracker.schedule_frame(f).unwrap();
            assert!(plan.compute_signal_value > prev_sig);
            assert_eq!(plan.graphics_wait_compute_value, plan.compute_signal_value);
            assert_eq!(plan.graphics_signal_value, plan.compute_signal_value);
            if f < 3 {
                assert_eq!(plan.compute_wait_graphics_value, None);
                assert_eq!(plan.host_wait_graphics_value, None);
            } else {
                assert_eq!(plan.compute_wait_graphics_value, Some(f + 1 - 3));
                assert_eq!(plan.host_wait_graphics_value, Some(f + 1 - 3));
                tracker.mark_completed(f + 1 - 3).unwrap();
            }
            prev_sig = plan.compute_signal_value;
        }
        tracker.mark_completed(10).unwrap();
        let stats = tracker.stats();
        assert_eq!(stats.frames_scheduled, 10);
        assert_eq!(stats.compute_timeline_value, 10);
        assert_eq!(stats.graphics_timeline_value, 10);
        assert_eq!(stats.completed_timeline_value, 10);
        assert_eq!(stats.compute_to_graphics_waits, 10);
        assert_eq!(stats.graphics_to_compute_waits, 7);
        assert_eq!(stats.max_in_flight_depth, 3);
    }

    #[test]
    fn timeline_dependency_tracker_rejects_non_monotonic_frame() {
        let mut tracker = TimelineDependencyTracker::new(3).unwrap();
        tracker.schedule_frame(0).unwrap();
        assert!(tracker.schedule_frame(0).is_err());
        assert!(tracker.schedule_frame(2).is_err());
        tracker.mark_completed(1).unwrap();
        assert!(tracker.mark_completed(0).is_err());
        assert!(tracker.mark_completed(5).is_err());
    }
}
