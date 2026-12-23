//! Live Hardware 3D Vulkan Graphics Pipeline (`al-shader` RDNA2 Vertex + Fragment SPIR-V 1.5,
//! `VK_FORMAT_D32_SFLOAT` depth buffer, `4 KiB`-pooled 2D texture sampling, bounded `HOST_CACHED`
//! chunked readback, and pure-Rust 3D Z-buffer reference rasterizer).

use crate::allocator::GpuResourceAllocator;
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::swapchain::{
    probe_display_capabilities, PresentMode, SwapchainBridge, SwapchainColorFormat, SwapchainConfig,
};
use crate::vulkan::{
    device_proc, VkBufferImageCopy, VkBufferMemoryBarrier, VkClearColorValue, VkClearValue,
    VkCommandBuffer, VkDevice, VkDeviceSize, VkFlags, VkGraphicsPipelineCreateInfo, VkImage,
    VkImageMemoryBarrier, VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView,
    VkImageViewCreateInfo, VkPipeline, VkPipelineColorBlendAttachmentState,
    VkPipelineColorBlendStateCreateInfo, VkPipelineDepthStencilStateCreateInfo,
    VkPipelineDynamicStateCreateInfo, VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineMultisampleStateCreateInfo,
    VkPipelineRasterizationStateCreateInfo, VkPipelineRenderingCreateInfo,
    VkPipelineShaderStageCreateInfo, VkPipelineVertexInputStateCreateInfo,
    VkPipelineViewportStateCreateInfo, VkRect2D, VkRenderingAttachmentInfo, VkRenderingInfo,
    VkResult, VkShaderModule, VkShaderModuleCreateInfo, VkStencilOpState,
    VkVertexInputAttributeDescription, VkVertexInputBindingDescription, VkViewport, VulkanDevice,
    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
    VK_ACCESS_INDEX_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL,
    VK_COMPARE_OP_LESS, VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT,
    VK_FORMAT_D32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_IMAGE_VIEW_TYPE_2D, VK_INDEX_TYPE_UINT16, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_PIPELINE_BIND_POINT_GRAPHICS,
    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, VK_POLYGON_MODE_FILL,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_QUEUE_FAMILY_IGNORED, VK_SAMPLE_COUNT_1_BIT,
    VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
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
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL, VK_SUCCESS, VK_TRUE,
    VK_VERTEX_INPUT_RATE_VERTEX, VK_WHOLE_SIZE,
};
use crate::vulkan_streaming::VulkanStreamingEngine;
use al_core::{
    AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use al_shader::CompiledRdna2Shader;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

/// HD 720p target width for the live 3D graphics pipeline verification.
pub const M4_3D_WIDTH: u32 = 1280;
/// HD 720p target height for the live 3D graphics pipeline verification.
pub const M4_3D_HEIGHT: u32 = 720;
/// Rows copied per bounded `HOST_CACHED` readback chunk (`1280 * 360 * 4 = 1,843,200 B <= 4 MiB`).
pub const M4_3D_READBACK_CHUNK_ROWS: u32 = 360;

type VkDescriptorSetLayout = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkSampler = u64;

const VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO: u32 = 31;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;

const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
const VK_FILTER_LINEAR: u32 = 1;
const VK_SAMPLER_MIPMAP_MODE_NEAREST: u32 = 0;
const VK_SAMPLER_ADDRESS_MODE_REPEAT: u32 = 0;
const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;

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
struct VkDescriptorImageInfo {
    sampler: VkSampler,
    image_view: VkImageView,
    image_layout: u32,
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

struct GraphicsDescFns {
    create_sampler: FnCreateSampler,
    destroy_sampler: FnDestroySampler,
    create_descriptor_set_layout: FnCreateDescriptorSetLayout,
    destroy_descriptor_set_layout: FnDestroyDescriptorSetLayout,
    create_descriptor_pool: FnCreateDescriptorPool,
    destroy_descriptor_pool: FnDestroyDescriptorPool,
    allocate_descriptor_sets: FnAllocateDescriptorSets,
    update_descriptor_sets: FnUpdateDescriptorSets,
    cmd_bind_descriptor_sets: FnCmdBindDescriptorSets,
}

impl GraphicsDescFns {
    unsafe fn load(vk_dev: &VulkanDevice) -> Result<Self, AlError> {
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;
        let dev = vk_dev.vk_device();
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
        })
    }
}

/// 3D vertex matching the RDNA2 3D Vertex shader inputs (`Location 0..2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vertex3d {
    pub clip_pos: [f32; 4],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

/// Result of executing the live 3D graphics pipeline (`1280x720`) on physical Vulkan hardware.
#[derive(Debug, Clone, PartialEq)]
pub struct Graphics3dRunResult {
    pub width: u32,
    pub height: u32,
    pub texture_width: u32,
    pub texture_height: u32,
    pub vertex_count: usize,
    pub index_count: usize,
    pub framebuffer_rgba8: Vec<u8>,
    pub ssim: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub depth_occlusion_inversions: usize,
    pub covered_pixels: usize,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub ref_fnv1a_64_hex: String,
    pub ref_sha256_hex: String,
    pub readback_chunks: u32,
    pub readback_chunk_bytes: u64,
    pub small_tex_aligned_bytes: u64,
    pub small_tex_saved_alignment_bytes: u64,
    pub observed_vendor_alignment_bytes: u64,
    pub effective_small_tex_alignment_bytes: u64,
    pub gpu_exec_time_us: u64,
    pub total_wall_time_us: u64,
    pub swapchain_format: SwapchainColorFormat,
    pub swapchain_present_mode: PresentMode,
    pub swapchain_vrr_supported: bool,
    pub swapchain_hdr_supported: bool,
}

/// Builds a crisp `32x32` RGBA8 procedural tile texture with high-contrast borders and
/// smooth inner gradients so perspective foreshortening and bilinear filtering stay clean.
#[must_use]
pub fn build_m4_3d_texture_rgba8(width: u32, height: u32) -> Vec<u8> {
    let cap = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .unwrap_or(0);
    let mut tex = Vec::with_capacity(cap);
    for y in 0..height {
        for x in 0..width {
            let border =
                x < 2 || y < 2 || x >= width.saturating_sub(2) || y >= height.saturating_sub(2);
            let mid_cross = (x >= (width / 2).saturating_sub(1) && x <= width / 2)
                || (y >= (height / 2).saturating_sub(1) && y <= height / 2);
            let checker = ((x / 8) ^ (y / 8)) & 1 == 0;
            let fx = (x as f32 + 0.5) / (width as f32);
            let fy = (y as f32 + 0.5) / (height as f32);
            let (r, g, b) = if border {
                (248u8, 250u8, 252u8)
            } else if mid_cross {
                (230u8, 236u8, 244u8)
            } else if checker {
                ((175.0 + 70.0 * fx) as u8, (195.0 + 50.0 * fy) as u8, 245u8)
            } else {
                ((90.0 + 80.0 * fy) as u8, (120.0 + 75.0 * fx) as u8, 185u8)
            };
            tex.extend_from_slice(&[r, g, b, 255]);
        }
    }
    tex
}

fn project_3d_vertex(world_pos: [f32; 3], uv: [f32; 2], color: [f32; 4], aspect: f32) -> Vertex3d {
    let f = 1.732_050_8_f32; // cot(60 deg / 2)
    let near = 0.5_f32;
    let far = 20.0_f32;
    let z = world_pos[2];
    let x_clip = world_pos[0] * (f / aspect);
    let y_clip = -world_pos[1] * f;
    let z_clip = z * (far / (far - near)) - (far * near / (far - near));
    Vertex3d {
        clip_pos: [x_clip, y_clip, z_clip, z],
        uv,
        color,
    }
}

/// Builds the 3D scene mesh:
/// 1. Tilted cool cyan-blue textured plane (`z = 1.80 -> 4.20` left-to-right)
/// 2. Oppositely tilted warm coral-gold textured plane (`z = 4.20 -> 1.80` left-to-right),
///    physically intersecting Plane 1 down the center so only a hardware Z-buffer resolves both halves
/// 3. Floating foreground emerald textured diamond (`z = 1.35..1.50`) occluding the intersection
/// 4. Back-facing CW triangle (`indices 12..15`) culled by `VK_CULL_MODE_BACK_BIT`
#[must_use]
pub fn build_m4_3d_scene_mesh(width: u32, height: u32) -> (Vec<Vertex3d>, Vec<u16>) {
    let aspect = (width as f32) / (height as f32);
    let vertices = vec![
        // Quad A: Cool cyan-blue tilted plane (front on left, back on right)
        project_3d_vertex(
            [-1.35, 0.92, 1.80],
            [0.0, 0.0],
            [0.40, 0.90, 1.00, 1.0],
            aspect,
        ),
        project_3d_vertex(
            [-1.35, -0.92, 1.80],
            [0.0, 2.0],
            [0.22, 0.62, 0.96, 1.0],
            aspect,
        ),
        project_3d_vertex(
            [1.35, -0.92, 4.20],
            [2.0, 2.0],
            [0.16, 0.44, 0.84, 1.0],
            aspect,
        ),
        project_3d_vertex(
            [1.35, 0.92, 4.20],
            [2.0, 0.0],
            [0.32, 0.76, 0.98, 1.0],
            aspect,
        ),
        // Quad B: Warm coral-gold tilted plane (back on left, front on right; intersects Quad A)
        project_3d_vertex(
            [-1.35, 0.74, 4.20],
            [0.0, 0.0],
            [0.96, 0.56, 0.26, 1.0],
            aspect,
        ),
        project_3d_vertex(
            [-1.35, -0.74, 4.20],
            [0.0, 2.0],
            [0.84, 0.34, 0.20, 1.0],
            aspect,
        ),
        project_3d_vertex(
            [1.35, -0.74, 1.80],
            [2.0, 2.0],
            [1.00, 0.76, 0.32, 1.0],
            aspect,
        ),
        project_3d_vertex(
            [1.35, 0.74, 1.80],
            [2.0, 0.0],
            [1.00, 0.92, 0.50, 1.0],
            aspect,
        ),
        // Quad C: Foreground emerald diamond occluding both intersecting planes
        project_3d_vertex(
            [0.0, 0.42, 1.35],
            [0.5, 0.0],
            [0.92, 1.00, 0.94, 1.0],
            aspect,
        ),
        project_3d_vertex(
            [-0.36, 0.0, 1.50],
            [0.0, 0.5],
            [0.45, 0.96, 0.72, 1.0],
            aspect,
        ),
        project_3d_vertex(
            [0.0, -0.42, 1.35],
            [0.5, 1.0],
            [0.34, 0.86, 0.64, 1.0],
            aspect,
        ),
        project_3d_vertex(
            [0.36, 0.0, 1.50],
            [1.0, 0.5],
            [0.74, 1.00, 0.86, 1.0],
            aspect,
        ),
        // Back-facing CW triangle (hardware backface cull must discard)
        project_3d_vertex(
            [-0.40, 0.35, 1.25],
            [0.0, 0.0],
            [1.0, 0.1, 0.1, 1.0],
            aspect,
        ),
        project_3d_vertex([0.40, 0.35, 1.25], [1.0, 0.0], [1.0, 0.1, 0.1, 1.0], aspect),
        project_3d_vertex([0.0, -0.35, 1.25], [0.5, 1.0], [1.0, 0.1, 0.1, 1.0], aspect),
    ];
    let indices: Vec<u16> = vec![
        0, 1, 2, 0, 2, 3, // Quad A (CCW)
        4, 5, 6, 4, 6, 7, // Quad B (CCW)
        8, 9, 10, 8, 10, 11, // Quad C (CCW)
        12, 13, 14, // Back-facing CW (culled)
    ];
    (vertices, indices)
}

/// Applies a deterministic per-frame 3D transform and lighting tint shift to a streamed
/// `build_m4_3d_scene_mesh` vertex buffer so multi-frame E2E runs produce distinct scenes
/// while preserving depth ordering and CCW winding.
#[must_use]
pub fn apply_e2e_frame_scene_shift(
    base_vertices: &[Vertex3d],
    width: u32,
    height: u32,
    frame_index: u32,
) -> Vec<Vertex3d> {
    if frame_index == 0 {
        return base_vertices.to_vec();
    }
    let aspect = (width as f32) / (height as f32);
    let f = 1.732_050_8_f32;
    let near = 0.5_f32;
    let far = 20.0_f32;

    let (dx, dy, dz, tint): (f32, f32, f32, [f32; 3]) = match frame_index % 3 {
        1 => (0.20, 0.06, -0.04, [0.06, 0.02, -0.04]),
        2 => (-0.20, -0.06, -0.08, [-0.04, 0.06, 0.05]),
        _ => (0.0, 0.0, 0.0, [0.0, 0.0, 0.0]),
    };

    base_vertices
        .iter()
        .enumerate()
        .map(|(idx, &v)| {
            let mut out = v;
            if (8..12).contains(&idx) {
                let z = (v.clip_pos[3] + dz).max(near + 0.1);
                out.clip_pos[0] += dx * (f / aspect);
                out.clip_pos[1] -= dy * f;
                out.clip_pos[2] = z * (far / (far - near)) - (far * near / (far - near));
                out.clip_pos[3] = z;
            }
            for (ch, &delta) in tint.iter().enumerate() {
                out.color[ch] = (out.color[ch] + delta).clamp(0.0, 1.0);
            }
            out
        })
        .collect()
}

#[inline]
fn float_to_unorm8(v: f32) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    ((f64::from(clamped) * 255.0) + 0.5).floor() as u8
}

#[inline]
fn sample_texture_bilinear_repeat(tex: &[u8], tex_w: u32, tex_h: u32, u: f32, v: f32) -> [f32; 4] {
    if tex_w == 0 || tex_h == 0 || tex.len() < 4 || !u.is_finite() || !v.is_finite() {
        return [0.0; 4];
    }
    let w = i32::try_from(tex_w).unwrap_or(i32::MAX);
    let h = i32::try_from(tex_h).unwrap_or(i32::MAX);
    let uf = u.rem_euclid(1.0) * (tex_w as f32) - 0.5;
    let vf = v.rem_euclid(1.0) * (tex_h as f32) - 0.5;
    let i0 = uf.floor() as i32;
    let j0 = vf.floor() as i32;
    let alpha = uf - (i0 as f32);
    let beta = vf - (j0 as f32);

    let fetch = |ix: i32, iy: i32| -> [f32; 4] {
        let rx = ix.rem_euclid(w) as usize;
        let ry = iy.rem_euclid(h) as usize;
        let Some(base) = ry
            .checked_mul(tex_w as usize)
            .and_then(|o| o.checked_add(rx))
            .and_then(|o| o.checked_mul(4))
        else {
            return [0.0; 4];
        };
        let Some(end) = base.checked_add(4) else {
            return [0.0; 4];
        };
        if end > tex.len() {
            return [0.0; 4];
        }
        [
            f32::from(tex[base]) / 255.0,
            f32::from(tex[base + 1]) / 255.0,
            f32::from(tex[base + 2]) / 255.0,
            f32::from(tex[base + 3]) / 255.0,
        ]
    };

    let c00 = fetch(i0, j0);
    let c10 = fetch(i0.wrapping_add(1), j0);
    let c01 = fetch(i0, j0.wrapping_add(1));
    let c11 = fetch(i0.wrapping_add(1), j0.wrapping_add(1));

    let mut out = [0.0f32; 4];
    for ch in 0..4 {
        let top = c00[ch] * (1.0 - alpha) + c10[ch] * alpha;
        let bot = c01[ch] * (1.0 - alpha) + c11[ch] * alpha;
        out[ch] = top * (1.0 - beta) + bot * beta;
    }
    out
}

/// Pure-Rust 3D software reference rasterizer for an explicit `(vertices, indices)` mesh
/// with configurable `clear_color`, perspective-correct UV & color interpolation, bilinear
/// repeat texture sampling, CCW backface culling, and `f32` Z-buffer (`depth < z_buf[px]`).
/// Returns `(rgba8, z_buffer, covered_pixels)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn reference_3d_scene_with_clear_and_mesh_rgba8(
    width: u32,
    height: u32,
    clear_color: [f32; 4],
    tex_w: u32,
    tex_h: u32,
    tex_rgba8: &[u8],
    vertices: &[Vertex3d],
    indices: &[u16],
) -> (Vec<u8>, Vec<f32>, usize) {
    let Some(pixel_count) = (width as usize).checked_mul(height as usize) else {
        return (Vec::new(), Vec::new(), 0);
    };
    let Some(fb_byte_len) = pixel_count.checked_mul(4) else {
        return (Vec::new(), Vec::new(), 0);
    };
    let clear = [
        float_to_unorm8(clear_color[0]),
        float_to_unorm8(clear_color[1]),
        float_to_unorm8(clear_color[2]),
        float_to_unorm8(clear_color[3]),
    ];
    let mut fb = Vec::with_capacity(fb_byte_len);
    for _ in 0..pixel_count {
        fb.extend_from_slice(&clear);
    }
    let mut zbuf = vec![1.0f32; pixel_count];
    let mut covered = vec![false; pixel_count];

    if pixel_count == 0 {
        return (fb, zbuf, 0);
    }

    let wf = width as f32;
    let hf = height as f32;

    // 8-bit subpixel snapping + top-left fill rule matching Vulkan §27.5.
    // Use i128 with checked arithmetic so extreme screen-space coordinates cannot overflow.
    const SUB: i128 = 256;
    const MAX_COORD_PX: f64 = 1.0e12;
    let to_subpixel = |s: f32| -> Option<i128> {
        let sf = f64::from(s);
        if !sf.is_finite() || sf.abs() > MAX_COORD_PX {
            return None;
        }
        let q = (sf * (SUB as f64)).round();
        if !q.is_finite() {
            return None;
        }
        Some(q as i128)
    };
    let edge_fn = |ax: i128, ay: i128, bx: i128, by: i128, px: i128, py: i128| -> Option<i128> {
        let dx = bx.checked_sub(ax)?;
        let dy = by.checked_sub(ay)?;
        let rx = px.checked_sub(ax)?;
        let ry = py.checked_sub(ay)?;
        dx.checked_mul(ry)?.checked_sub(dy.checked_mul(rx)?)
    };

    for tri in indices.chunks_exact(3) {
        let idx0 = usize::from(tri[0]);
        let idx1 = usize::from(tri[1]);
        let idx2 = usize::from(tri[2]);
        if idx0 >= vertices.len() || idx1 >= vertices.len() || idx2 >= vertices.len() {
            continue;
        }
        let v0 = vertices[idx0];
        let v1 = vertices[idx1];
        let v2 = vertices[idx2];

        if v0.clip_pos[3] == 0.0 || v1.clip_pos[3] == 0.0 || v2.clip_pos[3] == 0.0 {
            continue;
        }
        let inv_w0 = 1.0 / v0.clip_pos[3];
        let inv_w1 = 1.0 / v1.clip_pos[3];
        let inv_w2 = 1.0 / v2.clip_pos[3];
        if !inv_w0.is_finite() || !inv_w1.is_finite() || !inv_w2.is_finite() {
            continue;
        }

        let sx0 = (v0.clip_pos[0] * inv_w0 * 0.5 + 0.5) * wf;
        let sy0 = (v0.clip_pos[1] * inv_w0 * 0.5 + 0.5) * hf;
        let z0 = v0.clip_pos[2] * inv_w0;

        let sx1 = (v1.clip_pos[0] * inv_w1 * 0.5 + 0.5) * wf;
        let sy1 = (v1.clip_pos[1] * inv_w1 * 0.5 + 0.5) * hf;
        let z1 = v1.clip_pos[2] * inv_w1;

        let sx2 = (v2.clip_pos[0] * inv_w2 * 0.5 + 0.5) * wf;
        let sy2 = (v2.clip_pos[1] * inv_w2 * 0.5 + 0.5) * hf;
        let z2 = v2.clip_pos[2] * inv_w2;

        if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
            continue;
        }

        let (Some(qx0), Some(qy0), Some(qx1), Some(qy1), Some(qx2), Some(qy2)) = (
            to_subpixel(sx0),
            to_subpixel(sy0),
            to_subpixel(sx1),
            to_subpixel(sy1),
            to_subpixel(sx2),
            to_subpixel(sy2),
        ) else {
            continue;
        };

        // Y-down signed area: area < 0 is CounterClockwise (front-facing).
        let Some(area_i) = edge_fn(qx0, qy0, qx1, qy1, qx2, qy2) else {
            continue;
        };
        if area_i >= 0 {
            continue;
        }
        let area_f = area_i as f64;
        let is_tl =
            |ax: i128, ay: i128, bx: i128, by: i128| -> bool { (ay == by && bx < ax) || (by > ay) };
        let bias0: i128 = if is_tl(qx1, qy1, qx2, qy2) { 0 } else { -1 };
        let bias1: i128 = if is_tl(qx2, qy2, qx0, qy0) { 0 } else { -1 };
        let bias2: i128 = if is_tl(qx0, qy0, qx1, qy1) { 0 } else { -1 };

        let min_x = qx0
            .min(qx1)
            .min(qx2)
            .div_euclid(SUB)
            .clamp(0, i128::from(width)) as u32;
        let min_y = qy0
            .min(qy1)
            .min(qy2)
            .div_euclid(SUB)
            .clamp(0, i128::from(height)) as u32;
        let max_x = qx0
            .max(qx1)
            .max(qx2)
            .saturating_add(SUB - 1)
            .div_euclid(SUB)
            .clamp(0, i128::from(width)) as u32;
        let max_y = qy0
            .max(qy1)
            .max(qy2)
            .saturating_add(SUB - 1)
            .div_euclid(SUB)
            .clamp(0, i128::from(height)) as u32;

        for py in min_y..max_y {
            let Some(cy) = i128::from(py)
                .checked_mul(SUB)
                .and_then(|v| v.checked_add(SUB / 2))
            else {
                continue;
            };
            for px in min_x..max_x {
                let Some(cx) = i128::from(px)
                    .checked_mul(SUB)
                    .and_then(|v| v.checked_add(SUB / 2))
                else {
                    continue;
                };
                // Because area_i < 0, inside-triangle edge values are <= 0; negate to >= 0 for bias.
                let (Some(e0), Some(e1), Some(e2)) = (
                    edge_fn(qx1, qy1, qx2, qy2, cx, cy).and_then(i128::checked_neg),
                    edge_fn(qx2, qy2, qx0, qy0, cx, cy).and_then(i128::checked_neg),
                    edge_fn(qx0, qy0, qx1, qy1, cx, cy).and_then(i128::checked_neg),
                ) else {
                    continue;
                };
                if e0.saturating_add(bias0) >= 0
                    && e1.saturating_add(bias1) >= 0
                    && e2.saturating_add(bias2) >= 0
                {
                    let b0 = (-(e0 as f64) / area_f) as f32;
                    let b1 = (-(e1 as f64) / area_f) as f32;
                    let b2 = (-(e2 as f64) / area_f) as f32;

                    let depth = b0 * z0 + b1 * z1 + b2 * z2;
                    let Some(pidx) = (py as usize)
                        .checked_mul(width as usize)
                        .and_then(|o| o.checked_add(px as usize))
                    else {
                        continue;
                    };
                    if depth.is_finite() && depth >= 0.0 && depth < zbuf[pidx] {
                        let w0 = b0 * inv_w0;
                        let w1 = b1 * inv_w1;
                        let w2 = b2 * inv_w2;
                        let inv_w = w0 + w1 + w2;
                        if inv_w == 0.0 || !inv_w.is_finite() {
                            continue;
                        }

                        zbuf[pidx] = depth;
                        covered[pidx] = true;

                        let u = (v0.uv[0] * w0 + v1.uv[0] * w1 + v2.uv[0] * w2) / inv_w;
                        let v = (v0.uv[1] * w0 + v1.uv[1] * w1 + v2.uv[1] * w2) / inv_w;
                        let texel = sample_texture_bilinear_repeat(tex_rgba8, tex_w, tex_h, u, v);

                        let Some(dst) = pidx.checked_mul(4) else {
                            continue;
                        };
                        for ch in 0..4 {
                            let lit =
                                (v0.color[ch] * w0 + v1.color[ch] * w1 + v2.color[ch] * w2) / inv_w;
                            fb[dst + ch] = float_to_unorm8(texel[ch] * lit);
                        }
                    }
                }
            }
        }
    }

    let covered_pixels = covered.iter().filter(|&&c| c).count();
    (fb, zbuf, covered_pixels)
}

/// Pure-Rust 3D software reference rasterizer for an explicit `(vertices, indices)` mesh
/// using the canonical `[0.06, 0.08, 0.14, 1.0]` background clear color.
#[must_use]
pub fn reference_3d_scene_with_mesh_rgba8(
    width: u32,
    height: u32,
    tex_w: u32,
    tex_h: u32,
    tex_rgba8: &[u8],
    vertices: &[Vertex3d],
    indices: &[u16],
) -> (Vec<u8>, Vec<f32>, usize) {
    reference_3d_scene_with_clear_and_mesh_rgba8(
        width,
        height,
        [0.06, 0.08, 0.14, 1.0],
        tex_w,
        tex_h,
        tex_rgba8,
        vertices,
        indices,
    )
}

/// Pure-Rust 3D software reference rasterizer for the canonical `build_m4_3d_scene_mesh` scene.
#[must_use]
pub fn reference_3d_scene_rgba8(
    width: u32,
    height: u32,
    tex_w: u32,
    tex_h: u32,
    tex_rgba8: &[u8],
) -> (Vec<u8>, Vec<f32>, usize) {
    let (vertices, indices) = build_m4_3d_scene_mesh(width, height);
    reference_3d_scene_with_mesh_rgba8(width, height, tex_w, tex_h, tex_rgba8, &vertices, &indices)
}

pub(crate) fn check_depth_occlusion_inversions(
    gpu_fb: &[u8],
    ref_fb: &[u8],
    width: u32,
    height: u32,
) -> usize {
    // Check interior regions away from exact 1-pixel raster edges for any plane-ownership
    // inversions (cyan vs warm coral vs foreground emerald vs background).
    let mut inversions = 0usize;
    let w = width as usize;
    let h = height as usize;
    if w < 5 || h < 5 {
        return 0;
    }
    for y in 2..(h - 2) {
        for x in 2..(w - 2) {
            let Some(idx) = y
                .checked_mul(w)
                .and_then(|o| o.checked_add(x))
                .and_then(|o| o.checked_mul(4))
            else {
                continue;
            };
            let dr = gpu_fb[idx].abs_diff(ref_fb[idx]);
            let dg = gpu_fb[idx + 1].abs_diff(ref_fb[idx + 1]);
            let db = gpu_fb[idx + 2].abs_diff(ref_fb[idx + 2]);
            let max_d = dr.max(dg).max(db);
            if max_d > 24 {
                // Only flag as an occlusion inversion if ALL 4-neighbors in ref_fb agree closely
                // with ref_fb[idx] (meaning we are strictly inside a surface, not on a 1px silhouette).
                let n_left = (y * w + (x - 2)) * 4;
                let n_right = (y * w + (x + 2)) * 4;
                let n_up = ((y - 2) * w + x) * 4;
                let n_down = ((y + 2) * w + x) * 4;
                let interior = [n_left, n_right, n_up, n_down].iter().all(|&nb| {
                    ref_fb[idx].abs_diff(ref_fb[nb]) <= 16
                        && ref_fb[idx + 1].abs_diff(ref_fb[nb + 1]) <= 16
                        && ref_fb[idx + 2].abs_diff(ref_fb[nb + 2]) <= 16
                });
                if interior {
                    inversions += 1;
                }
            }
        }
    }
    inversions
}

/// Executes our RDNA2-compiled 3D Vertex + Textured Fragment SPIR-V 1.5 shaders in a real
/// Vulkan `1280x720` graphics pipeline with `VK_FORMAT_D32_SFLOAT` depth testing, a live
/// `4 KiB`-pooled 2D RGBA8 texture, bounded `<= 4 MiB` `HOST_CACHED` chunked readback,
/// `SwapchainBridge` HDR10/VRR pacing, and software Z-buffer parity comparison.
pub fn execute_rdna2_3d_graphics(
    vk_dev: &VulkanDevice,
    streaming: &mut VulkanStreamingEngine<'_>,
    allocator: &mut GpuResourceAllocator,
    vert_shader: &CompiledRdna2Shader,
    frag_shader: &CompiledRdna2Shader,
    recorder: Option<&FlightRecorder>,
) -> Result<Graphics3dRunResult, AlError> {
    let tex_w = 32u32;
    let tex_h = 32u32;
    let tex_rgba = build_m4_3d_texture_rgba8(tex_w, tex_h);
    let (vertices, indices) = build_m4_3d_scene_mesh(M4_3D_WIDTH, M4_3D_HEIGHT);
    execute_rdna2_3d_graphics_with_assets(
        vk_dev,
        streaming,
        allocator,
        &vert_shader.spirv.words,
        &frag_shader.spirv.words,
        tex_w,
        tex_h,
        &tex_rgba,
        &vertices,
        &indices,
        0,
        recorder,
    )
}

/// Executes a live `1280x720` Vulkan 3D render frame from explicit SPIR-V words, streamed
/// RGBA8 texture bytes, and 3D mesh buffers, verifying `VK_FORMAT_D32_SFLOAT` depth parity.
#[allow(clippy::too_many_arguments)]
pub fn execute_rdna2_3d_graphics_with_assets(
    vk_dev: &VulkanDevice,
    streaming: &mut VulkanStreamingEngine<'_>,
    allocator: &mut GpuResourceAllocator,
    vert_spirv_words: &[u32],
    frag_spirv_words: &[u32],
    tex_w: u32,
    tex_h: u32,
    tex_rgba: &[u8],
    vertices: &[Vertex3d],
    indices: &[u16],
    frame_index: u32,
    recorder: Option<&FlightRecorder>,
) -> Result<Graphics3dRunResult, AlError> {
    if !vk_dev.dynamic_rendering_enabled() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::vulkan_3d",
            "dynamicRendering not supported on selected Vulkan device",
        ));
    }

    let wall_start = Instant::now();
    let width = M4_3D_WIDTH;
    let height = M4_3D_HEIGHT;
    let fb_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| {
            AlError::new(
                ErrorKind::InvalidInput,
                "rhi::vulkan_3d",
                "framebuffer byte size overflow",
            )
        })?;
    let chunk_bytes = u64::from(width)
        .checked_mul(u64::from(M4_3D_READBACK_CHUNK_ROWS))
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| {
            AlError::new(
                ErrorKind::InvalidInput,
                "rhi::vulkan_3d",
                "readback chunk byte size overflow",
            )
        })?;

    let display_probe = probe_display_capabilities(Some(vk_dev));
    let mut swapchain = SwapchainBridge::new(
        SwapchainConfig {
            width,
            height,
            image_count: 3,
            preferred_format: SwapchainColorFormat::Hdr10St2084,
            preferred_present_mode: PresentMode::ImmediateAllowTearing,
            hdr_max_luminance_nits: 1000.0,
        },
        display_probe.capabilities.clone(),
        recorder,
    )?;
    let swapchain_format = swapchain.active_format();
    let swapchain_present_mode = swapchain.active_present_mode();
    let swapchain_vrr_supported = display_probe.capabilities.dxgi_allow_tearing;
    let swapchain_hdr_supported = swapchain_format.is_hdr();

    let (small_tex, upload_fence) =
        streaming.alloc_and_upload_small_texture(tex_w, tex_h, tex_rgba, recorder)?;
    streaming.wait_fence(upload_fence)?;
    let stream_stats = streaming.stats();

    let vb_bytes = std::mem::size_of_val(vertices) as u64;
    let ib_bytes = std::mem::size_of_val(indices) as u64;

    let desc_fns = unsafe { GraphicsDescFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let gpu_placed = allocator.alloc_placed(
        TelemetryMemoryClass::DeviceLocal,
        fb_bytes,
        64 * 1024,
        recorder,
    )?;
    let rb_handle = allocator.alloc_readback_buffer(chunk_bytes, recorder)?;

    let (color_img, color_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let (depth_img, depth_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    )?;

    let (vb_upload, vb_upload_mem) = vk_dev.create_buffer_with_memory(
        vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (vb_gpu, vb_gpu_mem) = vk_dev.create_buffer_with_memory(
        vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (ib_upload, ib_upload_mem) = vk_dev.create_buffer_with_memory(
        ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (ib_gpu, ib_gpu_mem) = vk_dev.create_buffer_with_memory(
        ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (rb_buf, rb_mem) = vk_dev.create_buffer_with_memory(
        chunk_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    let mut color_view: VkImageView = VK_NULL_HANDLE;
    let mut depth_view: VkImageView = VK_NULL_HANDLE;
    let mut tex_view: VkImageView = VK_NULL_HANDLE;
    let mut sampler: VkSampler = VK_NULL_HANDLE;
    let mut vert_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut frag_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
    let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
    let mut pipeline: VkPipeline = VK_NULL_HANDLE;
    let mut gpu_exec_time_us = 0u64;

    let exec_res = (|| -> Result<(Vec<u8>, u32), AlError> {
        unsafe {
            let mut p: *mut c_void = ptr::null_mut();
            if (dfns.map_memory)(dev, vb_upload_mem, 0, vb_bytes, 0, &mut p) != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::vulkan_3d",
                    "failed to map 3D vertex upload buffer",
                ));
            }
            ptr::copy_nonoverlapping(vertices.as_ptr().cast::<u8>(), p.cast(), vb_bytes as usize);
            (dfns.unmap_memory)(dev, vb_upload_mem);

            let mut p_ib: *mut c_void = ptr::null_mut();
            if (dfns.map_memory)(dev, ib_upload_mem, 0, ib_bytes, 0, &mut p_ib) != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::vulkan_3d",
                    "failed to map 3D index upload buffer",
                ));
            }
            ptr::copy_nonoverlapping(
                indices.as_ptr().cast::<u8>(),
                p_ib.cast(),
                ib_bytes as usize,
            );
            (dfns.unmap_memory)(dev, ib_upload_mem);
        }

        let create_view =
            |image: VkImage, format: u32, aspect_mask: VkFlags| -> Result<VkImageView, AlError> {
                let info = VkImageViewCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    image,
                    view_type: VK_IMAGE_VIEW_TYPE_2D,
                    format,
                    components: [0, 0, 0, 0],
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                let mut view: VkImageView = VK_NULL_HANDLE;
                let res = unsafe { (dfns.create_image_view)(dev, &info, ptr::null(), &mut view) };
                if res != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::vulkan_3d",
                        format!("vkCreateImageView failed: {res}"),
                    ));
                }
                Ok(view)
            };

        color_view = create_view(
            color_img,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        depth_view = create_view(depth_img, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT)?;
        tex_view = create_view(
            small_tex.image,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;

        let samp_info = VkSamplerCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            mag_filter: VK_FILTER_LINEAR,
            min_filter: VK_FILTER_LINEAR,
            mipmap_mode: VK_SAMPLER_MIPMAP_MODE_NEAREST,
            address_mode_u: VK_SAMPLER_ADDRESS_MODE_REPEAT,
            address_mode_v: VK_SAMPLER_ADDRESS_MODE_REPEAT,
            address_mode_w: VK_SAMPLER_ADDRESS_MODE_REPEAT,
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
        let res = unsafe { (desc_fns.create_sampler)(dev, &samp_info, ptr::null(), &mut sampler) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_3d",
                format!("vkCreateSampler(3d) failed: {res}"),
            ));
        }

        let vs_code_size = vert_spirv_words.len().checked_mul(4).ok_or_else(|| {
            AlError::new(
                ErrorKind::InvalidInput,
                "rhi::vulkan_3d",
                "vertex SPIR-V byte size overflow",
            )
        })?;
        let fs_code_size = frag_spirv_words.len().checked_mul(4).ok_or_else(|| {
            AlError::new(
                ErrorKind::InvalidInput,
                "rhi::vulkan_3d",
                "fragment SPIR-V byte size overflow",
            )
        })?;
        let vs_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: vs_code_size,
            p_code: vert_spirv_words.as_ptr(),
        };
        let fs_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: fs_code_size,
            p_code: frag_spirv_words.as_ptr(),
        };
        if unsafe { (dfns.create_shader_module)(dev, &vs_info, ptr::null(), &mut vert_mod) }
            != VK_SUCCESS
            || unsafe { (dfns.create_shader_module)(dev, &fs_info, ptr::null(), &mut frag_mod) }
                != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_3d",
                "vkCreateShaderModule failed for RDNA2 3D vertex/fragment SPIR-V",
            ));
        }

        let dsl_bindings = [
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
        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 2,
            p_bindings: dsl_bindings.as_ptr(),
        };
        let res = unsafe {
            (desc_fns.create_descriptor_set_layout)(dev, &dsl_info, ptr::null(), &mut set_layout)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_3d",
                format!("vkCreateDescriptorSetLayout(3d) failed: {res}"),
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
                "rhi::vulkan_3d",
                format!("vkCreatePipelineLayout(3d) failed: {res}"),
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
        ];
        let dp_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
            pool_size_count: 2,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let res = unsafe {
            (desc_fns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut desc_pool)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_3d",
                format!("vkCreateDescriptorPool(3d) failed: {res}"),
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
        let res = unsafe { (desc_fns.allocate_descriptor_sets)(dev, &alloc_ds, &mut desc_set) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_3d",
                format!("vkAllocateDescriptorSets(3d) failed: {res}"),
            ));
        }

        let img_info = VkDescriptorImageInfo {
            sampler: 0,
            image_view: tex_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let samp_desc_info = VkDescriptorImageInfo {
            sampler,
            image_view: 0,
            image_layout: 0,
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
        ];
        unsafe { (desc_fns.update_descriptor_sets)(dev, 2, writes.as_ptr(), 0, ptr::null()) };

        let entry = b"main\0";
        let stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: vert_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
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
            stride: size_of::<Vertex3d>() as u32,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let attr_descs = [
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
        let vertex_input = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &binding_desc,
            vertex_attribute_description_count: 3,
            p_vertex_attribute_descriptions: attr_descs.as_ptr(),
        };
        let input_assembly = VkPipelineInputAssemblyStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart_enable: 0,
        };
        let viewport_state = VkPipelineViewportStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            viewport_count: 1,
            p_viewports: ptr::null(),
            scissor_count: 1,
            p_scissors: ptr::null(),
        };
        let raster = VkPipelineRasterizationStateCreateInfo {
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
        let multisample = VkPipelineMultisampleStateCreateInfo {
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
        let depth_stencil = VkPipelineDepthStencilStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_test_enable: VK_TRUE,
            depth_write_enable: VK_TRUE,
            depth_compare_op: VK_COMPARE_OP_LESS,
            depth_bounds_test_enable: 0,
            stencil_test_enable: 0,
            front: VkStencilOpState::default(),
            back: VkStencilOpState::default(),
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
        };
        let blend_attach = VkPipelineColorBlendAttachmentState {
            blend_enable: 0,
            src_color_blend_factor: 1,
            dst_color_blend_factor: 0,
            color_blend_op: 0,
            src_alpha_blend_factor: 1,
            dst_alpha_blend_factor: 0,
            alpha_blend_op: 0,
            color_write_mask: VK_COLOR_COMPONENT_ALL,
        };
        let blend_state = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: 0,
            logic_op: 0,
            attachment_count: 1,
            p_attachments: &blend_attach,
            blend_constants: [0.0; 4],
        };
        let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let dyn_state_info = VkPipelineDynamicStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            dynamic_state_count: 2,
            p_dynamic_states: dyn_states.as_ptr(),
        };
        let color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        let dyn_ren_info = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachment_formats: &color_fmt,
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let pipe_info = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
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
            p_depth_stencil_state: (&raw const depth_stencil).cast(),
            p_color_blend_state: &blend_state,
            p_dynamic_state: &dyn_state_info,
            layout: pipe_layout,
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let p_res = unsafe {
            (dfns.create_graphics_pipelines)(
                dev,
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
                "rhi::vulkan_3d",
                format!("vkCreateGraphicsPipelines(3d) failed: {p_res}"),
            ));
        }

        let _acq = swapchain.acquire_next_image(0)?;
        let cmd = vk_dev.alloc_and_begin_cmd()?;

        unsafe {
            (dfns.cmd_copy_buffer)(cmd, vb_upload, vb_gpu, 1, &[0, 0, vb_bytes]);
            (dfns.cmd_copy_buffer)(cmd, ib_upload, ib_gpu, 1, &[0, 0, ib_bytes]);
        }

        let buf_barriers = [
            VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: vb_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            },
            VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_INDEX_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: ib_gpu,
                offset: 0,
                size: VK_WHOLE_SIZE,
            },
        ];
        let img_barriers = [
            VkImageMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: 0,
                dst_access_mask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image: color_img,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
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
                dst_access_mask: VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                    | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image: depth_img,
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
            },
        ];
        unsafe {
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_VERTEX_INPUT_BIT
                    | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                    | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                0,
                0,
                ptr::null(),
                2,
                buf_barriers.as_ptr(),
                3,
                img_barriers.as_ptr(),
            );
        }

        let color_attach = VkRenderingAttachmentInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
            p_next: ptr::null(),
            image_view: color_view,
            image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            resolve_mode: 0,
            resolve_image_view: VK_NULL_HANDLE,
            resolve_image_layout: 0,
            load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
            store_op: VK_ATTACHMENT_STORE_OP_STORE,
            clear_value: VkClearValue {
                color: VkClearColorValue {
                    float32: [0.06, 0.08, 0.14, 1.0],
                },
            },
        };
        let depth_attach = VkRenderingAttachmentInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
            p_next: ptr::null(),
            image_view: depth_view,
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
            color_attachment_count: 1,
            p_color_attachments: &color_attach,
            p_depth_attachment: (&raw const depth_attach).cast(),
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
        let scissor = VkRect2D {
            offset: [0, 0],
            extent: [width, height],
        };
        let vb_offset: VkDeviceSize = 0;

        unsafe {
            (dfns.cmd_begin_rendering)(cmd, &ren_info);
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            (desc_fns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                pipe_layout,
                0,
                1,
                &desc_set,
                0,
                ptr::null(),
            );
            (dfns.cmd_set_viewport)(cmd, 0, 1, &vp);
            (dfns.cmd_set_scissor)(cmd, 0, 1, &scissor);
            (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &vb_gpu, &vb_offset);
            (dfns.cmd_bind_index_buffer)(cmd, ib_gpu, 0, VK_INDEX_TYPE_UINT16);
            (dfns.cmd_draw_indexed)(cmd, indices.len() as u32, 1, 0, 0, 0);
            (dfns.cmd_end_rendering)(cmd);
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
            image: color_img,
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

        let gpu_start = Instant::now();
        let sub_res = vk_dev.submit_and_wait(cmd);
        gpu_exec_time_us = gpu_start.elapsed().as_micros().max(1) as u64;
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
        sub_res?;

        if let Some(img_idx) = _acq {
            swapchain.present(img_idx, 1)?;
        }

        // Bounded <= 4 MiB HOST_CACHED chunked readback of the 1280x720 RGBA8 color image.
        let mut fb_out = Vec::with_capacity(fb_bytes as usize);
        let mut chunks = 0u32;
        let mut y_off = 0u32;
        while y_off < height {
            let rows = (height - y_off).min(M4_3D_READBACK_CHUNK_ROWS);
            let this_bytes = u64::from(width)
                .checked_mul(u64::from(rows))
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| {
                    AlError::new(
                        ErrorKind::InvalidInput,
                        "rhi::vulkan_3d",
                        "readback slice byte size overflow",
                    )
                })?;
            allocator.begin_frame();
            allocator.submit_readback(&gpu_placed, &rb_handle, this_bytes, recorder)?;

            let rb_cmd = vk_dev.alloc_and_begin_cmd()?;
            let copy_region = VkBufferImageCopy {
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
            let to_host = VkBufferMemoryBarrier {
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
            unsafe {
                (dfns.cmd_copy_image_to_buffer)(
                    rb_cmd,
                    color_img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    rb_buf,
                    1,
                    &copy_region,
                );
                (dfns.cmd_pipeline_barrier)(
                    rb_cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0,
                    0,
                    ptr::null(),
                    1,
                    &to_host,
                    0,
                    ptr::null(),
                );
            }
            let rb_sub = vk_dev.submit_and_wait(rb_cmd);
            unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &rb_cmd) };
            rb_sub?;

            let mut mapped: *mut c_void = ptr::null_mut();
            let m_res = unsafe { (dfns.map_memory)(dev, rb_mem, 0, this_bytes, 0, &mut mapped) };
            if m_res != VK_SUCCESS || mapped.is_null() {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::vulkan_3d",
                    format!("vkMapMemory(3d readback) failed: {m_res}"),
                ));
            }
            let slice =
                unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), this_bytes as usize) };
            fb_out.extend_from_slice(slice);
            unsafe { (dfns.unmap_memory)(dev, rb_mem) };

            y_off += rows;
            chunks += 1;
        }

        Ok((fb_out, chunks))
    })();

    let _ = swapchain.destroy(Ok);
    unsafe {
        if pipeline != VK_NULL_HANDLE {
            (dfns.destroy_pipeline)(dev, pipeline, ptr::null());
        }
        if desc_pool != VK_NULL_HANDLE {
            (desc_fns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        if pipe_layout != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, pipe_layout, ptr::null());
        }
        if set_layout != VK_NULL_HANDLE {
            (desc_fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
        }
        if frag_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, frag_mod, ptr::null());
        }
        if vert_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, vert_mod, ptr::null());
        }
        if sampler != VK_NULL_HANDLE {
            (desc_fns.destroy_sampler)(dev, sampler, ptr::null());
        }
        if tex_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, tex_view, ptr::null());
        }
        if depth_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, depth_view, ptr::null());
        }
        if color_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, color_view, ptr::null());
        }
        (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
        (dfns.free_memory)(dev, rb_mem, ptr::null());
        (dfns.destroy_buffer)(dev, ib_gpu, ptr::null());
        (dfns.free_memory)(dev, ib_gpu_mem, ptr::null());
        (dfns.destroy_buffer)(dev, ib_upload, ptr::null());
        (dfns.free_memory)(dev, ib_upload_mem, ptr::null());
        (dfns.destroy_buffer)(dev, vb_gpu, ptr::null());
        (dfns.free_memory)(dev, vb_gpu_mem, ptr::null());
        (dfns.destroy_buffer)(dev, vb_upload, ptr::null());
        (dfns.free_memory)(dev, vb_upload_mem, ptr::null());
        (dfns.destroy_image)(dev, depth_img, ptr::null());
        (dfns.free_memory)(dev, depth_mem, ptr::null());
        (dfns.destroy_image)(dev, color_img, ptr::null());
        (dfns.free_memory)(dev, color_mem, ptr::null());
    }
    let _ = streaming.free_small_texture(small_tex.id, recorder);
    let _ = allocator.free_dma_buffer(rb_handle.id, recorder);
    let _ = allocator.release_placed(gpu_placed.id, 1, recorder);

    let (fb, readback_chunks) = exec_res?;
    let total_wall_time_us = wall_start.elapsed().as_micros().max(1) as u64;
    let (ref_fb, _ref_z, covered_pixels) = reference_3d_scene_with_mesh_rgba8(
        width, height, tex_w, tex_h, tex_rgba, vertices, indices,
    );
    let ssim = compute_ssim_rgba8(&fb, &ref_fb, width, height);
    let (diff_pixels, max_channel_diff) = diff_rgba8(&fb, &ref_fb);
    let depth_occlusion_inversions = check_depth_occlusion_inversions(&fb, &ref_fb, width, height);

    let fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&fb));
    let sha256_hex_val = sha256_hex(&fb);
    let ref_fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&ref_fb));
    let ref_sha256_hex = sha256_hex(&ref_fb);

    if let Some(rec) = recorder {
        let gpu_ms = (gpu_exec_time_us as f64 / 1000.0).max(0.05);
        rec.record_frame_sample(gpu_ms, total_wall_time_us, gpu_exec_time_us, 1, 0);
        rec.record_visual_hash(
            "vulkan_rdna2_3d_graphics",
            u64::from(frame_index),
            &fnv1a_64_hex,
        );
        let mut fields = BTreeMap::new();
        fields.insert("ssim".to_owned(), TelemetryValue::F64(ssim));
        fields.insert(
            "diff_pixels".to_owned(),
            TelemetryValue::U64(diff_pixels as u64),
        );
        fields.insert(
            "depth_occlusion_inversions".to_owned(),
            TelemetryValue::U64(depth_occlusion_inversions as u64),
        );
        fields.insert(
            "readback_chunks".to_owned(),
            TelemetryValue::U64(u64::from(readback_chunks)),
        );
        fields.insert(
            "gpu_exec_time_us".to_owned(),
            TelemetryValue::U64(gpu_exec_time_us),
        );
        fields.insert(
            "swapchain_format".to_owned(),
            TelemetryValue::Str(swapchain_format.as_str().to_owned()),
        );
        fields.insert(
            "swapchain_present_mode".to_owned(),
            TelemetryValue::Str(swapchain_present_mode.as_str().to_owned()),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "vulkan.rdna2_3d_graphics",
            Some(gpu_exec_time_us),
            format!(
                "Live 3D Graphics (1280x720 D32_SFLOAT): SSIM={ssim:.6} diff_px={diff_pixels} inversions={depth_occlusion_inversions} chunks={readback_chunks} gpu_us={gpu_exec_time_us}"
            ),
            fields,
        );
    }

    Ok(Graphics3dRunResult {
        width,
        height,
        texture_width: tex_w,
        texture_height: tex_h,
        vertex_count: vertices.len(),
        index_count: indices.len(),
        framebuffer_rgba8: fb,
        ssim,
        diff_pixels,
        max_channel_diff,
        depth_occlusion_inversions,
        covered_pixels,
        fnv1a_64_hex,
        sha256_hex: sha256_hex_val,
        ref_fnv1a_64_hex,
        ref_sha256_hex,
        readback_chunks,
        readback_chunk_bytes: chunk_bytes,
        small_tex_aligned_bytes: small_tex.aligned_bytes,
        small_tex_saved_alignment_bytes: small_tex.saved_alignment_bytes,
        observed_vendor_alignment_bytes: stream_stats.observed_vendor_alignment_bytes,
        effective_small_tex_alignment_bytes: stream_stats.effective_small_tex_alignment_bytes,
        gpu_exec_time_us,
        total_wall_time_us,
        swapchain_format,
        swapchain_present_mode,
        swapchain_vrr_supported,
        swapchain_hdr_supported,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_3d_scene_renders_intersecting_depth_layers_cleanly() {
        let tex = build_m4_3d_texture_rgba8(32, 32);
        let (fb, zbuf, covered) = reference_3d_scene_rgba8(320, 180, 32, 32, &tex);
        assert_eq!(fb.len(), 320 * 180 * 4);
        assert!(
            covered > 15_000,
            "expected substantial 3D coverage: {covered}"
        );

        // Left wing (Quad A cyan in front): B > R
        let left = (90 * 320 + 70) * 4;
        assert!(fb[left + 2] > fb[left], "expected cool cyan left wing");

        // Right wing (Quad B warm coral/gold in front): R > B
        let right = (90 * 320 + 250) * 4;
        assert!(fb[right] > fb[right + 2], "expected warm coral right wing");

        // Center (foreground emerald diamond at z ~ 1.35..1.50): closer than background planes
        let center_pidx = 90 * 320 + 160;
        let center = center_pidx * 4;
        assert!(
            zbuf[center_pidx] < 0.72,
            "expected foreground diamond depth"
        );
        assert!(
            fb[center + 1] > fb[center] && fb[center + 1] > fb[center + 2],
            "expected emerald foreground diamond at center"
        );
    }

    #[test]
    fn reference_3d_scene_handles_extreme_and_invalid_coordinates_without_overflow() {
        let tex = vec![255u8; 4 * 4 * 4];
        let clear = [0.1, 0.2, 0.3, 1.0];

        // Huge CCW triangle (Y-down: bottom-left -> bottom-right -> top) spanning > 1e8 pixels
        // in screen space (previously overflowed i64 at edge evaluation `(qx2 - qx1) * (cy - qy1)`),
        // yet cleanly covering the entire 16x16 view.
        let huge_ccw = [
            Vertex3d {
                clip_pos: [-1.0e8, 1.0e8, 0.5, 1.0],
                uv: [0.5, 0.5],
                color: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex3d {
                clip_pos: [1.0e8, 1.0e8, 0.5, 1.0],
                uv: [0.5, 0.5],
                color: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex3d {
                clip_pos: [0.0, -1.0e8, 0.5, 1.0],
                uv: [0.5, 0.5],
                color: [1.0, 0.0, 0.0, 1.0],
            },
        ];
        let (fb, _z, covered) = reference_3d_scene_with_clear_and_mesh_rgba8(
            16,
            16,
            clear,
            4,
            4,
            &tex,
            &huge_ccw,
            &[0, 1, 2],
        );
        assert_eq!(
            covered,
            16 * 16,
            "huge CCW triangle must cover viewport cleanly"
        );
        assert_eq!(&fb[0..4], &[255, 0, 0, 255]);

        // Degenerate, huge (> MAX_COORD_PX), zero-w, tiny-w, NaN, Inf, and out-of-bounds indices
        // must all skip cleanly without panicking and leave the clear color intact.
        let bad_verts = [
            Vertex3d {
                clip_pos: [1.0e25, -1.0e25, 0.5, 1.0],
                uv: [f32::NAN, f32::INFINITY],
                color: [1.0, 1.0, 1.0, 1.0],
            },
            Vertex3d {
                clip_pos: [1.0, 1.0, 0.5, 0.0],
                uv: [0.0, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
            },
            Vertex3d {
                clip_pos: [f32::NAN, 0.0, 0.5, 1.0],
                uv: [0.0, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
            },
            Vertex3d {
                clip_pos: [1.0, -1.0, 0.5, 1.0e-35],
                uv: [0.0, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
            },
        ];
        let (fb_bad, _z_bad, covered_bad) = reference_3d_scene_with_clear_and_mesh_rgba8(
            8,
            8,
            clear,
            0,
            0,
            &[],
            &bad_verts,
            &[0, 1, 2, 0, 2, 3, 0, 1, 99],
        );
        assert_eq!(covered_bad, 0);
        let exp_clear = [
            float_to_unorm8(clear[0]),
            float_to_unorm8(clear[1]),
            float_to_unorm8(clear[2]),
            float_to_unorm8(clear[3]),
        ];
        assert_eq!(&fb_bad[0..4], &exp_clear);
        assert_eq!(check_depth_occlusion_inversions(&fb_bad, &fb_bad, 2, 2), 0);
        assert_eq!(
            sample_texture_bilinear_repeat(&[], 0, 0, 0.5, 0.5),
            [0.0; 4]
        );
    }
}
