//! Stage 7 (`M6`) GPU-Driven Frustum + Hi-Z Depth Pyramid Occlusion Culling (`--m6-gpu-cull-hiz`).
//!
//! Vulkan-only (runs identically on Windows and Linux without D3D12 dependencies):
//! - **Pass 1 (Depth Pre-Pass + Occluders):** Renders foreground occluder walls, obelisk, and
//!   ground floor into a `1280x720 D32_SFLOAT` depth buffer.
//! - **Pass 2 (Compute Hi-Z Depth Pyramid Generation):** Copies `D32_SFLOAT` into mip 0 of an
//!   11-level `R32_SFLOAT` (`1280x720` -> `1x1`) Hi-Z pyramid and downsamples each level via a
//!   conservative `max` compute reduction (covering odd mip borders branchlessly) for standard
//!   `[0, 1]` Vulkan depth.
//! - **Pass 3 (Compute Frustum + Hi-Z Occlusion Culling):** Evaluates `288` instanced 3D objects
//!   across all 6 frustum planes and the conservative Hi-Z mip footprint, atomically compacting
//!   surviving instances into an output SSBO and writing `VkDrawIndexedIndirectCommand.instanceCount`.
//! - **Pass 4 (`vkCmdDrawIndexedIndirect` + Unculled Parity Check):** Renders occluders +
//!   surviving instances via `vkCmdDrawIndexedIndirect` into `1280x720 RGBA8` and compares
//!   pixel-for-pixel against an unculled reference draw of all `288` instances.

use crate::allocator::GpuResourceAllocator;
use crate::deferred_mrt::{create_view_2d, readback_host_vec, upload_host_slice};
use crate::hdr_post::SpirvBuilder;
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::render_graph::{
    DrawIndexedIndirectArgs, GraphAccessState, GraphVkFns, PassKind, PassResourceAccess,
    RenderGraph, VkBufferMemoryBarrier2, VkComputePipelineCreateInfo, VkDependencyInfo,
    VkDescriptorBufferInfo, VkDescriptorImageInfo, VkDescriptorPoolCreateInfo,
    VkDescriptorPoolSize, VkDescriptorSetAllocateInfo, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkImageMemoryBarrier2,
    VkWriteDescriptorSet, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    VK_ACCESS_2_TRANSFER_READ_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEPENDENCY_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use crate::vulkan::{
    VkBuffer, VkBufferImageCopy, VkClearColorValue, VkClearValue, VkCommandBuffer, VkFlags,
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
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL, VK_COMPARE_OP_LESS,
    VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT, VK_FALSE,
    VK_FORMAT_D32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
    VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_VIEW_TYPE_2D,
    VK_INDEX_TYPE_UINT16, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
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
    VK_VERTEX_INPUT_RATE_VERTEX,
};
use crate::vulkan_3d::{
    check_depth_occlusion_inversions, M4_3D_HEIGHT, M4_3D_READBACK_CHUNK_ROWS, M4_3D_WIDTH,
};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

const VK_FORMAT_R32_SFLOAT: u32 = 100;
const VK_IMAGE_USAGE_STORAGE_BIT: VkFlags = 0x0000_0008;
const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: u32 = 3;
const VK_IMAGE_LAYOUT_GENERAL: u32 = 1;
const VK_ACCESS_2_SHADER_STORAGE_READ_BIT: u64 = 0x0000_0002_0000_0000;
const VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT: u64 = 0x0000_0008;

const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_LOG2: u32 = 30;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_SMIN: u32 = 39;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_SCLAMP: u32 = 45;

/// Framebuffer width (`1280`).
pub const M6_HIZ_WIDTH: u32 = M4_3D_WIDTH;
/// Framebuffer height (`720`).
pub const M6_HIZ_HEIGHT: u32 = M4_3D_HEIGHT;
/// Number of mip levels in the `1280x720` -> `1x1` Hi-Z `R32_SFLOAT` pyramid.
pub const M6_HIZ_MIP_LEVELS: u32 = 11;
/// Total instanced 3D objects evaluated by Pass 3 GPU culling (`>= 256`).
pub const M6_HIZ_TOTAL_INSTANCES: usize = 288;

const HIZ_SKY_CLEAR: [f32; 4] = [0.56, 0.72, 0.88, 1.0];

/// 48-byte static occluder vertex (`pos`, `normal`, `color`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexOccluder3d {
    pub pos: [f32; 4],
    pub normal: [f32; 4],
    pub color: [f32; 4],
}

const _: () = assert!(size_of::<VertexOccluder3d>() == 48);

/// 32-byte unit cube vertex (`pos`, `normal`) used by instanced objects.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexInstanceCube3d {
    pub pos: [f32; 4],
    pub normal: [f32; 4],
}

const _: () = assert!(size_of::<VertexInstanceCube3d>() == 32);

/// 32-byte GPU instance descriptor (`center + half_xz`, `albedo + half_y`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstanceCullGpu {
    pub center_ext_xz: [f32; 4],
    pub color_ext_y: [f32; 4],
}

const _: () = assert!(size_of::<InstanceCullGpu>() == 32);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CullUniforms {
    col0: [f32; 4],
    col1: [f32; 4],
    col2: [f32; 4],
    col3: [f32; 4],
    screen_params: [u32; 4],
}

const _: () = assert!(size_of::<CullUniforms>() == 80);

/// Complete 3D occluders + 288-instance scene setup for `--m6-gpu-cull-hiz`.
#[derive(Debug, Clone)]
pub struct HizCullSceneData {
    pub occluder_verts: Vec<VertexOccluder3d>,
    pub occluder_indices: Vec<u16>,
    pub cube_verts: Vec<VertexInstanceCube3d>,
    pub cube_indices: Vec<u16>,
    pub instances: Vec<InstanceCullGpu>,
    pub uniforms: [f32; 16],
}

/// Complete live hardware metrics returned by [`execute_m6_gpu_cull_hiz`].
#[derive(Debug, Clone)]
pub struct M6GpuCullHizRunResult {
    pub width: u32,
    pub height: u32,
    pub hiz_mip_levels: u32,
    pub total_instances: u32,
    pub frustum_culled: u32,
    pub hiz_occluded: u32,
    pub surviving_drawn: u32,
    pub indirect_instance_count: u32,
    pub ssim_vs_unculled: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub depth_occlusion_inversions: usize,
    pub zero_visual_pop: bool,
    pub pass_count: usize,
    pub pass_order: Vec<String>,
    pub raw_barriers: usize,
    pub emitted_barriers: usize,
    pub coalesced_barriers: usize,
    pub readback_chunks: u32,
    pub readback_chunk_bytes: u64,
    pub gpu_us: u64,
    pub total_wall_time_us: u64,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub ref_sha256_hex: String,
    pub framebuffer_rgba8: Vec<u8>,
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn build_hiz_camera_vp(aspect: f32) -> [f32; 16] {
    let eye = [0.0f32, 1.90, -1.35];
    let target = [0.0f32, 0.30, 5.20];
    let up = [0.0f32, 1.0, 0.0];
    let f = normalize3(sub3(target, eye));
    let r = normalize3(cross3(up, f));
    let u = cross3(f, r);

    let fov_y = 54.0f32.to_radians();
    let fy = 1.0 / (fov_y * 0.5).tan();
    let fx = fy / aspect;
    let near = 0.25f32;
    let far = 40.0f32;
    let z_scale = far / (far - near);
    let z_bias = -(far * near) / (far - near);

    let tx = -dot3(r, eye);
    let ty = -dot3(u, eye);
    let tz = -dot3(f, eye);

    // Column-major Vulkan [0, 1] depth, -Y clip flip so +Y points up in the output image.
    [
        r[0] * fx,
        -u[0] * fy,
        f[0] * z_scale,
        f[0],
        r[1] * fx,
        -u[1] * fy,
        f[1] * z_scale,
        f[1],
        r[2] * fx,
        -u[2] * fy,
        f[2] * z_scale,
        f[2],
        tx * fx,
        -ty * fy,
        tz * z_scale + z_bias,
        tz,
    ]
}

fn push_box_occluder(
    verts: &mut Vec<VertexOccluder3d>,
    indices: &mut Vec<u16>,
    center: [f32; 3],
    half: [f32; 3],
    color: [f32; 3],
) {
    let [cx, cy, cz] = center;
    let [hx, hy, hz] = half;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        // Front (-Z)
        (
            [0.0, 0.0, -1.0],
            [
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
            ],
        ),
        // Back (+Z)
        (
            [0.0, 0.0, 1.0],
            [
                [cx + hx, cy - hy, cz + hz],
                [cx - hx, cy - hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
            ],
        ),
        // Left (-X)
        (
            [-1.0, 0.0, 0.0],
            [
                [cx - hx, cy - hy, cz + hz],
                [cx - hx, cy - hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz + hz],
            ],
        ),
        // Right (+X)
        (
            [1.0, 0.0, 0.0],
            [
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx + hx, cy + hy, cz - hz],
            ],
        ),
        // Top (+Y)
        (
            [0.0, 1.0, 0.0],
            [
                [cx - hx, cy + hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
        ),
        // Bottom (-Y)
        (
            [0.0, -1.0, 0.0],
            [
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz - hz],
                [cx - hx, cy - hy, cz - hz],
            ],
        ),
    ];

    for (n, corners) in faces {
        let base = verts.len() as u16;
        for c in corners {
            verts.push(VertexOccluder3d {
                pos: [c[0], c[1], c[2], 1.0],
                normal: [n[0], n[1], n[2], 0.0],
                color: [color[0], color[1], color[2], 1.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn build_unit_cube_mesh() -> (Vec<VertexInstanceCube3d>, Vec<u16>) {
    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, -1.0],
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
            ],
        ),
        (
            [0.0, 0.0, 1.0],
            [
                [1.0, -1.0, 1.0],
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-1.0, -1.0, 1.0],
                [-1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, 1.0, 1.0],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, -1.0],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [-1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, -1.0, -1.0],
            ],
        ),
    ];

    for (n, corners) in faces {
        let base = verts.len() as u16;
        for c in corners {
            verts.push(VertexInstanceCube3d {
                pos: [c[0], c[1], c[2], 1.0],
                normal: [n[0], n[1], n[2], 0.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (verts, indices)
}

/// Builds the deterministic 3D scene (`3` foreground occluder walls/pillars + floor + `288`
/// instanced 3D objects split across visible, Hi-Z occluded, and frustum-culled zones).
#[must_use]
pub fn build_m6_hiz_scene() -> HizCullSceneData {
    let mut occluder_verts = Vec::new();
    let mut occluder_indices = Vec::new();

    // Ground slab
    push_box_occluder(
        &mut occluder_verts,
        &mut occluder_indices,
        [0.0, -1.05, 8.0],
        [14.0, 0.25, 11.0],
        [0.42, 0.45, 0.50],
    );
    // Left foreground slate occluder bunker wall
    push_box_occluder(
        &mut occluder_verts,
        &mut occluder_indices,
        [-1.75, 0.35, 2.25],
        [1.15, 1.15, 0.22],
        [0.24, 0.33, 0.44],
    );
    // Right foreground terracotta occluder bunker wall
    push_box_occluder(
        &mut occluder_verts,
        &mut occluder_indices,
        [1.75, 0.35, 2.25],
        [1.15, 1.15, 0.22],
        [0.48, 0.32, 0.28],
    );
    // Center tall sandstone occluder obelisk
    push_box_occluder(
        &mut occluder_verts,
        &mut occluder_indices,
        [0.0, 0.55, 1.95],
        [0.45, 1.35, 0.22],
        [0.52, 0.48, 0.38],
    );

    let (cube_verts, cube_indices) = build_unit_cube_mesh();
    let mut instances = Vec::with_capacity(M6_HIZ_TOTAL_INSTANCES);

    // 1) 40 visible foreground cubes in front of the occluder walls (emerald & gold).
    for i in 0..40usize {
        let col = (i % 10) as f32;
        let row = (i / 10) as f32;
        let x = -2.25 + col * 0.50;
        let z = 0.55 + row * 0.28;
        let y = -0.62 + ((i % 3) as f32) * 0.16;
        let color = if i % 2 == 0 {
            [0.16, 0.78, 0.48]
        } else {
            [0.92, 0.72, 0.20]
        };
        instances.push(InstanceCullGpu {
            center_ext_xz: [x, y, z, 0.13],
            color_ext_y: [color[0], color[1], color[2], 0.16],
        });
    }

    // 2) 56 visible sky towers & elevated beacons rising above the occluder walls (cyan & coral).
    for i in 0..56usize {
        let col = (i % 14) as f32;
        let row = (i / 14) as f32;
        let x = -3.25 + col * 0.50;
        let z = 3.80 + row * 1.15;
        let y = 1.95 + ((i % 4) as f32) * 0.22;
        let color = if i % 3 == 0 {
            [0.18, 0.72, 0.92]
        } else if i % 3 == 1 {
            [0.92, 0.42, 0.32]
        } else {
            [0.65, 0.52, 0.94]
        };
        instances.push(InstanceCullGpu {
            center_ext_xz: [x, y, z, 0.15],
            color_ext_y: [color[0], color[1], color[2], 0.34],
        });
    }

    // 3) 112 Hi-Z occluded instances tucked behind Left (56) and Right (56) occluder walls.
    for side in 0..2usize {
        let x_base = if side == 0 { -2.45 } else { 1.05 };
        for i in 0..56usize {
            let col = (i % 7) as f32;
            let row = (i / 7) as f32;
            let x = x_base + col * 0.23;
            let y = -0.35 + (row % 4.0) * 0.28;
            let z = 3.60 + (row / 4.0).floor() * 1.25;
            instances.push(InstanceCullGpu {
                center_ext_xz: [x, y, z, 0.12],
                color_ext_y: [0.95, 0.20, 0.55, 0.14],
            });
        }
    }

    // 4) 80 frustum-culled instances strictly outside the view frustum.
    for i in 0..40usize {
        let sign = if i % 2 == 0 { -1.0 } else { 1.0 };
        let x = sign * (10.5 + ((i / 2) % 5) as f32 * 0.8);
        let z = 2.5 + ((i / 10) as f32) * 1.2;
        instances.push(InstanceCullGpu {
            center_ext_xz: [x, 0.25, z, 0.20],
            color_ext_y: [0.50, 0.50, 0.50, 0.20],
        });
    }
    for i in 0..20usize {
        // Behind camera near plane
        let x = -3.0 + (i as f32) * 0.32;
        instances.push(InstanceCullGpu {
            center_ext_xz: [x, 0.5, -5.0 - (i as f32) * 0.2, 0.18],
            color_ext_y: [0.40, 0.40, 0.40, 0.18],
        });
    }
    for i in 0..20usize {
        // Beyond far plane
        let x = -3.0 + (i as f32) * 0.32;
        instances.push(InstanceCullGpu {
            center_ext_xz: [x, 0.5, 48.0 + (i as f32) * 0.5, 0.22],
            color_ext_y: [0.40, 0.40, 0.40, 0.22],
        });
    }

    assert_eq!(instances.len(), M6_HIZ_TOTAL_INSTANCES);

    HizCullSceneData {
        occluder_verts,
        occluder_indices,
        cube_verts,
        cube_indices,
        instances,
        uniforms: build_hiz_camera_vp((M6_HIZ_WIDTH as f32) / (M6_HIZ_HEIGHT as f32)),
    }
}

fn emit_vp_mul(s: &mut SpirvBuilder, t_f32: u32, t_v4: u32, cols: [u32; 4], world_pos: u32) -> u32 {
    let [col0, col1, col2, col3] = cols;
    let x = s.id();
    let y = s.id();
    let z = s.id();
    let w = s.id();
    s.emit(81, &[t_f32, x, world_pos, 0]);
    s.emit(81, &[t_f32, y, world_pos, 1]);
    s.emit(81, &[t_f32, z, world_pos, 2]);
    s.emit(81, &[t_f32, w, world_pos, 3]);
    let t0 = s.id();
    let t1 = s.id();
    let t2 = s.id();
    let t3 = s.id();
    s.emit(142, &[t_v4, t0, col0, x]); // VectorTimesScalar
    s.emit(142, &[t_v4, t1, col1, y]);
    s.emit(142, &[t_v4, t2, col2, z]);
    s.emit(142, &[t_v4, t3, col3, w]);
    let s01 = s.id();
    let s23 = s.id();
    let clip = s.id();
    s.emit(129, &[t_v4, s01, t0, t1]); // FAdd
    s.emit(129, &[t_v4, s23, t2, t3]);
    s.emit(129, &[t_v4, clip, s01, s23]);
    clip
}

/// Builds static occluder Vertex SPIR-V 1.5 shader (`VertexOccluder3d` -> `gl_Position`, `normal`, `color`).
#[must_use]
pub fn build_m6_hiz_occluder_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let ubo_var = s.id();
    let in_pos = s.id();
    let in_norm = s.id();
    let in_col = s.id();
    let gl_pos = s.id();
    let out_norm = s.id();
    let out_col = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_u32 = s.id();
    let t_v4 = s.id();
    let t_v4u = s.id();
    let t_ubo = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        0,
        main_id,
        "main",
        &[in_pos, in_norm, in_col, gl_pos, out_norm, out_col],
    );

    s.emit(71, &[t_ubo, 2]);
    for idx in 0..5u32 {
        s.emit(72, &[t_ubo, idx, 35, idx * 16]);
    }
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);
    s.emit(71, &[gl_pos, 11, 0]);
    s.emit(71, &[in_pos, 30, 0]);
    s.emit(71, &[in_norm, 30, 1]);
    s.emit(71, &[in_col, 30, 2]);
    s.emit(71, &[out_norm, 30, 0]);
    s.emit(71, &[out_col, 30, 1]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(30, &[t_ubo, t_v4, t_v4, t_v4, t_v4, t_v4u]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

    let c0 = s.id();
    let c1 = s.id();
    let c2 = s.id();
    let c3 = s.id();
    s.emit(43, &[t_u32, c0, 0]);
    s.emit(43, &[t_u32, c1, 1]);
    s.emit(43, &[t_u32, c2, 2]);
    s.emit(43, &[t_u32, c3, 3]);

    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_in_v4, in_pos, 1]);
    s.emit(59, &[t_ptr_in_v4, in_norm, 1]);
    s.emit(59, &[t_ptr_in_v4, in_col, 1]);
    s.emit(59, &[t_ptr_out_v4, gl_pos, 3]);
    s.emit(59, &[t_ptr_out_v4, out_norm, 3]);
    s.emit(59, &[t_ptr_out_v4, out_col, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let mut cols = [0u32; 4];
    for (i, cid) in [c0, c1, c2, c3].iter().enumerate() {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4, p, ubo_var, *cid]);
        s.emit(61, &[t_v4, v, p]);
        cols[i] = v;
    }

    let pos = s.id();
    let norm = s.id();
    let col = s.id();
    s.emit(61, &[t_v4, pos, in_pos]);
    s.emit(61, &[t_v4, norm, in_norm]);
    s.emit(61, &[t_v4, col, in_col]);
    let clip = emit_vp_mul(&mut s, t_f32, t_v4, cols, pos);
    s.emit(62, &[gl_pos, clip]);
    s.emit(62, &[out_norm, norm]);
    s.emit(62, &[out_col, col]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds instanced 3D object Vertex SPIR-V 1.5 shader reading `InstanceCullGpu[gl_InstanceIndex]`.
#[must_use]
pub fn build_m6_hiz_instanced_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let ubo_var = s.id();
    let ssbo_var = s.id();
    let in_pos = s.id();
    let in_norm = s.id();
    let gl_inst = s.id();
    let gl_pos = s.id();
    let out_norm = s.id();
    let out_col = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_v3 = s.id();
    let t_v4 = s.id();
    let t_v4u = s.id();
    let t_ubo = s.id();
    let t_inst = s.id();
    let t_rt_inst = s.id();
    let t_ssbo = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();
    let t_ptr_ssbo = s.id();
    let t_ptr_ssbo_v4 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_in_i32 = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        0,
        main_id,
        "main",
        &[in_pos, in_norm, gl_inst, gl_pos, out_norm, out_col],
    );

    s.emit(71, &[t_ubo, 2]);
    for idx in 0..5u32 {
        s.emit(72, &[t_ubo, idx, 35, idx * 16]);
    }
    s.emit(72, &[t_inst, 0, 35, 0]);
    s.emit(72, &[t_inst, 1, 35, 16]);
    s.emit(71, &[t_rt_inst, 6, 32]);
    s.emit(71, &[t_ssbo, 2]);
    s.emit(72, &[t_ssbo, 0, 35, 0]);
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);
    s.emit(71, &[ssbo_var, 34, 0]);
    s.emit(71, &[ssbo_var, 33, 1]);
    s.emit(71, &[ssbo_var, 24]); // NonWritable

    s.emit(71, &[gl_pos, 11, 0]);
    s.emit(71, &[gl_inst, 11, 43]); // BuiltIn InstanceIndex
    s.emit(71, &[in_pos, 30, 0]);
    s.emit(71, &[in_norm, 30, 1]);
    s.emit(71, &[out_norm, 30, 0]);
    s.emit(71, &[out_col, 30, 1]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(23, &[t_v3, t_f32, 3]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(30, &[t_ubo, t_v4, t_v4, t_v4, t_v4, t_v4u]);
    s.emit(30, &[t_inst, t_v4, t_v4]);
    s.emit(29, &[t_rt_inst, t_inst]);
    s.emit(30, &[t_ssbo, t_rt_inst]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4]);
    s.emit(32, &[t_ptr_ssbo, 12, t_ssbo]);
    s.emit(32, &[t_ptr_ssbo_v4, 12, t_v4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_in_i32, 1, t_i32]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

    let c0 = s.id();
    let c1 = s.id();
    let c2 = s.id();
    let c3 = s.id();
    let f1 = s.id();
    s.emit(43, &[t_u32, c0, 0]);
    s.emit(43, &[t_u32, c1, 1]);
    s.emit(43, &[t_u32, c2, 2]);
    s.emit(43, &[t_u32, c3, 3]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);

    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_ssbo, ssbo_var, 12]);
    s.emit(59, &[t_ptr_in_v4, in_pos, 1]);
    s.emit(59, &[t_ptr_in_v4, in_norm, 1]);
    s.emit(59, &[t_ptr_in_i32, gl_inst, 1]);
    s.emit(59, &[t_ptr_out_v4, gl_pos, 3]);
    s.emit(59, &[t_ptr_out_v4, out_norm, 3]);
    s.emit(59, &[t_ptr_out_v4, out_col, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let mut cols = [0u32; 4];
    for (i, cid) in [c0, c1, c2, c3].iter().enumerate() {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4, p, ubo_var, *cid]);
        s.emit(61, &[t_v4, v, p]);
        cols[i] = v;
    }

    let inst_i = s.id();
    s.emit(61, &[t_i32, inst_i, gl_inst]);
    let p_ce = s.id();
    let p_col = s.id();
    let ce = s.id();
    let col_ext = s.id();
    s.emit(65, &[t_ptr_ssbo_v4, p_ce, ssbo_var, c0, inst_i, c0]);
    s.emit(65, &[t_ptr_ssbo_v4, p_col, ssbo_var, c0, inst_i, c1]);
    s.emit(61, &[t_v4, ce, p_ce]);
    s.emit(61, &[t_v4, col_ext, p_col]);

    let local_p = s.id();
    let local_n = s.id();
    s.emit(61, &[t_v4, local_p, in_pos]);
    s.emit(61, &[t_v4, local_n, in_norm]);

    let cx = s.id();
    let cy = s.id();
    let cz = s.id();
    let hxz = s.id();
    let hy = s.id();
    s.emit(81, &[t_f32, cx, ce, 0]);
    s.emit(81, &[t_f32, cy, ce, 1]);
    s.emit(81, &[t_f32, cz, ce, 2]);
    s.emit(81, &[t_f32, hxz, ce, 3]);
    s.emit(81, &[t_f32, hy, col_ext, 3]);

    let px = s.id();
    let py = s.id();
    let pz = s.id();
    s.emit(81, &[t_f32, px, local_p, 0]);
    s.emit(81, &[t_f32, py, local_p, 1]);
    s.emit(81, &[t_f32, pz, local_p, 2]);

    let sx = s.id();
    let sy = s.id();
    let sz = s.id();
    s.emit(133, &[t_f32, sx, px, hxz]); // FMul
    s.emit(133, &[t_f32, sy, py, hy]);
    s.emit(133, &[t_f32, sz, pz, hxz]);

    let wx = s.id();
    let wy = s.id();
    let wz = s.id();
    s.emit(129, &[t_f32, wx, cx, sx]); // FAdd
    s.emit(129, &[t_f32, wy, cy, sy]);
    s.emit(129, &[t_f32, wz, cz, sz]);

    let world = s.id();
    s.emit(80, &[t_v4, world, wx, wy, wz, f1]);
    let clip = emit_vp_mul(&mut s, t_f32, t_v4, cols, world);

    let r = s.id();
    let g = s.id();
    let b = s.id();
    let out_c = s.id();
    s.emit(81, &[t_f32, r, col_ext, 0]);
    s.emit(81, &[t_f32, g, col_ext, 1]);
    s.emit(81, &[t_f32, b, col_ext, 2]);
    s.emit(80, &[t_v4, out_c, r, g, b, f1]);

    s.emit(62, &[gl_pos, clip]);
    s.emit(62, &[out_norm, local_n]);
    s.emit(62, &[out_col, out_c]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 4 lit Fragment SPIR-V 1.5 shader shared by occluders and instanced objects.
#[must_use]
pub fn build_m6_hiz_lit_frag_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let in_norm = s.id();
    let in_col = s.id();
    let out_col = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v3 = s.id();
    let t_v4 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(4, main_id, "main", &[in_norm, in_col, out_col]);
    s.emit(16, &[main_id, 7]); // OriginUpperLeft
    s.emit(71, &[in_norm, 30, 0]);
    s.emit(71, &[in_col, 30, 1]);
    s.emit(71, &[out_col, 30, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3, t_f32, 3]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

    let mk_f = |s: &mut SpirvBuilder, v: f32| {
        let id = s.id();
        s.emit(43, &[t_f32, id, v.to_bits()]);
        id
    };
    let f0 = mk_f(&mut s, 0.0);
    let f1 = mk_f(&mut s, 1.0);
    let f_amb = mk_f(&mut s, 0.28);
    let f_hemi = mk_f(&mut s, 0.10);
    let f_sun = mk_f(&mut s, 0.72);
    let f_tiny = mk_f(&mut s, 1e-6);
    let lx = mk_f(&mut s, 0.448);
    let ly = mk_f(&mut s, 0.796);
    let lz = mk_f(&mut s, -0.405);
    let ldir = s.id();
    s.emit(44, &[t_v3, ldir, lx, ly, lz]);

    s.emit(59, &[t_ptr_in_v4, in_norm, 1]);
    s.emit(59, &[t_ptr_in_v4, in_col, 1]);
    s.emit(59, &[t_ptr_out_v4, out_col, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let n4 = s.id();
    let c4 = s.id();
    s.emit(61, &[t_v4, n4, in_norm]);
    s.emit(61, &[t_v4, c4, in_col]);

    let n3 = s.id();
    let c3 = s.id();
    s.emit(79, &[t_v3, n3, n4, n4, 0, 1, 2]);
    s.emit(79, &[t_v3, c3, c4, c4, 0, 1, 2]);

    let nn = s.id();
    let nn_safe = s.id();
    let inv_len = s.id();
    let n_unit = s.id();
    s.emit(148, &[t_f32, nn, n3, n3]);
    s.emit(12, &[t_f32, nn_safe, glsl, GLSL_FMAX, nn, f_tiny]);
    s.emit(12, &[t_f32, inv_len, glsl, GLSL_INVERSE_SQRT, nn_safe]);
    s.emit(142, &[t_v3, n_unit, n3, inv_len]);

    let ndotl_raw = s.id();
    let ndotl = s.id();
    s.emit(148, &[t_f32, ndotl_raw, n_unit, ldir]);
    s.emit(12, &[t_f32, ndotl, glsl, GLSL_FMAX, ndotl_raw, f0]);

    let ny = s.id();
    let ny_pos = s.id();
    let hemi = s.id();
    let amb = s.id();
    s.emit(81, &[t_f32, ny, n_unit, 1]);
    s.emit(12, &[t_f32, ny_pos, glsl, GLSL_FMAX, ny, f0]);
    s.emit(133, &[t_f32, hemi, ny_pos, f_hemi]);
    s.emit(129, &[t_f32, amb, f_amb, hemi]);

    let sun_term = s.id();
    let light = s.id();
    let lit = s.id();
    let clamped = s.id();
    s.emit(133, &[t_f32, sun_term, ndotl, f_sun]);
    s.emit(129, &[t_f32, light, amb, sun_term]);
    s.emit(142, &[t_v3, lit, c3, light]);
    let v0 = s.id();
    let v1 = s.id();
    s.emit(80, &[t_v3, v0, f0, f0, f0]);
    s.emit(80, &[t_v3, v1, f1, f1, f1]);
    s.emit(12, &[t_v3, clamped, glsl, GLSL_FCLAMP, lit, v0, v1]);

    let r = s.id();
    let g = s.id();
    let b = s.id();
    let final_c = s.id();
    s.emit(81, &[t_f32, r, clamped, 0]);
    s.emit(81, &[t_f32, g, clamped, 1]);
    s.emit(81, &[t_f32, b, clamped, 2]);
    s.emit(80, &[t_v4, final_c, r, g, b, f1]);
    s.emit(62, &[out_col, final_c]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 2a Compute SPIR-V 1.5 shader copying `D32_SFLOAT` (`binding 0`) into Hi-Z mip 0 `R32_SFLOAT` (`binding 1`).
#[must_use]
pub fn build_m6_hiz_copy_depth_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let gl_gid = s.id();
    let push_var = s.id();
    let src_var = s.id();
    let dst_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v3u = s.id();
    let t_v4u = s.id();
    let t_v2i = s.id();
    let t_v4f = s.id();
    let t_push = s.id();
    let t_sampled_img = s.id();
    let t_storage_img = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_push = s.id();
    let t_ptr_push_v4u = s.id();
    let t_ptr_sampled = s.id();
    let t_ptr_storage = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(16, &[main_id, 17, 8, 8, 1]);

    s.emit(71, &[gl_gid, 11, 28]);
    s.emit(71, &[t_push, 2]);
    s.emit(72, &[t_push, 0, 35, 0]);
    s.emit(71, &[src_var, 34, 0]);
    s.emit(71, &[src_var, 33, 0]);
    s.emit(71, &[dst_var, 34, 0]);
    s.emit(71, &[dst_var, 33, 1]);
    s.emit(71, &[dst_var, 25]); // NonReadable

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(23, &[t_v2i, t_i32, 2]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(30, &[t_push, t_v4u]);
    s.emit(25, &[t_sampled_img, t_f32, 1, 0, 0, 0, 1, 0]); // 2D sampled Unknown
    s.emit(25, &[t_storage_img, t_f32, 1, 0, 0, 0, 2, 3]); // 2D storage R32f

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_push, 9, t_push]);
    s.emit(32, &[t_ptr_push_v4u, 9, t_v4u]);
    s.emit(32, &[t_ptr_sampled, 0, t_sampled_img]);
    s.emit(32, &[t_ptr_storage, 0, t_storage_img]);

    let c0_u = s.id();
    let c0_i = s.id();
    let f0 = s.id();
    let f1 = s.id();
    s.emit(43, &[t_u32, c0_u, 0]);
    s.emit(43, &[t_i32, c0_i, 0]);
    s.emit(43, &[t_f32, f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_push, push_var, 9]);
    s.emit(59, &[t_ptr_sampled, src_var, 0]);
    s.emit(59, &[t_ptr_storage, dst_var, 0]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let work_lbl = s.id();
    let done_lbl = s.id();
    s.emit(248, &[entry_lbl]);

    let gid = s.id();
    let gx = s.id();
    let gy = s.id();
    s.emit(61, &[t_v3u, gid, gl_gid]);
    s.emit(81, &[t_u32, gx, gid, 0]);
    s.emit(81, &[t_u32, gy, gid, 1]);

    let p_pc = s.id();
    let pc = s.id();
    let w_u = s.id();
    let h_u = s.id();
    s.emit(65, &[t_ptr_push_v4u, p_pc, push_var, c0_u]);
    s.emit(61, &[t_v4u, pc, p_pc]);
    s.emit(81, &[t_u32, w_u, pc, 0]);
    s.emit(81, &[t_u32, h_u, pc, 1]);

    let ok_x = s.id();
    let ok_y = s.id();
    let in_b = s.id();
    s.emit(176, &[t_bool, ok_x, gx, w_u]);
    s.emit(176, &[t_bool, ok_y, gy, h_u]);
    s.emit(167, &[t_bool, in_b, ok_x, ok_y]);
    s.emit(247, &[done_lbl, 0]);
    s.emit(250, &[in_b, work_lbl, done_lbl]);

    s.emit(248, &[work_lbl]);
    let ix = s.id();
    let iy = s.id();
    let coord = s.id();
    s.emit(124, &[t_i32, ix, gx]);
    s.emit(124, &[t_i32, iy, gy]);
    s.emit(80, &[t_v2i, coord, ix, iy]);

    let src_val = s.id();
    let dst_val = s.id();
    let fetched = s.id();
    let depth_f = s.id();
    let out_v4 = s.id();
    s.emit(61, &[t_sampled_img, src_val, src_var]);
    s.emit(61, &[t_storage_img, dst_val, dst_var]);
    s.emit(95, &[t_v4f, fetched, src_val, coord, 0x2, c0_i]); // OpImageFetch Lod 0
    s.emit(81, &[t_f32, depth_f, fetched, 0]);
    s.emit(80, &[t_v4f, out_v4, depth_f, f0, f0, f1]);
    s.emit(99, &[dst_val, coord, out_v4]);
    s.emit(249, &[done_lbl]);

    s.emit(248, &[done_lbl]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 2b Compute SPIR-V 1.5 shader downsampling Hi-Z mip `k-1` (`binding 0`) into mip `k` (`binding 1`)
/// using conservative `max` reduction across `2x2` plus odd-border columns/rows.
#[must_use]
pub fn build_m6_hiz_downsample_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_gid = s.id();
    let push_var = s.id();
    let src_var = s.id();
    let dst_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v3u = s.id();
    let t_v4u = s.id();
    let t_v2i = s.id();
    let t_v4f = s.id();
    let t_push = s.id();
    let t_sampled_img = s.id();
    let t_storage_img = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_push = s.id();
    let t_ptr_push_v4u = s.id();
    let t_ptr_sampled = s.id();
    let t_ptr_storage = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(16, &[main_id, 17, 8, 8, 1]);

    s.emit(71, &[gl_gid, 11, 28]);
    s.emit(71, &[t_push, 2]);
    s.emit(72, &[t_push, 0, 35, 0]);
    s.emit(71, &[src_var, 34, 0]);
    s.emit(71, &[src_var, 33, 0]);
    s.emit(71, &[dst_var, 34, 0]);
    s.emit(71, &[dst_var, 33, 1]);
    s.emit(71, &[dst_var, 25]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(23, &[t_v2i, t_i32, 2]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(30, &[t_push, t_v4u]);
    s.emit(25, &[t_sampled_img, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(25, &[t_storage_img, t_f32, 1, 0, 0, 0, 2, 3]);

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_push, 9, t_push]);
    s.emit(32, &[t_ptr_push_v4u, 9, t_v4u]);
    s.emit(32, &[t_ptr_sampled, 0, t_sampled_img]);
    s.emit(32, &[t_ptr_storage, 0, t_storage_img]);

    let c0_u = s.id();
    let c0_i = s.id();
    let c1_i = s.id();
    let c2_i = s.id();
    let f0 = s.id();
    let f1 = s.id();
    s.emit(43, &[t_u32, c0_u, 0]);
    s.emit(43, &[t_i32, c0_i, 0]);
    s.emit(43, &[t_i32, c1_i, 1]);
    s.emit(43, &[t_i32, c2_i, 2]);
    s.emit(43, &[t_f32, f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_push, push_var, 9]);
    s.emit(59, &[t_ptr_sampled, src_var, 0]);
    s.emit(59, &[t_ptr_storage, dst_var, 0]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let work_lbl = s.id();
    let done_lbl = s.id();
    s.emit(248, &[entry_lbl]);

    let gid = s.id();
    let gx = s.id();
    let gy = s.id();
    s.emit(61, &[t_v3u, gid, gl_gid]);
    s.emit(81, &[t_u32, gx, gid, 0]);
    s.emit(81, &[t_u32, gy, gid, 1]);

    let p_pc = s.id();
    let pc = s.id();
    let src_wu = s.id();
    let src_hu = s.id();
    let dst_wu = s.id();
    let dst_hu = s.id();
    s.emit(65, &[t_ptr_push_v4u, p_pc, push_var, c0_u]);
    s.emit(61, &[t_v4u, pc, p_pc]);
    s.emit(81, &[t_u32, src_wu, pc, 0]);
    s.emit(81, &[t_u32, src_hu, pc, 1]);
    s.emit(81, &[t_u32, dst_wu, pc, 2]);
    s.emit(81, &[t_u32, dst_hu, pc, 3]);

    let ok_x = s.id();
    let ok_y = s.id();
    let in_b = s.id();
    s.emit(176, &[t_bool, ok_x, gx, dst_wu]);
    s.emit(176, &[t_bool, ok_y, gy, dst_hu]);
    s.emit(167, &[t_bool, in_b, ok_x, ok_y]);
    s.emit(247, &[done_lbl, 0]);
    s.emit(250, &[in_b, work_lbl, done_lbl]);

    s.emit(248, &[work_lbl]);
    let src_wi = s.id();
    let src_hi = s.id();
    let dst_wi = s.id();
    let dst_hi = s.id();
    let ix = s.id();
    let iy = s.id();
    s.emit(124, &[t_i32, src_wi, src_wu]);
    s.emit(124, &[t_i32, src_hi, src_hu]);
    s.emit(124, &[t_i32, dst_wi, dst_wu]);
    s.emit(124, &[t_i32, dst_hi, dst_hu]);
    s.emit(124, &[t_i32, ix, gx]);
    s.emit(124, &[t_i32, iy, gy]);

    let max_x = s.id();
    let max_y = s.id();
    s.emit(130, &[t_i32, max_x, src_wi, c1_i]); // ISub
    s.emit(130, &[t_i32, max_y, src_hi, c1_i]);

    let sx0_raw = s.id();
    let sy0_raw = s.id();
    let sx1_raw = s.id();
    let sy1_raw = s.id();
    let sx2_raw = s.id();
    let sy2_raw = s.id();
    s.emit(132, &[t_i32, sx0_raw, ix, c2_i]); // IMul
    s.emit(132, &[t_i32, sy0_raw, iy, c2_i]);
    s.emit(128, &[t_i32, sx1_raw, sx0_raw, c1_i]); // IAdd
    s.emit(128, &[t_i32, sy1_raw, sy0_raw, c1_i]);
    s.emit(128, &[t_i32, sx2_raw, sx0_raw, c2_i]);
    s.emit(128, &[t_i32, sy2_raw, sy0_raw, c2_i]);

    let sx0 = s.id();
    let sy0 = s.id();
    let sx1 = s.id();
    let sy1 = s.id();
    let sx2 = s.id();
    let sy2 = s.id();
    s.emit(12, &[t_i32, sx0, glsl, GLSL_SMIN, sx0_raw, max_x]);
    s.emit(12, &[t_i32, sy0, glsl, GLSL_SMIN, sy0_raw, max_y]);
    s.emit(12, &[t_i32, sx1, glsl, GLSL_SMIN, sx1_raw, max_x]);
    s.emit(12, &[t_i32, sy1, glsl, GLSL_SMIN, sy1_raw, max_y]);
    s.emit(12, &[t_i32, sx2, glsl, GLSL_SMIN, sx2_raw, max_x]);
    s.emit(12, &[t_i32, sy2, glsl, GLSL_SMIN, sy2_raw, max_y]);

    let last_x_i = s.id();
    let last_y_i = s.id();
    let is_last_x = s.id();
    let is_last_y = s.id();
    let extra_x = s.id();
    let extra_y = s.id();
    s.emit(130, &[t_i32, last_x_i, dst_wi, c1_i]);
    s.emit(130, &[t_i32, last_y_i, dst_hi, c1_i]);
    s.emit(170, &[t_bool, is_last_x, ix, last_x_i]); // IEqual
    s.emit(170, &[t_bool, is_last_y, iy, last_y_i]);
    s.emit(169, &[t_i32, extra_x, is_last_x, sx2, sx1]); // OpSelect
    s.emit(169, &[t_i32, extra_y, is_last_y, sy2, sy1]);

    let src_val = s.id();
    let dst_val = s.id();
    s.emit(61, &[t_sampled_img, src_val, src_var]);
    s.emit(61, &[t_storage_img, dst_val, dst_var]);

    let mut fetch_depth = |x_id: u32, y_id: u32| -> u32 {
        let c = s.id();
        let f = s.id();
        let d = s.id();
        s.emit(80, &[t_v2i, c, x_id, y_id]);
        s.emit(95, &[t_v4f, f, src_val, c, 0x2, c0_i]);
        s.emit(81, &[t_f32, d, f, 0]);
        d
    };

    let d00 = fetch_depth(sx0, sy0);
    let d10 = fetch_depth(sx1, sy0);
    let d01 = fetch_depth(sx0, sy1);
    let d11 = fetch_depth(sx1, sy1);
    let d20 = fetch_depth(extra_x, sy0);
    let d21 = fetch_depth(extra_x, sy1);
    let d02 = fetch_depth(sx0, extra_y);
    let d12 = fetch_depth(sx1, extra_y);
    let d22 = fetch_depth(extra_x, extra_y);

    let mut fmax = |a: u32, b: u32| -> u32 {
        let r = s.id();
        s.emit(12, &[t_f32, r, glsl, GLSL_FMAX, a, b]);
        r
    };
    let m0 = fmax(d00, d10);
    let m1 = fmax(d01, d11);
    let m2 = fmax(m0, m1);
    let m3 = fmax(d20, d21);
    let m4 = fmax(d02, d12);
    let m5 = fmax(m3, m4);
    let m6 = fmax(m2, m5);
    let m_all = fmax(m6, d22);

    let dst_coord = s.id();
    let out_v4 = s.id();
    s.emit(80, &[t_v2i, dst_coord, ix, iy]);
    s.emit(80, &[t_v4f, out_v4, m_all, f0, f0, f1]);
    s.emit(99, &[dst_val, dst_coord, out_v4]);
    s.emit(249, &[done_lbl]);

    s.emit(248, &[done_lbl]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 3 Compute SPIR-V 1.5 shader performing 6-plane frustum culling + conservative Hi-Z
/// occlusion culling + atomic compaction into `CulledInstances` & `VkDrawIndexedIndirectCommand`.
#[must_use]
pub fn build_m6_hiz_cull_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_gid = s.id();

    let ubo_var = s.id(); // binding 0: CullUniforms
    let all_var = s.id(); // binding 1: AllInstances (readonly)
    let culled_var = s.id(); // binding 2: CulledInstances
    let ind_var = s.id(); // binding 3: IndirectCmd ([u32; 8])
    let stats_var = s.id(); // binding 4: CullStats ([u32; 4])
    let hiz_var = s.id(); // binding 5: hiz_pyramid (sampled 2D image)

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v3u = s.id();
    let t_v4u = s.id();
    let t_v2i = s.id();
    let t_v4f = s.id();
    let t_ubo = s.id();
    let t_inst = s.id();
    let t_rt_inst = s.id();
    let t_ssbo_inst = s.id();
    let t_rt_u32 = s.id();
    let t_ssbo_u32 = s.id();
    let t_sampled_img = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_ubo_v4u = s.id();
    let t_ptr_ssbo_inst = s.id();
    let t_ptr_ssbo_v4f = s.id();
    let t_ptr_ssbo_u32_buf = s.id();
    let t_ptr_ssbo_u32 = s.id();
    let t_ptr_sampled = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(16, &[main_id, 17, 64, 1, 1]);

    s.emit(71, &[gl_gid, 11, 28]);
    s.emit(71, &[t_ubo, 2]);
    for idx in 0..5u32 {
        s.emit(72, &[t_ubo, idx, 35, idx * 16]);
    }
    s.emit(72, &[t_inst, 0, 35, 0]);
    s.emit(72, &[t_inst, 1, 35, 16]);
    s.emit(71, &[t_rt_inst, 6, 32]);
    s.emit(71, &[t_ssbo_inst, 2]);
    s.emit(72, &[t_ssbo_inst, 0, 35, 0]);
    s.emit(71, &[t_rt_u32, 6, 4]);
    s.emit(71, &[t_ssbo_u32, 2]);
    s.emit(72, &[t_ssbo_u32, 0, 35, 0]);

    for (var, b) in [
        (ubo_var, 0u32),
        (all_var, 1),
        (culled_var, 2),
        (ind_var, 3),
        (stats_var, 4),
        (hiz_var, 5),
    ] {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, b]);
    }
    s.emit(71, &[all_var, 24]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(23, &[t_v2i, t_i32, 2]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(30, &[t_ubo, t_v4f, t_v4f, t_v4f, t_v4f, t_v4u]);
    s.emit(30, &[t_inst, t_v4f, t_v4f]);
    s.emit(29, &[t_rt_inst, t_inst]);
    s.emit(30, &[t_ssbo_inst, t_rt_inst]);
    s.emit(29, &[t_rt_u32, t_u32]);
    s.emit(30, &[t_ssbo_u32, t_rt_u32]);
    s.emit(25, &[t_sampled_img, t_f32, 1, 0, 0, 0, 1, 0]);

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_ubo_v4u, 2, t_v4u]);
    s.emit(32, &[t_ptr_ssbo_inst, 12, t_ssbo_inst]);
    s.emit(32, &[t_ptr_ssbo_v4f, 12, t_v4f]);
    s.emit(32, &[t_ptr_ssbo_u32_buf, 12, t_ssbo_u32]);
    s.emit(32, &[t_ptr_ssbo_u32, 12, t_u32]);
    s.emit(32, &[t_ptr_sampled, 0, t_sampled_img]);

    let c0 = s.id();
    let c1 = s.id();
    let c2 = s.id();
    let c3 = s.id();
    let c4 = s.id();
    s.emit(43, &[t_u32, c0, 0]);
    s.emit(43, &[t_u32, c1, 1]);
    s.emit(43, &[t_u32, c2, 2]);
    s.emit(43, &[t_u32, c3, 3]);
    s.emit(43, &[t_u32, c4, 4]);

    let ci0 = s.id();
    let ci1 = s.id();
    s.emit(43, &[t_i32, ci0, 0]);
    s.emit(43, &[t_i32, ci1, 1]);

    let c_true = s.id();
    let c_false = s.id();
    s.emit(41, &[t_bool, c_true]);
    s.emit(42, &[t_bool, c_false]);

    let f0 = s.id();
    let f_half = s.id();
    let f1 = s.id();
    let f_eps_w = s.id();
    let f_eps_z = s.id();
    s.emit(43, &[t_f32, f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_half, 0.5f32.to_bits()]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_eps_w, 0.0001f32.to_bits()]);
    s.emit(43, &[t_f32, f_eps_z, 0.00002f32.to_bits()]);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_ssbo_inst, all_var, 12]);
    s.emit(59, &[t_ptr_ssbo_inst, culled_var, 12]);
    s.emit(59, &[t_ptr_ssbo_u32_buf, ind_var, 12]);
    s.emit(59, &[t_ptr_ssbo_u32_buf, stats_var, 12]);
    s.emit(59, &[t_ptr_sampled, hiz_var, 0]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let work_lbl = s.id();
    let frustum_lbl = s.id();
    let not_frustum_lbl = s.id();
    let do_hiz_lbl = s.id();
    let hiz_merge_lbl = s.id();
    let hiz_occ_lbl = s.id();
    let survive_lbl = s.id();
    let inner_done_lbl = s.id();
    let done_work_lbl = s.id();
    let after_bounds_lbl = s.id();

    s.emit(248, &[entry_lbl]);
    let gid = s.id();
    let idx_u = s.id();
    s.emit(61, &[t_v3u, gid, gl_gid]);
    s.emit(81, &[t_u32, idx_u, gid, 0]);

    let p_sp = s.id();
    let sp = s.id();
    let width_u = s.id();
    let height_u = s.id();
    let mips_u = s.id();
    let total_u = s.id();
    s.emit(65, &[t_ptr_ubo_v4u, p_sp, ubo_var, c4]);
    s.emit(61, &[t_v4u, sp, p_sp]);
    s.emit(81, &[t_u32, width_u, sp, 0]);
    s.emit(81, &[t_u32, height_u, sp, 1]);
    s.emit(81, &[t_u32, mips_u, sp, 2]);
    s.emit(81, &[t_u32, total_u, sp, 3]);

    let in_bounds = s.id();
    s.emit(176, &[t_bool, in_bounds, idx_u, total_u]);
    s.emit(247, &[after_bounds_lbl, 0]);
    s.emit(250, &[in_bounds, work_lbl, after_bounds_lbl]);

    s.emit(248, &[work_lbl]);
    // stats[0] += 1 (total_evaluated)
    let p_stat0 = s.id();
    let old_s0 = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_stat0, stats_var, c0, c0]);
    s.emit(234, &[t_u32, old_s0, p_stat0, c1, c0, c1]);

    let mut cols = [0u32; 4];
    for (i, cid) in [c0, c1, c2, c3].iter().enumerate() {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4f, p, ubo_var, *cid]);
        s.emit(61, &[t_v4f, v, p]);
        cols[i] = v;
    }

    let p_ce = s.id();
    let p_col = s.id();
    let ce = s.id();
    let col_ext = s.id();
    s.emit(65, &[t_ptr_ssbo_v4f, p_ce, all_var, c0, idx_u, c0]);
    s.emit(65, &[t_ptr_ssbo_v4f, p_col, all_var, c0, idx_u, c1]);
    s.emit(61, &[t_v4f, ce, p_ce]);
    s.emit(61, &[t_v4f, col_ext, p_col]);

    let cx = s.id();
    let cy = s.id();
    let cz = s.id();
    let hxz = s.id();
    let hy = s.id();
    s.emit(81, &[t_f32, cx, ce, 0]);
    s.emit(81, &[t_f32, cy, ce, 1]);
    s.emit(81, &[t_f32, cz, ce, 2]);
    s.emit(81, &[t_f32, hxz, ce, 3]);
    s.emit(81, &[t_f32, hy, col_ext, 3]);

    let min_x = s.id();
    let max_x = s.id();
    let min_y = s.id();
    let max_y = s.id();
    let min_z = s.id();
    let max_z = s.id();
    s.emit(131, &[t_f32, min_x, cx, hxz]); // FSub
    s.emit(129, &[t_f32, max_x, cx, hxz]); // FAdd
    s.emit(131, &[t_f32, min_y, cy, hy]);
    s.emit(129, &[t_f32, max_y, cy, hy]);
    s.emit(131, &[t_f32, min_z, cz, hxz]);
    s.emit(129, &[t_f32, max_z, cz, hxz]);

    let mut all_left = c_true;
    let mut all_right = c_true;
    let mut all_top = c_true;
    let mut all_bottom = c_true;
    let mut all_near = c_true;
    let mut all_far = c_true;
    let mut any_behind = c_false;

    let mut min_u = f1;
    let mut min_v = f1;
    let mut max_u = f0;
    let mut max_v = f0;
    let mut min_ndc_z = f1;

    for corner in 0..8u32 {
        let px = if (corner & 1) == 0 { min_x } else { max_x };
        let py = if (corner & 2) == 0 { min_y } else { max_y };
        let pz = if (corner & 4) == 0 { min_z } else { max_z };
        let wp = s.id();
        s.emit(80, &[t_v4f, wp, px, py, pz, f1]);
        let clip = emit_vp_mul(&mut s, t_f32, t_v4f, cols, wp);

        let rx = s.id();
        let ry = s.id();
        let rz = s.id();
        let rw = s.id();
        let neg_rw = s.id();
        s.emit(81, &[t_f32, rx, clip, 0]);
        s.emit(81, &[t_f32, ry, clip, 1]);
        s.emit(81, &[t_f32, rz, clip, 2]);
        s.emit(81, &[t_f32, rw, clip, 3]);
        s.emit(127, &[t_f32, neg_rw, rw]); // FNegate

        let c_l = s.id();
        let c_r = s.id();
        let c_t = s.id();
        let c_b = s.id();
        let c_n = s.id();
        let c_f = s.id();
        let c_beh = s.id();
        s.emit(184, &[t_bool, c_l, rx, neg_rw]); // FOrdLessThan
        s.emit(186, &[t_bool, c_r, rx, rw]); // FOrdGreaterThan
        s.emit(184, &[t_bool, c_t, ry, neg_rw]);
        s.emit(186, &[t_bool, c_b, ry, rw]);
        s.emit(184, &[t_bool, c_n, rz, f0]);
        s.emit(186, &[t_bool, c_f, rz, rw]);
        s.emit(188, &[t_bool, c_beh, rw, f_eps_w]); // FOrdLessThanEqual

        let na_l = s.id();
        let na_r = s.id();
        let na_t = s.id();
        let na_b = s.id();
        let na_n = s.id();
        let na_f = s.id();
        let na_beh = s.id();
        s.emit(167, &[t_bool, na_l, all_left, c_l]); // LogicalAnd
        s.emit(167, &[t_bool, na_r, all_right, c_r]);
        s.emit(167, &[t_bool, na_t, all_top, c_t]);
        s.emit(167, &[t_bool, na_b, all_bottom, c_b]);
        s.emit(167, &[t_bool, na_n, all_near, c_n]);
        s.emit(167, &[t_bool, na_f, all_far, c_f]);
        s.emit(166, &[t_bool, na_beh, any_behind, c_beh]); // LogicalOr
        all_left = na_l;
        all_right = na_r;
        all_top = na_t;
        all_bottom = na_b;
        all_near = na_n;
        all_far = na_f;
        any_behind = na_beh;

        let safe_w = s.id();
        let inv_w = s.id();
        let ndc_x = s.id();
        let ndc_y = s.id();
        let ndc_z = s.id();
        s.emit(12, &[t_f32, safe_w, glsl, GLSL_FMAX, rw, f_eps_w]);
        s.emit(136, &[t_f32, inv_w, f1, safe_w]); // FDiv
        s.emit(133, &[t_f32, ndc_x, rx, inv_w]);
        s.emit(133, &[t_f32, ndc_y, ry, inv_w]);
        s.emit(133, &[t_f32, ndc_z, rz, inv_w]);

        let hx0 = s.id();
        let hy0 = s.id();
        let u_raw = s.id();
        let v_raw = s.id();
        let u = s.id();
        let v = s.id();
        let zc = s.id();
        s.emit(133, &[t_f32, hx0, ndc_x, f_half]);
        s.emit(133, &[t_f32, hy0, ndc_y, f_half]);
        s.emit(129, &[t_f32, u_raw, hx0, f_half]);
        s.emit(129, &[t_f32, v_raw, hy0, f_half]);
        s.emit(12, &[t_f32, u, glsl, GLSL_FCLAMP, u_raw, f0, f1]);
        s.emit(12, &[t_f32, v, glsl, GLSL_FCLAMP, v_raw, f0, f1]);
        s.emit(12, &[t_f32, zc, glsl, GLSL_FCLAMP, ndc_z, f0, f1]);

        let n_min_u = s.id();
        let n_min_v = s.id();
        let n_max_u = s.id();
        let n_max_v = s.id();
        let n_min_z = s.id();
        s.emit(12, &[t_f32, n_min_u, glsl, GLSL_FMIN, min_u, u]);
        s.emit(12, &[t_f32, n_min_v, glsl, GLSL_FMIN, min_v, v]);
        s.emit(12, &[t_f32, n_max_u, glsl, GLSL_FMAX, max_u, u]);
        s.emit(12, &[t_f32, n_max_v, glsl, GLSL_FMAX, max_v, v]);
        s.emit(12, &[t_f32, n_min_z, glsl, GLSL_FMIN, min_ndc_z, zc]);
        min_u = n_min_u;
        min_v = n_min_v;
        max_u = n_max_u;
        max_v = n_max_v;
        min_ndc_z = n_min_z;
    }

    let o01 = s.id();
    let o23 = s.id();
    let o45 = s.id();
    let o0123 = s.id();
    let frustum_out = s.id();
    s.emit(166, &[t_bool, o01, all_left, all_right]);
    s.emit(166, &[t_bool, o23, all_top, all_bottom]);
    s.emit(166, &[t_bool, o45, all_near, all_far]);
    s.emit(166, &[t_bool, o0123, o01, o23]);
    s.emit(166, &[t_bool, frustum_out, o0123, o45]);

    s.emit(247, &[done_work_lbl, 0]);
    s.emit(250, &[frustum_out, frustum_lbl, not_frustum_lbl]);

    // Frustum culled
    s.emit(248, &[frustum_lbl]);
    let p_stat1 = s.id();
    let old_s1 = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_stat1, stats_var, c0, c1]);
    s.emit(234, &[t_u32, old_s1, p_stat1, c1, c0, c1]);
    s.emit(249, &[done_work_lbl]);

    // Inside frustum -> test Hi-Z if !any_behind
    s.emit(248, &[not_frustum_lbl]);
    let can_hiz = s.id();
    s.emit(168, &[t_bool, can_hiz, any_behind]); // LogicalNot
    s.emit(247, &[hiz_merge_lbl, 0]);
    s.emit(250, &[can_hiz, do_hiz_lbl, hiz_merge_lbl]);

    s.emit(248, &[do_hiz_lbl]);
    let wf = s.id();
    let hf = s.id();
    let du = s.id();
    let dv = s.id();
    let span_x = s.id();
    let span_y = s.id();
    let max_span = s.id();
    let clamped_span = s.id();
    let lg2 = s.id();
    let lod_f = s.id();
    let lod_i_raw = s.id();
    let mips_i = s.id();
    let max_lod_i = s.id();
    let lod_i = s.id();

    s.emit(111, &[t_f32, wf, width_u]); // ConvertUToF
    s.emit(111, &[t_f32, hf, height_u]);
    s.emit(131, &[t_f32, du, max_u, min_u]);
    s.emit(131, &[t_f32, dv, max_v, min_v]);
    s.emit(133, &[t_f32, span_x, du, wf]);
    s.emit(133, &[t_f32, span_y, dv, hf]);
    s.emit(12, &[t_f32, max_span, glsl, GLSL_FMAX, span_x, span_y]);
    s.emit(12, &[t_f32, clamped_span, glsl, GLSL_FMAX, max_span, f1]);
    s.emit(12, &[t_f32, lg2, glsl, GLSL_LOG2, clamped_span]);
    s.emit(12, &[t_f32, lod_f, glsl, GLSL_CEIL, lg2]);
    s.emit(110, &[t_i32, lod_i_raw, lod_f]); // ConvertFToS
    s.emit(124, &[t_i32, mips_i, mips_u]);
    s.emit(130, &[t_i32, max_lod_i, mips_i, ci1]);
    s.emit(
        12,
        &[t_i32, lod_i, glsl, GLSL_SCLAMP, lod_i_raw, ci0, max_lod_i],
    );

    // mip_w = max(int(width) >> lod_i, 1), mip_h = max(int(height) >> lod_i, 1)
    let wi = s.id();
    let hi = s.id();
    let mip_w_raw = s.id();
    let mip_h_raw = s.id();
    let mip_w = s.id();
    let mip_h = s.id();
    let mip_max_x = s.id();
    let mip_max_y = s.id();
    let mip_wf = s.id();
    let mip_hf = s.id();
    s.emit(124, &[t_i32, wi, width_u]);
    s.emit(124, &[t_i32, hi, height_u]);
    s.emit(195, &[t_i32, mip_w_raw, wi, lod_i]); // ShiftRightArithmetic
    s.emit(195, &[t_i32, mip_h_raw, hi, lod_i]);
    s.emit(12, &[t_i32, mip_w, glsl, 42, mip_w_raw, ci1]); // SMax
    s.emit(12, &[t_i32, mip_h, glsl, 42, mip_h_raw, ci1]);
    s.emit(130, &[t_i32, mip_max_x, mip_w, ci1]);
    s.emit(130, &[t_i32, mip_max_y, mip_h, ci1]);
    s.emit(112, &[t_f32, mip_wf, mip_w]); // ConvertSToF
    s.emit(112, &[t_f32, mip_hf, mip_h]);

    let min_uf = s.id();
    let max_uf = s.id();
    let min_vf = s.id();
    let max_vf = s.id();
    s.emit(133, &[t_f32, min_uf, min_u, mip_wf]);
    s.emit(133, &[t_f32, max_uf, max_u, mip_wf]);
    s.emit(133, &[t_f32, min_vf, min_v, mip_hf]);
    s.emit(133, &[t_f32, max_vf, max_v, mip_hf]);

    let x0_f = s.id();
    let x1_f = s.id();
    let y0_f = s.id();
    let y1_f = s.id();
    s.emit(12, &[t_f32, x0_f, glsl, GLSL_FLOOR, min_uf]);
    s.emit(12, &[t_f32, x1_f, glsl, GLSL_FLOOR, max_uf]);
    s.emit(12, &[t_f32, y0_f, glsl, GLSL_FLOOR, min_vf]);
    s.emit(12, &[t_f32, y1_f, glsl, GLSL_FLOOR, max_vf]);

    let x0_r = s.id();
    let x1_r = s.id();
    let y0_r = s.id();
    let y1_r = s.id();
    s.emit(110, &[t_i32, x0_r, x0_f]);
    s.emit(110, &[t_i32, x1_r, x1_f]);
    s.emit(110, &[t_i32, y0_r, y0_f]);
    s.emit(110, &[t_i32, y1_r, y1_f]);

    let x0 = s.id();
    let x1 = s.id();
    let y0 = s.id();
    let y1 = s.id();
    s.emit(12, &[t_i32, x0, glsl, GLSL_SCLAMP, x0_r, ci0, mip_max_x]);
    s.emit(12, &[t_i32, x1, glsl, GLSL_SCLAMP, x1_r, ci0, mip_max_x]);
    s.emit(12, &[t_i32, y0, glsl, GLSL_SCLAMP, y0_r, ci0, mip_max_y]);
    s.emit(12, &[t_i32, y1, glsl, GLSL_SCLAMP, y1_r, ci0, mip_max_y]);

    let hiz_img = s.id();
    s.emit(61, &[t_sampled_img, hiz_img, hiz_var]);

    let mut fetch_hiz = |tx: u32, ty: u32| -> u32 {
        let tc = s.id();
        let fv = s.id();
        let d = s.id();
        s.emit(80, &[t_v2i, tc, tx, ty]);
        s.emit(95, &[t_v4f, fv, hiz_img, tc, 0x2, lod_i]);
        s.emit(81, &[t_f32, d, fv, 0]);
        d
    };
    let h00 = fetch_hiz(x0, y0);
    let h10 = fetch_hiz(x1, y0);
    let h01 = fetch_hiz(x0, y1);
    let h11 = fetch_hiz(x1, y1);
    let hm0 = s.id();
    let hm1 = s.id();
    let hiz_max = s.id();
    s.emit(12, &[t_f32, hm0, glsl, GLSL_FMAX, h00, h10]);
    s.emit(12, &[t_f32, hm1, glsl, GLSL_FMAX, h01, h11]);
    s.emit(12, &[t_f32, hiz_max, glsl, GLSL_FMAX, hm0, hm1]);

    let hiz_thresh = s.id();
    let hiz_occ = s.id();
    s.emit(129, &[t_f32, hiz_thresh, hiz_max, f_eps_z]);
    s.emit(186, &[t_bool, hiz_occ, min_ndc_z, hiz_thresh]);
    s.emit(249, &[hiz_merge_lbl]);

    s.emit(248, &[hiz_merge_lbl]);
    let occ_phi = s.id();
    s.emit(
        245,
        &[
            t_bool,
            occ_phi,
            hiz_occ,
            do_hiz_lbl,
            c_false,
            not_frustum_lbl,
        ],
    );
    s.emit(247, &[inner_done_lbl, 0]);
    s.emit(250, &[occ_phi, hiz_occ_lbl, survive_lbl]);

    s.emit(248, &[hiz_occ_lbl]);
    let p_stat2 = s.id();
    let old_s2 = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_stat2, stats_var, c0, c2]);
    s.emit(234, &[t_u32, old_s2, p_stat2, c1, c0, c1]);
    s.emit(249, &[inner_done_lbl]);

    s.emit(248, &[survive_lbl]);
    // slot = atomicAdd(indirect[1], 1)
    let p_ind1 = s.id();
    let slot = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_ind1, ind_var, c0, c1]);
    s.emit(234, &[t_u32, slot, p_ind1, c1, c0, c1]);
    // stats[3] += 1 (surviving_drawn)
    let p_stat3 = s.id();
    let old_s3 = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_stat3, stats_var, c0, c3]);
    s.emit(234, &[t_u32, old_s3, p_stat3, c1, c0, c1]);
    // CulledInstances[slot] = inst
    let p_dst_ce = s.id();
    let p_dst_col = s.id();
    s.emit(65, &[t_ptr_ssbo_v4f, p_dst_ce, culled_var, c0, slot, c0]);
    s.emit(65, &[t_ptr_ssbo_v4f, p_dst_col, culled_var, c0, slot, c1]);
    s.emit(62, &[p_dst_ce, ce]);
    s.emit(62, &[p_dst_col, col_ext]);
    s.emit(249, &[inner_done_lbl]);

    s.emit(248, &[inner_done_lbl]);
    s.emit(249, &[done_work_lbl]);

    s.emit(248, &[done_work_lbl]);
    s.emit(249, &[after_bounds_lbl]);

    s.emit(248, &[after_bounds_lbl]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

unsafe fn create_view_2d_mip(
    vk_dev: &VulkanDevice,
    image: VkImage,
    format: u32,
    aspect_mask: u32,
    base_mip_level: u32,
    level_count: u32,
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
            aspect_mask,
            base_mip_level,
            level_count: level_count.max(1),
            base_array_layer: 0,
            layer_count: 1,
        },
    };
    let mut view: VkImageView = VK_NULL_HANDLE;
    let res =
        (vk_dev.device_fns().create_image_view)(vk_dev.vk_device(), &info, ptr::null(), &mut view);
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::gpu_cull_hiz",
            format!("vkCreateImageView(mip={base_mip_level}) failed: {res}"),
        ));
    }
    Ok(view)
}

unsafe fn create_shader_mod(
    vk_dev: &VulkanDevice,
    words: &[u32],
) -> Result<VkShaderModule, AlError> {
    let info = VkShaderModuleCreateInfo {
        s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        code_size: std::mem::size_of_val(words),
        p_code: words.as_ptr(),
    };
    let mut module: VkShaderModule = VK_NULL_HANDLE;
    let res = (vk_dev.device_fns().create_shader_module)(
        vk_dev.vk_device(),
        &info,
        ptr::null(),
        &mut module,
    );
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::gpu_cull_hiz",
            format!("vkCreateShaderModule failed: {res}"),
        ));
    }
    Ok(module)
}

/// Computes the `(width, height)` dimensions of each Hi-Z mip level `0..M6_HIZ_MIP_LEVELS`.
#[must_use]
pub fn hiz_mip_dimensions(width: u32, height: u32, mip_levels: u32) -> Vec<(u32, u32)> {
    (0..mip_levels)
        .map(|lvl| ((width >> lvl).max(1), (height >> lvl).max(1)))
        .collect()
}

/// Executes the complete Stage 7 (`M6`) 4-pass GPU-Driven Frustum + Hi-Z Depth Pyramid Occlusion
/// Culling pipeline on live Vulkan 1.4 hardware and verifies pixel-for-pixel parity against an
/// unculled reference draw of all `288` instances.
pub fn execute_m6_gpu_cull_hiz(
    vk_dev: &mut VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M6GpuCullHizRunResult, AlError> {
    if !vk_dev.dynamic_rendering_enabled() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::gpu_cull_hiz",
            "Vulkan 1.3+ dynamic rendering required for M6 GPU Cull + Hi-Z",
        ));
    }

    let wall_start = Instant::now();
    let width = M6_HIZ_WIDTH;
    let height = M6_HIZ_HEIGHT;
    let mip_levels = M6_HIZ_MIP_LEVELS;
    let scene = build_m6_hiz_scene();

    let ubo_data = CullUniforms {
        col0: [
            scene.uniforms[0],
            scene.uniforms[1],
            scene.uniforms[2],
            scene.uniforms[3],
        ],
        col1: [
            scene.uniforms[4],
            scene.uniforms[5],
            scene.uniforms[6],
            scene.uniforms[7],
        ],
        col2: [
            scene.uniforms[8],
            scene.uniforms[9],
            scene.uniforms[10],
            scene.uniforms[11],
        ],
        col3: [
            scene.uniforms[12],
            scene.uniforms[13],
            scene.uniforms[14],
            scene.uniforms[15],
        ],
        screen_params: [width, height, mip_levels, scene.instances.len() as u32],
    };

    let init_indirect = [
        DrawIndexedIndirectArgs {
            index_count: scene.cube_indices.len() as u32,
            instance_count: 0,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        DrawIndexedIndirectArgs {
            index_count: 0,
            instance_count: 0,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
    ];
    let init_stats = [0u32; 8];

    // Build RenderGraph for Pass 1..4 barrier tracking & coalescing telemetry.
    let mut graph = RenderGraph::new();
    let pre_depth_res = graph.add_depth_image("prepass_depth_d32", width, height);
    let hiz_res = graph.add_color_image("hiz_pyramid_r32_11mips", width, height);
    let culled_ssbo_res = graph.add_buffer(
        "culled_instances_ssbo",
        (scene.instances.len() * size_of::<InstanceCullGpu>()) as u64,
    );
    let ind_buf_res = graph.add_buffer("indirect_draw_cmd_buf", 32);
    let color_res = graph.add_color_image("main_culled_rgba8", width, height);

    let p1 = graph.add_pass(
        "pass1_depth_prepass_occluders",
        PassKind::Graphics,
        Vec::new(),
        vec![PassResourceAccess {
            resource: pre_depth_res,
            access: GraphAccessState::DepthAttachmentWrite,
        }],
        Vec::new(),
    );
    let p2 = graph.add_pass(
        "pass2_compute_hiz_pyramid",
        PassKind::Compute,
        vec![PassResourceAccess {
            resource: pre_depth_res,
            access: GraphAccessState::FragmentShaderRead,
        }],
        vec![PassResourceAccess {
            resource: hiz_res,
            access: GraphAccessState::ColorAttachmentWrite,
        }],
        vec![p1],
    );
    let p3 = graph.add_pass(
        "pass3_compute_frustum_hiz_cull",
        PassKind::Compute,
        vec![PassResourceAccess {
            resource: hiz_res,
            access: GraphAccessState::FragmentShaderRead,
        }],
        vec![
            PassResourceAccess {
                resource: culled_ssbo_res,
                access: GraphAccessState::ComputeWrite,
            },
            PassResourceAccess {
                resource: ind_buf_res,
                access: GraphAccessState::ComputeWrite,
            },
        ],
        vec![p2],
    );
    let p4 = graph.add_pass(
        "pass4_indirect_instanced_draw",
        PassKind::Graphics,
        vec![
            PassResourceAccess {
                resource: ind_buf_res,
                access: GraphAccessState::IndirectRead,
            },
            PassResourceAccess {
                resource: culled_ssbo_res,
                access: GraphAccessState::FragmentShaderRead,
            },
        ],
        vec![PassResourceAccess {
            resource: color_res,
            access: GraphAccessState::ColorAttachmentWrite,
        }],
        vec![p3],
    );
    let _p5 = graph.add_pass(
        "readback_copy",
        PassKind::Transfer,
        vec![PassResourceAccess {
            resource: color_res,
            access: GraphAccessState::TransferSrc,
        }],
        Vec::new(),
        vec![p4],
    );
    let compiled_graph = graph.compile()?;

    // Track DMA readback slice under allocator.
    let fb_bytes = (width as usize * height as usize * 4) as u64;
    let row_bytes = u64::from(width) * 4;
    let readback_chunk_bytes = u64::from(M4_3D_READBACK_CHUNK_ROWS) * row_bytes;
    let rb_handle = allocator.alloc_readback_buffer(readback_chunk_bytes, recorder)?;

    let gfns = unsafe { GraphVkFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    // Create images: pre_depth (D32), hiz (R32 11 mips), culled color (RGBA8), ref color (RGBA8), ref depth (D32).
    let (pre_depth_img, pre_depth_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
    )?;
    let (hiz_img, hiz_mem) = vk_dev.create_image_2d_with_mips_and_format(
        width,
        height,
        mip_levels,
        VK_FORMAT_R32_SFLOAT,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
    )?;
    let (color_img, color_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let (main_depth_img, main_depth_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    )?;
    let (ref_color_img, ref_color_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let (ref_depth_img, ref_depth_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    )?;

    let occ_vb_bytes = std::mem::size_of_val(scene.occluder_verts.as_slice()) as u64;
    let occ_ib_bytes = std::mem::size_of_val(scene.occluder_indices.as_slice()) as u64;
    let cube_vb_bytes = std::mem::size_of_val(scene.cube_verts.as_slice()) as u64;
    let cube_ib_bytes = std::mem::size_of_val(scene.cube_indices.as_slice()) as u64;
    let inst_bytes = std::mem::size_of_val(scene.instances.as_slice()) as u64;
    let ubo_bytes = size_of::<CullUniforms>() as u64;

    let host_vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let host_rb = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

    let (occ_vb_up, occ_vb_up_mem) = vk_dev.create_buffer_with_memory(
        occ_vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (occ_vb_gpu, occ_vb_gpu_mem) = vk_dev.create_buffer_with_memory(
        occ_vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (occ_ib_up, occ_ib_up_mem) = vk_dev.create_buffer_with_memory(
        occ_ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (occ_ib_gpu, occ_ib_gpu_mem) = vk_dev.create_buffer_with_memory(
        occ_ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let (cube_vb_up, cube_vb_up_mem) = vk_dev.create_buffer_with_memory(
        cube_vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (cube_vb_gpu, cube_vb_gpu_mem) = vk_dev.create_buffer_with_memory(
        cube_vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (cube_ib_up, cube_ib_up_mem) = vk_dev.create_buffer_with_memory(
        cube_ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (cube_ib_gpu, cube_ib_gpu_mem) = vk_dev.create_buffer_with_memory(
        cube_ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let (inst_up, inst_up_mem) = vk_dev.create_buffer_with_memory(
        inst_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (all_inst_gpu, all_inst_gpu_mem) = vk_dev.create_buffer_with_memory(
        inst_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (culled_inst_gpu, culled_inst_gpu_mem) = vk_dev.create_buffer_with_memory(
        inst_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let (ubo_buf, ubo_mem) = vk_dev.create_buffer_with_memory(
        ubo_bytes,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        host_vis,
        host_vis,
    )?;

    let (ind_up, ind_up_mem) = vk_dev.create_buffer_with_memory(
        64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (ind_gpu, ind_gpu_mem) = vk_dev.create_buffer_with_memory(
        64,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (stats_up, stats_up_mem) = vk_dev.create_buffer_with_memory(
        64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (stats_gpu, stats_gpu_mem) = vk_dev.create_buffer_with_memory(
        64,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let (ind_rb, ind_rb_mem) = vk_dev.create_buffer_with_memory(
        64,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        host_rb,
        host_vis,
    )?;
    let (stats_rb, stats_rb_mem) = vk_dev.create_buffer_with_memory(
        64,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        host_rb,
        host_vis,
    )?;
    let (fb_rb, fb_rb_mem) = vk_dev.create_buffer_with_memory(
        fb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        host_rb,
        host_vis,
    )?;
    let (ref_fb_rb, ref_fb_rb_mem) = vk_dev.create_buffer_with_memory(
        fb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        host_rb,
        host_vis,
    )?;

    unsafe {
        upload_host_slice(vk_dev, occ_vb_up_mem, &scene.occluder_verts)?;
        upload_host_slice(vk_dev, occ_ib_up_mem, &scene.occluder_indices)?;
        upload_host_slice(vk_dev, cube_vb_up_mem, &scene.cube_verts)?;
        upload_host_slice(vk_dev, cube_ib_up_mem, &scene.cube_indices)?;
        upload_host_slice(vk_dev, inst_up_mem, &scene.instances)?;
        upload_host_slice(vk_dev, ubo_mem, &[ubo_data])?;
        upload_host_slice(vk_dev, ind_up_mem, &init_indirect)?;
        upload_host_slice(vk_dev, stats_up_mem, &init_stats)?;
    }

    let mut pre_depth_view = VK_NULL_HANDLE;
    let mut hiz_full_view = VK_NULL_HANDLE;
    let mut hiz_mip_views: Vec<VkImageView> = Vec::with_capacity(mip_levels as usize);
    let mut color_view = VK_NULL_HANDLE;
    let mut main_depth_view = VK_NULL_HANDLE;
    let mut ref_color_view = VK_NULL_HANDLE;
    let mut ref_depth_view = VK_NULL_HANDLE;

    let mut occ_vs_mod = VK_NULL_HANDLE;
    let mut inst_vs_mod = VK_NULL_HANDLE;
    let mut lit_fs_mod = VK_NULL_HANDLE;
    let mut copy_cs_mod = VK_NULL_HANDLE;
    let mut down_cs_mod = VK_NULL_HANDLE;
    let mut cull_cs_mod = VK_NULL_HANDLE;

    let mut hiz_step_dsl = VK_NULL_HANDLE;
    let mut cull_dsl = VK_NULL_HANDLE;
    let mut occ_dsl = VK_NULL_HANDLE;
    let mut inst_dsl = VK_NULL_HANDLE;

    let mut hiz_step_pl = VK_NULL_HANDLE;
    let mut cull_pl = VK_NULL_HANDLE;
    let mut occ_pl = VK_NULL_HANDLE;
    let mut inst_pl = VK_NULL_HANDLE;

    let mut desc_pool = VK_NULL_HANDLE;
    let mut copy_pipe = VK_NULL_HANDLE;
    let mut down_pipe = VK_NULL_HANDLE;
    let mut cull_pipe = VK_NULL_HANDLE;
    let mut prepass_pipe = VK_NULL_HANDLE;
    let mut occ_color_pipe = VK_NULL_HANDLE;
    let mut inst_color_pipe = VK_NULL_HANDLE;

    struct ExecOut {
        ind_words: [u32; 8],
        stats_words: [u32; 8],
        culled_fb: Vec<u8>,
        ref_fb: Vec<u8>,
        readback_chunks: u32,
        gpu_us: u64,
    }

    let exec_res: Result<ExecOut, AlError> = (|| unsafe {
        pre_depth_view = create_view_2d(
            vk_dev,
            pre_depth_img,
            VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_ASPECT_DEPTH_BIT,
            1,
        )?;
        hiz_full_view = create_view_2d(
            vk_dev,
            hiz_img,
            VK_FORMAT_R32_SFLOAT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            mip_levels,
        )?;
        for lvl in 0..mip_levels {
            hiz_mip_views.push(create_view_2d_mip(
                vk_dev,
                hiz_img,
                VK_FORMAT_R32_SFLOAT,
                VK_IMAGE_ASPECT_COLOR_BIT,
                lvl,
                1,
            )?);
        }
        color_view = create_view_2d(
            vk_dev,
            color_img,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
        )?;
        main_depth_view = create_view_2d(
            vk_dev,
            main_depth_img,
            VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_ASPECT_DEPTH_BIT,
            1,
        )?;
        ref_color_view = create_view_2d(
            vk_dev,
            ref_color_img,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
        )?;
        ref_depth_view = create_view_2d(
            vk_dev,
            ref_depth_img,
            VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_ASPECT_DEPTH_BIT,
            1,
        )?;

        occ_vs_mod = create_shader_mod(vk_dev, &build_m6_hiz_occluder_vert_spv())?;
        inst_vs_mod = create_shader_mod(vk_dev, &build_m6_hiz_instanced_vert_spv())?;
        lit_fs_mod = create_shader_mod(vk_dev, &build_m6_hiz_lit_frag_spv())?;
        copy_cs_mod = create_shader_mod(vk_dev, &build_m6_hiz_copy_depth_comp_spv())?;
        down_cs_mod = create_shader_mod(vk_dev, &build_m6_hiz_downsample_comp_spv())?;
        cull_cs_mod = create_shader_mod(vk_dev, &build_m6_hiz_cull_comp_spv())?;

        let make_dsl =
            |bindings: &[VkDescriptorSetLayoutBinding]| -> Result<VkDescriptorSetLayout, AlError> {
                let info = VkDescriptorSetLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    binding_count: bindings.len() as u32,
                    p_bindings: bindings.as_ptr(),
                };
                let mut dsl = VK_NULL_HANDLE;
                if (gfns.create_descriptor_set_layout)(dev, &info, ptr::null(), &mut dsl)
                    != VK_SUCCESS
                {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::gpu_cull_hiz",
                        "vkCreateDescriptorSetLayout failed",
                    ));
                }
                Ok(dsl)
            };

        let make_pl = |dsl: VkDescriptorSetLayout,
                       pc_bytes: u32,
                       pc_stage: VkFlags|
         -> Result<VkPipelineLayout, AlError> {
            let pc_range = VkPushConstantRange {
                stage_flags: pc_stage,
                offset: 0,
                size: pc_bytes,
            };
            let info = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &dsl,
                push_constant_range_count: u32::from(pc_bytes > 0),
                p_push_constant_ranges: if pc_bytes > 0 {
                    (&raw const pc_range).cast()
                } else {
                    ptr::null()
                },
            };
            let mut pl = VK_NULL_HANDLE;
            if (dfns.create_pipeline_layout)(dev, &info, ptr::null(), &mut pl) != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::gpu_cull_hiz",
                    "vkCreatePipelineLayout failed",
                ));
            }
            Ok(pl)
        };

        // Hi-Z copy & downsample DSL: binding 0 = sampled_image, binding 1 = storage_image
        hiz_step_dsl = make_dsl(&[
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ])?;
        hiz_step_pl = make_pl(hiz_step_dsl, 16, VK_SHADER_STAGE_COMPUTE_BIT)?;

        // Cull compute DSL: b0 UBO, b1..b4 SSBO, b5 sampled hiz pyramid
        cull_dsl = make_dsl(&[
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
            VkDescriptorSetLayoutBinding {
                binding: 4,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 5,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ])?;
        cull_pl = make_pl(cull_dsl, 0, 0)?;

        // Occluder graphics DSL: b0 UBO
        occ_dsl = make_dsl(&[VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_VERTEX_BIT,
            p_immutable_samplers: ptr::null(),
        }])?;
        occ_pl = make_pl(occ_dsl, 0, 0)?;

        // Instanced graphics DSL: b0 UBO, b1 SSBO
        inst_dsl = make_dsl(&[
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_VERTEX_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_VERTEX_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ])?;
        inst_pl = make_pl(inst_dsl, 0, 0)?;

        // Descriptor pool: 11 Hi-Z step sets + 1 cull set + 1 occ set + 2 inst sets (culled + ref) = 15 sets
        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 16,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: 16,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 8,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 8,
            },
        ];
        let dp_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 16,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        if (gfns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut desc_pool) != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::gpu_cull_hiz",
                "vkCreateDescriptorPool failed",
            ));
        }

        let mut dsl_list = vec![hiz_step_dsl; mip_levels as usize];
        dsl_list.push(cull_dsl);
        dsl_list.push(occ_dsl);
        dsl_list.push(inst_dsl);
        dsl_list.push(inst_dsl);

        let alloc_info = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: dsl_list.len() as u32,
            p_set_layouts: dsl_list.as_ptr(),
        };
        let mut dsets = vec![VK_NULL_HANDLE; dsl_list.len()];
        if (gfns.allocate_descriptor_sets)(dev, &alloc_info, dsets.as_mut_ptr()) != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::gpu_cull_hiz",
                "vkAllocateDescriptorSets failed",
            ));
        }
        let hiz_sets = &dsets[0..mip_levels as usize];
        let cull_set = dsets[mip_levels as usize];
        let occ_set = dsets[mip_levels as usize + 1];
        let inst_culled_set = dsets[mip_levels as usize + 2];
        let inst_ref_set = dsets[mip_levels as usize + 3];

        // Write descriptor sets
        let ubo_bi = VkDescriptorBufferInfo {
            buffer: ubo_buf,
            offset: 0,
            range: ubo_bytes,
        };
        let all_bi = VkDescriptorBufferInfo {
            buffer: all_inst_gpu,
            offset: 0,
            range: inst_bytes,
        };
        let culled_bi = VkDescriptorBufferInfo {
            buffer: culled_inst_gpu,
            offset: 0,
            range: inst_bytes,
        };
        let ind_bi = VkDescriptorBufferInfo {
            buffer: ind_gpu,
            offset: 0,
            range: 32,
        };
        let stats_bi = VkDescriptorBufferInfo {
            buffer: stats_gpu,
            offset: 0,
            range: 32,
        };
        let hiz_full_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: hiz_full_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };

        let mut img_infos = Vec::with_capacity((mip_levels as usize) * 2);
        for lvl in 0..mip_levels as usize {
            let src_view = if lvl == 0 {
                pre_depth_view
            } else {
                hiz_mip_views[lvl - 1]
            };
            img_infos.push(VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                image_view: src_view,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            });
            img_infos.push(VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                image_view: hiz_mip_views[lvl],
                image_layout: VK_IMAGE_LAYOUT_GENERAL,
            });
        }

        let mut writes = Vec::with_capacity(mip_levels as usize * 2 + 12);
        for lvl in 0..mip_levels as usize {
            writes.push(VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: hiz_sets[lvl],
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: &img_infos[lvl * 2],
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            });
            writes.push(VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: hiz_sets[lvl],
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                p_image_info: &img_infos[lvl * 2 + 1],
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            });
        }

        let write_buf = |dst_set, dst_binding, descriptor_type, bi: &VkDescriptorBufferInfo| {
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set,
                dst_binding,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type,
                p_image_info: ptr::null(),
                p_buffer_info: bi,
                p_texel_buffer_view: ptr::null(),
            }
        };
        writes.push(write_buf(
            cull_set,
            0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            &ubo_bi,
        ));
        writes.push(write_buf(
            cull_set,
            1,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            &all_bi,
        ));
        writes.push(write_buf(
            cull_set,
            2,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            &culled_bi,
        ));
        writes.push(write_buf(
            cull_set,
            3,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            &ind_bi,
        ));
        writes.push(write_buf(
            cull_set,
            4,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            &stats_bi,
        ));
        writes.push(VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: cull_set,
            dst_binding: 5,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            p_image_info: &hiz_full_ii,
            p_buffer_info: ptr::null(),
            p_texel_buffer_view: ptr::null(),
        });
        writes.push(write_buf(
            occ_set,
            0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            &ubo_bi,
        ));
        writes.push(write_buf(
            inst_culled_set,
            0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            &ubo_bi,
        ));
        writes.push(write_buf(
            inst_culled_set,
            1,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            &culled_bi,
        ));
        writes.push(write_buf(
            inst_ref_set,
            0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            &ubo_bi,
        ));
        writes.push(write_buf(
            inst_ref_set,
            1,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            &all_bi,
        ));

        (gfns.update_descriptor_sets)(dev, writes.len() as u32, writes.as_ptr(), 0, ptr::null());

        let entry = b"main\0";
        let make_cp = |module: VkShaderModule,
                       layout: VkPipelineLayout|
         -> Result<VkPipeline, AlError> {
            let info = VkComputePipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_COMPUTE_BIT,
                    module,
                    p_name: entry.as_ptr().cast(),
                    p_specialization_info: ptr::null(),
                },
                layout,
                base_pipeline_handle: VK_NULL_HANDLE,
                base_pipeline_index: -1,
            };
            let mut p = VK_NULL_HANDLE;
            if (gfns.create_compute_pipelines)(dev, VK_NULL_HANDLE, 1, &info, ptr::null(), &mut p)
                != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::gpu_cull_hiz",
                    "vkCreateComputePipelines failed",
                ));
            }
            Ok(p)
        };
        copy_pipe = make_cp(copy_cs_mod, hiz_step_pl)?;
        down_pipe = make_cp(down_cs_mod, hiz_step_pl)?;
        cull_pipe = make_cp(cull_cs_mod, cull_pl)?;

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
            min_sample_shading: 0.0,
            p_sample_mask: ptr::null(),
            alpha_to_coverage_enable: 0,
            alpha_to_one_enable: 0,
        };
        let ds = VkPipelineDepthStencilStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_test_enable: VK_TRUE,
            depth_write_enable: VK_TRUE,
            depth_compare_op: VK_COMPARE_OP_LESS,
            depth_bounds_test_enable: VK_FALSE,
            stencil_test_enable: VK_FALSE,
            front: VkStencilOpState::default(),
            back: VkStencilOpState::default(),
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
        let blend_att = VkPipelineColorBlendAttachmentState {
            blend_enable: VK_FALSE,
            src_color_blend_factor: 0,
            dst_color_blend_factor: 0,
            color_blend_op: 0,
            src_alpha_blend_factor: 0,
            dst_alpha_blend_factor: 0,
            alpha_blend_op: 0,
            color_write_mask: VK_COLOR_COMPONENT_ALL,
        };
        let color_cb = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: 0,
            logic_op: 0,
            attachment_count: 1,
            p_attachments: &blend_att,
            blend_constants: [0.0; 4],
        };
        let depth_only_cb = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: 0,
            logic_op: 0,
            attachment_count: 0,
            p_attachments: ptr::null(),
            blend_constants: [0.0; 4],
        };

        let occ_bind = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<VertexOccluder3d>() as u32,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let occ_attrs = [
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
                format: VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 32,
            },
        ];
        let occ_vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &occ_bind,
            vertex_attribute_description_count: occ_attrs.len() as u32,
            p_vertex_attribute_descriptions: occ_attrs.as_ptr(),
        };

        let inst_bind = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<VertexInstanceCube3d>() as u32,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let inst_attrs = [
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
        let inst_vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &inst_bind,
            vertex_attribute_description_count: inst_attrs.len() as u32,
            p_vertex_attribute_descriptions: inst_attrs.as_ptr(),
        };

        let prepass_stages = [VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_VERTEX_BIT,
            module: occ_vs_mod,
            p_name: entry.as_ptr().cast(),
            p_specialization_info: ptr::null(),
        }];
        let prepass_dyn = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 0,
            p_color_attachment_formats: ptr::null(),
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let prepass_info = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const prepass_dyn).cast(),
            flags: 0,
            stage_count: 1,
            p_stages: prepass_stages.as_ptr(),
            p_vertex_input_state: &occ_vi,
            p_input_assembly_state: &ia,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&raw const ds).cast(),
            p_color_blend_state: &depth_only_cb,
            p_dynamic_state: &dyn_info,
            layout: occ_pl,
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        if (dfns.create_graphics_pipelines)(
            dev,
            VK_NULL_HANDLE,
            1,
            &prepass_info,
            ptr::null(),
            &mut prepass_pipe,
        ) != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::gpu_cull_hiz",
                "prepass graphics pipeline failed",
            ));
        }

        let color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        let color_dyn = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachment_formats: &color_fmt,
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };

        let occ_stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: occ_vs_mod,
                p_name: entry.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: lit_fs_mod,
                p_name: entry.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
        ];
        let occ_info = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const color_dyn).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: occ_stages.as_ptr(),
            p_vertex_input_state: &occ_vi,
            p_input_assembly_state: &ia,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&raw const ds).cast(),
            p_color_blend_state: &color_cb,
            p_dynamic_state: &dyn_info,
            layout: occ_pl,
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        if (dfns.create_graphics_pipelines)(
            dev,
            VK_NULL_HANDLE,
            1,
            &occ_info,
            ptr::null(),
            &mut occ_color_pipe,
        ) != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::gpu_cull_hiz",
                "occluder color pipeline failed",
            ));
        }

        let inst_stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: inst_vs_mod,
                p_name: entry.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: lit_fs_mod,
                p_name: entry.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
        ];
        let inst_info = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const color_dyn).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: inst_stages.as_ptr(),
            p_vertex_input_state: &inst_vi,
            p_input_assembly_state: &ia,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&raw const ds).cast(),
            p_color_blend_state: &color_cb,
            p_dynamic_state: &dyn_info,
            layout: inst_pl,
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        if (dfns.create_graphics_pipelines)(
            dev,
            VK_NULL_HANDLE,
            1,
            &inst_info,
            ptr::null(),
            &mut inst_color_pipe,
        ) != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::gpu_cull_hiz",
                "instanced color pipeline failed",
            ));
        }

        let img_barrier = |cmd: VkCommandBuffer,
                           image: VkImage,
                           aspect_mask: u32,
                           base_mip: u32,
                           level_count: u32,
                           old_layout: u32,
                           new_layout: u32,
                           src_stage: u64,
                           src_access: u64,
                           dst_stage: u64,
                           dst_access: u64| {
            let b = VkImageMemoryBarrier2 {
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
                    aspect_mask,
                    base_mip_level: base_mip,
                    level_count,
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
                p_image_memory_barriers: &b,
            };
            (gfns.cmd_pipeline_barrier2)(cmd, &dep);
        };

        let buf_barrier = |cmd: VkCommandBuffer,
                           buffer: VkBuffer,
                           size: u64,
                           src_stage: u64,
                           src_access: u64,
                           dst_stage: u64,
                           dst_access: u64| {
            let b = VkBufferMemoryBarrier2 {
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
            let dep = VkDependencyInfo {
                s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                p_next: ptr::null(),
                dependency_flags: 0,
                memory_barrier_count: 0,
                p_memory_barriers: ptr::null(),
                buffer_memory_barrier_count: 1,
                p_buffer_memory_barriers: &b,
                image_memory_barrier_count: 0,
                p_image_memory_barriers: ptr::null(),
            };
            (gfns.cmd_pipeline_barrier2)(cmd, &dep);
        };

        let set_vp_sc = |cmd: VkCommandBuffer| {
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
        };

        let copy_buf = |cmd: VkCommandBuffer, src: VkBuffer, dst: VkBuffer, size: u64| {
            (dfns.cmd_copy_buffer)(cmd, src, dst, 1, &[0, 0, size]);
        };

        let readback_chunks = height.div_ceil(M4_3D_READBACK_CHUNK_ROWS);
        let copy_color_to_rb = |cmd: VkCommandBuffer, src_img: VkImage, dst_buf: VkBuffer| {
            let mut regions = Vec::with_capacity(readback_chunks as usize);
            let mut row = 0u32;
            while row < height {
                let rows_now = M4_3D_READBACK_CHUNK_ROWS.min(height - row);
                regions.push(VkBufferImageCopy {
                    buffer_offset: u64::from(row) * row_bytes,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: VkImageSubresourceLayers {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: [0, row as i32, 0],
                    image_extent: [width, rows_now, 1],
                });
                row += rows_now;
            }
            (dfns.cmd_copy_image_to_buffer)(
                cmd,
                src_img,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                dst_buf,
                regions.len() as u32,
                regions.as_ptr(),
            );
        };

        // --- Submit 1: 4-Pass GPU-Driven Frustum + Hi-Z Occlusion Culling Pipeline ---
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        {
            // Upload geometry & initial indirect/stats buffers
            copy_buf(cmd, occ_vb_up, occ_vb_gpu, occ_vb_bytes);
            copy_buf(cmd, occ_ib_up, occ_ib_gpu, occ_ib_bytes);
            copy_buf(cmd, cube_vb_up, cube_vb_gpu, cube_vb_bytes);
            copy_buf(cmd, cube_ib_up, cube_ib_gpu, cube_ib_bytes);
            copy_buf(cmd, inst_up, all_inst_gpu, inst_bytes);
            copy_buf(cmd, ind_up, ind_gpu, 64);
            copy_buf(cmd, stats_up, stats_gpu, 64);

            buf_barrier(
                cmd,
                all_inst_gpu,
                inst_bytes,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            );
            buf_barrier(
                cmd,
                ind_gpu,
                64,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            );
            buf_barrier(
                cmd,
                stats_gpu,
                64,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            );

            // Pass 1: Depth Pre-Pass + Occluders (1280x720 D32_SFLOAT)
            img_barrier(
                cmd,
                pre_depth_img,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                0,
                1,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            );

            let pre_depth_att = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: pre_depth_view,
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
            let pre_ren = VkRenderingInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                render_area: VkRect2D {
                    offset: [0, 0],
                    extent: [width, height],
                },
                layer_count: 1,
                view_mask: 0,
                color_attachment_count: 0,
                p_color_attachments: ptr::null(),
                p_depth_attachment: (&raw const pre_depth_att).cast(),
                p_stencil_attachment: ptr::null(),
            };
            (dfns.cmd_begin_rendering)(cmd, &pre_ren);
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, prepass_pipe);
            set_vp_sc(cmd);
            (gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                occ_pl,
                0,
                1,
                &occ_set,
                0,
                ptr::null(),
            );
            let zero_off: u64 = 0;
            (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &occ_vb_gpu, &zero_off);
            (dfns.cmd_bind_index_buffer)(cmd, occ_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
            (dfns.cmd_draw_indexed)(cmd, scene.occluder_indices.len() as u32, 1, 0, 0, 0);
            (dfns.cmd_end_rendering)(cmd);

            // Transition pre_depth -> SHADER_READ_ONLY_OPTIMAL for Pass 2a
            img_barrier(
                cmd,
                pre_depth_img,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                0,
                1,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            );

            // Pass 2a: Copy D32_SFLOAT -> Hi-Z Mip 0
            img_barrier(
                cmd,
                hiz_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                0,
                1,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            );
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, copy_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                hiz_step_pl,
                0,
                1,
                &hiz_sets[0],
                0,
                ptr::null(),
            );
            let pc0: [u32; 4] = [width, height, width, height];
            (dfns.cmd_push_constants)(
                cmd,
                hiz_step_pl,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                16,
                pc0.as_ptr().cast(),
            );
            (gfns.cmd_dispatch)(cmd, width.div_ceil(8), height.div_ceil(8), 1);

            img_barrier(
                cmd,
                hiz_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                0,
                1,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            );

            // Pass 2b: Conservative Max Downsample Mip 1..10
            let mip_dims = hiz_mip_dimensions(width, height, mip_levels);
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, down_pipe);
            for lvl in 1..mip_levels as usize {
                let (src_w, src_h) = mip_dims[lvl - 1];
                let (dst_w, dst_h) = mip_dims[lvl];
                img_barrier(
                    cmd,
                    hiz_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    lvl as u32,
                    1,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                );
                (gfns.cmd_bind_descriptor_sets)(
                    cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    hiz_step_pl,
                    0,
                    1,
                    &hiz_sets[lvl],
                    0,
                    ptr::null(),
                );
                let pc_lvl: [u32; 4] = [src_w, src_h, dst_w, dst_h];
                (dfns.cmd_push_constants)(
                    cmd,
                    hiz_step_pl,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    16,
                    pc_lvl.as_ptr().cast(),
                );
                (gfns.cmd_dispatch)(cmd, dst_w.div_ceil(8), dst_h.div_ceil(8), 1);
                img_barrier(
                    cmd,
                    hiz_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    lvl as u32,
                    1,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                );
            }

            // Pass 3: Compute Frustum + Hi-Z Occlusion Culling & Atomic Compaction
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                cull_pl,
                0,
                1,
                &cull_set,
                0,
                ptr::null(),
            );
            (gfns.cmd_dispatch)(cmd, (scene.instances.len() as u32).div_ceil(64), 1, 1);

            buf_barrier(
                cmd,
                ind_gpu,
                64,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
            );
            buf_barrier(
                cmd,
                culled_inst_gpu,
                inst_bytes,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            );
            buf_barrier(
                cmd,
                stats_gpu,
                64,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            );

            // Pass 4: Indirect Instanced Draw into 1280x720 RGBA8 + D32_SFLOAT
            img_barrier(
                cmd,
                color_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                0,
                1,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            );
            img_barrier(
                cmd,
                main_depth_img,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                0,
                1,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            );

            let color_att = VkRenderingAttachmentInfo {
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
                        float32: HIZ_SKY_CLEAR,
                    },
                },
            };
            let depth_att = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: main_depth_view,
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
            let main_ren = VkRenderingInfo {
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
            (dfns.cmd_begin_rendering)(cmd, &main_ren);
            set_vp_sc(cmd);
            // Draw occluder walls + ground
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, occ_color_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                occ_pl,
                0,
                1,
                &occ_set,
                0,
                ptr::null(),
            );
            (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &occ_vb_gpu, &zero_off);
            (dfns.cmd_bind_index_buffer)(cmd, occ_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
            (dfns.cmd_draw_indexed)(cmd, scene.occluder_indices.len() as u32, 1, 0, 0, 0);

            // Draw surviving culled instances via vkCmdDrawIndexedIndirect
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, inst_color_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                inst_pl,
                0,
                1,
                &inst_culled_set,
                0,
                ptr::null(),
            );
            (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &cube_vb_gpu, &zero_off);
            (dfns.cmd_bind_index_buffer)(cmd, cube_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
            (gfns.cmd_draw_indexed_indirect)(cmd, ind_gpu, 0, 1, 20);
            (dfns.cmd_end_rendering)(cmd);

            img_barrier(
                cmd,
                color_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                0,
                1,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            );
            copy_color_to_rb(cmd, color_img, fb_rb);
            copy_buf(cmd, ind_gpu, ind_rb, 64);
            copy_buf(cmd, stats_gpu, stats_rb, 64);
        }
        let gpu_start = Instant::now();
        vk_dev.submit_and_wait(cmd)?;
        let gpu_us = gpu_start.elapsed().as_micros() as u64;

        // --- Submit 2: Unculled Reference Draw of all 288 instances for pixel-for-pixel parity ---
        let ref_cmd = vk_dev.alloc_and_begin_cmd()?;
        {
            img_barrier(
                ref_cmd,
                ref_color_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                0,
                1,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            );
            img_barrier(
                ref_cmd,
                ref_depth_img,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                0,
                1,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            );

            let ref_color_att = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: ref_color_view,
                image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                resolve_mode: 0,
                resolve_image_view: VK_NULL_HANDLE,
                resolve_image_layout: 0,
                load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                clear_value: VkClearValue {
                    color: VkClearColorValue {
                        float32: HIZ_SKY_CLEAR,
                    },
                },
            };
            let ref_depth_att = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: ref_depth_view,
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
            let ref_ren = VkRenderingInfo {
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
                p_color_attachments: &ref_color_att,
                p_depth_attachment: (&raw const ref_depth_att).cast(),
                p_stencil_attachment: ptr::null(),
            };
            let zero_off: u64 = 0;
            (dfns.cmd_begin_rendering)(ref_cmd, &ref_ren);
            set_vp_sc(ref_cmd);
            (dfns.cmd_bind_pipeline)(ref_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, occ_color_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                ref_cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                occ_pl,
                0,
                1,
                &occ_set,
                0,
                ptr::null(),
            );
            (dfns.cmd_bind_vertex_buffers)(ref_cmd, 0, 1, &occ_vb_gpu, &zero_off);
            (dfns.cmd_bind_index_buffer)(ref_cmd, occ_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
            (dfns.cmd_draw_indexed)(ref_cmd, scene.occluder_indices.len() as u32, 1, 0, 0, 0);

            (dfns.cmd_bind_pipeline)(ref_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, inst_color_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                ref_cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                inst_pl,
                0,
                1,
                &inst_ref_set,
                0,
                ptr::null(),
            );
            (dfns.cmd_bind_vertex_buffers)(ref_cmd, 0, 1, &cube_vb_gpu, &zero_off);
            (dfns.cmd_bind_index_buffer)(ref_cmd, cube_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
            (dfns.cmd_draw_indexed)(
                ref_cmd,
                scene.cube_indices.len() as u32,
                scene.instances.len() as u32,
                0,
                0,
                0,
            );
            (dfns.cmd_end_rendering)(ref_cmd);

            img_barrier(
                ref_cmd,
                ref_color_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                0,
                1,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            );
            copy_color_to_rb(ref_cmd, ref_color_img, ref_fb_rb);
        }
        vk_dev.submit_and_wait(ref_cmd)?;

        let ind_vec: Vec<u32> = readback_host_vec(vk_dev, ind_rb_mem, 8)?;
        let stats_vec: Vec<u32> = readback_host_vec(vk_dev, stats_rb_mem, 8)?;
        let culled_fb: Vec<u8> = readback_host_vec(vk_dev, fb_rb_mem, fb_bytes as usize)?;
        let ref_fb: Vec<u8> = readback_host_vec(vk_dev, ref_fb_rb_mem, fb_bytes as usize)?;

        let mut ind_words = [0u32; 8];
        ind_words.copy_from_slice(&ind_vec);
        let mut stats_words = [0u32; 8];
        stats_words.copy_from_slice(&stats_vec);

        Ok(ExecOut {
            ind_words,
            stats_words,
            culled_fb,
            ref_fb,
            readback_chunks,
            gpu_us,
        })
    })();

    // Clean up Vulkan handles deterministically
    unsafe {
        for p in [
            copy_pipe,
            down_pipe,
            cull_pipe,
            prepass_pipe,
            occ_color_pipe,
            inst_color_pipe,
        ] {
            if p != VK_NULL_HANDLE {
                (dfns.destroy_pipeline)(dev, p, ptr::null());
            }
        }
        if desc_pool != VK_NULL_HANDLE {
            (gfns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        for pl in [hiz_step_pl, cull_pl, occ_pl, inst_pl] {
            if pl != VK_NULL_HANDLE {
                (dfns.destroy_pipeline_layout)(dev, pl, ptr::null());
            }
        }
        for dsl in [hiz_step_dsl, cull_dsl, occ_dsl, inst_dsl] {
            if dsl != VK_NULL_HANDLE {
                (gfns.destroy_descriptor_set_layout)(dev, dsl, ptr::null());
            }
        }
        for m in [
            occ_vs_mod,
            inst_vs_mod,
            lit_fs_mod,
            copy_cs_mod,
            down_cs_mod,
            cull_cs_mod,
        ] {
            if m != VK_NULL_HANDLE {
                (dfns.destroy_shader_module)(dev, m, ptr::null());
            }
        }
        for v in hiz_mip_views {
            if v != VK_NULL_HANDLE {
                (dfns.destroy_image_view)(dev, v, ptr::null());
            }
        }
        for v in [
            pre_depth_view,
            hiz_full_view,
            color_view,
            main_depth_view,
            ref_color_view,
            ref_depth_view,
        ] {
            if v != VK_NULL_HANDLE {
                (dfns.destroy_image_view)(dev, v, ptr::null());
            }
        }
        for (img, mem) in [
            (pre_depth_img, pre_depth_mem),
            (hiz_img, hiz_mem),
            (color_img, color_mem),
            (main_depth_img, main_depth_mem),
            (ref_color_img, ref_color_mem),
            (ref_depth_img, ref_depth_mem),
        ] {
            (dfns.destroy_image)(dev, img, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }
        for (buf, mem) in [
            (occ_vb_up, occ_vb_up_mem),
            (occ_vb_gpu, occ_vb_gpu_mem),
            (occ_ib_up, occ_ib_up_mem),
            (occ_ib_gpu, occ_ib_gpu_mem),
            (cube_vb_up, cube_vb_up_mem),
            (cube_vb_gpu, cube_vb_gpu_mem),
            (cube_ib_up, cube_ib_up_mem),
            (cube_ib_gpu, cube_ib_gpu_mem),
            (inst_up, inst_up_mem),
            (all_inst_gpu, all_inst_gpu_mem),
            (culled_inst_gpu, culled_inst_gpu_mem),
            (ubo_buf, ubo_mem),
            (ind_up, ind_up_mem),
            (ind_gpu, ind_gpu_mem),
            (stats_up, stats_up_mem),
            (stats_gpu, stats_gpu_mem),
            (ind_rb, ind_rb_mem),
            (stats_rb, stats_rb_mem),
            (fb_rb, fb_rb_mem),
            (ref_fb_rb, ref_fb_rb_mem),
        ] {
            (dfns.destroy_buffer)(dev, buf, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }
    }
    let _ = allocator.free_dma_buffer(rb_handle.id, recorder);

    let ExecOut {
        ind_words,
        stats_words,
        culled_fb,
        ref_fb,
        readback_chunks,
        gpu_us,
    } = exec_res?;

    let total_evaluated = stats_words[0];
    let frustum_culled = stats_words[1];
    let hiz_occluded = stats_words[2];
    let surviving_drawn = stats_words[3];
    let indirect_instance_count = ind_words[1];

    if total_evaluated != M6_HIZ_TOTAL_INSTANCES as u32
        || frustum_culled + hiz_occluded + surviving_drawn != M6_HIZ_TOTAL_INSTANCES as u32
        || indirect_instance_count != surviving_drawn
    {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::gpu_cull_hiz",
            format!(
                "GPU cull accounting mismatch: eval={total_evaluated} frustum={frustum_culled} hiz={hiz_occluded} surviving={surviving_drawn} indirect_cnt={indirect_instance_count}"
            ),
        ));
    }

    let ssim_vs_unculled = compute_ssim_rgba8(&culled_fb, &ref_fb, width, height);
    let (diff_pixels, max_channel_diff) = diff_rgba8(&culled_fb, &ref_fb);
    let depth_occlusion_inversions =
        check_depth_occlusion_inversions(&culled_fb, &ref_fb, width, height);
    let zero_visual_pop = diff_pixels == 0 && ssim_vs_unculled >= 0.9995;

    let total_wall_time_us = wall_start.elapsed().as_micros() as u64;
    let fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&culled_fb));
    let sha256_hex_val = sha256_hex(&culled_fb);
    let ref_sha256_hex = sha256_hex(&ref_fb);

    if let Some(rec) = recorder {
        let mut fields = std::collections::BTreeMap::new();
        fields.insert(
            "total_instances".to_owned(),
            TelemetryValue::U64(u64::from(total_evaluated)),
        );
        fields.insert(
            "frustum_culled".to_owned(),
            TelemetryValue::U64(u64::from(frustum_culled)),
        );
        fields.insert(
            "hiz_occluded".to_owned(),
            TelemetryValue::U64(u64::from(hiz_occluded)),
        );
        fields.insert(
            "surviving_drawn".to_owned(),
            TelemetryValue::U64(u64::from(surviving_drawn)),
        );
        fields.insert(
            "ssim_vs_unculled".to_owned(),
            TelemetryValue::F64(ssim_vs_unculled),
        );
        fields.insert("gpu_us".to_owned(), TelemetryValue::U64(gpu_us));
        fields.insert(
            "zero_visual_pop".to_owned(),
            TelemetryValue::Bool(zero_visual_pop),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "rhi.m6_gpu_cull_hiz",
            None,
            format!(
                "M6 GPU Frustum+Hi-Z Cull: {total_evaluated} -> {surviving_drawn} drawn ({frustum_culled} frustum, {hiz_occluded} hiz), SSIM={ssim_vs_unculled:.6}, gpu={gpu_us}us"
            ),
            fields,
        );
    }

    Ok(M6GpuCullHizRunResult {
        width,
        height,
        hiz_mip_levels: mip_levels,
        total_instances: total_evaluated,
        frustum_culled,
        hiz_occluded,
        surviving_drawn,
        indirect_instance_count,
        ssim_vs_unculled,
        diff_pixels,
        max_channel_diff,
        depth_occlusion_inversions,
        zero_visual_pop,
        pass_count: compiled_graph.passes.len(),
        pass_order: compiled_graph
            .passes
            .iter()
            .map(|p| p.name.clone())
            .collect(),
        raw_barriers: compiled_graph.raw_barrier_count,
        emitted_barriers: compiled_graph.emitted_barrier_count,
        coalesced_barriers: compiled_graph.coalesced_barrier_count,
        readback_chunks,
        readback_chunk_bytes,
        gpu_us,
        total_wall_time_us,
        fnv1a_64_hex,
        sha256_hex: sha256_hex_val,
        ref_sha256_hex,
        framebuffer_rgba8: culled_fb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_spirv_header(words: &[u32]) {
        assert!(words.len() >= 5);
        assert_eq!(words[0], 0x0723_0203);
        assert_eq!(words[1], 0x0001_0500);
        assert!(words[3] > 1);
    }

    #[test]
    fn hiz_cull_spirv_modules_validate_headers_and_words() {
        assert_spirv_header(&build_m6_hiz_occluder_vert_spv());
        assert_spirv_header(&build_m6_hiz_instanced_vert_spv());
        assert_spirv_header(&build_m6_hiz_lit_frag_spv());
        assert_spirv_header(&build_m6_hiz_copy_depth_comp_spv());
        assert_spirv_header(&build_m6_hiz_downsample_comp_spv());
        assert_spirv_header(&build_m6_hiz_cull_comp_spv());
    }

    #[test]
    fn hiz_scene_has_288_instances_and_non_empty_occluders() {
        let scene = build_m6_hiz_scene();
        assert_eq!(scene.instances.len(), M6_HIZ_TOTAL_INSTANCES);
        assert!(scene.instances.len() >= 256);
        assert!(!scene.occluder_verts.is_empty());
        assert!(!scene.occluder_indices.is_empty());
        assert_eq!(scene.cube_verts.len(), 24);
        assert_eq!(scene.cube_indices.len(), 36);
    }

    #[test]
    fn hiz_mip_chain_dimensions_match_1280x720_to_1x1() {
        let mips = hiz_mip_dimensions(M6_HIZ_WIDTH, M6_HIZ_HEIGHT, M6_HIZ_MIP_LEVELS);
        assert_eq!(mips.len(), 11);
        assert_eq!(mips[0], (1280, 720));
        assert_eq!(mips[4], (80, 45));
        assert_eq!(mips[5], (40, 22));
        assert_eq!(mips[10], (1, 1));
    }
}
