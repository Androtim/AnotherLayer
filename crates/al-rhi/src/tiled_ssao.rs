//! Stage 7 (`M6`) Compute 16x16 Tiled 64-Light Culling & Depth-Aware Bilateral SSAO (`--m6-tiled-ssao`).
//!
//! Vulkan-only (runs identically on Windows and Linux without D3D12 dependencies):
//! - **Pass 1 (Geometry + Depth Pre-Pass):** Renders a 3D multi-corridor / multi-pillar
//!   sanctuary (`1280x720`) into MRT G-Buffer targets (`g_albedo` `RGBA8`, `g_normal` `RGBA16F`,
//!   `g_depth` `D32_SFLOAT`).
//! - **Pass 2 (Compute 16x16 Tiled Light Culling):** Dispatches an `80x45` workgroup grid
//!   computing per-tile min/max depth bounds in `Workgroup` shared memory (`OpAtomicUMin` /
//!   `OpAtomicUMax`), unprojecting the tile frustum slice into a conservative world-space AABB,
//!   and culling **64 dynamic colored point lights** in parallel into per-tile light lists.
//! - **Pass 3 (Compute SSAO + Edge-Preserving Bilateral Blur):** Evaluates a 16-sample rotated
//!   hemisphere SSAO pass from `D32_SFLOAT` + `RGBA16F` normals, followed by separable 9-tap H/V
//!   depth- and normal-aware bilateral blur passes.
//! - **Pass 4 (Tiled Lit + SSAO Composite + Unculled Brute-Force Parity Oracle):** Shades every
//!   pixel using ONLY its tile's culled light list multiplied by blurred SSAO into both `RGBA16F`
//!   and `RGBA8`, then verifies pixel-for-pixel parity against an unculled 64-light + SSAO
//!   reference (`SSIM >= 0.9995`, `avg_lights_per_tile << 64`, `ssao_crevice_contrast > 1.3x`,
//!   `0` NaN/Inf pixels).

use crate::allocator::GpuResourceAllocator;
use crate::deferred_mrt::{create_view_2d, readback_host_vec, upload_host_slice};
use crate::hdr_post::{f16_to_f32, SpirvBuilder};
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::render_graph::{
    GraphVkFns, VkBufferMemoryBarrier2, VkComputePipelineCreateInfo, VkDependencyInfo,
    VkDescriptorBufferInfo, VkDescriptorImageInfo, VkDescriptorPoolCreateInfo,
    VkDescriptorPoolSize, VkDescriptorSetAllocateInfo, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkImageMemoryBarrier2,
    VkWriteDescriptorSet, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use crate::vulkan::{
    VkBuffer, VkBufferImageCopy, VkClearColorValue, VkClearValue, VkCommandBuffer, VkFlags,
    VkGraphicsPipelineCreateInfo, VkImage, VkImageSubresourceLayers, VkImageSubresourceRange,
    VkImageView, VkPipeline, VkPipelineColorBlendAttachmentState,
    VkPipelineColorBlendStateCreateInfo, VkPipelineDepthStencilStateCreateInfo,
    VkPipelineDynamicStateCreateInfo, VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineMultisampleStateCreateInfo,
    VkPipelineRasterizationStateCreateInfo, VkPipelineRenderingCreateInfo,
    VkPipelineShaderStageCreateInfo, VkPipelineVertexInputStateCreateInfo,
    VkPipelineViewportStateCreateInfo, VkRect2D, VkRenderingAttachmentInfo, VkRenderingInfo,
    VkShaderModule, VkShaderModuleCreateInfo, VkStencilOpState, VkVertexInputAttributeDescription,
    VkVertexInputBindingDescription, VkViewport, VulkanDevice, VK_ATTACHMENT_LOAD_OP_CLEAR,
    VK_ATTACHMENT_STORE_OP_STORE, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL, VK_COMPARE_OP_LESS,
    VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT, VK_FALSE,
    VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
    VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_INDEX_TYPE_UINT16,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE,
    VK_PIPELINE_BIND_POINT_GRAPHICS, VK_POLYGON_MODE_FILL, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    VK_QUEUE_FAMILY_IGNORED, VK_SAMPLE_COUNT_1_BIT, VK_SHADER_STAGE_FRAGMENT_BIT,
    VK_SHADER_STAGE_VERTEX_BIT, VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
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
use crate::vulkan_3d::{M4_3D_HEIGHT, M4_3D_WIDTH};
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

const GLSL_FABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_POW: u32 = 26;
const GLSL_EXP: u32 = 27;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_SCLAMP: u32 = 45;

/// Framebuffer width (`1280`).
pub const M6_TILED_WIDTH: u32 = M4_3D_WIDTH;
/// Framebuffer height (`720`).
pub const M6_TILED_HEIGHT: u32 = M4_3D_HEIGHT;
/// Screen tile dimension (`16x16` pixels).
pub const M6_TILED_TILE_SIZE: u32 = 16;
/// Number of horizontal tiles (`80`).
pub const M6_TILED_TILES_X: u32 = M6_TILED_WIDTH / M6_TILED_TILE_SIZE;
/// Number of vertical tiles (`45`).
pub const M6_TILED_TILES_Y: u32 = M6_TILED_HEIGHT / M6_TILED_TILE_SIZE;
/// Total tiles (`3600`).
pub const M6_TILED_TOTAL_TILES: u32 = M6_TILED_TILES_X * M6_TILED_TILES_Y;
/// Number of dynamic colored point lights (`64`).
pub const M6_TILED_LIGHT_COUNT: usize = 64;
/// Number of hemisphere samples evaluated per pixel by SSAO.
pub const M6_SSAO_KERNEL_SAMPLES: usize = 16;

const CAMERA_NEAR: f32 = 0.25;
const CAMERA_FAR: f32 = 36.0;
const SSAO_RADIUS: f32 = 0.72;
const CAMERA_EYE: [f32; 3] = [0.0, 2.45, -1.65];
const CAMERA_TARGET: [f32; 3] = [0.0, 1.05, 8.20];

/// 48-byte scene vertex (`pos`, `normal`, `albedo`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexTiled3d {
    pub pos: [f32; 4],
    pub normal: [f32; 4],
    pub albedo: [f32; 4],
}

const _: () = assert!(size_of::<VertexTiled3d>() == 48);

/// 32-byte dynamic point light descriptor (`world_pos + radius`, `linear_rgb + intensity`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointLightGpu {
    pub pos_radius: [f32; 4],
    pub color_intensity: [f32; 4],
}

const _: () = assert!(size_of::<PointLightGpu>() == 32);

/// 432-byte `std140` scene & SSAO uniform block shared across all passes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TiledSceneUniforms {
    pub vp_col0: [f32; 4],
    pub vp_col1: [f32; 4],
    pub vp_col2: [f32; 4],
    pub vp_col3: [f32; 4],
    pub inv_vp_col0: [f32; 4],
    pub inv_vp_col1: [f32; 4],
    pub inv_vp_col2: [f32; 4],
    pub inv_vp_col3: [f32; 4],
    pub cam_pos_near: [f32; 4],
    pub screen_far: [f32; 4],
    pub grid_counts: [u32; 4],
    pub ssao_samples: [[f32; 4]; M6_SSAO_KERNEL_SAMPLES],
}

const _: () = assert!(size_of::<TiledSceneUniforms>() == 432);

/// Complete 3D multi-corridor / multi-pillar scene + 64 colored point lights.
#[derive(Debug, Clone)]
pub struct TiledSsaoSceneData {
    pub vertices: Vec<VertexTiled3d>,
    pub indices: Vec<u16>,
    pub lights: Vec<PointLightGpu>,
    pub uniforms: TiledSceneUniforms,
    pub vp_matrix: [f32; 16],
}

/// Live RTX hardware metrics returned by [`execute_m6_tiled_ssao`].
#[derive(Debug, Clone)]
pub struct M6TiledSsaoRunResult {
    pub width: u32,
    pub height: u32,
    pub tile_size: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub total_tiles: u32,
    pub light_count: u32,
    pub min_lights_per_tile: u32,
    pub max_lights_per_tile: u32,
    pub avg_lights_per_tile: f64,
    pub tiles_culled_to_zero: u32,
    pub total_tile_light_refs: u64,
    pub ssao_open_mean: f64,
    pub ssao_crevice_mean: f64,
    pub ssao_crevice_contrast: f64,
    pub ssao_edge_bleed_diff: f64,
    pub ssim_vs_unculled: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub nan_inf_pixels: usize,
    pub depth_occlusion_inversions: usize,
    pub pass_count: usize,
    pub raw_barriers: usize,
    pub emitted_barriers: usize,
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

fn invert_mat4_col_major(m: &[f32; 16]) -> [f32; 16] {
    let mut inv = [0.0f32; 16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15]
        + m[9] * m[7] * m[14]
        + m[13] * m[6] * m[11]
        - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15]
        - m[8] * m[7] * m[14]
        - m[12] * m[6] * m[11]
        + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15]
        + m[8] * m[7] * m[13]
        + m[12] * m[5] * m[11]
        - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14]
        - m[8] * m[6] * m[13]
        - m[12] * m[5] * m[10]
        + m[12] * m[6] * m[9];

    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15]
        - m[9] * m[3] * m[14]
        - m[13] * m[2] * m[11]
        + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15]
        + m[8] * m[3] * m[14]
        + m[12] * m[2] * m[11]
        - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15]
        - m[8] * m[3] * m[13]
        - m[12] * m[1] * m[11]
        + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14]
        + m[8] * m[2] * m[13]
        + m[12] * m[1] * m[10]
        - m[12] * m[2] * m[9];

    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15]
        + m[5] * m[3] * m[14]
        + m[13] * m[2] * m[7]
        - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15]
        - m[4] * m[3] * m[14]
        - m[12] * m[2] * m[7]
        + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15]
        + m[4] * m[3] * m[13]
        + m[12] * m[1] * m[7]
        - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14]
        - m[4] * m[2] * m[13]
        - m[12] * m[1] * m[6]
        + m[12] * m[2] * m[5];

    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11]
        - m[5] * m[3] * m[10]
        - m[9] * m[2] * m[7]
        + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11]
        + m[4] * m[3] * m[10]
        + m[8] * m[2] * m[7]
        - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11]
        - m[4] * m[3] * m[9]
        - m[8] * m[1] * m[7]
        + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10]
        + m[4] * m[2] * m[9]
        + m[8] * m[1] * m[6]
        - m[8] * m[2] * m[5];

    let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    let inv_det = if det.abs() > 1e-12 { 1.0 / det } else { 0.0 };
    for v in &mut inv {
        *v *= inv_det;
    }
    inv
}

fn build_tiled_camera_vp(aspect: f32) -> [f32; 16] {
    let f = normalize3(sub3(CAMERA_TARGET, CAMERA_EYE));
    let r = normalize3(cross3([0.0, 1.0, 0.0], f));
    let u = cross3(f, r);

    let fov_y = 56.0f32.to_radians();
    let fy = 1.0 / (fov_y * 0.5).tan();
    let fx = fy / aspect;
    let z_scale = CAMERA_FAR / (CAMERA_FAR - CAMERA_NEAR);
    let z_bias = -(CAMERA_FAR * CAMERA_NEAR) / (CAMERA_FAR - CAMERA_NEAR);

    let tx = -dot3(r, CAMERA_EYE);
    let ty = -dot3(u, CAMERA_EYE);
    let tz = -dot3(f, CAMERA_EYE);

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

fn project_world_to_pixel(vp: &[f32; 16], p: [f32; 3], w: u32, h: u32) -> Option<(u32, u32, f32)> {
    let cx = vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12];
    let cy = vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13];
    let cz = vp[2] * p[0] + vp[6] * p[1] + vp[10] * p[2] + vp[14];
    let cw = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
    if cw <= 0.01 {
        return None;
    }
    let nx = cx / cw;
    let ny = cy / cw;
    let nz = cz / cw;
    if !(-0.98..=0.98).contains(&nx) || !(-0.98..=0.98).contains(&ny) || !(0.0..=1.0).contains(&nz)
    {
        return None;
    }
    let px = ((nx * 0.5 + 0.5) * (w as f32)).clamp(0.0, (w - 1) as f32) as u32;
    let py = ((ny * 0.5 + 0.5) * (h as f32)).clamp(0.0, (h - 1) as f32) as u32;
    Some((px, py, nz))
}

fn push_box(
    verts: &mut Vec<VertexTiled3d>,
    indices: &mut Vec<u16>,
    center: [f32; 3],
    half: [f32; 3],
    color: [f32; 3],
    spec: f32,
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

    for (n, quad) in faces {
        let base = verts.len() as u16;
        for q in quad {
            verts.push(VertexTiled3d {
                pos: [q[0], q[1], q[2], 1.0],
                normal: [n[0], n[1], n[2], 0.0],
                albedo: [color[0], color[1], color[2], spec],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn build_ssao_hemisphere_kernel() -> [[f32; 4]; M6_SSAO_KERNEL_SAMPLES] {
    let mut kernel = [[0.0f32; 4]; M6_SSAO_KERNEL_SAMPLES];
    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let mut next_f = || -> f32 {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        let v = seed.wrapping_mul(0x2545_f491_4f6c_dd1d);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    };

    for (i, slot) in kernel.iter_mut().enumerate() {
        let mut x = next_f() * 2.0 - 1.0;
        let mut y = next_f() * 2.0 - 1.0;
        let mut z = 0.22 + next_f() * 0.78;
        let len = (x * x + y * y + z * z).sqrt().max(1e-4);
        x /= len;
        y /= len;
        z /= len;
        let t = (i as f32) / (M6_SSAO_KERNEL_SAMPLES as f32);
        let scale = 0.14 + 0.86 * t * t;
        *slot = [x * scale, y * scale, z * scale, 0.0];
    }
    kernel
}

/// Builds the 3D multi-corridor / multi-pillar sanctuary and 64 colored point lights.
#[must_use]
pub fn build_m6_tiled_ssao_scene() -> TiledSsaoSceneData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    // 1. Tiled stone floor (8 x 10 grid across x in [-6.8, 6.8], z in [-0.5, 16.5])
    let tile_w = 1.70f32;
    let tile_d = 1.70f32;
    for iz in 0..10 {
        for ix in 0..8 {
            let cx = -6.8 + (ix as f32 + 0.5) * tile_w;
            let cz = -0.5 + (iz as f32 + 0.5) * tile_d;
            let is_light = (ix + iz) % 2 == 0;
            let color = if is_light {
                [0.54, 0.50, 0.46]
            } else {
                [0.37, 0.40, 0.45]
            };
            push_box(
                &mut vertices,
                &mut indices,
                [cx, -0.10, cz],
                [tile_w * 0.5, 0.10, tile_d * 0.5],
                color,
                0.7,
            );
        }
    }

    // 2. Outer left & right corridor walls + protruding buttresses creating recessed alcoves
    push_box(
        &mut vertices,
        &mut indices,
        [-6.45, 2.0, 8.0],
        [0.35, 2.0, 8.5],
        [0.48, 0.45, 0.42],
        0.5,
    );
    push_box(
        &mut vertices,
        &mut indices,
        [6.45, 2.0, 8.0],
        [0.35, 2.0, 8.5],
        [0.48, 0.45, 0.42],
        0.5,
    );
    for z in [1.8f32, 5.2, 8.6, 12.0, 15.0] {
        push_box(
            &mut vertices,
            &mut indices,
            [-5.65, 1.90, z],
            [0.45, 1.90, 0.45],
            [0.62, 0.55, 0.48],
            0.6,
        );
        push_box(
            &mut vertices,
            &mut indices,
            [5.65, 1.90, z],
            [0.45, 1.90, 0.45],
            [0.62, 0.55, 0.48],
            0.6,
        );
    }

    // 3. Back sanctuary wall + stepped altar platform
    push_box(
        &mut vertices,
        &mut indices,
        [0.0, 2.25, 16.35],
        [6.80, 2.25, 0.35],
        [0.50, 0.47, 0.45],
        0.6,
    );
    push_box(
        &mut vertices,
        &mut indices,
        [0.0, 0.22, 14.8],
        [2.20, 0.22, 1.15],
        [0.58, 0.54, 0.48],
        0.8,
    );
    push_box(
        &mut vertices,
        &mut indices,
        [0.0, 0.62, 15.1],
        [1.10, 0.40, 0.65],
        [0.68, 0.62, 0.52],
        0.9,
    );
    push_box(
        &mut vertices,
        &mut indices,
        [0.0, 1.50, 15.2],
        [0.42, 0.65, 0.36],
        [0.78, 0.72, 0.64],
        1.0,
    );

    // 4. Two inner colonnades (left x=-2.25, right x=+2.25) with stepped plinths + capitals
    for (idx, z) in [2.1f32, 4.9, 7.7, 10.5, 13.3].iter().enumerate() {
        for side in [-1.0f32, 1.0] {
            let x = side * 2.25;
            // Base plinth
            push_box(
                &mut vertices,
                &mut indices,
                [x, 0.18, *z],
                [0.64, 0.18, 0.64],
                [0.56, 0.52, 0.48],
                0.7,
            );
            // Pillar shaft
            let shaft_col = if idx % 2 == 0 {
                [0.66, 0.62, 0.56]
            } else {
                [0.58, 0.60, 0.64]
            };
            push_box(
                &mut vertices,
                &mut indices,
                [x, 1.80, *z],
                [0.42, 1.44, 0.42],
                shaft_col,
                0.8,
            );
            // Capital
            push_box(
                &mut vertices,
                &mut indices,
                [x, 3.38, *z],
                [0.62, 0.16, 0.62],
                [0.62, 0.58, 0.52],
                0.7,
            );
        }
    }

    // 5. Dividing corridor baffle walls between pillars (creating true left/center/right corridors)
    for (z, h) in [(3.5f32, 1.35), (9.1, 1.55)] {
        for side in [-1.0f32, 1.0] {
            push_box(
                &mut vertices,
                &mut indices,
                [side * 2.25, h * 0.5, z],
                [0.24, h * 0.5, 0.78],
                [0.46, 0.44, 0.42],
                0.5,
            );
        }
    }

    // 6. Overhead arch beams spanning across colonnades (leaving sky strips visible)
    for z in [4.9f32, 10.5, 13.3] {
        push_box(
            &mut vertices,
            &mut indices,
            [0.0, 3.74, z],
            [6.10, 0.22, 0.46],
            [0.52, 0.49, 0.46],
            0.5,
        );
    }

    // 7. Foreground & mid-ground sculpted plinths + corner crates in center corridor
    push_box(
        &mut vertices,
        &mut indices,
        [-0.95, 0.34, 6.2],
        [0.42, 0.34, 0.42],
        [0.64, 0.56, 0.48],
        0.9,
    );
    push_box(
        &mut vertices,
        &mut indices,
        [0.95, 0.42, 8.8],
        [0.44, 0.42, 0.44],
        [0.54, 0.60, 0.66],
        0.9,
    );

    // 64 Dynamic Colored Point Lights across all 3 corridors, alcoves, and upper bays
    let mut lights = Vec::with_capacity(M6_TILED_LIGHT_COUNT);
    let palette: [[f32; 3]; 8] = [
        [1.00, 0.58, 0.18], // warm amber torch
        [0.16, 0.84, 1.00], // electric cyan
        [0.98, 0.30, 0.58], // coral magenta
        [0.24, 0.96, 0.52], // emerald crystal
        [1.00, 0.82, 0.40], // golden sconce
        [0.42, 0.58, 1.00], // cobalt blue
        [0.82, 0.40, 1.00], // violet accent
        [1.00, 0.44, 0.24], // copper ember
    ];

    // 18 left corridor lights (x in [-4.9, -3.3], z in [1.0..15.2])
    for i in 0..18usize {
        let z = 0.9 + (i as f32) * 0.84;
        let x = if i % 2 == 0 { -4.85 } else { -3.45 };
        let y = if i % 3 == 0 { 1.45 } else { 0.85 };
        let col = palette[i % 4];
        lights.push(PointLightGpu {
            pos_radius: [x, y, z, 2.35],
            color_intensity: [col[0], col[1], col[2], 3.10],
        });
    }
    // 18 right corridor lights (x in [+3.3, +4.9], z in [1.0..15.2])
    for i in 0..18usize {
        let z = 0.9 + (i as f32) * 0.84;
        let x = if i % 2 == 0 { 4.85 } else { 3.45 };
        let y = if i % 3 == 0 { 1.45 } else { 0.85 };
        let col = palette[4 + (i % 4)];
        lights.push(PointLightGpu {
            pos_radius: [x, y, z, 2.35],
            color_intensity: [col[0], col[1], col[2], 3.10],
        });
    }
    // 16 center nave pillar-flank & pedestal lights
    for i in 0..16usize {
        let z = 1.4 + (i as f32) * 0.92;
        let x = match i % 3 {
            0 => -1.35,
            1 => 1.35,
            _ => 0.0,
        };
        let y = if i % 2 == 0 { 1.15 } else { 2.05 };
        let col = palette[(i * 3 + 1) % 8];
        lights.push(PointLightGpu {
            pos_radius: [x, y, z, 2.45],
            color_intensity: [col[0], col[1], col[2], 2.75],
        });
    }
    // 12 upper vault / back sanctuary lights
    for i in 0..12usize {
        let z = 3.2 + (i as f32) * 1.12;
        let x = ((i as f32) - 5.5) * 0.68;
        let y = 2.85 + ((i % 2) as f32) * 0.45;
        let col = palette[(i * 5 + 2) % 8];
        lights.push(PointLightGpu {
            pos_radius: [x, y, z, 2.70],
            color_intensity: [col[0], col[1], col[2], 2.60],
        });
    }
    debug_assert_eq!(lights.len(), M6_TILED_LIGHT_COUNT);

    let vp = build_tiled_camera_vp((M6_TILED_WIDTH as f32) / (M6_TILED_HEIGHT as f32));
    let inv_vp = invert_mat4_col_major(&vp);
    let uniforms = TiledSceneUniforms {
        vp_col0: [vp[0], vp[1], vp[2], vp[3]],
        vp_col1: [vp[4], vp[5], vp[6], vp[7]],
        vp_col2: [vp[8], vp[9], vp[10], vp[11]],
        vp_col3: [vp[12], vp[13], vp[14], vp[15]],
        inv_vp_col0: [inv_vp[0], inv_vp[1], inv_vp[2], inv_vp[3]],
        inv_vp_col1: [inv_vp[4], inv_vp[5], inv_vp[6], inv_vp[7]],
        inv_vp_col2: [inv_vp[8], inv_vp[9], inv_vp[10], inv_vp[11]],
        inv_vp_col3: [inv_vp[12], inv_vp[13], inv_vp[14], inv_vp[15]],
        cam_pos_near: [CAMERA_EYE[0], CAMERA_EYE[1], CAMERA_EYE[2], CAMERA_NEAR],
        screen_far: [
            M6_TILED_WIDTH as f32,
            M6_TILED_HEIGHT as f32,
            CAMERA_FAR,
            SSAO_RADIUS,
        ],
        grid_counts: [
            M6_TILED_WIDTH,
            M6_TILED_HEIGHT,
            M6_TILED_TILES_X,
            M6_TILED_LIGHT_COUNT as u32,
        ],
        ssao_samples: build_ssao_hemisphere_kernel(),
    };

    TiledSsaoSceneData {
        vertices,
        indices,
        lights,
        uniforms,
        vp_matrix: vp,
    }
}

// ============================================================================
// SPIR-V 1.5 Shader Generators (Pure Rust, Zero External Crates)
// ============================================================================

fn emit_scene_uniform_decorations(s: &mut SpirvBuilder, t_ubo: u32, t_arr16_v4f: u32) {
    s.emit(71, &[t_arr16_v4f, 6, 16]); // ArrayStride 16
    s.emit(71, &[t_ubo, 2]); // Block
    for m in 0..12u32 {
        s.emit(72, &[t_ubo, m, 35, m * 16]);
    }
}

fn emit_mat4_vec4_mul(s: &mut SpirvBuilder, t_f32: u32, t_v4f: u32, cols: [u32; 4], v: u32) -> u32 {
    let vx = s.id();
    let vy = s.id();
    let vz = s.id();
    let vw = s.id();
    s.emit(81, &[t_f32, vx, v, 0]);
    s.emit(81, &[t_f32, vy, v, 1]);
    s.emit(81, &[t_f32, vz, v, 2]);
    s.emit(81, &[t_f32, vw, v, 3]);

    let p0 = s.id();
    let p1 = s.id();
    let p2 = s.id();
    let p3 = s.id();
    s.emit(142, &[t_v4f, p0, cols[0], vx]); // OpVectorTimesScalar
    s.emit(142, &[t_v4f, p1, cols[1], vy]);
    s.emit(142, &[t_v4f, p2, cols[2], vz]);
    s.emit(142, &[t_v4f, p3, cols[3], vw]);

    let s01 = s.id();
    let s23 = s.id();
    let res = s.id();
    s.emit(129, &[t_v4f, s01, p0, p1]); // OpFAdd
    s.emit(129, &[t_v4f, s23, p2, p3]);
    s.emit(129, &[t_v4f, res, s01, s23]);
    res
}

fn emit_dot3(s: &mut SpirvBuilder, t_f32: u32, a: u32, b: u32) -> u32 {
    let d = s.id();
    s.emit(148, &[t_f32, d, a, b]);
    d
}

fn emit_normalize3(
    s: &mut SpirvBuilder,
    glsl: u32,
    t_f32: u32,
    t_v3f: u32,
    v: u32,
    f_tiny: u32,
) -> u32 {
    let nn = emit_dot3(s, t_f32, v, v);
    let nn_safe = s.id();
    let inv_len = s.id();
    let out = s.id();
    s.emit(12, &[t_f32, nn_safe, glsl, GLSL_FMAX, nn, f_tiny]);
    s.emit(12, &[t_f32, inv_len, glsl, GLSL_INVERSE_SQRT, nn_safe]);
    s.emit(142, &[t_v3f, out, v, inv_len]);
    out
}

fn emit_cross3(s: &mut SpirvBuilder, t_f32: u32, t_v3f: u32, a: u32, b: u32) -> u32 {
    let ax = s.id();
    let ay = s.id();
    let az = s.id();
    let bx = s.id();
    let by = s.id();
    let bz = s.id();
    s.emit(81, &[t_f32, ax, a, 0]);
    s.emit(81, &[t_f32, ay, a, 1]);
    s.emit(81, &[t_f32, az, a, 2]);
    s.emit(81, &[t_f32, bx, b, 0]);
    s.emit(81, &[t_f32, by, b, 1]);
    s.emit(81, &[t_f32, bz, b, 2]);

    let mut term = |u1: u32, v1: u32, u2: u32, v2: u32| -> u32 {
        let m1 = s.id();
        let m2 = s.id();
        let d = s.id();
        s.emit(133, &[t_f32, m1, u1, v1]);
        s.emit(133, &[t_f32, m2, u2, v2]);
        s.emit(131, &[t_f32, d, m1, m2]);
        d
    };
    let rx = term(ay, bz, az, by);
    let ry = term(az, bx, ax, bz);
    let rz = term(ax, by, ay, bx);
    let out = s.id();
    s.emit(80, &[t_v3f, out, rx, ry, rz]);
    out
}

fn emit_linear_z(
    s: &mut SpirvBuilder,
    glsl: u32,
    t_f32: u32,
    depth: u32,
    near_v: u32,
    far_v: u32,
    f_tiny: u32,
) -> u32 {
    let fn_prod = s.id();
    let f_minus_n = s.id();
    let d_scaled = s.id();
    let denom_raw = s.id();
    let denom = s.id();
    let res = s.id();
    s.emit(133, &[t_f32, fn_prod, far_v, near_v]); // far * near
    s.emit(131, &[t_f32, f_minus_n, far_v, near_v]); // far - near
    s.emit(133, &[t_f32, d_scaled, depth, f_minus_n]); // depth * (far - near)
    s.emit(131, &[t_f32, denom_raw, far_v, d_scaled]); // far - depth*(far - near)
    s.emit(12, &[t_f32, denom, glsl, GLSL_FMAX, denom_raw, f_tiny]);
    s.emit(136, &[t_f32, res, fn_prod, denom]);
    res
}

struct UnprojectTypes {
    glsl: u32,
    t_f32: u32,
    t_v3f: u32,
    t_v4f: u32,
    inv_cols: [u32; 4],
    f1: u32,
    f_tiny: u32,
}

fn emit_unproject_world(
    s: &mut SpirvBuilder,
    ty: &UnprojectTypes,
    ndc_x: u32,
    ndc_y: u32,
    depth: u32,
) -> u32 {
    let clip = s.id();
    s.emit(80, &[ty.t_v4f, clip, ndc_x, ndc_y, depth, ty.f1]);
    let w4 = emit_mat4_vec4_mul(s, ty.t_f32, ty.t_v4f, ty.inv_cols, clip);
    let wx = s.id();
    let wy = s.id();
    let wz = s.id();
    let ww = s.id();
    s.emit(81, &[ty.t_f32, wx, w4, 0]);
    s.emit(81, &[ty.t_f32, wy, w4, 1]);
    s.emit(81, &[ty.t_f32, wz, w4, 2]);
    s.emit(81, &[ty.t_f32, ww, w4, 3]);
    let abs_w = s.id();
    let safe_w = s.id();
    let inv_w = s.id();
    let w3 = s.id();
    let out = s.id();
    s.emit(12, &[ty.t_f32, abs_w, ty.glsl, GLSL_FABS, ww]);
    s.emit(
        12,
        &[ty.t_f32, safe_w, ty.glsl, GLSL_FMAX, abs_w, ty.f_tiny],
    );
    s.emit(136, &[ty.t_f32, inv_w, ty.f1, safe_w]);
    s.emit(80, &[ty.t_v3f, w3, wx, wy, wz]);
    s.emit(142, &[ty.t_v3f, out, w3, inv_w]);
    out
}

/// Pass 1 Vertex SPIR-V 1.5 shader (`VertexTiled3d` -> `gl_Position`, `out_norm`, `out_albedo`).
#[must_use]
pub fn build_m6_tiled_gbuffer_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let ubo_var = s.id();
    let in_pos = s.id();
    let in_norm = s.id();
    let in_alb = s.id();
    let gl_pos = s.id();
    let out_norm = s.id();
    let out_alb = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_u32 = s.id();
    let t_v4f = s.id();
    let t_v4u = s.id();
    let t_arr16_v4f = s.id();
    let t_ubo = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_in_v4f = s.id();
    let t_ptr_out_v4f = s.id();

    s.emit(17, &[1]); // Capability Shader
    s.emit(14, &[0, 1]); // MemoryModel Logical GLSL450
    s.entry_point(
        0,
        main_id,
        "main",
        &[in_pos, in_norm, in_alb, gl_pos, out_norm, out_alb],
    );

    emit_scene_uniform_decorations(&mut s, t_ubo, t_arr16_v4f);
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);
    s.emit(71, &[gl_pos, 11, 0]);
    s.emit(71, &[in_pos, 30, 0]);
    s.emit(71, &[in_norm, 30, 1]);
    s.emit(71, &[in_alb, 30, 2]);
    s.emit(71, &[out_norm, 30, 0]);
    s.emit(71, &[out_alb, 30, 1]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(23, &[t_v4u, t_u32, 4]);

    let c_u: [u32; 4] = [s.id(), s.id(), s.id(), s.id()];
    let c16_u = s.id();
    for (i, &cid) in c_u.iter().enumerate() {
        s.emit(43, &[t_u32, cid, i as u32]);
    }
    s.emit(43, &[t_u32, c16_u, M6_SSAO_KERNEL_SAMPLES as u32]);

    s.emit(28, &[t_arr16_v4f, t_v4f, c16_u]);
    s.emit(
        30,
        &[
            t_ubo,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4u,
            t_arr16_v4f,
        ],
    );
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_in_v4f, 1, t_v4f]);
    s.emit(32, &[t_ptr_out_v4f, 3, t_v4f]);

    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_in_v4f, in_pos, 1]);
    s.emit(59, &[t_ptr_in_v4f, in_norm, 1]);
    s.emit(59, &[t_ptr_in_v4f, in_alb, 1]);
    s.emit(59, &[t_ptr_out_v4f, gl_pos, 3]);
    s.emit(59, &[t_ptr_out_v4f, out_norm, 3]);
    s.emit(59, &[t_ptr_out_v4f, out_alb, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    s.emit(248, &[entry_lbl]);

    let mut cols = [0u32; 4];
    for i in 0..4 {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4f, p, ubo_var, c_u[i]]);
        s.emit(61, &[t_v4f, v, p]);
        cols[i] = v;
    }
    let pos = s.id();
    let norm = s.id();
    let alb = s.id();
    s.emit(61, &[t_v4f, pos, in_pos]);
    s.emit(61, &[t_v4f, norm, in_norm]);
    s.emit(61, &[t_v4f, alb, in_alb]);

    let clip = emit_mat4_vec4_mul(&mut s, t_f32, t_v4f, cols, pos);
    s.emit(62, &[gl_pos, clip]);
    s.emit(62, &[out_norm, norm]);
    s.emit(62, &[out_alb, alb]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Pass 1 MRT Fragment SPIR-V 1.5 shader outputting `g_albedo` (`loc 0`) & `g_normal` (`loc 1`).
#[must_use]
pub fn build_m6_tiled_gbuffer_frag_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let in_norm = s.id();
    let in_alb = s.id();
    let out_alb = s.id();
    let out_norm = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_ptr_in_v4f = s.id();
    let t_ptr_out_v4f = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(4, main_id, "main", &[in_norm, in_alb, out_alb, out_norm]);
    s.emit(16, &[main_id, 7]); // OriginUpperLeft

    s.emit(71, &[in_norm, 30, 0]);
    s.emit(71, &[in_alb, 30, 1]);
    s.emit(71, &[out_alb, 30, 0]);
    s.emit(71, &[out_norm, 30, 1]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(32, &[t_ptr_in_v4f, 1, t_v4f]);
    s.emit(32, &[t_ptr_out_v4f, 3, t_v4f]);

    let f1 = s.id();
    let f_tiny = s.id();
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_tiny, 1e-6f32.to_bits()]);

    s.emit(59, &[t_ptr_in_v4f, in_norm, 1]);
    s.emit(59, &[t_ptr_in_v4f, in_alb, 1]);
    s.emit(59, &[t_ptr_out_v4f, out_alb, 3]);
    s.emit(59, &[t_ptr_out_v4f, out_norm, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    s.emit(248, &[entry_lbl]);

    let n4 = s.id();
    let a4 = s.id();
    s.emit(61, &[t_v4f, n4, in_norm]);
    s.emit(61, &[t_v4f, a4, in_alb]);

    let nx = s.id();
    let ny = s.id();
    let nz = s.id();
    let n3 = s.id();
    s.emit(81, &[t_f32, nx, n4, 0]);
    s.emit(81, &[t_f32, ny, n4, 1]);
    s.emit(81, &[t_f32, nz, n4, 2]);
    s.emit(80, &[t_v3f, n3, nx, ny, nz]);
    let n_unit = emit_normalize3(&mut s, glsl, t_f32, t_v3f, n3, f_tiny);

    let ax = s.id();
    let ay = s.id();
    let az = s.id();
    let aw = s.id();
    s.emit(81, &[t_f32, ax, a4, 0]);
    s.emit(81, &[t_f32, ay, a4, 1]);
    s.emit(81, &[t_f32, az, a4, 2]);
    s.emit(81, &[t_f32, aw, a4, 3]);
    let ux = s.id();
    let uy = s.id();
    let uz = s.id();
    s.emit(81, &[t_f32, ux, n_unit, 0]);
    s.emit(81, &[t_f32, uy, n_unit, 1]);
    s.emit(81, &[t_f32, uz, n_unit, 2]);

    let rt_alb = s.id();
    let rt_norm = s.id();
    s.emit(80, &[t_v4f, rt_alb, ax, ay, az, f1]);
    s.emit(80, &[t_v4f, rt_norm, ux, uy, uz, aw]);
    s.emit(62, &[out_alb, rt_alb]);
    s.emit(62, &[out_norm, rt_norm]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Pass 2 Compute SPIR-V 1.5 shader (`16x16` workgroup, `80x45` grid):
/// Computes per-tile min/max depth in `Workgroup` shared memory (`OpAtomicUMin` / `OpAtomicUMax`),
/// unprojects the 8 tile frustum corners into a conservative world-space AABB, and culls 64 lights
/// in parallel into `tile_light_counts` and `tile_light_indices`.
#[must_use]
pub fn build_m6_tiled_light_cull_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_gid = s.id();
    let gl_wg = s.id();
    let gl_lidx = s.id();

    let ubo_var = s.id();
    let depth_var = s.id();
    let lights_var = s.id();
    let counts_var = s.id();
    let indices_var = s.id();

    let s_min_d = s.id();
    let s_max_d = s.id();
    let s_tile_cnt = s.id();
    let s_has_geom = s.id();
    let s_aabb_min = s.id();
    let s_aabb_max = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v3u = s.id();
    let t_v4u = s.id();
    let t_v2i = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_arr16_v4f = s.id();
    let t_ubo = s.id();
    let t_sampled_img = s.id();
    let t_light = s.id();
    let t_rt_light = s.id();
    let t_ssbo_lights = s.id();
    let t_rt_u32 = s.id();
    let t_ssbo_u32 = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_in_u32 = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_ubo_v4u = s.id();
    let t_ptr_sampled = s.id();
    let t_ptr_ssbo_lights = s.id();
    let t_ptr_ssbo_v4f = s.id();
    let t_ptr_ssbo_u32_arr = s.id();
    let t_ptr_ssbo_u32 = s.id();
    let t_ptr_wg_u32 = s.id();
    let t_ptr_wg_v4f = s.id();

    s.emit(17, &[1]); // Capability Shader
    s.emit(14, &[0, 1]); // MemoryModel Logical GLSL450
    s.entry_point(
        5,
        main_id,
        "main",
        &[
            gl_gid,
            gl_wg,
            gl_lidx,
            ubo_var,
            depth_var,
            lights_var,
            counts_var,
            indices_var,
            s_min_d,
            s_max_d,
            s_tile_cnt,
            s_has_geom,
            s_aabb_min,
            s_aabb_max,
        ],
    );
    s.emit(
        16,
        &[main_id, 17, M6_TILED_TILE_SIZE, M6_TILED_TILE_SIZE, 1],
    );

    s.emit(71, &[gl_gid, 11, 28]); // BuiltIn GlobalInvocationId
    s.emit(71, &[gl_wg, 11, 26]); // BuiltIn WorkgroupId
    s.emit(71, &[gl_lidx, 11, 29]); // BuiltIn LocalInvocationIndex

    emit_scene_uniform_decorations(&mut s, t_ubo, t_arr16_v4f);
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);
    s.emit(71, &[depth_var, 34, 0]);
    s.emit(71, &[depth_var, 33, 1]);

    s.emit(72, &[t_light, 0, 35, 0]);
    s.emit(72, &[t_light, 1, 35, 16]);
    s.emit(71, &[t_rt_light, 6, 32]);
    s.emit(71, &[t_ssbo_lights, 2]);
    s.emit(72, &[t_ssbo_lights, 0, 35, 0]);
    s.emit(71, &[lights_var, 34, 0]);
    s.emit(71, &[lights_var, 33, 2]);
    s.emit(71, &[lights_var, 24]); // NonWritable

    s.emit(71, &[t_rt_u32, 6, 4]);
    s.emit(71, &[t_ssbo_u32, 2]);
    s.emit(72, &[t_ssbo_u32, 0, 35, 0]);
    s.emit(71, &[counts_var, 34, 0]);
    s.emit(71, &[counts_var, 33, 3]);
    s.emit(71, &[indices_var, 34, 0]);
    s.emit(71, &[indices_var, 33, 4]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(23, &[t_v2i, t_i32, 2]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);

    let c0_u = s.id();
    let c1_u = s.id();
    let c2_u = s.id();
    let c4_u = s.id();
    let c5_u = s.id();
    let c6_u = s.id();
    let c7_u = s.id();
    let c10_u = s.id();
    let c16_u = s.id();
    let c_tile_sz = s.id();
    let c_max_lights = s.id();
    let c_barrier_sem = s.id();
    let c_init_min = s.id();
    let c0_i = s.id();
    let f0 = s.id();
    let f1 = s.id();
    let f2 = s.id();
    let f_sky_d = s.id();
    let f_eps = s.id();
    let f_tiny = s.id();
    let f_big = s.id();
    let f_neg_big = s.id();

    s.emit(43, &[t_u32, c0_u, 0]);
    s.emit(43, &[t_u32, c1_u, 1]);
    s.emit(43, &[t_u32, c2_u, 2]);
    s.emit(43, &[t_u32, c4_u, 4]);
    s.emit(43, &[t_u32, c5_u, 5]);
    s.emit(43, &[t_u32, c6_u, 6]);
    s.emit(43, &[t_u32, c7_u, 7]);
    s.emit(43, &[t_u32, c10_u, 10]);
    s.emit(43, &[t_u32, c16_u, M6_SSAO_KERNEL_SAMPLES as u32]);
    s.emit(43, &[t_u32, c_tile_sz, M6_TILED_TILE_SIZE]);
    s.emit(43, &[t_u32, c_max_lights, M6_TILED_LIGHT_COUNT as u32]);
    s.emit(43, &[t_u32, c_barrier_sem, 0x108]); // AcquireRelease | WorkgroupMemory
    s.emit(43, &[t_u32, c_init_min, 1.0f32.to_bits()]);
    s.emit(43, &[t_i32, c0_i, 0]);
    s.emit(43, &[t_f32, f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, f2, 2.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_sky_d, 0.99999f32.to_bits()]);
    s.emit(43, &[t_f32, f_eps, 0.02f32.to_bits()]);
    s.emit(43, &[t_f32, f_tiny, 1e-6f32.to_bits()]);
    s.emit(43, &[t_f32, f_big, 1e9f32.to_bits()]);
    s.emit(43, &[t_f32, f_neg_big, (-1e9f32).to_bits()]);

    s.emit(28, &[t_arr16_v4f, t_v4f, c16_u]);
    s.emit(
        30,
        &[
            t_ubo,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4u,
            t_arr16_v4f,
        ],
    );
    s.emit(25, &[t_sampled_img, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(30, &[t_light, t_v4f, t_v4f]);
    s.emit(29, &[t_rt_light, t_light]);
    s.emit(30, &[t_ssbo_lights, t_rt_light]);
    s.emit(29, &[t_rt_u32, t_u32]);
    s.emit(30, &[t_ssbo_u32, t_rt_u32]);

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_in_u32, 1, t_u32]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_ubo_v4u, 2, t_v4u]);
    s.emit(32, &[t_ptr_sampled, 0, t_sampled_img]);
    s.emit(32, &[t_ptr_ssbo_lights, 12, t_ssbo_lights]);
    s.emit(32, &[t_ptr_ssbo_v4f, 12, t_v4f]);
    s.emit(32, &[t_ptr_ssbo_u32_arr, 12, t_ssbo_u32]);
    s.emit(32, &[t_ptr_ssbo_u32, 12, t_u32]);
    s.emit(32, &[t_ptr_wg_u32, 4, t_u32]); // StorageClass Workgroup
    s.emit(32, &[t_ptr_wg_v4f, 4, t_v4f]);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_in_v3u, gl_wg, 1]);
    s.emit(59, &[t_ptr_in_u32, gl_lidx, 1]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_sampled, depth_var, 0]);
    s.emit(59, &[t_ptr_ssbo_lights, lights_var, 12]);
    s.emit(59, &[t_ptr_ssbo_u32_arr, counts_var, 12]);
    s.emit(59, &[t_ptr_ssbo_u32_arr, indices_var, 12]);

    s.emit(59, &[t_ptr_wg_u32, s_min_d, 4]);
    s.emit(59, &[t_ptr_wg_u32, s_max_d, 4]);
    s.emit(59, &[t_ptr_wg_u32, s_tile_cnt, 4]);
    s.emit(59, &[t_ptr_wg_u32, s_has_geom, 4]);
    s.emit(59, &[t_ptr_wg_v4f, s_aabb_min, 4]);
    s.emit(59, &[t_ptr_wg_v4f, s_aabb_max, 4]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let init_do = s.id();
    let init_done = s.id();
    let px_in = s.id();
    let depth_geom = s.id();
    let px_inner_done = s.id();
    let px_done = s.id();
    let aabb_do = s.id();
    let aabb_done = s.id();
    let test_light = s.id();
    let hit_light = s.id();
    let hit_done = s.id();
    let test_done = s.id();
    let write_cnt = s.id();
    let write_cnt_done = s.id();

    s.emit(248, &[entry_lbl]);

    let lidx = s.id();
    let gid = s.id();
    let wg = s.id();
    let gx = s.id();
    let gy = s.id();
    let wgx = s.id();
    let wgy = s.id();
    s.emit(61, &[t_u32, lidx, gl_lidx]);
    s.emit(61, &[t_v3u, gid, gl_gid]);
    s.emit(61, &[t_v3u, wg, gl_wg]);
    s.emit(81, &[t_u32, gx, gid, 0]);
    s.emit(81, &[t_u32, gy, gid, 1]);
    s.emit(81, &[t_u32, wgx, wg, 0]);
    s.emit(81, &[t_u32, wgy, wg, 1]);

    let p_grid = s.id();
    let grid = s.id();
    let w_u = s.id();
    let h_u = s.id();
    let tiles_x = s.id();
    let light_cnt = s.id();
    s.emit(65, &[t_ptr_ubo_v4u, p_grid, ubo_var, c10_u]);
    s.emit(61, &[t_v4u, grid, p_grid]);
    s.emit(81, &[t_u32, w_u, grid, 0]);
    s.emit(81, &[t_u32, h_u, grid, 1]);
    s.emit(81, &[t_u32, tiles_x, grid, 2]);
    s.emit(81, &[t_u32, light_cnt, grid, 3]);

    let ty_off = s.id();
    let tile_idx = s.id();
    s.emit(132, &[t_u32, ty_off, wgy, tiles_x]);
    s.emit(128, &[t_u32, tile_idx, ty_off, wgx]);

    // Thread 0 initializes shared memory
    let is_t0 = s.id();
    s.emit(170, &[t_bool, is_t0, lidx, c0_u]);
    s.emit(247, &[init_done, 0]);
    s.emit(250, &[is_t0, init_do, init_done]);

    s.emit(248, &[init_do]);
    s.emit(62, &[s_min_d, c_init_min]);
    s.emit(62, &[s_max_d, c0_u]);
    s.emit(62, &[s_tile_cnt, c0_u]);
    s.emit(62, &[s_has_geom, c0_u]);
    s.emit(249, &[init_done]);

    s.emit(248, &[init_done]);
    s.emit(224, &[c2_u, c2_u, c_barrier_sem]); // OpControlBarrier #1 (top-level)

    let ok_x = s.id();
    let ok_y = s.id();
    let in_bounds = s.id();
    s.emit(176, &[t_bool, ok_x, gx, w_u]);
    s.emit(176, &[t_bool, ok_y, gy, h_u]);
    s.emit(167, &[t_bool, in_bounds, ok_x, ok_y]);
    s.emit(247, &[px_done, 0]);
    s.emit(250, &[in_bounds, px_in, px_done]);

    s.emit(248, &[px_in]);
    let ix = s.id();
    let iy = s.id();
    let coord = s.id();
    let d_img = s.id();
    let d_fetch = s.id();
    let d_val = s.id();
    let is_geom = s.id();
    s.emit(124, &[t_i32, ix, gx]);
    s.emit(124, &[t_i32, iy, gy]);
    s.emit(80, &[t_v2i, coord, ix, iy]);
    s.emit(61, &[t_sampled_img, d_img, depth_var]);
    s.emit(95, &[t_v4f, d_fetch, d_img, coord, 0x2, c0_i]);
    s.emit(81, &[t_f32, d_val, d_fetch, 0]);
    s.emit(184, &[t_bool, is_geom, d_val, f_sky_d]); // FOrdLessThan
    s.emit(247, &[px_inner_done, 0]);
    s.emit(250, &[is_geom, depth_geom, px_inner_done]);

    s.emit(248, &[depth_geom]);
    let d_bits = s.id();
    let old_min = s.id();
    let old_max = s.id();
    let old_hg = s.id();
    s.emit(124, &[t_u32, d_bits, d_val]);
    s.emit(237, &[t_u32, old_min, s_min_d, c2_u, c0_u, d_bits]); // OpAtomicUMin
    s.emit(239, &[t_u32, old_max, s_max_d, c2_u, c0_u, d_bits]); // OpAtomicUMax
    s.emit(241, &[t_u32, old_hg, s_has_geom, c2_u, c0_u, c1_u]); // OpAtomicOr
    s.emit(62, &[s_has_geom, c1_u]);
    s.emit(249, &[px_inner_done]);

    s.emit(248, &[px_inner_done]);
    s.emit(249, &[px_done]);

    s.emit(248, &[px_done]);
    s.emit(224, &[c2_u, c2_u, c_barrier_sem]); // OpControlBarrier #2 (top-level)

    let hg_val = s.id();
    let any_geom = s.id();
    let do_aabb = s.id();
    s.emit(61, &[t_u32, hg_val, s_has_geom]);
    s.emit(171, &[t_bool, any_geom, hg_val, c0_u]); // INotEqual
    s.emit(167, &[t_bool, do_aabb, is_t0, any_geom]);
    s.emit(247, &[aabb_done, 0]);
    s.emit(250, &[do_aabb, aabb_do, aabb_done]);

    s.emit(248, &[aabb_do]);
    let min_bits = s.id();
    let max_bits = s.id();
    let min_d = s.id();
    let max_d = s.id();
    s.emit(61, &[t_u32, min_bits, s_min_d]);
    s.emit(61, &[t_u32, max_bits, s_max_d]);
    s.emit(124, &[t_f32, min_d, min_bits]);
    s.emit(124, &[t_f32, max_d, max_bits]);

    let mut inv_cols = [0u32; 4];
    for (idx, m) in [c4_u, c5_u, c6_u, c7_u].iter().enumerate() {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4f, p, ubo_var, *m]);
        s.emit(61, &[t_v4f, v, p]);
        inv_cols[idx] = v;
    }

    let px0_u = s.id();
    let py0_u = s.id();
    let px1_raw = s.id();
    let py1_raw = s.id();
    let px1_u = s.id();
    let py1_u = s.id();
    s.emit(132, &[t_u32, px0_u, wgx, c_tile_sz]);
    s.emit(132, &[t_u32, py0_u, wgy, c_tile_sz]);
    s.emit(128, &[t_u32, px1_raw, px0_u, c_tile_sz]);
    s.emit(128, &[t_u32, py1_raw, py0_u, c_tile_sz]);
    s.emit(12, &[t_u32, px1_u, glsl, 38, px1_raw, w_u]); // UMin = 38
    s.emit(12, &[t_u32, py1_u, glsl, 38, py1_raw, h_u]);

    let to_ndc = |s: &mut SpirvBuilder, val_u: u32, dim_u: u32| -> u32 {
        let vf = s.id();
        let df = s.id();
        let norm = s.id();
        let sc = s.id();
        let ndc = s.id();
        s.emit(111, &[t_f32, vf, val_u]); // ConvertUToF
        s.emit(111, &[t_f32, df, dim_u]);
        s.emit(136, &[t_f32, norm, vf, df]);
        s.emit(133, &[t_f32, sc, norm, f2]);
        s.emit(131, &[t_f32, ndc, sc, f1]);
        ndc
    };
    let x0 = to_ndc(&mut s, px0_u, w_u);
    let x1 = to_ndc(&mut s, px1_u, w_u);
    let y0 = to_ndc(&mut s, py0_u, h_u);
    let y1 = to_ndc(&mut s, py1_u, h_u);

    let mut cur_min = s.id();
    let mut cur_max = s.id();
    s.emit(80, &[t_v3f, cur_min, f_big, f_big, f_big]);
    s.emit(80, &[t_v3f, cur_max, f_neg_big, f_neg_big, f_neg_big]);

    for &nx in &[x0, x1] {
        for &ny in &[y0, y1] {
            for &nz in &[min_d, max_d] {
                let wp = emit_unproject_world(
                    &mut s,
                    &UnprojectTypes {
                        glsl,
                        t_f32,
                        t_v3f,
                        t_v4f,
                        inv_cols,
                        f1,
                        f_tiny,
                    },
                    nx,
                    ny,
                    nz,
                );
                let nxt_min = s.id();
                let nxt_max = s.id();
                s.emit(12, &[t_v3f, nxt_min, glsl, GLSL_FMIN, cur_min, wp]);
                s.emit(12, &[t_v3f, nxt_max, glsl, GLSL_FMAX, cur_max, wp]);
                cur_min = nxt_min;
                cur_max = nxt_max;
            }
        }
    }

    let pad_v3 = s.id();
    let aabb_min3 = s.id();
    let aabb_max3 = s.id();
    s.emit(80, &[t_v3f, pad_v3, f_eps, f_eps, f_eps]);
    s.emit(131, &[t_v3f, aabb_min3, cur_min, pad_v3]);
    s.emit(129, &[t_v3f, aabb_max3, cur_max, pad_v3]);

    let minx = s.id();
    let miny = s.id();
    let minz = s.id();
    let maxx = s.id();
    let maxy = s.id();
    let maxz = s.id();
    s.emit(81, &[t_f32, minx, aabb_min3, 0]);
    s.emit(81, &[t_f32, miny, aabb_min3, 1]);
    s.emit(81, &[t_f32, minz, aabb_min3, 2]);
    s.emit(81, &[t_f32, maxx, aabb_max3, 0]);
    s.emit(81, &[t_f32, maxy, aabb_max3, 1]);
    s.emit(81, &[t_f32, maxz, aabb_max3, 2]);
    let aabb_min4 = s.id();
    let aabb_max4 = s.id();
    s.emit(80, &[t_v4f, aabb_min4, minx, miny, minz, f0]);
    s.emit(80, &[t_v4f, aabb_max4, maxx, maxy, maxz, f0]);
    s.emit(62, &[s_aabb_min, aabb_min4]);
    s.emit(62, &[s_aabb_max, aabb_max4]);
    s.emit(249, &[aabb_done]);

    s.emit(248, &[aabb_done]);
    s.emit(224, &[c2_u, c2_u, c_barrier_sem]); // OpControlBarrier #3 (top-level)

    // First 64 threads test the 64 point lights in parallel when tile has geometry
    let is_light_thread = s.id();
    let do_light_test = s.id();
    s.emit(176, &[t_bool, is_light_thread, lidx, light_cnt]);
    s.emit(167, &[t_bool, do_light_test, any_geom, is_light_thread]);
    s.emit(247, &[test_done, 0]);
    s.emit(250, &[do_light_test, test_light, test_done]);

    s.emit(248, &[test_light]);
    let p_lpos = s.id();
    let lpos = s.id();
    s.emit(65, &[t_ptr_ssbo_v4f, p_lpos, lights_var, c0_u, lidx, c0_u]);
    s.emit(61, &[t_v4f, lpos, p_lpos]);
    let lpx = s.id();
    let lpy = s.id();
    let lpz = s.id();
    let lrad = s.id();
    let lc3 = s.id();
    s.emit(81, &[t_f32, lpx, lpos, 0]);
    s.emit(81, &[t_f32, lpy, lpos, 1]);
    s.emit(81, &[t_f32, lpz, lpos, 2]);
    s.emit(81, &[t_f32, lrad, lpos, 3]);
    s.emit(80, &[t_v3f, lc3, lpx, lpy, lpz]);

    let smin4 = s.id();
    let smax4 = s.id();
    s.emit(61, &[t_v4f, smin4, s_aabb_min]);
    s.emit(61, &[t_v4f, smax4, s_aabb_max]);
    let bmin3 = s.id();
    let bmax3 = s.id();
    let smnx = s.id();
    let smny = s.id();
    let smnz = s.id();
    let smxx = s.id();
    let smxy = s.id();
    let smxz = s.id();
    s.emit(81, &[t_f32, smnx, smin4, 0]);
    s.emit(81, &[t_f32, smny, smin4, 1]);
    s.emit(81, &[t_f32, smnz, smin4, 2]);
    s.emit(81, &[t_f32, smxx, smax4, 0]);
    s.emit(81, &[t_f32, smxy, smax4, 1]);
    s.emit(81, &[t_f32, smxz, smax4, 2]);
    s.emit(80, &[t_v3f, bmin3, smnx, smny, smnz]);
    s.emit(80, &[t_v3f, bmax3, smxx, smxy, smxz]);

    let closest_id = s.id();
    let delta_id = s.id();
    s.emit(
        12,
        &[t_v3f, closest_id, glsl, GLSL_FCLAMP, lc3, bmin3, bmax3],
    );
    s.emit(131, &[t_v3f, delta_id, lc3, closest_id]);
    let d2 = emit_dot3(&mut s, t_f32, delta_id, delta_id);
    let r2 = s.id();
    let hits = s.id();
    s.emit(133, &[t_f32, r2, lrad, lrad]);
    s.emit(188, &[t_bool, hits, d2, r2]); // FOrdLessThanEqual
    s.emit(247, &[hit_done, 0]);
    s.emit(250, &[hits, hit_light, hit_done]);

    s.emit(248, &[hit_light]);
    let slot = s.id();
    let base_off = s.id();
    let out_idx = s.id();
    let p_idx = s.id();
    s.emit(234, &[t_u32, slot, s_tile_cnt, c2_u, c0_u, c1_u]); // OpAtomicIAdd
    s.emit(132, &[t_u32, base_off, tile_idx, c_max_lights]);
    s.emit(128, &[t_u32, out_idx, base_off, slot]);
    s.emit(65, &[t_ptr_ssbo_u32, p_idx, indices_var, c0_u, out_idx]);
    s.emit(62, &[p_idx, lidx]);
    s.emit(249, &[hit_done]);

    s.emit(248, &[hit_done]);
    s.emit(249, &[test_done]);

    s.emit(248, &[test_done]);
    s.emit(224, &[c2_u, c2_u, c_barrier_sem]); // OpControlBarrier #4 (top-level)

    s.emit(247, &[write_cnt_done, 0]);
    s.emit(250, &[is_t0, write_cnt, write_cnt_done]);

    s.emit(248, &[write_cnt]);
    let raw_cnt = s.id();
    let final_cnt = s.id();
    let p_cnt = s.id();
    s.emit(61, &[t_u32, raw_cnt, s_tile_cnt]);
    s.emit(169, &[t_u32, final_cnt, any_geom, raw_cnt, c0_u]);
    s.emit(65, &[t_ptr_ssbo_u32, p_cnt, counts_var, c0_u, tile_idx]);
    s.emit(62, &[p_cnt, final_cnt]);
    s.emit(249, &[write_cnt_done]);

    s.emit(248, &[write_cnt_done]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Pass 3a Compute SPIR-V 1.5 shader (`16x16`):
/// 16-sample rotated hemisphere SSAO from `g_depth` + `g_normal` -> `ssao_raw` (`R32f`).
#[must_use]
pub fn build_m6_ssao_raw_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_gid = s.id();
    let ubo_var = s.id();
    let depth_var = s.id();
    let norm_var = s.id();
    let out_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v2i = s.id();
    let t_v3u = s.id();
    let t_v4u = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_arr16_v4f = s.id();
    let t_ubo = s.id();
    let t_sampled_img = s.id();
    let t_storage_img = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_ubo_v4u = s.id();
    let t_ptr_sampled = s.id();
    let t_ptr_storage = s.id();
    let t_ptr_fn_u32 = s.id();
    let t_ptr_fn_f32 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(
        16,
        &[main_id, 17, M6_TILED_TILE_SIZE, M6_TILED_TILE_SIZE, 1],
    );

    s.emit(71, &[gl_gid, 11, 28]);
    emit_scene_uniform_decorations(&mut s, t_ubo, t_arr16_v4f);
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);
    s.emit(71, &[depth_var, 34, 0]);
    s.emit(71, &[depth_var, 33, 1]);
    s.emit(71, &[norm_var, 34, 0]);
    s.emit(71, &[norm_var, 33, 2]);
    s.emit(71, &[out_var, 34, 0]);
    s.emit(71, &[out_var, 33, 3]);
    s.emit(71, &[out_var, 25]); // NonReadable

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2i, t_i32, 2]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);

    let c_u: [u32; 12] = [
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
    ];
    let c16_u = s.id();
    for (i, &cid) in c_u.iter().enumerate() {
        s.emit(43, &[t_u32, cid, i as u32]);
    }
    s.emit(43, &[t_u32, c16_u, M6_SSAO_KERNEL_SAMPLES as u32]);

    let c0_i = s.id();
    let c1_i = s.id();
    let f0 = s.id();
    let f_half = s.id();
    let f1 = s.id();
    let f2 = s.id();
    let f_sky_d = s.id();
    let f_tiny = s.id();
    let f_bias = s.id();
    let f_up_thresh = s.id();
    let f_h1 = s.id();
    let f_h2 = s.id();
    let f_h3 = s.id();
    let f_tau = s.id();
    let f_inv_n = s.id();
    let f_pow = s.id();

    s.emit(43, &[t_i32, c0_i, 0]);
    s.emit(43, &[t_i32, c1_i, 1]);
    s.emit(43, &[t_f32, f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_half, 0.5f32.to_bits()]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, f2, 2.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_sky_d, 0.99999f32.to_bits()]);
    s.emit(43, &[t_f32, f_tiny, 1e-4f32.to_bits()]);
    s.emit(43, &[t_f32, f_bias, 0.032f32.to_bits()]);
    s.emit(43, &[t_f32, f_up_thresh, 0.98f32.to_bits()]);
    s.emit(43, &[t_f32, f_h1, 12.9898f32.to_bits()]);
    s.emit(43, &[t_f32, f_h2, 78.233f32.to_bits()]);
    s.emit(43, &[t_f32, f_h3, 43758.545f32.to_bits()]);
    s.emit(43, &[t_f32, f_tau, 6.283_185_5_f32.to_bits()]);
    s.emit(
        43,
        &[
            t_f32,
            f_inv_n,
            (1.0f32 / (M6_SSAO_KERNEL_SAMPLES as f32)).to_bits(),
        ],
    );
    s.emit(43, &[t_f32, f_pow, 1.85f32.to_bits()]);

    s.emit(28, &[t_arr16_v4f, t_v4f, c16_u]);
    s.emit(
        30,
        &[
            t_ubo,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4u,
            t_arr16_v4f,
        ],
    );
    s.emit(25, &[t_sampled_img, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(25, &[t_storage_img, t_f32, 1, 0, 0, 0, 2, 3]); // R32f

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_ubo_v4u, 2, t_v4u]);
    s.emit(32, &[t_ptr_sampled, 0, t_sampled_img]);
    s.emit(32, &[t_ptr_storage, 0, t_storage_img]);
    s.emit(32, &[t_ptr_fn_u32, 7, t_u32]);
    s.emit(32, &[t_ptr_fn_f32, 7, t_f32]);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_sampled, depth_var, 0]);
    s.emit(59, &[t_ptr_sampled, norm_var, 0]);
    s.emit(59, &[t_ptr_storage, out_var, 0]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let work_lbl = s.id();
    let sky_lbl = s.id();
    let geom_lbl = s.id();
    let loop_hdr = s.id();
    let loop_body = s.id();
    let loop_cont = s.id();
    let loop_exit = s.id();
    let occ_yes = s.id();
    let occ_merge = s.id();
    let work_done_lbl = s.id();
    let done_lbl = s.id();

    s.emit(248, &[entry_lbl]);
    let var_k = s.id();
    let var_occ = s.id();
    s.emit(59, &[t_ptr_fn_u32, var_k, 7]);
    s.emit(59, &[t_ptr_fn_f32, var_occ, 7]);

    let gid = s.id();
    let gx = s.id();
    let gy = s.id();
    s.emit(61, &[t_v3u, gid, gl_gid]);
    s.emit(81, &[t_u32, gx, gid, 0]);
    s.emit(81, &[t_u32, gy, gid, 1]);

    let p_grid = s.id();
    let grid = s.id();
    let w_u = s.id();
    let h_u = s.id();
    s.emit(65, &[t_ptr_ubo_v4u, p_grid, ubo_var, c_u[10]]);
    s.emit(61, &[t_v4u, grid, p_grid]);
    s.emit(81, &[t_u32, w_u, grid, 0]);
    s.emit(81, &[t_u32, h_u, grid, 1]);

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

    let d_img = s.id();
    let n_img = s.id();
    let dst_img = s.id();
    s.emit(61, &[t_sampled_img, d_img, depth_var]);
    s.emit(61, &[t_sampled_img, n_img, norm_var]);
    s.emit(61, &[t_storage_img, dst_img, out_var]);

    let d_fetch = s.id();
    let depth = s.id();
    let is_geom = s.id();
    s.emit(95, &[t_v4f, d_fetch, d_img, coord, 0x2, c0_i]);
    s.emit(81, &[t_f32, depth, d_fetch, 0]);
    s.emit(184, &[t_bool, is_geom, depth, f_sky_d]);
    s.emit(247, &[work_done_lbl, 0]);
    s.emit(250, &[is_geom, geom_lbl, sky_lbl]);

    s.emit(248, &[sky_lbl]);
    let sky_v4 = s.id();
    s.emit(80, &[t_v4f, sky_v4, f1, f0, f0, f1]);
    s.emit(99, &[dst_img, coord, sky_v4]);
    s.emit(249, &[work_done_lbl]);

    s.emit(248, &[geom_lbl]);
    let mut vp_cols = [0u32; 4];
    for i in 0..4 {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4f, p, ubo_var, c_u[i]]);
        s.emit(61, &[t_v4f, v, p]);
        vp_cols[i] = v;
    }
    let mut inv_cols = [0u32; 4];
    for i in 0..4 {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4f, p, ubo_var, c_u[4 + i]]);
        s.emit(61, &[t_v4f, v, p]);
        inv_cols[i] = v;
    }
    let p_cn = s.id();
    let cn = s.id();
    let near_v = s.id();
    s.emit(65, &[t_ptr_ubo_v4f, p_cn, ubo_var, c_u[8]]);
    s.emit(61, &[t_v4f, cn, p_cn]);
    s.emit(81, &[t_f32, near_v, cn, 3]);

    let p_sf = s.id();
    let sf = s.id();
    let wf = s.id();
    let hf = s.id();
    let far_v = s.id();
    let radius_v = s.id();
    s.emit(65, &[t_ptr_ubo_v4f, p_sf, ubo_var, c_u[9]]);
    s.emit(61, &[t_v4f, sf, p_sf]);
    s.emit(81, &[t_f32, wf, sf, 0]);
    s.emit(81, &[t_f32, hf, sf, 1]);
    s.emit(81, &[t_f32, far_v, sf, 2]);
    s.emit(81, &[t_f32, radius_v, sf, 3]);

    let gxf = s.id();
    let gyf = s.id();
    let gxf_c = s.id();
    let gyf_c = s.id();
    let uvx = s.id();
    let uvy = s.id();
    let ndc_x = s.id();
    let ndc_y = s.id();
    s.emit(111, &[t_f32, gxf, gx]);
    s.emit(111, &[t_f32, gyf, gy]);
    s.emit(129, &[t_f32, gxf_c, gxf, f_half]);
    s.emit(129, &[t_f32, gyf_c, gyf, f_half]);
    s.emit(136, &[t_f32, uvx, gxf_c, wf]);
    s.emit(136, &[t_f32, uvy, gyf_c, hf]);
    let uvx2 = s.id();
    let uvy2 = s.id();
    s.emit(133, &[t_f32, uvx2, uvx, f2]);
    s.emit(133, &[t_f32, uvy2, uvy, f2]);
    s.emit(131, &[t_f32, ndc_x, uvx2, f1]);
    s.emit(131, &[t_f32, ndc_y, uvy2, f1]);

    let world_p = emit_unproject_world(
        &mut s,
        &UnprojectTypes {
            glsl,
            t_f32,
            t_v3f,
            t_v4f,
            inv_cols,
            f1,
            f_tiny,
        },
        ndc_x,
        ndc_y,
        depth,
    );
    let p_lin_z = emit_linear_z(&mut s, glsl, t_f32, depth, near_v, far_v, f_tiny);

    let n_fetch = s.id();
    let nx = s.id();
    let ny = s.id();
    let nz = s.id();
    let n3_raw = s.id();
    s.emit(95, &[t_v4f, n_fetch, n_img, coord, 0x2, c0_i]);
    s.emit(81, &[t_f32, nx, n_fetch, 0]);
    s.emit(81, &[t_f32, ny, n_fetch, 1]);
    s.emit(81, &[t_f32, nz, n_fetch, 2]);
    s.emit(80, &[t_v3f, n3_raw, nx, ny, nz]);
    let n3 = emit_normalize3(&mut s, glsl, t_f32, t_v3f, n3_raw, f_tiny);

    // Build orthonormal tangent frame (T, B, N)
    let ny_unit = s.id();
    let ny_abs = s.id();
    let use_y_up = s.id();
    let up_y = s.id();
    let up_x = s.id();
    let up_ref = s.id();
    s.emit(81, &[t_f32, ny_unit, n3, 1]);
    s.emit(12, &[t_f32, ny_abs, glsl, GLSL_FABS, ny_unit]);
    s.emit(184, &[t_bool, use_y_up, ny_abs, f_up_thresh]);
    s.emit(80, &[t_v3f, up_y, f0, f1, f0]);
    s.emit(80, &[t_v3f, up_x, f1, f0, f0]);
    s.emit(169, &[t_v3f, up_ref, use_y_up, up_y, up_x]);
    let t_raw = emit_cross3(&mut s, t_f32, t_v3f, up_ref, n3);
    let t_vec = emit_normalize3(&mut s, glsl, t_f32, t_v3f, t_raw, f_tiny);
    let b_vec = emit_cross3(&mut s, t_f32, t_v3f, n3, t_vec);

    // Deterministic per-pixel rotation angle phi
    let hx = s.id();
    let hy = s.id();
    let hdot = s.id();
    let hsin = s.id();
    let hmul = s.id();
    let hfl = s.id();
    let hfract = s.id();
    let phi = s.id();
    let cos_a = s.id();
    let sin_a = s.id();
    s.emit(133, &[t_f32, hx, gxf, f_h1]);
    s.emit(133, &[t_f32, hy, gyf, f_h2]);
    s.emit(129, &[t_f32, hdot, hx, hy]);
    s.emit(12, &[t_f32, hsin, glsl, GLSL_SIN, hdot]);
    s.emit(133, &[t_f32, hmul, hsin, f_h3]);
    s.emit(12, &[t_f32, hfl, glsl, GLSL_FLOOR, hmul]);
    s.emit(131, &[t_f32, hfract, hmul, hfl]);
    s.emit(133, &[t_f32, phi, hfract, f_tau]);
    s.emit(12, &[t_f32, cos_a, glsl, GLSL_COS, phi]);
    s.emit(12, &[t_f32, sin_a, glsl, GLSL_SIN, phi]);

    let w_i = s.id();
    let h_i = s.id();
    let max_xi = s.id();
    let max_yi = s.id();
    s.emit(124, &[t_i32, w_i, w_u]);
    s.emit(124, &[t_i32, h_i, h_u]);
    s.emit(130, &[t_i32, max_xi, w_i, c1_i]);
    s.emit(130, &[t_i32, max_yi, h_i, c1_i]);

    s.emit(62, &[var_k, c_u[0]]);
    s.emit(62, &[var_occ, f0]);
    s.emit(249, &[loop_hdr]);

    s.emit(248, &[loop_hdr]);
    let k_val = s.id();
    let k_cond = s.id();
    s.emit(61, &[t_u32, k_val, var_k]);
    s.emit(176, &[t_bool, k_cond, k_val, c16_u]);
    s.emit(246, &[loop_exit, loop_cont, 0]);
    s.emit(250, &[k_cond, loop_body, loop_exit]);

    s.emit(248, &[loop_body]);
    let p_samp = s.id();
    let samp4 = s.id();
    s.emit(65, &[t_ptr_ubo_v4f, p_samp, ubo_var, c_u[11], k_val]);
    s.emit(61, &[t_v4f, samp4, p_samp]);
    let sx = s.id();
    let sy = s.id();
    let sz = s.id();
    s.emit(81, &[t_f32, sx, samp4, 0]);
    s.emit(81, &[t_f32, sy, samp4, 1]);
    s.emit(81, &[t_f32, sz, samp4, 2]);

    let sxc = s.id();
    let sys = s.id();
    let rtx = s.id();
    let sxs = s.id();
    let syc = s.id();
    let rty = s.id();
    s.emit(133, &[t_f32, sxc, sx, cos_a]);
    s.emit(133, &[t_f32, sys, sy, sin_a]);
    s.emit(131, &[t_f32, rtx, sxc, sys]);
    s.emit(133, &[t_f32, sxs, sx, sin_a]);
    s.emit(133, &[t_f32, syc, sy, cos_a]);
    s.emit(129, &[t_f32, rty, sxs, syc]);

    let off_t = s.id();
    let off_b = s.id();
    let off_n = s.id();
    let off_tb = s.id();
    let off_dir = s.id();
    let off_scaled = s.id();
    let samp_world = s.id();
    s.emit(142, &[t_v3f, off_t, t_vec, rtx]);
    s.emit(142, &[t_v3f, off_b, b_vec, rty]);
    s.emit(142, &[t_v3f, off_n, n3, sz]);
    s.emit(129, &[t_v3f, off_tb, off_t, off_b]);
    s.emit(129, &[t_v3f, off_dir, off_tb, off_n]);
    s.emit(142, &[t_v3f, off_scaled, off_dir, radius_v]);
    s.emit(129, &[t_v3f, samp_world, world_p, off_scaled]);

    let swx = s.id();
    let swy = s.id();
    let swz = s.id();
    let sw4 = s.id();
    s.emit(81, &[t_f32, swx, samp_world, 0]);
    s.emit(81, &[t_f32, swy, samp_world, 1]);
    s.emit(81, &[t_f32, swz, samp_world, 2]);
    s.emit(80, &[t_v4f, sw4, swx, swy, swz, f1]);

    let sclip = emit_mat4_vec4_mul(&mut s, t_f32, t_v4f, vp_cols, sw4);
    let scx = s.id();
    let scy = s.id();
    let scz = s.id();
    let scw = s.id();
    s.emit(81, &[t_f32, scx, sclip, 0]);
    s.emit(81, &[t_f32, scy, sclip, 1]);
    s.emit(81, &[t_f32, scz, sclip, 2]);
    s.emit(81, &[t_f32, scw, sclip, 3]);
    let safe_scw = s.id();
    let inv_scw = s.id();
    let sndc_x = s.id();
    let sndc_y = s.id();
    let sndc_z = s.id();
    s.emit(12, &[t_f32, safe_scw, glsl, GLSL_FMAX, scw, f_tiny]);
    s.emit(136, &[t_f32, inv_scw, f1, safe_scw]);
    s.emit(133, &[t_f32, sndc_x, scx, inv_scw]);
    s.emit(133, &[t_f32, sndc_y, scy, inv_scw]);
    s.emit(133, &[t_f32, sndc_z, scz, inv_scw]);

    let suv_x_raw = s.id();
    let suv_y_raw = s.id();
    let suv_x = s.id();
    let suv_y = s.id();
    let spx_f = s.id();
    let spy_f = s.id();
    let spx_i = s.id();
    let spy_i = s.id();
    let spx_c = s.id();
    let spy_c = s.id();
    let scoord = s.id();

    let hx_1 = s.id();
    let hy_1 = s.id();
    s.emit(133, &[t_f32, hx_1, sndc_x, f_half]);
    s.emit(133, &[t_f32, hy_1, sndc_y, f_half]);
    s.emit(129, &[t_f32, suv_x_raw, hx_1, f_half]);
    s.emit(129, &[t_f32, suv_y_raw, hy_1, f_half]);
    s.emit(12, &[t_f32, suv_x, glsl, GLSL_FCLAMP, suv_x_raw, f0, f1]);
    s.emit(12, &[t_f32, suv_y, glsl, GLSL_FCLAMP, suv_y_raw, f0, f1]);
    s.emit(133, &[t_f32, spx_f, suv_x, wf]);
    s.emit(133, &[t_f32, spy_f, suv_y, hf]);
    s.emit(110, &[t_i32, spx_i, spx_f]); // ConvertFToS
    s.emit(110, &[t_i32, spy_i, spy_f]);
    s.emit(12, &[t_i32, spx_c, glsl, GLSL_SCLAMP, spx_i, c0_i, max_xi]);
    s.emit(12, &[t_i32, spy_c, glsl, GLSL_SCLAMP, spy_i, c0_i, max_yi]);
    s.emit(80, &[t_v2i, scoord, spx_c, spy_c]);

    let occ_fetch = s.id();
    let occ_d = s.id();
    s.emit(95, &[t_v4f, occ_fetch, d_img, scoord, 0x2, c0_i]);
    s.emit(81, &[t_f32, occ_d, occ_fetch, 0]);

    let s_lin_z = emit_linear_z(&mut s, glsl, t_f32, sndc_z, near_v, far_v, f_tiny);
    let occ_lin_z = emit_linear_z(&mut s, glsl, t_f32, occ_d, near_v, far_v, f_tiny);
    let occ_plus_bias = s.id();
    let is_occ = s.id();
    s.emit(129, &[t_f32, occ_plus_bias, occ_lin_z, f_bias]);
    s.emit(184, &[t_bool, is_occ, occ_plus_bias, s_lin_z]); // occ_lin_z + bias < s_lin_z

    s.emit(247, &[occ_merge, 0]);
    s.emit(250, &[is_occ, occ_yes, occ_merge]);

    s.emit(248, &[occ_yes]);
    let dz_raw = s.id();
    let dz_abs = s.id();
    let dz_safe = s.id();
    let rc_raw = s.id();
    let rc_clamp = s.id();
    let occ_cur = s.id();
    let occ_next = s.id();
    s.emit(131, &[t_f32, dz_raw, p_lin_z, occ_lin_z]);
    s.emit(12, &[t_f32, dz_abs, glsl, GLSL_FABS, dz_raw]);
    s.emit(12, &[t_f32, dz_safe, glsl, GLSL_FMAX, dz_abs, f_tiny]);
    s.emit(136, &[t_f32, rc_raw, radius_v, dz_safe]);
    s.emit(12, &[t_f32, rc_clamp, glsl, GLSL_FCLAMP, rc_raw, f0, f1]);
    s.emit(61, &[t_f32, occ_cur, var_occ]);
    s.emit(129, &[t_f32, occ_next, occ_cur, rc_clamp]);
    s.emit(62, &[var_occ, occ_next]);
    s.emit(249, &[occ_merge]);

    s.emit(248, &[occ_merge]);
    s.emit(249, &[loop_cont]);

    s.emit(248, &[loop_cont]);
    let k_next = s.id();
    s.emit(128, &[t_u32, k_next, k_val, c_u[1]]);
    s.emit(62, &[var_k, k_next]);
    s.emit(249, &[loop_hdr]);

    s.emit(248, &[loop_exit]);
    let occ_sum = s.id();
    let occ_norm = s.id();
    let ao_lin = s.id();
    let ao_clamp = s.id();
    let ao_final = s.id();
    let ao_out = s.id();
    s.emit(61, &[t_f32, occ_sum, var_occ]);
    s.emit(133, &[t_f32, occ_norm, occ_sum, f_inv_n]);
    s.emit(131, &[t_f32, ao_lin, f1, occ_norm]);
    s.emit(
        12,
        &[t_f32, ao_clamp, glsl, GLSL_FCLAMP, ao_lin, f_tiny, f1],
    );
    s.emit(12, &[t_f32, ao_final, glsl, GLSL_POW, ao_clamp, f_pow]);
    s.emit(80, &[t_v4f, ao_out, ao_final, f0, f0, f1]);
    s.emit(99, &[dst_img, coord, ao_out]);
    s.emit(249, &[work_done_lbl]);

    s.emit(248, &[work_done_lbl]);
    s.emit(249, &[done_lbl]);

    s.emit(248, &[done_lbl]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Pass 3b/3c Compute SPIR-V 1.5 shader (`16x16`):
/// 9-tap separable (`horizontal = true/false`) depth- & normal-aware bilateral blur on SSAO (`R32f`).
#[must_use]
pub fn build_m6_ssao_bilateral_blur_comp_spv(horizontal: bool) -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_gid = s.id();
    let ubo_var = s.id();
    let depth_var = s.id();
    let norm_var = s.id();
    let src_ao_var = s.id();
    let dst_ao_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v2i = s.id();
    let t_v3u = s.id();
    let t_v4u = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_arr16_v4f = s.id();
    let t_ubo = s.id();
    let t_sampled_img = s.id();
    let t_storage_img = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_ubo_v4u = s.id();
    let t_ptr_sampled = s.id();
    let t_ptr_storage = s.id();
    let t_ptr_fn_i32 = s.id();
    let t_ptr_fn_f32 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(
        16,
        &[main_id, 17, M6_TILED_TILE_SIZE, M6_TILED_TILE_SIZE, 1],
    );

    s.emit(71, &[gl_gid, 11, 28]);
    emit_scene_uniform_decorations(&mut s, t_ubo, t_arr16_v4f);
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);
    s.emit(71, &[depth_var, 34, 0]);
    s.emit(71, &[depth_var, 33, 1]);
    s.emit(71, &[norm_var, 34, 0]);
    s.emit(71, &[norm_var, 33, 2]);
    s.emit(71, &[src_ao_var, 34, 0]);
    s.emit(71, &[src_ao_var, 33, 3]);
    s.emit(71, &[dst_ao_var, 34, 0]);
    s.emit(71, &[dst_ao_var, 33, 4]);
    s.emit(71, &[dst_ao_var, 25]); // NonReadable

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2i, t_i32, 2]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);

    let c8_u = s.id();
    let c9_u = s.id();
    let c10_u = s.id();
    let c16_u = s.id();
    let cm4_i = s.id();
    let c0_i = s.id();
    let c1_i = s.id();
    let c5_i = s.id();
    let f0 = s.id();
    let f1 = s.id();
    let f_sky_d = s.id();
    let f_tiny = s.id();
    let f_neg_sp = s.id();
    let f_neg_dz = s.id();

    s.emit(43, &[t_u32, c8_u, 8]);
    s.emit(43, &[t_u32, c9_u, 9]);
    s.emit(43, &[t_u32, c10_u, 10]);
    s.emit(43, &[t_u32, c16_u, M6_SSAO_KERNEL_SAMPLES as u32]);
    s.emit(43, &[t_i32, cm4_i, (-4i32) as u32]);
    s.emit(43, &[t_i32, c0_i, 0]);
    s.emit(43, &[t_i32, c1_i, 1]);
    s.emit(43, &[t_i32, c5_i, 5]);
    s.emit(43, &[t_f32, f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_sky_d, 0.99999f32.to_bits()]);
    s.emit(43, &[t_f32, f_tiny, 1e-6f32.to_bits()]);
    s.emit(43, &[t_f32, f_neg_sp, (-0.12f32).to_bits()]);
    s.emit(43, &[t_f32, f_neg_dz, (-22.0f32).to_bits()]);

    s.emit(28, &[t_arr16_v4f, t_v4f, c16_u]);
    s.emit(
        30,
        &[
            t_ubo,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4u,
            t_arr16_v4f,
        ],
    );
    s.emit(25, &[t_sampled_img, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(25, &[t_storage_img, t_f32, 1, 0, 0, 0, 2, 3]);

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_ubo_v4u, 2, t_v4u]);
    s.emit(32, &[t_ptr_sampled, 0, t_sampled_img]);
    s.emit(32, &[t_ptr_storage, 0, t_storage_img]);
    s.emit(32, &[t_ptr_fn_i32, 7, t_i32]);
    s.emit(32, &[t_ptr_fn_f32, 7, t_f32]);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_sampled, depth_var, 0]);
    s.emit(59, &[t_ptr_sampled, norm_var, 0]);
    s.emit(59, &[t_ptr_sampled, src_ao_var, 0]);
    s.emit(59, &[t_ptr_storage, dst_ao_var, 0]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let work_lbl = s.id();
    let sky_lbl = s.id();
    let geom_lbl = s.id();
    let loop_hdr = s.id();
    let loop_body = s.id();
    let tap_geom = s.id();
    let tap_merge = s.id();
    let loop_cont = s.id();
    let loop_exit = s.id();
    let blur_work_done = s.id();
    let done_lbl = s.id();

    s.emit(248, &[entry_lbl]);
    let var_t = s.id();
    let var_sum = s.id();
    let var_wsum = s.id();
    s.emit(59, &[t_ptr_fn_i32, var_t, 7]);
    s.emit(59, &[t_ptr_fn_f32, var_sum, 7]);
    s.emit(59, &[t_ptr_fn_f32, var_wsum, 7]);

    let gid = s.id();
    let gx = s.id();
    let gy = s.id();
    s.emit(61, &[t_v3u, gid, gl_gid]);
    s.emit(81, &[t_u32, gx, gid, 0]);
    s.emit(81, &[t_u32, gy, gid, 1]);

    let p_grid = s.id();
    let grid = s.id();
    let w_u = s.id();
    let h_u = s.id();
    s.emit(65, &[t_ptr_ubo_v4u, p_grid, ubo_var, c10_u]);
    s.emit(61, &[t_v4u, grid, p_grid]);
    s.emit(81, &[t_u32, w_u, grid, 0]);
    s.emit(81, &[t_u32, h_u, grid, 1]);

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
    let w_i = s.id();
    let h_i = s.id();
    let max_xi = s.id();
    let max_yi = s.id();
    let coord = s.id();
    s.emit(124, &[t_i32, ix, gx]);
    s.emit(124, &[t_i32, iy, gy]);
    s.emit(124, &[t_i32, w_i, w_u]);
    s.emit(124, &[t_i32, h_i, h_u]);
    s.emit(130, &[t_i32, max_xi, w_i, c1_i]);
    s.emit(130, &[t_i32, max_yi, h_i, c1_i]);
    s.emit(80, &[t_v2i, coord, ix, iy]);

    let d_img = s.id();
    let n_img = s.id();
    let src_img = s.id();
    let dst_img = s.id();
    s.emit(61, &[t_sampled_img, d_img, depth_var]);
    s.emit(61, &[t_sampled_img, n_img, norm_var]);
    s.emit(61, &[t_sampled_img, src_img, src_ao_var]);
    s.emit(61, &[t_storage_img, dst_img, dst_ao_var]);

    let cd_fetch = s.id();
    let c_depth = s.id();
    let is_geom = s.id();
    s.emit(95, &[t_v4f, cd_fetch, d_img, coord, 0x2, c0_i]);
    s.emit(81, &[t_f32, c_depth, cd_fetch, 0]);
    s.emit(184, &[t_bool, is_geom, c_depth, f_sky_d]);
    s.emit(247, &[blur_work_done, 0]);
    s.emit(250, &[is_geom, geom_lbl, sky_lbl]);

    s.emit(248, &[sky_lbl]);
    let sky_v4 = s.id();
    s.emit(80, &[t_v4f, sky_v4, f1, f0, f0, f1]);
    s.emit(99, &[dst_img, coord, sky_v4]);
    s.emit(249, &[blur_work_done]);

    s.emit(248, &[geom_lbl]);
    let p_cn = s.id();
    let cn = s.id();
    let near_v = s.id();
    let p_sf = s.id();
    let sf = s.id();
    let far_v = s.id();
    s.emit(65, &[t_ptr_ubo_v4f, p_cn, ubo_var, c8_u]);
    s.emit(61, &[t_v4f, cn, p_cn]);
    s.emit(81, &[t_f32, near_v, cn, 3]);
    s.emit(65, &[t_ptr_ubo_v4f, p_sf, ubo_var, c9_u]);
    s.emit(61, &[t_v4f, sf, p_sf]);
    s.emit(81, &[t_f32, far_v, sf, 2]);

    let c_lin_z = emit_linear_z(&mut s, glsl, t_f32, c_depth, near_v, far_v, f_tiny);
    let cn_fetch = s.id();
    let cnx = s.id();
    let cny = s.id();
    let cnz = s.id();
    let c_norm = s.id();
    s.emit(95, &[t_v4f, cn_fetch, n_img, coord, 0x2, c0_i]);
    s.emit(81, &[t_f32, cnx, cn_fetch, 0]);
    s.emit(81, &[t_f32, cny, cn_fetch, 1]);
    s.emit(81, &[t_f32, cnz, cn_fetch, 2]);
    s.emit(80, &[t_v3f, c_norm, cnx, cny, cnz]);

    s.emit(62, &[var_t, cm4_i]);
    s.emit(62, &[var_sum, f0]);
    s.emit(62, &[var_wsum, f0]);
    s.emit(249, &[loop_hdr]);

    s.emit(248, &[loop_hdr]);
    let t_val = s.id();
    let t_cond = s.id();
    s.emit(61, &[t_i32, t_val, var_t]);
    s.emit(177, &[t_bool, t_cond, t_val, c5_i]); // SLessThan 5 (-4..=4)
    s.emit(246, &[loop_exit, loop_cont, 0]);
    s.emit(250, &[t_cond, loop_body, loop_exit]);

    s.emit(248, &[loop_body]);
    let qx = s.id();
    let qy = s.id();
    if horizontal {
        let qx_raw = s.id();
        s.emit(128, &[t_i32, qx_raw, ix, t_val]);
        s.emit(12, &[t_i32, qx, glsl, GLSL_SCLAMP, qx_raw, c0_i, max_xi]);
        s.emit(128, &[t_i32, qy, iy, c0_i]);
    } else {
        let qy_raw = s.id();
        s.emit(128, &[t_i32, qx, ix, c0_i]);
        s.emit(128, &[t_i32, qy_raw, iy, t_val]);
        s.emit(12, &[t_i32, qy, glsl, GLSL_SCLAMP, qy_raw, c0_i, max_yi]);
    }
    let qcoord = s.id();
    let qd_fetch = s.id();
    let q_depth = s.id();
    let q_is_geom = s.id();
    s.emit(80, &[t_v2i, qcoord, qx, qy]);
    s.emit(95, &[t_v4f, qd_fetch, d_img, qcoord, 0x2, c0_i]);
    s.emit(81, &[t_f32, q_depth, qd_fetch, 0]);
    s.emit(184, &[t_bool, q_is_geom, q_depth, f_sky_d]);
    s.emit(247, &[tap_merge, 0]);
    s.emit(250, &[q_is_geom, tap_geom, tap_merge]);

    s.emit(248, &[tap_geom]);
    let q_lin_z = emit_linear_z(&mut s, glsl, t_f32, q_depth, near_v, far_v, f_tiny);
    let qn_fetch = s.id();
    let qnx = s.id();
    let qny = s.id();
    let qnz = s.id();
    let q_norm = s.id();
    s.emit(95, &[t_v4f, qn_fetch, n_img, qcoord, 0x2, c0_i]);
    s.emit(81, &[t_f32, qnx, qn_fetch, 0]);
    s.emit(81, &[t_f32, qny, qn_fetch, 1]);
    s.emit(81, &[t_f32, qnz, qn_fetch, 2]);
    s.emit(80, &[t_v3f, q_norm, qnx, qny, qnz]);

    let tf = s.id();
    let t2 = s.id();
    let sp_arg = s.id();
    let w_sp = s.id();
    s.emit(112, &[t_f32, tf, t_val]); // ConvertSToF
    s.emit(133, &[t_f32, t2, tf, tf]);
    s.emit(133, &[t_f32, sp_arg, t2, f_neg_sp]);
    s.emit(12, &[t_f32, w_sp, glsl, GLSL_EXP, sp_arg]);

    let dz = s.id();
    let dz2 = s.id();
    let dz_arg = s.id();
    let w_dz = s.id();
    s.emit(131, &[t_f32, dz, q_lin_z, c_lin_z]);
    s.emit(133, &[t_f32, dz2, dz, dz]);
    s.emit(133, &[t_f32, dz_arg, dz2, f_neg_dz]);
    s.emit(12, &[t_f32, w_dz, glsl, GLSL_EXP, dz_arg]);

    let nd_raw = emit_dot3(&mut s, t_f32, c_norm, q_norm);
    let nd = s.id();
    let nd2 = s.id();
    let w_norm = s.id();
    s.emit(12, &[t_f32, nd, glsl, GLSL_FMAX, nd_raw, f0]);
    s.emit(133, &[t_f32, nd2, nd, nd]);
    s.emit(133, &[t_f32, w_norm, nd2, nd2]);

    let w_sd = s.id();
    let w = s.id();
    let q_ao_fetch = s.id();
    let q_ao = s.id();
    let contrib = s.id();
    let cur_sum = s.id();
    let nxt_sum = s.id();
    let cur_wsum = s.id();
    let nxt_wsum = s.id();
    s.emit(133, &[t_f32, w_sd, w_sp, w_dz]);
    s.emit(133, &[t_f32, w, w_sd, w_norm]);
    s.emit(95, &[t_v4f, q_ao_fetch, src_img, qcoord, 0x2, c0_i]);
    s.emit(81, &[t_f32, q_ao, q_ao_fetch, 0]);
    s.emit(133, &[t_f32, contrib, q_ao, w]);
    s.emit(61, &[t_f32, cur_sum, var_sum]);
    s.emit(129, &[t_f32, nxt_sum, cur_sum, contrib]);
    s.emit(62, &[var_sum, nxt_sum]);
    s.emit(61, &[t_f32, cur_wsum, var_wsum]);
    s.emit(129, &[t_f32, nxt_wsum, cur_wsum, w]);
    s.emit(62, &[var_wsum, nxt_wsum]);
    s.emit(249, &[tap_merge]);

    s.emit(248, &[tap_merge]);
    s.emit(249, &[loop_cont]);

    s.emit(248, &[loop_cont]);
    let t_next = s.id();
    s.emit(128, &[t_i32, t_next, t_val, c1_i]);
    s.emit(62, &[var_t, t_next]);
    s.emit(249, &[loop_hdr]);

    s.emit(248, &[loop_exit]);
    let fin_sum = s.id();
    let fin_wsum = s.id();
    let safe_wsum = s.id();
    let blur_ao = s.id();
    let out_v4 = s.id();
    s.emit(61, &[t_f32, fin_sum, var_sum]);
    s.emit(61, &[t_f32, fin_wsum, var_wsum]);
    s.emit(12, &[t_f32, safe_wsum, glsl, GLSL_FMAX, fin_wsum, f_tiny]);
    s.emit(136, &[t_f32, blur_ao, fin_sum, safe_wsum]);
    s.emit(80, &[t_v4f, out_v4, blur_ao, f0, f0, f1]);
    s.emit(99, &[dst_img, coord, out_v4]);
    s.emit(249, &[blur_work_done]);

    s.emit(248, &[blur_work_done]);
    s.emit(249, &[done_lbl]);

    s.emit(248, &[done_lbl]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Pass 4 Compute SPIR-V 1.5 shader (`16x16`):
/// When `use_tiled_list == true`, evaluates ONLY `tile_light_counts[tile_idx]` culled lights;
/// when `use_tiled_list == false`, evaluates all 64 lights unconditionally as the parity oracle.
/// Multiplies by blurred SSAO, outputs linear HDR (`RGBA16F`) and ACES Filmic + sRGB (`RGBA8`).
#[must_use]
pub fn build_m6_tiled_shade_comp_spv(use_tiled_list: bool) -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_gid = s.id();
    let gl_wg = s.id();

    let ubo_var = s.id();
    let alb_var = s.id();
    let norm_var = s.id();
    let depth_var = s.id();
    let ssao_var = s.id();
    let lights_var = s.id();
    let counts_var = s.id();
    let indices_var = s.id();
    let out_hdr_var = s.id();
    let out_ldr_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v2i = s.id();
    let t_v3u = s.id();
    let t_v4u = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_arr16_v4f = s.id();
    let t_ubo = s.id();
    let t_sampled_img = s.id();
    let t_hdr_img = s.id();
    let t_ldr_img = s.id();
    let t_light = s.id();
    let t_rt_light = s.id();
    let t_ssbo_lights = s.id();
    let t_rt_u32 = s.id();
    let t_ssbo_u32 = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_ubo_v4u = s.id();
    let t_ptr_sampled = s.id();
    let t_ptr_hdr = s.id();
    let t_ptr_ldr = s.id();
    let t_ptr_ssbo_lights = s.id();
    let t_ptr_ssbo_v4f = s.id();
    let t_ptr_ssbo_u32_arr = s.id();
    let t_ptr_ssbo_u32 = s.id();
    let t_ptr_fn_u32 = s.id();
    let t_ptr_fn_v3f = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(5, main_id, "main", &[gl_gid, gl_wg]);
    s.emit(
        16,
        &[main_id, 17, M6_TILED_TILE_SIZE, M6_TILED_TILE_SIZE, 1],
    );

    s.emit(71, &[gl_gid, 11, 28]);
    s.emit(71, &[gl_wg, 11, 26]);
    emit_scene_uniform_decorations(&mut s, t_ubo, t_arr16_v4f);
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);
    s.emit(71, &[alb_var, 34, 0]);
    s.emit(71, &[alb_var, 33, 1]);
    s.emit(71, &[norm_var, 34, 0]);
    s.emit(71, &[norm_var, 33, 2]);
    s.emit(71, &[depth_var, 34, 0]);
    s.emit(71, &[depth_var, 33, 3]);
    s.emit(71, &[ssao_var, 34, 0]);
    s.emit(71, &[ssao_var, 33, 4]);

    s.emit(72, &[t_light, 0, 35, 0]);
    s.emit(72, &[t_light, 1, 35, 16]);
    s.emit(71, &[t_rt_light, 6, 32]);
    s.emit(71, &[t_ssbo_lights, 2]);
    s.emit(72, &[t_ssbo_lights, 0, 35, 0]);
    s.emit(71, &[lights_var, 34, 0]);
    s.emit(71, &[lights_var, 33, 5]);
    s.emit(71, &[lights_var, 24]);

    s.emit(71, &[t_rt_u32, 6, 4]);
    s.emit(71, &[t_ssbo_u32, 2]);
    s.emit(72, &[t_ssbo_u32, 0, 35, 0]);
    s.emit(71, &[counts_var, 34, 0]);
    s.emit(71, &[counts_var, 33, 6]);
    s.emit(71, &[counts_var, 24]);
    s.emit(71, &[indices_var, 34, 0]);
    s.emit(71, &[indices_var, 33, 7]);
    s.emit(71, &[indices_var, 24]);

    s.emit(71, &[out_hdr_var, 34, 0]);
    s.emit(71, &[out_hdr_var, 33, 8]);
    s.emit(71, &[out_hdr_var, 25]);
    s.emit(71, &[out_ldr_var, 34, 0]);
    s.emit(71, &[out_ldr_var, 33, 9]);
    s.emit(71, &[out_ldr_var, 25]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2i, t_i32, 2]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);

    let c_u: [u32; 11] = [
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
        s.id(),
    ];
    let c16_u = s.id();
    let c_max_lights = s.id();
    for (i, &cid) in c_u.iter().enumerate() {
        s.emit(43, &[t_u32, cid, i as u32]);
    }
    s.emit(43, &[t_u32, c16_u, M6_SSAO_KERNEL_SAMPLES as u32]);
    s.emit(43, &[t_u32, c_max_lights, M6_TILED_LIGHT_COUNT as u32]);

    let c0_i = s.id();
    let f0 = s.id();
    let f_half = s.id();
    let f1 = s.id();
    let f2 = s.id();
    let f_sky_d = s.id();
    let f_tiny = s.id();
    let f_att_k = s.id();
    let f_spec_pow = s.id();
    let f_spec_k = s.id();
    let f_ao_base = s.id();
    let f_ao_scale = s.id();
    let f_amb_r = s.id();
    let f_amb_g = s.id();
    let f_amb_b = s.id();
    let f_sky_r = s.id();
    let f_sky_g = s.id();
    let f_sky_b = s.id();
    let f_aces_a = s.id();
    let f_aces_b = s.id();
    let f_aces_c = s.id();
    let f_aces_d = s.id();
    let f_aces_e = s.id();
    let f_gamma = s.id();
    let f_bg_top_r = s.id();
    let f_bg_top_g = s.id();
    let f_bg_top_b = s.id();

    s.emit(43, &[t_i32, c0_i, 0]);
    s.emit(43, &[t_f32, f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_half, 0.5f32.to_bits()]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, f2, 2.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_sky_d, 0.99999f32.to_bits()]);
    s.emit(43, &[t_f32, f_tiny, 1e-6f32.to_bits()]);
    s.emit(43, &[t_f32, f_att_k, 0.40f32.to_bits()]);
    s.emit(43, &[t_f32, f_spec_pow, 32.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_spec_k, 0.16f32.to_bits()]);
    s.emit(43, &[t_f32, f_ao_base, 0.30f32.to_bits()]);
    s.emit(43, &[t_f32, f_ao_scale, 0.70f32.to_bits()]);
    s.emit(43, &[t_f32, f_amb_r, 0.14f32.to_bits()]);
    s.emit(43, &[t_f32, f_amb_g, 0.15f32.to_bits()]);
    s.emit(43, &[t_f32, f_amb_b, 0.19f32.to_bits()]);
    s.emit(43, &[t_f32, f_sky_r, 0.18f32.to_bits()]);
    s.emit(43, &[t_f32, f_sky_g, 0.21f32.to_bits()]);
    s.emit(43, &[t_f32, f_sky_b, 0.26f32.to_bits()]);
    s.emit(43, &[t_f32, f_aces_a, 2.51f32.to_bits()]);
    s.emit(43, &[t_f32, f_aces_b, 0.03f32.to_bits()]);
    s.emit(43, &[t_f32, f_aces_c, 2.43f32.to_bits()]);
    s.emit(43, &[t_f32, f_aces_d, 0.59f32.to_bits()]);
    s.emit(43, &[t_f32, f_aces_e, 0.14f32.to_bits()]);
    s.emit(43, &[t_f32, f_gamma, (1.0f32 / 2.2f32).to_bits()]);
    s.emit(43, &[t_f32, f_bg_top_r, 0.03f32.to_bits()]);
    s.emit(43, &[t_f32, f_bg_top_g, 0.05f32.to_bits()]);
    s.emit(43, &[t_f32, f_bg_top_b, 0.10f32.to_bits()]);

    s.emit(28, &[t_arr16_v4f, t_v4f, c16_u]);
    s.emit(
        30,
        &[
            t_ubo,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4f,
            t_v4u,
            t_arr16_v4f,
        ],
    );
    s.emit(25, &[t_sampled_img, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(25, &[t_hdr_img, t_f32, 1, 0, 0, 0, 2, 2]); // Rgba16f
    s.emit(25, &[t_ldr_img, t_f32, 1, 0, 0, 0, 2, 4]); // Rgba8
    s.emit(30, &[t_light, t_v4f, t_v4f]);
    s.emit(29, &[t_rt_light, t_light]);
    s.emit(30, &[t_ssbo_lights, t_rt_light]);
    s.emit(29, &[t_rt_u32, t_u32]);
    s.emit(30, &[t_ssbo_u32, t_rt_u32]);

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_ubo_v4u, 2, t_v4u]);
    s.emit(32, &[t_ptr_sampled, 0, t_sampled_img]);
    s.emit(32, &[t_ptr_hdr, 0, t_hdr_img]);
    s.emit(32, &[t_ptr_ldr, 0, t_ldr_img]);
    s.emit(32, &[t_ptr_ssbo_lights, 12, t_ssbo_lights]);
    s.emit(32, &[t_ptr_ssbo_v4f, 12, t_v4f]);
    s.emit(32, &[t_ptr_ssbo_u32_arr, 12, t_ssbo_u32]);
    s.emit(32, &[t_ptr_ssbo_u32, 12, t_u32]);
    s.emit(32, &[t_ptr_fn_u32, 7, t_u32]);
    s.emit(32, &[t_ptr_fn_v3f, 7, t_v3f]);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_in_v3u, gl_wg, 1]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_sampled, alb_var, 0]);
    s.emit(59, &[t_ptr_sampled, norm_var, 0]);
    s.emit(59, &[t_ptr_sampled, depth_var, 0]);
    s.emit(59, &[t_ptr_sampled, ssao_var, 0]);
    s.emit(59, &[t_ptr_ssbo_lights, lights_var, 12]);
    s.emit(59, &[t_ptr_ssbo_u32_arr, counts_var, 12]);
    s.emit(59, &[t_ptr_ssbo_u32_arr, indices_var, 12]);
    s.emit(59, &[t_ptr_hdr, out_hdr_var, 0]);
    s.emit(59, &[t_ptr_ldr, out_ldr_var, 0]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let work_lbl = s.id();
    let sky_lbl = s.id();
    let geom_lbl = s.id();
    let loop_hdr = s.id();
    let loop_body = s.id();
    let light_in = s.id();
    let light_merge = s.id();
    let loop_cont = s.id();
    let loop_exit = s.id();
    let write_lbl = s.id();
    let done_lbl = s.id();

    s.emit(248, &[entry_lbl]);
    let var_i = s.id();
    let var_accum = s.id();
    let var_hdr = s.id();
    s.emit(59, &[t_ptr_fn_u32, var_i, 7]);
    s.emit(59, &[t_ptr_fn_v3f, var_accum, 7]);
    s.emit(59, &[t_ptr_fn_v3f, var_hdr, 7]);

    let gid = s.id();
    let wg = s.id();
    let gx = s.id();
    let gy = s.id();
    let wgx = s.id();
    let wgy = s.id();
    s.emit(61, &[t_v3u, gid, gl_gid]);
    s.emit(61, &[t_v3u, wg, gl_wg]);
    s.emit(81, &[t_u32, gx, gid, 0]);
    s.emit(81, &[t_u32, gy, gid, 1]);
    s.emit(81, &[t_u32, wgx, wg, 0]);
    s.emit(81, &[t_u32, wgy, wg, 1]);

    let p_grid = s.id();
    let grid = s.id();
    let w_u = s.id();
    let h_u = s.id();
    let tiles_x = s.id();
    let total_lights = s.id();
    s.emit(65, &[t_ptr_ubo_v4u, p_grid, ubo_var, c_u[10]]);
    s.emit(61, &[t_v4u, grid, p_grid]);
    s.emit(81, &[t_u32, w_u, grid, 0]);
    s.emit(81, &[t_u32, h_u, grid, 1]);
    s.emit(81, &[t_u32, tiles_x, grid, 2]);
    s.emit(81, &[t_u32, total_lights, grid, 3]);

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

    let a_img = s.id();
    let n_img = s.id();
    let d_img = s.id();
    let ao_img = s.id();
    let hdr_img = s.id();
    let ldr_img = s.id();
    s.emit(61, &[t_sampled_img, a_img, alb_var]);
    s.emit(61, &[t_sampled_img, n_img, norm_var]);
    s.emit(61, &[t_sampled_img, d_img, depth_var]);
    s.emit(61, &[t_sampled_img, ao_img, ssao_var]);
    s.emit(61, &[t_hdr_img, hdr_img, out_hdr_var]);
    s.emit(61, &[t_ldr_img, ldr_img, out_ldr_var]);

    let p_sf = s.id();
    let sf = s.id();
    let wf = s.id();
    let hf = s.id();
    s.emit(65, &[t_ptr_ubo_v4f, p_sf, ubo_var, c_u[9]]);
    s.emit(61, &[t_v4f, sf, p_sf]);
    s.emit(81, &[t_f32, wf, sf, 0]);
    s.emit(81, &[t_f32, hf, sf, 1]);

    let gxf = s.id();
    let gyf = s.id();
    let gxf_c = s.id();
    let gyf_c = s.id();
    let uvx = s.id();
    let uvy = s.id();
    s.emit(111, &[t_f32, gxf, gx]);
    s.emit(111, &[t_f32, gyf, gy]);
    s.emit(129, &[t_f32, gxf_c, gxf, f_half]);
    s.emit(129, &[t_f32, gyf_c, gyf, f_half]);
    s.emit(136, &[t_f32, uvx, gxf_c, wf]);
    s.emit(136, &[t_f32, uvy, gyf_c, hf]);

    let d_fetch = s.id();
    let depth = s.id();
    let is_geom = s.id();
    s.emit(95, &[t_v4f, d_fetch, d_img, coord, 0x2, c0_i]);
    s.emit(81, &[t_f32, depth, d_fetch, 0]);
    s.emit(184, &[t_bool, is_geom, depth, f_sky_d]);
    s.emit(247, &[write_lbl, 0]);
    s.emit(250, &[is_geom, geom_lbl, sky_lbl]);

    s.emit(248, &[sky_lbl]);
    let sky_c = s.id();
    s.emit(80, &[t_v3f, sky_c, f_bg_top_r, f_bg_top_g, f_bg_top_b]);
    s.emit(62, &[var_hdr, sky_c]);
    s.emit(249, &[write_lbl]);

    s.emit(248, &[geom_lbl]);
    let mut inv_cols = [0u32; 4];
    for i in 0..4 {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4f, p, ubo_var, c_u[4 + i]]);
        s.emit(61, &[t_v4f, v, p]);
        inv_cols[i] = v;
    }
    let p_cn = s.id();
    let cn = s.id();
    let cx = s.id();
    let cy = s.id();
    let cz = s.id();
    let cam_pos = s.id();
    s.emit(65, &[t_ptr_ubo_v4f, p_cn, ubo_var, c_u[8]]);
    s.emit(61, &[t_v4f, cn, p_cn]);
    s.emit(81, &[t_f32, cx, cn, 0]);
    s.emit(81, &[t_f32, cy, cn, 1]);
    s.emit(81, &[t_f32, cz, cn, 2]);
    s.emit(80, &[t_v3f, cam_pos, cx, cy, cz]);

    let uvx2 = s.id();
    let uvy2 = s.id();
    let ndc_x = s.id();
    let ndc_y = s.id();
    s.emit(133, &[t_f32, uvx2, uvx, f2]);
    s.emit(133, &[t_f32, uvy2, uvy, f2]);
    s.emit(131, &[t_f32, ndc_x, uvx2, f1]);
    s.emit(131, &[t_f32, ndc_y, uvy2, f1]);
    let world_p = emit_unproject_world(
        &mut s,
        &UnprojectTypes {
            glsl,
            t_f32,
            t_v3f,
            t_v4f,
            inv_cols,
            f1,
            f_tiny,
        },
        ndc_x,
        ndc_y,
        depth,
    );

    let a_fetch = s.id();
    let ax = s.id();
    let ay = s.id();
    let az = s.id();
    let albedo = s.id();
    s.emit(95, &[t_v4f, a_fetch, a_img, coord, 0x2, c0_i]);
    s.emit(81, &[t_f32, ax, a_fetch, 0]);
    s.emit(81, &[t_f32, ay, a_fetch, 1]);
    s.emit(81, &[t_f32, az, a_fetch, 2]);
    s.emit(80, &[t_v3f, albedo, ax, ay, az]);

    let n_fetch = s.id();
    let nx = s.id();
    let ny = s.id();
    let nz = s.id();
    let spec_mask = s.id();
    let n3_raw = s.id();
    s.emit(95, &[t_v4f, n_fetch, n_img, coord, 0x2, c0_i]);
    s.emit(81, &[t_f32, nx, n_fetch, 0]);
    s.emit(81, &[t_f32, ny, n_fetch, 1]);
    s.emit(81, &[t_f32, nz, n_fetch, 2]);
    s.emit(81, &[t_f32, spec_mask, n_fetch, 3]);
    s.emit(80, &[t_v3f, n3_raw, nx, ny, nz]);
    let n3 = emit_normalize3(&mut s, glsl, t_f32, t_v3f, n3_raw, f_tiny);

    let ao_fetch = s.id();
    let ao = s.id();
    s.emit(95, &[t_v4f, ao_fetch, ao_img, coord, 0x2, c0_i]);
    s.emit(81, &[t_f32, ao, ao_fetch, 0]);

    let v_raw = s.id();
    s.emit(131, &[t_v3f, v_raw, cam_pos, world_p]);
    let v_dir = emit_normalize3(&mut s, glsl, t_f32, t_v3f, v_raw, f_tiny);

    // Ambient + sky hemisphere bounce modulated strongly by SSAO
    let ny_u = s.id();
    let hemi_raw = s.id();
    let hemi_s = s.id();
    let hemi = s.id();
    s.emit(81, &[t_f32, ny_u, n3, 1]);
    s.emit(133, &[t_f32, hemi_s, ny_u, f_half]);
    s.emit(129, &[t_f32, hemi_raw, hemi_s, f_half]);
    s.emit(12, &[t_f32, hemi, glsl, GLSL_FCLAMP, hemi_raw, f0, f1]);

    let amb_c = s.id();
    let sky_c_dir = s.id();
    let sky_term = s.id();
    let env_sum = s.id();
    let env_alb = s.id();
    let env_ao = s.id();
    s.emit(80, &[t_v3f, amb_c, f_amb_r, f_amb_g, f_amb_b]);
    s.emit(80, &[t_v3f, sky_c_dir, f_sky_r, f_sky_g, f_sky_b]);
    s.emit(142, &[t_v3f, sky_term, sky_c_dir, hemi]);
    s.emit(129, &[t_v3f, env_sum, amb_c, sky_term]);
    s.emit(133, &[t_v3f, env_alb, env_sum, albedo]);
    s.emit(142, &[t_v3f, env_ao, env_alb, ao]);

    // Modulate direct light slightly with SSAO (0.30 + 0.70 * ao) so crevices stay rich even near lights
    let ao_scaled = s.id();
    let light_ao_mod = s.id();
    s.emit(133, &[t_f32, ao_scaled, ao, f_ao_scale]);
    s.emit(129, &[t_f32, light_ao_mod, f_ao_base, ao_scaled]);

    let ty_off = s.id();
    let tile_idx = s.id();
    let base_idx_off = s.id();
    let loop_limit = if use_tiled_list {
        let p_cnt = s.id();
        let cnt = s.id();
        s.emit(132, &[t_u32, ty_off, wgy, tiles_x]);
        s.emit(128, &[t_u32, tile_idx, ty_off, wgx]);
        s.emit(132, &[t_u32, base_idx_off, tile_idx, c_max_lights]);
        s.emit(65, &[t_ptr_ssbo_u32, p_cnt, counts_var, c_u[0], tile_idx]);
        s.emit(61, &[t_u32, cnt, p_cnt]);
        cnt
    } else {
        total_lights
    };

    s.emit(62, &[var_i, c_u[0]]);
    s.emit(62, &[var_accum, env_ao]);
    s.emit(249, &[loop_hdr]);

    s.emit(248, &[loop_hdr]);
    let i_val = s.id();
    let i_cond = s.id();
    s.emit(61, &[t_u32, i_val, var_i]);
    s.emit(176, &[t_bool, i_cond, i_val, loop_limit]);
    s.emit(246, &[loop_exit, loop_cont, 0]);
    s.emit(250, &[i_cond, loop_body, loop_exit]);

    s.emit(248, &[loop_body]);
    let l_idx = if use_tiled_list {
        let slot = s.id();
        let p_li = s.id();
        let li = s.id();
        s.emit(128, &[t_u32, slot, base_idx_off, i_val]);
        s.emit(65, &[t_ptr_ssbo_u32, p_li, indices_var, c_u[0], slot]);
        s.emit(61, &[t_u32, li, p_li]);
        li
    } else {
        i_val
    };

    let p_lp = s.id();
    let p_lc = s.id();
    let lp4 = s.id();
    let lc4 = s.id();
    s.emit(
        65,
        &[t_ptr_ssbo_v4f, p_lp, lights_var, c_u[0], l_idx, c_u[0]],
    );
    s.emit(
        65,
        &[t_ptr_ssbo_v4f, p_lc, lights_var, c_u[0], l_idx, c_u[1]],
    );
    s.emit(61, &[t_v4f, lp4, p_lp]);
    s.emit(61, &[t_v4f, lc4, p_lc]);

    let lpx = s.id();
    let lpy = s.id();
    let lpz = s.id();
    let lrad = s.id();
    let lpos = s.id();
    s.emit(81, &[t_f32, lpx, lp4, 0]);
    s.emit(81, &[t_f32, lpy, lp4, 1]);
    s.emit(81, &[t_f32, lpz, lp4, 2]);
    s.emit(81, &[t_f32, lrad, lp4, 3]);
    s.emit(80, &[t_v3f, lpos, lpx, lpy, lpz]);

    let lvec = s.id();
    s.emit(131, &[t_v3f, lvec, lpos, world_p]);
    let d2 = emit_dot3(&mut s, t_f32, lvec, lvec);
    let d = s.id();
    let within = s.id();
    s.emit(12, &[t_f32, d, glsl, GLSL_SQRT, d2]);
    s.emit(184, &[t_bool, within, d, lrad]);
    s.emit(247, &[light_merge, 0]);
    s.emit(250, &[within, light_in, light_merge]);

    s.emit(248, &[light_in]);
    let lcx = s.id();
    let lcy = s.id();
    let lcz = s.id();
    let lint = s.id();
    let lcol = s.id();
    s.emit(81, &[t_f32, lcx, lc4, 0]);
    s.emit(81, &[t_f32, lcy, lc4, 1]);
    s.emit(81, &[t_f32, lcz, lc4, 2]);
    s.emit(81, &[t_f32, lint, lc4, 3]);
    s.emit(80, &[t_v3f, lcol, lcx, lcy, lcz]);

    let safe_d = s.id();
    let inv_d = s.id();
    let ldir = s.id();
    s.emit(12, &[t_f32, safe_d, glsl, GLSL_FMAX, d, f_tiny]);
    s.emit(136, &[t_f32, inv_d, f1, safe_d]);
    s.emit(142, &[t_v3f, ldir, lvec, inv_d]);

    let dr = s.id();
    let dr2 = s.id();
    let win_raw = s.id();
    let win = s.id();
    let win2 = s.id();
    let d2k = s.id();
    let denom = s.id();
    let att = s.id();
    s.emit(136, &[t_f32, dr, d, lrad]);
    s.emit(133, &[t_f32, dr2, dr, dr]);
    s.emit(131, &[t_f32, win_raw, f1, dr2]);
    s.emit(12, &[t_f32, win, glsl, GLSL_FCLAMP, win_raw, f0, f1]);
    s.emit(133, &[t_f32, win2, win, win]);
    s.emit(133, &[t_f32, d2k, d2, f_att_k]);
    s.emit(129, &[t_f32, denom, f1, d2k]);
    s.emit(136, &[t_f32, att, win2, denom]);

    let ndotl_raw = emit_dot3(&mut s, t_f32, n3, ldir);
    let ndotl = s.id();
    s.emit(12, &[t_f32, ndotl, glsl, GLSL_FMAX, ndotl_raw, f0]);

    let hv_raw = s.id();
    s.emit(129, &[t_v3f, hv_raw, ldir, v_dir]);
    let hv = emit_normalize3(&mut s, glsl, t_f32, t_v3f, hv_raw, f_tiny);
    let ndoth_raw = emit_dot3(&mut s, t_f32, n3, hv);
    let ndoth = s.id();
    let spec_p = s.id();
    let spec_s = s.id();
    let spec = s.id();
    s.emit(12, &[t_f32, ndoth, glsl, GLSL_FMAX, ndoth_raw, f0]);
    s.emit(12, &[t_f32, spec_p, glsl, GLSL_POW, ndoth, f_spec_pow]);
    s.emit(133, &[t_f32, spec_s, spec_p, f_spec_k]);
    s.emit(133, &[t_f32, spec, spec_s, spec_mask]);

    let diff_term = s.id();
    let spec_v3 = s.id();
    let brdf = s.id();
    let rad_w = s.id();
    let rad_ao = s.id();
    let lrad_rgb = s.id();
    let contrib = s.id();
    let cur_acc = s.id();
    let nxt_acc = s.id();
    s.emit(142, &[t_v3f, diff_term, albedo, ndotl]);
    s.emit(80, &[t_v3f, spec_v3, spec, spec, spec]);
    s.emit(129, &[t_v3f, brdf, diff_term, spec_v3]);
    s.emit(133, &[t_f32, rad_w, lint, att]);
    s.emit(133, &[t_f32, rad_ao, rad_w, light_ao_mod]);
    s.emit(142, &[t_v3f, lrad_rgb, lcol, rad_ao]);
    s.emit(133, &[t_v3f, contrib, brdf, lrad_rgb]);
    s.emit(61, &[t_v3f, cur_acc, var_accum]);
    s.emit(129, &[t_v3f, nxt_acc, cur_acc, contrib]);
    s.emit(62, &[var_accum, nxt_acc]);
    s.emit(249, &[light_merge]);

    s.emit(248, &[light_merge]);
    s.emit(249, &[loop_cont]);

    s.emit(248, &[loop_cont]);
    let i_next = s.id();
    s.emit(128, &[t_u32, i_next, i_val, c_u[1]]);
    s.emit(62, &[var_i, i_next]);
    s.emit(249, &[loop_hdr]);

    s.emit(248, &[loop_exit]);
    let fin_acc = s.id();
    s.emit(61, &[t_v3f, fin_acc, var_accum]);
    s.emit(62, &[var_hdr, fin_acc]);
    s.emit(249, &[write_lbl]);

    s.emit(248, &[write_lbl]);
    let hdr3 = s.id();
    s.emit(61, &[t_v3f, hdr3, var_hdr]);
    let hx = s.id();
    let hy = s.id();
    let hz = s.id();
    let hdr4 = s.id();
    s.emit(81, &[t_f32, hx, hdr3, 0]);
    s.emit(81, &[t_f32, hy, hdr3, 1]);
    s.emit(81, &[t_f32, hz, hdr3, 2]);
    s.emit(80, &[t_v4f, hdr4, hx, hy, hz, f1]);
    s.emit(99, &[hdr_img, coord, hdr4]);

    let aces_ch = |s: &mut SpirvBuilder, x: u32| -> u32 {
        let ax = s.id();
        let num_in = s.id();
        let num = s.id();
        let cx = s.id();
        let den_m = s.id();
        let den_in = s.id();
        let den = s.id();
        let q = s.id();
        let cl = s.id();
        let gam = s.id();
        s.emit(133, &[t_f32, ax, x, f_aces_a]);
        s.emit(129, &[t_f32, num_in, ax, f_aces_b]);
        s.emit(133, &[t_f32, num, x, num_in]);
        s.emit(133, &[t_f32, cx, x, f_aces_c]);
        s.emit(129, &[t_f32, den_m, cx, f_aces_d]);
        s.emit(133, &[t_f32, den_in, x, den_m]);
        s.emit(129, &[t_f32, den, den_in, f_aces_e]);
        s.emit(136, &[t_f32, q, num, den]);
        s.emit(12, &[t_f32, cl, glsl, GLSL_FCLAMP, q, f0, f1]);
        s.emit(12, &[t_f32, gam, glsl, GLSL_POW, cl, f_gamma]);
        gam
    };
    let lx = aces_ch(&mut s, hx);
    let ly = aces_ch(&mut s, hy);
    let lz = aces_ch(&mut s, hz);
    let ldr4 = s.id();
    s.emit(80, &[t_v4f, ldr4, lx, ly, lz, f1]);
    s.emit(99, &[ldr_img, coord, ldr4]);
    s.emit(249, &[done_lbl]);

    s.emit(248, &[done_lbl]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

// ============================================================================
// Live Vulkan 1.4 Execution & Parity Oracle
// ============================================================================

/// Executes the 4-pass Compute 16x16 Tiled 64-Light Culling & Bilateral SSAO pipeline on Vulkan 1.4.
pub fn execute_m6_tiled_ssao(
    vk_dev: &mut VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M6TiledSsaoRunResult, AlError> {
    let wall_start = Instant::now();
    let width = M6_TILED_WIDTH;
    let height = M6_TILED_HEIGHT;
    let tiles_x = M6_TILED_TILES_X;
    let tiles_y = M6_TILED_TILES_Y;
    let total_tiles = M6_TILED_TOTAL_TILES;
    let scene = build_m6_tiled_ssao_scene();

    let gfns = unsafe { GraphVkFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let vb_bytes = (scene.vertices.len() * size_of::<VertexTiled3d>()) as u64;
    let ib_bytes = (scene.indices.len() * size_of::<u16>()) as u64;
    let lights_bytes = (scene.lights.len() * size_of::<PointLightGpu>()) as u64;
    let ubo_bytes = size_of::<TiledSceneUniforms>() as u64;
    let counts_bytes = u64::from(total_tiles) * 4;
    let indices_bytes = u64::from(total_tiles) * (M6_TILED_LIGHT_COUNT as u64) * 4;

    // 1. Buffers
    let (vb_up, vb_up_mem) = vk_dev.create_buffer_with_memory(
        vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (vb_gpu, vb_gpu_mem) = vk_dev.create_buffer_with_memory(
        vb_bytes,
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let (ib_up, ib_up_mem) = vk_dev.create_buffer_with_memory(
        ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (ib_gpu, ib_gpu_mem) = vk_dev.create_buffer_with_memory(
        ib_bytes,
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let (lights_up, lights_up_mem) = vk_dev.create_buffer_with_memory(
        lights_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (lights_gpu, lights_gpu_mem) = vk_dev.create_buffer_with_memory(
        lights_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    let (ubo_gpu, ubo_mem) = vk_dev.create_buffer_with_memory(
        ubo_bytes,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    let (counts_gpu, counts_mem) = vk_dev.create_buffer_with_memory(
        counts_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (counts_rb, counts_rb_mem) = vk_dev.create_buffer_with_memory(
        counts_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    let (indices_gpu, indices_mem) = vk_dev.create_buffer_with_memory(
        indices_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;

    // Bounded 1.76 MiB chunked readback buffer (<= 4 MiB per-frame cap)
    let chunk_rows = 180u32;
    let rb_chunk_bytes = u64::from(width) * u64::from(chunk_rows) * 8;
    let _rb_track = allocator.alloc_readback_buffer(rb_chunk_bytes, recorder)?;
    let (rb_buf, rb_mem) = vk_dev.create_buffer_with_memory(
        rb_chunk_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    unsafe {
        upload_host_slice(vk_dev, vb_up_mem, &scene.vertices)?;
        upload_host_slice(vk_dev, ib_up_mem, &scene.indices)?;
        upload_host_slice(vk_dev, lights_up_mem, &scene.lights)?;
        upload_host_slice(vk_dev, ubo_mem, &[scene.uniforms])?;
    }

    // 2. Images & views
    let (g_alb_img, g_alb_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
    )?;
    let g_alb_view = unsafe {
        create_view_2d(
            vk_dev,
            g_alb_img,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
        )?
    };

    let (g_norm_img, g_norm_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
    )?;
    let g_norm_view = unsafe {
        create_view_2d(
            vk_dev,
            g_norm_img,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
        )?
    };

    let (g_depth_img, g_depth_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_SAMPLED_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let g_depth_view = unsafe {
        create_view_2d(
            vk_dev,
            g_depth_img,
            VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_ASPECT_DEPTH_BIT,
            1,
        )?
    };

    let create_r32f_img = |extra_usage: VkFlags| -> Result<(VkImage, _, VkImageView), AlError> {
        let (img, mem) = vk_dev.create_image_2d_with_format(
            width,
            height,
            VK_FORMAT_R32_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | extra_usage,
        )?;
        let view = unsafe {
            create_view_2d(
                vk_dev,
                img,
                VK_FORMAT_R32_SFLOAT,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
            )?
        };
        Ok((img, mem, view))
    };
    let (ssao_raw_img, ssao_raw_mem, ssao_raw_view) = create_r32f_img(0)?;
    let (ssao_tmp_img, ssao_tmp_mem, ssao_tmp_view) = create_r32f_img(0)?;
    let (ssao_blur_img, ssao_blur_mem, ssao_blur_view) =
        create_r32f_img(VK_IMAGE_USAGE_TRANSFER_SRC_BIT)?;

    let (tiled_hdr_img, tiled_hdr_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let tiled_hdr_view = unsafe {
        create_view_2d(
            vk_dev,
            tiled_hdr_img,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
        )?
    };

    let (tiled_ldr_img, tiled_ldr_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let tiled_ldr_view = unsafe {
        create_view_2d(
            vk_dev,
            tiled_ldr_img,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
        )?
    };

    let (ref_hdr_img, ref_hdr_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT,
    )?;
    let ref_hdr_view = unsafe {
        create_view_2d(
            vk_dev,
            ref_hdr_img,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
        )?
    };

    let (ref_ldr_img, ref_ldr_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let ref_ldr_view = unsafe {
        create_view_2d(
            vk_dev,
            ref_ldr_img,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
        )?
    };

    // 3. Shader modules
    let create_sm = |words: &[u32]| -> Result<VkShaderModule, AlError> {
        let info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: std::mem::size_of_val(words),
            p_code: words.as_ptr(),
        };
        let mut sm = VK_NULL_HANDLE;
        let res = unsafe { (dfns.create_shader_module)(dev, &info, ptr::null(), &mut sm) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::tiled_ssao",
                format!("vkCreateShaderModule failed: {res}"),
            ));
        }
        Ok(sm)
    };

    let gb_vs_sm = create_sm(&build_m6_tiled_gbuffer_vert_spv())?;
    let gb_fs_sm = create_sm(&build_m6_tiled_gbuffer_frag_spv())?;
    let cull_cs_sm = create_sm(&build_m6_tiled_light_cull_comp_spv())?;
    let ssao_cs_sm = create_sm(&build_m6_ssao_raw_comp_spv())?;
    let blur_h_sm = create_sm(&build_m6_ssao_bilateral_blur_comp_spv(true))?;
    let blur_v_sm = create_sm(&build_m6_ssao_bilateral_blur_comp_spv(false))?;
    let shade_tiled_sm = create_sm(&build_m6_tiled_shade_comp_spv(true))?;
    let shade_ref_sm = create_sm(&build_m6_tiled_shade_comp_spv(false))?;

    // 4. Descriptor set layouts & pipelines
    let dsl_binding = |b: u32, ty: u32, stage: u32| VkDescriptorSetLayoutBinding {
        binding: b,
        descriptor_type: ty,
        descriptor_count: 1,
        stage_flags: stage,
        p_immutable_samplers: ptr::null(),
    };
    let create_dsl =
        |bindings: &[VkDescriptorSetLayoutBinding]| -> Result<VkDescriptorSetLayout, AlError> {
            let info = VkDescriptorSetLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                binding_count: bindings.len() as u32,
                p_bindings: bindings.as_ptr(),
            };
            let mut dsl = 0;
            let res =
                unsafe { (gfns.create_descriptor_set_layout)(dev, &info, ptr::null(), &mut dsl) };
            if res != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::tiled_ssao",
                    format!("vkCreateDescriptorSetLayout failed: {res}"),
                ));
            }
            Ok(dsl)
        };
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
        let mut pl = VK_NULL_HANDLE;
        let res = unsafe { (dfns.create_pipeline_layout)(dev, &info, ptr::null(), &mut pl) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::tiled_ssao",
                format!("vkCreatePipelineLayout failed: {res}"),
            ));
        }
        Ok(pl)
    };
    let create_cp = |pl: VkPipelineLayout, sm: VkShaderModule| -> Result<VkPipeline, AlError> {
        let entry = b"main\0";
        let info = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: sm,
                p_name: entry.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            layout: pl,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut pipe = VK_NULL_HANDLE;
        let res = unsafe {
            (gfns.create_compute_pipelines)(dev, VK_NULL_HANDLE, 1, &info, ptr::null(), &mut pipe)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::tiled_ssao",
                format!("vkCreateComputePipelines failed: {res}"),
            ));
        }
        Ok(pipe)
    };

    let gb_dsl = create_dsl(&[dsl_binding(
        0,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_SHADER_STAGE_VERTEX_BIT,
    )])?;
    let cull_dsl = create_dsl(&[
        dsl_binding(
            0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            1,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            2,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            3,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            4,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
    ])?;
    let ssao_dsl = create_dsl(&[
        dsl_binding(
            0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            1,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            2,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            3,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
    ])?;
    let blur_dsl = create_dsl(&[
        dsl_binding(
            0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            1,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            2,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            3,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            4,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
    ])?;
    let shade_dsl = create_dsl(&[
        dsl_binding(
            0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            1,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            2,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            3,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            4,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            5,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            6,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            7,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            8,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
        dsl_binding(
            9,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            VK_SHADER_STAGE_COMPUTE_BIT,
        ),
    ])?;

    let gb_pl = create_pl(gb_dsl)?;
    let cull_pl = create_pl(cull_dsl)?;
    let ssao_pl = create_pl(ssao_dsl)?;
    let blur_pl = create_pl(blur_dsl)?;
    let shade_pl = create_pl(shade_dsl)?;

    let cull_pipe = create_cp(cull_pl, cull_cs_sm)?;
    let ssao_pipe = create_cp(ssao_pl, ssao_cs_sm)?;
    let blur_h_pipe = create_cp(blur_pl, blur_h_sm)?;
    let blur_v_pipe = create_cp(blur_pl, blur_v_sm)?;
    let shade_tiled_pipe = create_cp(shade_pl, shade_tiled_sm)?;
    let shade_ref_pipe = create_cp(shade_pl, shade_ref_sm)?;

    // Pass 1 MRT Graphics Pipeline
    let entry = b"main\0";
    let gb_stages = [
        VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_VERTEX_BIT,
            module: gb_vs_sm,
            p_name: entry.as_ptr().cast(),
            p_specialization_info: ptr::null(),
        },
        VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_FRAGMENT_BIT,
            module: gb_fs_sm,
            p_name: entry.as_ptr().cast(),
            p_specialization_info: ptr::null(),
        },
    ];
    let gb_bind = VkVertexInputBindingDescription {
        binding: 0,
        stride: size_of::<VertexTiled3d>() as u32,
        input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
    };
    let gb_attrs = [
        VkVertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: VK_FORMAT_R16G16B16A16_SFLOAT + 12, // VK_FORMAT_R32G32B32A32_SFLOAT = 109
            offset: 0,
        },
        VkVertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: 109,
            offset: 16,
        },
        VkVertexInputAttributeDescription {
            location: 2,
            binding: 0,
            format: 109,
            offset: 32,
        },
    ];
    let gb_vi = VkPipelineVertexInputStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        vertex_binding_description_count: 1,
        p_vertex_binding_descriptions: &gb_bind,
        vertex_attribute_description_count: gb_attrs.len() as u32,
        p_vertex_attribute_descriptions: gb_attrs.as_ptr(),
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
        cull_mode: VK_CULL_MODE_BACK_BIT,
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
    let blend_atts = [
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
    let cb = VkPipelineColorBlendStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        logic_op_enable: 0,
        logic_op: 0,
        attachment_count: blend_atts.len() as u32,
        p_attachments: blend_atts.as_ptr(),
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
    let gb_fmts = [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT];
    let gb_dyn = VkPipelineRenderingCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
        p_next: ptr::null(),
        view_mask: 0,
        color_attachment_count: gb_fmts.len() as u32,
        p_color_attachment_formats: gb_fmts.as_ptr(),
        depth_attachment_format: VK_FORMAT_D32_SFLOAT,
        stencil_attachment_format: 0,
    };
    let gb_info = VkGraphicsPipelineCreateInfo {
        s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
        p_next: (&raw const gb_dyn).cast(),
        flags: 0,
        stage_count: gb_stages.len() as u32,
        p_stages: gb_stages.as_ptr(),
        p_vertex_input_state: &gb_vi,
        p_input_assembly_state: &ia,
        p_tessellation_state: ptr::null(),
        p_viewport_state: &vp_state,
        p_rasterization_state: &rast,
        p_multisample_state: &ms,
        p_depth_stencil_state: (&raw const ds).cast(),
        p_color_blend_state: &cb,
        p_dynamic_state: &dyn_info,
        layout: gb_pl,
        render_pass: VK_NULL_HANDLE,
        subpass: 0,
        base_pipeline_handle: VK_NULL_HANDLE,
        base_pipeline_index: -1,
    };
    let mut gb_pipe = VK_NULL_HANDLE;
    let res = unsafe {
        (dfns.create_graphics_pipelines)(
            dev,
            VK_NULL_HANDLE,
            1,
            &gb_info,
            ptr::null(),
            &mut gb_pipe,
        )
    };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::tiled_ssao",
            format!("vkCreateGraphicsPipelines failed: {res}"),
        ));
    }

    // 5. Descriptor pool & sets
    let pool_sizes = [
        VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptor_count: 16,
        },
        VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptor_count: 24,
        },
        VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 16,
        },
        VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            descriptor_count: 16,
        },
    ];
    let pool_info = VkDescriptorPoolCreateInfo {
        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        max_sets: 7,
        pool_size_count: pool_sizes.len() as u32,
        p_pool_sizes: pool_sizes.as_ptr(),
    };
    let mut desc_pool = 0u64;
    let res =
        unsafe { (gfns.create_descriptor_pool)(dev, &pool_info, ptr::null(), &mut desc_pool) };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::tiled_ssao",
            format!("vkCreateDescriptorPool failed: {res}"),
        ));
    }

    let layouts = [
        gb_dsl, cull_dsl, ssao_dsl, blur_dsl, blur_dsl, shade_dsl, shade_dsl,
    ];
    let mut sets = [0u64; 7];
    let alloc_info = VkDescriptorSetAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        p_next: ptr::null(),
        descriptor_pool: desc_pool,
        descriptor_set_count: layouts.len() as u32,
        p_set_layouts: layouts.as_ptr(),
    };
    let res = unsafe { (gfns.allocate_descriptor_sets)(dev, &alloc_info, sets.as_mut_ptr()) };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::tiled_ssao",
            format!("vkAllocateDescriptorSets failed: {res}"),
        ));
    }
    let [gb_set, cull_set, ssao_set, blur_h_set, blur_v_set, shade_tiled_set, shade_ref_set] = sets;

    let ubo_bi = VkDescriptorBufferInfo {
        buffer: ubo_gpu,
        offset: 0,
        range: ubo_bytes,
    };
    let lights_bi = VkDescriptorBufferInfo {
        buffer: lights_gpu,
        offset: 0,
        range: lights_bytes,
    };
    let counts_bi = VkDescriptorBufferInfo {
        buffer: counts_gpu,
        offset: 0,
        range: counts_bytes,
    };
    let indices_bi = VkDescriptorBufferInfo {
        buffer: indices_gpu,
        offset: 0,
        range: indices_bytes,
    };
    let img_ro = |v: VkImageView| VkDescriptorImageInfo {
        sampler: 0,
        image_view: v,
        image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    let img_rw = |v: VkImageView| VkDescriptorImageInfo {
        sampler: 0,
        image_view: v,
        image_layout: VK_IMAGE_LAYOUT_GENERAL,
    };

    let alb_ro = img_ro(g_alb_view);
    let norm_ro = img_ro(g_norm_view);
    let depth_ro = img_ro(g_depth_view);
    let ssao_raw_ro = img_ro(ssao_raw_view);
    let ssao_tmp_ro = img_ro(ssao_tmp_view);
    let ssao_blur_ro = img_ro(ssao_blur_view);

    let ssao_raw_rw = img_rw(ssao_raw_view);
    let ssao_tmp_rw = img_rw(ssao_tmp_view);
    let ssao_blur_rw = img_rw(ssao_blur_view);
    let tiled_hdr_rw = img_rw(tiled_hdr_view);
    let tiled_ldr_rw = img_rw(tiled_ldr_view);
    let ref_hdr_rw = img_rw(ref_hdr_view);
    let ref_ldr_rw = img_rw(ref_ldr_view);

    let write_buf = |set: u64, b: u32, ty: u32, bi: &VkDescriptorBufferInfo| VkWriteDescriptorSet {
        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        p_next: ptr::null(),
        dst_set: set,
        dst_binding: b,
        dst_array_element: 0,
        descriptor_count: 1,
        descriptor_type: ty,
        p_image_info: ptr::null(),
        p_buffer_info: bi,
        p_texel_buffer_view: ptr::null(),
    };
    let write_img = |set: u64, b: u32, ty: u32, ii: &VkDescriptorImageInfo| VkWriteDescriptorSet {
        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        p_next: ptr::null(),
        dst_set: set,
        dst_binding: b,
        dst_array_element: 0,
        descriptor_count: 1,
        descriptor_type: ty,
        p_image_info: ii,
        p_buffer_info: ptr::null(),
        p_texel_buffer_view: ptr::null(),
    };

    let writes = [
        // gb_set
        write_buf(gb_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_bi),
        // cull_set
        write_buf(cull_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_bi),
        write_img(cull_set, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &depth_ro),
        write_buf(cull_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &lights_bi),
        write_buf(cull_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &counts_bi),
        write_buf(cull_set, 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &indices_bi),
        // ssao_set
        write_buf(ssao_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_bi),
        write_img(ssao_set, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &depth_ro),
        write_img(ssao_set, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &norm_ro),
        write_img(ssao_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ssao_raw_rw),
        // blur_h_set
        write_buf(blur_h_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_bi),
        write_img(blur_h_set, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &depth_ro),
        write_img(blur_h_set, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &norm_ro),
        write_img(
            blur_h_set,
            3,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            &ssao_raw_ro,
        ),
        write_img(
            blur_h_set,
            4,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            &ssao_tmp_rw,
        ),
        // blur_v_set
        write_buf(blur_v_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_bi),
        write_img(blur_v_set, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &depth_ro),
        write_img(blur_v_set, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &norm_ro),
        write_img(
            blur_v_set,
            3,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            &ssao_tmp_ro,
        ),
        write_img(
            blur_v_set,
            4,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            &ssao_blur_rw,
        ),
        // shade_tiled_set
        write_buf(
            shade_tiled_set,
            0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            &ubo_bi,
        ),
        write_img(
            shade_tiled_set,
            1,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            &alb_ro,
        ),
        write_img(
            shade_tiled_set,
            2,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            &norm_ro,
        ),
        write_img(
            shade_tiled_set,
            3,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            &depth_ro,
        ),
        write_img(
            shade_tiled_set,
            4,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            &ssao_blur_ro,
        ),
        write_buf(
            shade_tiled_set,
            5,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            &lights_bi,
        ),
        write_buf(
            shade_tiled_set,
            6,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            &counts_bi,
        ),
        write_buf(
            shade_tiled_set,
            7,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            &indices_bi,
        ),
        write_img(
            shade_tiled_set,
            8,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            &tiled_hdr_rw,
        ),
        write_img(
            shade_tiled_set,
            9,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            &tiled_ldr_rw,
        ),
        // shade_ref_set
        write_buf(shade_ref_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_bi),
        write_img(shade_ref_set, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &alb_ro),
        write_img(shade_ref_set, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &norm_ro),
        write_img(
            shade_ref_set,
            3,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            &depth_ro,
        ),
        write_img(
            shade_ref_set,
            4,
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            &ssao_blur_ro,
        ),
        write_buf(
            shade_ref_set,
            5,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            &lights_bi,
        ),
        write_buf(
            shade_ref_set,
            6,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            &counts_bi,
        ),
        write_buf(
            shade_ref_set,
            7,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            &indices_bi,
        ),
        write_img(
            shade_ref_set,
            8,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            &ref_hdr_rw,
        ),
        write_img(
            shade_ref_set,
            9,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            &ref_ldr_rw,
        ),
    ];
    unsafe {
        (gfns.update_descriptor_sets)(dev, writes.len() as u32, writes.as_ptr(), 0, ptr::null())
    };

    // 6. Execute Passes 1 -> 4 in one Vulkan 1.4 command buffer
    let mut barrier_count = 0usize;
    let img_barrier = |cmd: VkCommandBuffer,
                       img: VkImage,
                       aspect: u32,
                       old_l: u32,
                       new_l: u32,
                       src_s: u64,
                       src_a: u64,
                       dst_s: u64,
                       dst_a: u64,
                       cnt: &mut usize| {
        *cnt += 1;
        let b = VkImageMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: src_s,
            src_access_mask: src_a,
            dst_stage_mask: dst_s,
            dst_access_mask: dst_a,
            old_layout: old_l,
            new_layout: new_l,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image: img,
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
            p_image_memory_barriers: &b,
        };
        unsafe { (gfns.cmd_pipeline_barrier2)(cmd, &dep) };
    };
    let buf_barrier = |cmd: VkCommandBuffer,
                       buf: VkBuffer,
                       size: u64,
                       src_s: u64,
                       src_a: u64,
                       dst_s: u64,
                       dst_a: u64,
                       cnt: &mut usize| {
        *cnt += 1;
        let b = VkBufferMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: src_s,
            src_access_mask: src_a,
            dst_stage_mask: dst_s,
            dst_access_mask: dst_a,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            buffer: buf,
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
        unsafe { (gfns.cmd_pipeline_barrier2)(cmd, &dep) };
    };

    let cmd = vk_dev.alloc_and_begin_cmd()?;
    unsafe {
        (dfns.cmd_copy_buffer)(cmd, vb_up, vb_gpu, 1, &[0, 0, vb_bytes]);
        (dfns.cmd_copy_buffer)(cmd, ib_up, ib_gpu, 1, &[0, 0, ib_bytes]);
        (dfns.cmd_copy_buffer)(cmd, lights_up, lights_gpu, 1, &[0, 0, lights_bytes]);

        buf_barrier(
            cmd,
            lights_gpu,
            lights_bytes,
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            &mut barrier_count,
        );
        buf_barrier(
            cmd,
            vb_gpu,
            vb_bytes,
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            &mut barrier_count,
        );

        // Pass 1: MRT G-Buffer + Depth Pre-Pass
        img_barrier(
            cmd,
            g_alb_img,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            &mut barrier_count,
        );
        img_barrier(
            cmd,
            g_norm_img,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            &mut barrier_count,
        );
        img_barrier(
            cmd,
            g_depth_img,
            VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            &mut barrier_count,
        );

        let color_atts = [
            VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: g_alb_view,
                image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                resolve_mode: 0,
                resolve_image_view: VK_NULL_HANDLE,
                resolve_image_layout: 0,
                load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                clear_value: VkClearValue {
                    color: VkClearColorValue {
                        float32: [0.0, 0.0, 0.0, 0.0],
                    },
                },
            },
            VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: g_norm_view,
                image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                resolve_mode: 0,
                resolve_image_view: VK_NULL_HANDLE,
                resolve_image_layout: 0,
                load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                clear_value: VkClearValue {
                    color: VkClearColorValue {
                        float32: [0.0, 0.0, 1.0, 0.0],
                    },
                },
            },
        ];
        let depth_att = VkRenderingAttachmentInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
            p_next: ptr::null(),
            image_view: g_depth_view,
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
            color_attachment_count: color_atts.len() as u32,
            p_color_attachments: color_atts.as_ptr(),
            p_depth_attachment: (&raw const depth_att).cast(),
            p_stencil_attachment: ptr::null(),
        };
        (dfns.cmd_begin_rendering)(cmd, &ren_info);
        (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gb_pipe);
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
        (gfns.cmd_bind_descriptor_sets)(
            cmd,
            VK_PIPELINE_BIND_POINT_GRAPHICS,
            gb_pl,
            0,
            1,
            &gb_set,
            0,
            ptr::null(),
        );
        let zero_off: u64 = 0;
        (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &vb_gpu, &zero_off);
        (dfns.cmd_bind_index_buffer)(cmd, ib_gpu, 0, VK_INDEX_TYPE_UINT16);
        (dfns.cmd_draw_indexed)(cmd, scene.indices.len() as u32, 1, 0, 0, 0);
        (dfns.cmd_end_rendering)(cmd);

        // Transition G-buffer -> SHADER_READ_ONLY_OPTIMAL
        img_barrier(
            cmd,
            g_alb_img,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            &mut barrier_count,
        );
        img_barrier(
            cmd,
            g_norm_img,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            &mut barrier_count,
        );
        img_barrier(
            cmd,
            g_depth_img,
            VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            &mut barrier_count,
        );

        // Pass 2: Compute 16x16 Tiled 64-Light Culling (80x45 workgroups)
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
        (gfns.cmd_dispatch)(cmd, tiles_x, tiles_y, 1);

        // Pass 3a: Compute Raw SSAO (16-sample hemisphere -> ssao_raw)
        img_barrier(
            cmd,
            ssao_raw_img,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            &mut barrier_count,
        );
        (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ssao_pipe);
        (gfns.cmd_bind_descriptor_sets)(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            ssao_pl,
            0,
            1,
            &ssao_set,
            0,
            ptr::null(),
        );
        (gfns.cmd_dispatch)(cmd, tiles_x, tiles_y, 1);

        // Pass 3b: Horizontal Bilateral Blur (ssao_raw -> ssao_tmp)
        img_barrier(
            cmd,
            ssao_raw_img,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            &mut barrier_count,
        );
        img_barrier(
            cmd,
            ssao_tmp_img,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            &mut barrier_count,
        );
        (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blur_h_pipe);
        (gfns.cmd_bind_descriptor_sets)(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            blur_pl,
            0,
            1,
            &blur_h_set,
            0,
            ptr::null(),
        );
        (gfns.cmd_dispatch)(cmd, tiles_x, tiles_y, 1);

        // Pass 3c: Vertical Bilateral Blur (ssao_tmp -> ssao_blur)
        img_barrier(
            cmd,
            ssao_tmp_img,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            &mut barrier_count,
        );
        img_barrier(
            cmd,
            ssao_blur_img,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            &mut barrier_count,
        );
        (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blur_v_pipe);
        (gfns.cmd_bind_descriptor_sets)(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            blur_pl,
            0,
            1,
            &blur_v_set,
            0,
            ptr::null(),
        );
        (gfns.cmd_dispatch)(cmd, tiles_x, tiles_y, 1);

        // Barriers before Pass 4
        img_barrier(
            cmd,
            ssao_blur_img,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            &mut barrier_count,
        );
        buf_barrier(
            cmd,
            counts_gpu,
            counts_bytes,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
            &mut barrier_count,
        );
        buf_barrier(
            cmd,
            indices_gpu,
            indices_bytes,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            &mut barrier_count,
        );
        for out_i in [tiled_hdr_img, tiled_ldr_img, ref_hdr_img, ref_ldr_img] {
            img_barrier(
                cmd,
                out_i,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                &mut barrier_count,
            );
        }

        // Pass 4a: Tiled Lit + SSAO Composite
        (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, shade_tiled_pipe);
        (gfns.cmd_bind_descriptor_sets)(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            shade_pl,
            0,
            1,
            &shade_tiled_set,
            0,
            ptr::null(),
        );
        (gfns.cmd_dispatch)(cmd, tiles_x, tiles_y, 1);

        // Pass 4b: Unculled Brute-Force 64-Light + SSAO Parity Reference
        (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, shade_ref_pipe);
        (gfns.cmd_bind_descriptor_sets)(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            shade_pl,
            0,
            1,
            &shade_ref_set,
            0,
            ptr::null(),
        );
        (gfns.cmd_dispatch)(cmd, tiles_x, tiles_y, 1);

        // Readback tile light counts & prepare transfer sources
        (dfns.cmd_copy_buffer)(cmd, counts_gpu, counts_rb, 1, &[0, 0, counts_bytes]);
        for (img, aspect, old_l) in [
            (
                tiled_ldr_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_GENERAL,
            ),
            (
                ref_ldr_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_GENERAL,
            ),
            (
                tiled_hdr_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_GENERAL,
            ),
            (
                ssao_blur_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            ),
            (
                g_depth_img,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            ),
        ] {
            img_barrier(
                cmd,
                img,
                aspect,
                old_l,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
                &mut barrier_count,
            );
        }
    }

    let gpu_start = Instant::now();
    vk_dev.submit_and_wait(cmd)?;
    let gpu_us = gpu_start.elapsed().as_micros() as u64;

    // Bounded chunked image readback (<= 1.76 MiB per submit)
    let readback_image =
        |vk_dev: &VulkanDevice, img: VkImage, aspect: u32, bpp: u32| -> Result<Vec<u8>, AlError> {
            let mut out = Vec::with_capacity((width as usize) * (height as usize) * (bpp as usize));
            let mut y = 0u32;
            while y < height {
                let rows = chunk_rows.min(height - y);
                let cmd_rb = vk_dev.alloc_and_begin_cmd()?;
                let region = VkBufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: VkImageSubresourceLayers {
                        aspect_mask: aspect,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: [0, y as i32, 0],
                    image_extent: [width, rows, 1],
                };
                unsafe {
                    (dfns.cmd_copy_image_to_buffer)(
                        cmd_rb,
                        img,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        rb_buf,
                        1,
                        &region,
                    );
                }
                vk_dev.submit_and_wait(cmd_rb)?;
                let count = (width as usize) * (rows as usize) * (bpp as usize);
                let chunk: Vec<u8> = unsafe { readback_host_vec(vk_dev, rb_mem, count)? };
                out.extend_from_slice(&chunk);
                y += rows;
            }
            Ok(out)
        };

    let tile_counts: Vec<u32> =
        unsafe { readback_host_vec(vk_dev, counts_rb_mem, total_tiles as usize)? };
    let tiled_ldr = readback_image(vk_dev, tiled_ldr_img, VK_IMAGE_ASPECT_COLOR_BIT, 4)?;
    let ref_ldr = readback_image(vk_dev, ref_ldr_img, VK_IMAGE_ASPECT_COLOR_BIT, 4)?;
    let tiled_hdr_raw = readback_image(vk_dev, tiled_hdr_img, VK_IMAGE_ASPECT_COLOR_BIT, 8)?;
    let ssao_raw = readback_image(vk_dev, ssao_blur_img, VK_IMAGE_ASPECT_COLOR_BIT, 4)?;
    let depth_raw = readback_image(vk_dev, g_depth_img, VK_IMAGE_ASPECT_DEPTH_BIT, 4)?;

    // Cleanup Vulkan objects cleanly before computing CPU summaries
    unsafe {
        (gfns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        for pipe in [
            gb_pipe,
            cull_pipe,
            ssao_pipe,
            blur_h_pipe,
            blur_v_pipe,
            shade_tiled_pipe,
            shade_ref_pipe,
        ] {
            (dfns.destroy_pipeline)(dev, pipe, ptr::null());
        }
        for pl in [gb_pl, cull_pl, ssao_pl, blur_pl, shade_pl] {
            (dfns.destroy_pipeline_layout)(dev, pl, ptr::null());
        }
        for dsl in [gb_dsl, cull_dsl, ssao_dsl, blur_dsl, shade_dsl] {
            (gfns.destroy_descriptor_set_layout)(dev, dsl, ptr::null());
        }
        for sm in [
            gb_vs_sm,
            gb_fs_sm,
            cull_cs_sm,
            ssao_cs_sm,
            blur_h_sm,
            blur_v_sm,
            shade_tiled_sm,
            shade_ref_sm,
        ] {
            (dfns.destroy_shader_module)(dev, sm, ptr::null());
        }
        for view in [
            g_alb_view,
            g_norm_view,
            g_depth_view,
            ssao_raw_view,
            ssao_tmp_view,
            ssao_blur_view,
            tiled_hdr_view,
            tiled_ldr_view,
            ref_hdr_view,
            ref_ldr_view,
        ] {
            (dfns.destroy_image_view)(dev, view, ptr::null());
        }
        for (img, mem) in [
            (g_alb_img, g_alb_mem),
            (g_norm_img, g_norm_mem),
            (g_depth_img, g_depth_mem),
            (ssao_raw_img, ssao_raw_mem),
            (ssao_tmp_img, ssao_tmp_mem),
            (ssao_blur_img, ssao_blur_mem),
            (tiled_hdr_img, tiled_hdr_mem),
            (tiled_ldr_img, tiled_ldr_mem),
            (ref_hdr_img, ref_hdr_mem),
            (ref_ldr_img, ref_ldr_mem),
        ] {
            (dfns.destroy_image)(dev, img, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }
        for (buf, mem) in [
            (vb_up, vb_up_mem),
            (vb_gpu, vb_gpu_mem),
            (ib_up, ib_up_mem),
            (ib_gpu, ib_gpu_mem),
            (lights_up, lights_up_mem),
            (lights_gpu, lights_gpu_mem),
            (ubo_gpu, ubo_mem),
            (counts_gpu, counts_mem),
            (counts_rb, counts_rb_mem),
            (indices_gpu, indices_mem),
            (rb_buf, rb_mem),
        ] {
            (dfns.destroy_buffer)(dev, buf, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }
    }

    // Analyze metrics
    let mut min_lights = u32::MAX;
    let mut max_lights = 0u32;
    let mut total_refs = 0u64;
    let mut zero_tiles = 0u32;
    for &c in &tile_counts {
        min_lights = min_lights.min(c);
        max_lights = max_lights.max(c);
        total_refs += u64::from(c);
        if c == 0 {
            zero_tiles += 1;
        }
    }
    let avg_lights = (total_refs as f64) / (f64::from(total_tiles));

    // Check 0 NaN/Inf across RGBA16F HDR output and R32F SSAO output
    let mut nan_inf_pixels = 0usize;
    let total_px = (width as usize) * (height as usize);
    for px in 0..total_px {
        let base = px * 8;
        let mut bad = false;
        for c in 0..4 {
            let bits =
                u16::from_le_bytes([tiled_hdr_raw[base + c * 2], tiled_hdr_raw[base + c * 2 + 1]]);
            if !f16_to_f32(bits).is_finite() {
                bad = true;
                break;
            }
        }
        let sb = px * 4;
        let ao_val = f32::from_le_bytes([
            ssao_raw[sb],
            ssao_raw[sb + 1],
            ssao_raw[sb + 2],
            ssao_raw[sb + 3],
        ]);
        if !ao_val.is_finite() {
            bad = true;
        }
        if bad {
            nan_inf_pixels += 1;
        }
    }

    let read_ssao = |x: u32, y: u32| -> f64 {
        let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
        f64::from(f32::from_le_bytes([
            ssao_raw[idx],
            ssao_raw[idx + 1],
            ssao_raw[idx + 2],
            ssao_raw[idx + 3],
        ]))
    };
    let read_depth = |x: u32, y: u32| -> f32 {
        let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
        f32::from_le_bytes([
            depth_raw[idx],
            depth_raw[idx + 1],
            depth_raw[idx + 2],
            depth_raw[idx + 3],
        ])
    };

    // Sample open flat floor patches vs 90-degree interior pillar-plinth/floor crevices
    let open_pts = [
        [0.0f32, 0.01, 2.2],
        [0.0, 0.01, 4.2],
        [0.0, 0.01, 10.6],
        [-3.8, 0.01, 4.2],
        [3.8, 0.01, 4.2],
    ];
    let crevice_pts = [
        [-1.60f32, 0.02, 2.1],
        [1.60, 0.02, 2.1],
        [-1.60, 0.02, 4.9],
        [1.60, 0.02, 4.9],
        [-2.25, 0.02, 1.44],
        [2.25, 0.02, 1.44],
        [-0.51, 0.02, 6.2],
        [0.49, 0.02, 8.8],
    ];

    let sample_patch_ao = |pts: &[[f32; 3]]| -> f64 {
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for &p in pts {
            if let Some((px, py, _)) = project_world_to_pixel(&scene.vp_matrix, p, width, height) {
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let sx = (px as i32 + dx).clamp(0, width as i32 - 1) as u32;
                        let sy = (py as i32 + dy).clamp(0, height as i32 - 1) as u32;
                        if read_depth(sx, sy) < 0.99999 {
                            sum += read_ssao(sx, sy);
                            count += 1;
                        }
                    }
                }
            }
        }
        if count > 0 {
            sum / (count as f64)
        } else {
            1.0
        }
    };

    let ssao_open_mean = sample_patch_ao(&open_pts);
    let ssao_crevice_mean = sample_patch_ao(&crevice_pts);
    let ssao_crevice_contrast = ssao_open_mean / ssao_crevice_mean.max(1e-4);

    // Measure bilateral edge preservation across foreground pillar silhouettes vs distant floor/wall
    let mut edge_bleed_diff = 0.0f64;
    let mut edge_pairs = 0usize;
    for y in 200..(height - 40) {
        for x in 10..(width - 10) {
            let d0 = read_depth(x, y);
            let d1 = read_depth(x + 2, y);
            if d0 < 0.9999 && d1 < 0.9999 && (d1 - d0).abs() > 0.08 {
                let ao_near = read_ssao(x, y);
                let ao_far = read_ssao(x + 2, y);
                edge_bleed_diff += (ao_far - ao_near).abs();
                edge_pairs += 1;
            }
        }
    }
    if edge_pairs > 0 {
        edge_bleed_diff /= edge_pairs as f64;
    }

    // Check foreground-to-background depth ordering (0 depth inversions)
    let mut depth_inversions = 0usize;
    if let (Some((x_fg, y_fg, _)), Some((x_bg, y_bg, _))) = (
        project_world_to_pixel(&scene.vp_matrix, [-2.25, 1.2, 2.1], width, height),
        project_world_to_pixel(&scene.vp_matrix, [0.0, 1.2, 15.2], width, height),
    ) {
        let d_fg = read_depth(x_fg, y_fg);
        let d_bg = read_depth(x_bg, y_bg);
        if d_fg >= d_bg {
            depth_inversions += 1;
        }
    }

    let ssim_vs_unculled = compute_ssim_rgba8(&tiled_ldr, &ref_ldr, width, height);
    let (diff_pixels, max_channel_diff) = diff_rgba8(&tiled_ldr, &ref_ldr);
    let fnv1a = fnv1a_64(&tiled_ldr);
    let fb_sha = sha256_hex(&tiled_ldr);
    let ref_sha = sha256_hex(&ref_ldr);

    let total_wall_time_us = wall_start.elapsed().as_micros() as u64;
    if let Some(rec) = recorder {
        let mut fields = std::collections::BTreeMap::new();
        fields.insert(
            "tiles_total".to_owned(),
            TelemetryValue::U64(u64::from(total_tiles)),
        );
        fields.insert(
            "light_count".to_owned(),
            TelemetryValue::U64(M6_TILED_LIGHT_COUNT as u64),
        );
        fields.insert(
            "avg_lights_per_tile".to_owned(),
            TelemetryValue::F64(avg_lights),
        );
        fields.insert(
            "ssao_crevice_contrast".to_owned(),
            TelemetryValue::F64(ssao_crevice_contrast),
        );
        fields.insert(
            "ssim_vs_unculled".to_owned(),
            TelemetryValue::F64(ssim_vs_unculled),
        );
        fields.insert(
            "nan_inf_pixels".to_owned(),
            TelemetryValue::U64(nan_inf_pixels as u64),
        );
        fields.insert("gpu_us".to_owned(), TelemetryValue::U64(gpu_us));
        rec.emit_event(
            SubsystemDomain::Rhi,
            "rhi.m6_tiled_ssao",
            Some(gpu_us),
            format!(
                "M6 Tiled+SSAO: avg_lights={avg_lights:.2}/64, contrast={ssao_crevice_contrast:.2}x, SSIM={ssim_vs_unculled:.6}, gpu={gpu_us}us"
            ),
            fields,
        );
    }

    Ok(M6TiledSsaoRunResult {
        width,
        height,
        tile_size: M6_TILED_TILE_SIZE,
        tiles_x,
        tiles_y,
        total_tiles,
        light_count: M6_TILED_LIGHT_COUNT as u32,
        min_lights_per_tile: if min_lights == u32::MAX {
            0
        } else {
            min_lights
        },
        max_lights_per_tile: max_lights,
        avg_lights_per_tile: avg_lights,
        tiles_culled_to_zero: zero_tiles,
        total_tile_light_refs: total_refs,
        ssao_open_mean,
        ssao_crevice_mean,
        ssao_crevice_contrast,
        ssao_edge_bleed_diff: edge_bleed_diff,
        ssim_vs_unculled,
        diff_pixels,
        max_channel_diff,
        nan_inf_pixels,
        depth_occlusion_inversions: depth_inversions,
        pass_count: 7,
        raw_barriers: barrier_count,
        emitted_barriers: barrier_count,
        gpu_us,
        total_wall_time_us,
        fnv1a_64_hex: format!("0x{fnv1a:016x}"),
        sha256_hex: fb_sha,
        ref_sha256_hex: ref_sha,
        framebuffer_rgba8: tiled_ldr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GraphicsDevice;

    #[test]
    fn tiled_ssao_scene_and_spirv_modules_build_cleanly() {
        let scene = build_m6_tiled_ssao_scene();
        assert_eq!(scene.lights.len(), M6_TILED_LIGHT_COUNT);
        assert!(scene.vertices.len() >= 1000);
        assert!(scene.indices.len() >= 1500);

        for spv in [
            build_m6_tiled_gbuffer_vert_spv(),
            build_m6_tiled_gbuffer_frag_spv(),
            build_m6_tiled_light_cull_comp_spv(),
            build_m6_ssao_raw_comp_spv(),
            build_m6_ssao_bilateral_blur_comp_spv(true),
            build_m6_ssao_bilateral_blur_comp_spv(false),
            build_m6_tiled_shade_comp_spv(true),
            build_m6_tiled_shade_comp_spv(false),
        ] {
            assert_eq!(spv[0], 0x0723_0203);
            assert!(spv.len() > 20);
        }
    }

    #[test]
    fn live_m6_tiled_ssao_passes_on_vulkan_hardware() {
        let _guard = crate::gpu_test_lock();
        let mut vk_dev = match VulkanDevice::new_best_hardware(None) {
            Ok(d) => d,
            Err(_) => return,
        };
        if !vk_dev.capabilities().supports_baseline_bindless() {
            return;
        }
        let mut alloc = GpuResourceAllocator::new(Default::default());
        let res = execute_m6_tiled_ssao(&mut vk_dev, &mut alloc, None).expect("m6 tiled ssao");
        assert_eq!(res.width, 1280);
        assert_eq!(res.height, 720);
        assert_eq!(res.light_count, 64);
        assert!(res.ssim_vs_unculled >= 0.9995);
        assert!(res.avg_lights_per_tile < 32.0);
        assert!(res.ssao_crevice_contrast > 1.3);
        assert_eq!(res.nan_inf_pixels, 0);
        assert_eq!(res.depth_occlusion_inversions, 0);
    }
}
