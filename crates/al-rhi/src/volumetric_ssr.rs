//! Stage 8 (`M7`) Multi-Pass Volumetric Fog / Henyey-Greenstein Light-Shaft Raymarching +
//! Screen-Space Reflections (`SSR`) & ACES Filmic Composite (`--m7-volumetric-ssr`).
//!
//! Vulkan-only (runs identically on Windows and Linux without D3D12 dependencies):
//! - **Pass 1 (`RGBA16F` HDR Color + `RGBA16F` World Normal/Roughness + `D32_SFLOAT` Depth):**
//!   Renders a wet/glossy dark stone reflective floor beneath glowing colored monolith pillars
//!   and overhead colonnade cross-beams that cast real-time analytical AABB shadows.
//! - **Pass 2 (Compute `16x16` Screen-Space Reflections - SSR):**
//!   Transforms surface positions and normals into view space, raymarches reflection rays
//!   against the `D32_SFLOAT` depth buffer (`64` steps + `4` binary refinement steps) with
//!   Schlick Fresnel weighting, glossy roughness fade, and screen-edge attenuation, reflecting
//!   the glowing monolith pillars directly onto the wet stone floor.
//! - **Pass 3 (Compute `16x16` Volumetric Fog, Henyey-Greenstein Light Shafts & ACES Composite):**
//!   Marches `32` jittered volumetric steps per pixel through an exponential height-fog medium
//!   lit by shadowed directional shafts and `2` overhead spotlights using the Henyey-Greenstein
//!   anisotropic phase function (`g = 0.72`), Beer-Lambert transmittance, SSR compositing,
//!   and ACES Filmic + sRGB tone-mapping into `1280x720 RGBA8`.
//! - **Verification Oracle:**
//!   Compares live GPU output against a reference CPU/GPU oracle (`SSIM >= 0.999`,
//!   `ssr_hit_pixels > 40,000`, measurable volumetric shaft contrast `>= 1.5x`,
//!   `0` NaN/Inf pixels, `0` depth inversions).

use crate::allocator::GpuResourceAllocator;
use crate::deferred_mrt::{create_view_2d, readback_host_vec, upload_host_slice};
use crate::hdr_post::{f16_to_f32, SpirvBuilder};
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::render_graph::{
    GraphAccessState, GraphVkFns, PassKind, PassResourceAccess, RenderGraph,
    VkComputePipelineCreateInfo, VkDependencyInfo, VkDescriptorBufferInfo, VkDescriptorImageInfo,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayout, VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo,
    VkImageMemoryBarrier2, VkSampler, VkSamplerCreateInfo, VkWriteDescriptorSet,
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    VK_ACCESS_2_TRANSFER_READ_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEPENDENCY_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use crate::vulkan::{
    VkBuffer, VkBufferImageCopy, VkClearColorValue, VkClearValue, VkCommandBuffer, VkDeviceMemory,
    VkFlags, VkGraphicsPipelineCreateInfo, VkImage, VkImageCreateInfo, VkImageSubresourceLayers,
    VkImageSubresourceRange, VkImageView, VkMemoryRequirements, VkPipeline,
    VkPipelineColorBlendAttachmentState, VkPipelineColorBlendStateCreateInfo,
    VkPipelineDepthStencilStateCreateInfo, VkPipelineDynamicStateCreateInfo,
    VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VkPipelineMultisampleStateCreateInfo, VkPipelineRasterizationStateCreateInfo,
    VkPipelineRenderingCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPipelineVertexInputStateCreateInfo, VkPipelineViewportStateCreateInfo, VkRect2D,
    VkRenderingAttachmentInfo, VkRenderingInfo, VkShaderModule, VkShaderModuleCreateInfo,
    VkStencilOpState, VkVertexInputAttributeDescription, VkVertexInputBindingDescription,
    VkViewport, VulkanDevice, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL,
    VK_COMPARE_OP_LESS, VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT,
    VK_FALSE, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_INDEX_TYPE_UINT16,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE,
    VK_PIPELINE_BIND_POINT_GRAPHICS, VK_POLYGON_MODE_FILL, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    VK_SAMPLE_COUNT_1_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT,
    VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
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
use crate::vulkan_3d::{M4_3D_HEIGHT, M4_3D_READBACK_CHUNK_ROWS, M4_3D_WIDTH};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: u32 = 3;
const VK_IMAGE_LAYOUT_GENERAL: u32 = 1;
const VK_IMAGE_USAGE_STORAGE_BIT: VkFlags = 0x0000_0008;
const VK_SAMPLER_MIPMAP_MODE_NEAREST: u32 = 0;
const VK_FILTER_LINEAR: u32 = 1;

const GLSL_FABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_POW: u32 = 26;
const GLSL_EXP: u32 = 27;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_SCLAMP: u32 = 45;

/// Render width (`1280`).
pub const M7_VOL_SSR_WIDTH: u32 = M4_3D_WIDTH;
/// Render height (`720`).
pub const M7_VOL_SSR_HEIGHT: u32 = M4_3D_HEIGHT;
/// Volumetric raymarch steps per pixel (`32`).
pub const M7_VOL_FOG_STEPS: u32 = 32;
/// SSR view-space raymarch linear steps (`64`).
pub const M7_SSR_MAX_STEPS: u32 = 64;
/// Number of AABB shadow/shaft occluders (`8`).
pub const M7_OCCLUDER_COUNT: usize = 8;

const UBO_VEC4_COUNT: usize = 47;

/// 48-byte vertex (`pos_emissive`, `normal_rough`, `albedo_spec`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexVolSsr3d {
    pub pos_emissive: [f32; 4],
    pub normal_rough: [f32; 4],
    pub albedo_spec: [f32; 4],
}

const _: () = assert!(size_of::<VertexVolSsr3d>() == 48);

/// 752-byte std140 UBO (`47` `[f32; 4]` vectors) shared across Pass 1, Pass 2, and Pass 3.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VolumetricSsrUniforms {
    pub vp: [[f32; 4]; 4],           // 0..4
    pub inv_vp: [[f32; 4]; 4],       // 4..8
    pub view: [[f32; 4]; 4],         // 8..12
    pub proj: [[f32; 4]; 4],         // 12..16
    pub inv_proj: [[f32; 4]; 4],     // 16..20
    pub cam_pos_near: [f32; 4],      // 20: [cam_x, cam_y, cam_z, near]
    pub grid_far: [f32; 4],          // 21: [width, height, far, ssr_step]
    pub sun_dir_g: [f32; 4],         // 22: [sun_x, sun_y, sun_z, hg_g]
    pub sun_col_fog_dens: [f32; 4],  // 23: [sun_r, sun_g, sun_b, fog_density]
    pub fog_params: [f32; 4],        // 24: [height_falloff, sigma_s, sigma_t, max_march]
    pub spot0_pos_cos_in: [f32; 4],  // 25: [x, y, z, cos_inner]
    pub spot0_dir_cos_out: [f32; 4], // 26: [dx, dy, dz, cos_outer]
    pub spot0_col_int: [f32; 4],     // 27: [r, g, b, intensity]
    pub spot1_pos_cos_in: [f32; 4],  // 28: [x, y, z, cos_inner]
    pub spot1_dir_cos_out: [f32; 4], // 29: [dx, dy, dz, cos_outer]
    pub spot1_col_int: [f32; 4],     // 30: [r, g, b, intensity]
    pub occ_min: [[f32; 4]; 8],      // 31..39
    pub occ_max: [[f32; 4]; 8],      // 39..47
}

const _: () = assert!(size_of::<VolumetricSsrUniforms>() == UBO_VEC4_COUNT * 16);

/// Built 3D reflective sanctuary scene + AABB occluders.
#[derive(Debug, Clone)]
pub struct VolumetricSsrSceneData {
    pub vertices: Vec<VertexVolSsr3d>,
    pub indices: Vec<u16>,
    pub occ_min: [[f32; 4]; M7_OCCLUDER_COUNT],
    pub occ_max: [[f32; 4]; M7_OCCLUDER_COUNT],
    pub depth_ref_points: Vec<[f32; 3]>,
}

/// Complete live hardware output and verification metrics from [`execute_m7_volumetric_ssr`].
#[derive(Debug, Clone)]
pub struct M7VolumetricSsrRunResult {
    pub width: u32,
    pub height: u32,
    pub volumetric_steps: u32,
    pub ssr_max_steps: u32,
    pub triangle_count: usize,
    pub ssr_hit_pixels: usize,
    pub ssr_hit_pixels_oracle: usize,
    pub ssr_mean_luma: f32,
    pub volumetric_shaft_lit_luma: f32,
    pub volumetric_shaft_shadow_luma: f32,
    pub volumetric_shaft_contrast_ratio: f64,
    pub peak_hdr_luma: f32,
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
// Pure Math, Camera Projection & Scene Builder
// ============================================================================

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
    let l2 = dot3(v, v).max(1e-12);
    let inv = 1.0 / l2.sqrt();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

#[inline]
fn mat4_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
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

fn mat4_inverse(m: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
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
    let inv_det = if det.abs() > 1e-18 { 1.0 / det } else { 0.0 };
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = (inv[c * 4 + r] * inv_det) as f32;
        }
    }
    out
}

struct CameraMatrices {
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    vp: [[f32; 4]; 4],
    inv_vp: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
}

fn build_camera_matrices(
    eye: [f32; 3],
    target: [f32; 3],
    fov_y_deg: f32,
    aspect: f32,
    near: f32,
    far: f32,
) -> CameraMatrices {
    let fwd = normalize3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let right = normalize3(cross3(fwd, [0.0, 1.0, 0.0]));
    let up = cross3(right, fwd);

    let view = [
        [right[0], up[0], -fwd[0], 0.0],
        [right[1], up[1], -fwd[1], 0.0],
        [right[2], up[2], -fwd[2], 0.0],
        [-dot3(right, eye), -dot3(up, eye), dot3(fwd, eye), 1.0],
    ];

    let tan_y = (fov_y_deg.to_radians() * 0.5).tan();
    let tan_x = tan_y * aspect;
    let proj = [
        [1.0 / tan_x, 0.0, 0.0, 0.0],
        [0.0, -1.0 / tan_y, 0.0, 0.0],
        [0.0, 0.0, far / (near - far), -1.0],
        [0.0, 0.0, (near * far) / (near - far), 0.0],
    ];
    let vp = mat4_mul(&proj, &view);
    CameraMatrices {
        view,
        proj,
        vp,
        inv_vp: mat4_inverse(&vp),
        inv_proj: mat4_inverse(&proj),
    }
}

#[allow(clippy::too_many_arguments)]
fn push_quad(
    verts: &mut Vec<VertexVolSsr3d>,
    idxs: &mut Vec<u16>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    emissive: f32,
    roughness: f32,
    albedo: [f32; 3],
    spec: f32,
) {
    let base = verts.len() as u16;
    let n = normalize3(normal);
    for p in [p0, p1, p2, p3] {
        verts.push(VertexVolSsr3d {
            pos_emissive: [p[0], p[1], p[2], emissive],
            normal_rough: [n[0], n[1], n[2], roughness],
            albedo_spec: [albedo[0], albedo[1], albedo[2], spec],
        });
    }
    idxs.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[allow(clippy::too_many_arguments)]
fn push_aabb_box(
    verts: &mut Vec<VertexVolSsr3d>,
    idxs: &mut Vec<u16>,
    min_p: [f32; 3],
    max_p: [f32; 3],
    emissive: f32,
    roughness: f32,
    albedo: [f32; 3],
    spec: f32,
) {
    let (x0, y0, z0) = (min_p[0], min_p[1], min_p[2]);
    let (x1, y1, z1) = (max_p[0], max_p[1], max_p[2]);
    // +Z front
    push_quad(
        verts,
        idxs,
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
        [0.0, 0.0, 1.0],
        emissive,
        roughness,
        albedo,
        spec,
    );
    // -Z back
    push_quad(
        verts,
        idxs,
        [x1, y0, z0],
        [x0, y0, z0],
        [x0, y1, z0],
        [x1, y1, z0],
        [0.0, 0.0, -1.0],
        emissive,
        roughness,
        albedo,
        spec,
    );
    // +X right
    push_quad(
        verts,
        idxs,
        [x1, y0, z1],
        [x1, y0, z0],
        [x1, y1, z0],
        [x1, y1, z1],
        [1.0, 0.0, 0.0],
        emissive,
        roughness,
        albedo,
        spec,
    );
    // -X left
    push_quad(
        verts,
        idxs,
        [x0, y0, z0],
        [x0, y0, z1],
        [x0, y1, z1],
        [x0, y1, z0],
        [-1.0, 0.0, 0.0],
        emissive,
        roughness,
        albedo,
        spec,
    );
    // +Y top
    push_quad(
        verts,
        idxs,
        [x0, y1, z1],
        [x1, y1, z1],
        [x1, y1, z0],
        [x0, y1, z0],
        [0.0, 1.0, 0.0],
        emissive,
        roughness,
        albedo,
        spec,
    );
    // -Y bottom
    push_quad(
        verts,
        idxs,
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y0, z1],
        [x0, y0, z1],
        [0.0, -1.0, 0.0],
        emissive,
        roughness,
        albedo,
        spec,
    );
}

#[allow(clippy::too_many_arguments)]
fn push_monolith_with_beacon(
    verts: &mut Vec<VertexVolSsr3d>,
    idxs: &mut Vec<u16>,
    center_xz: [f32; 2],
    half_xz: [f32; 2],
    height: f32,
    glow_color: [f32; 3],
) {
    let min_p = [center_xz[0] - half_xz[0], 0.0, center_xz[1] - half_xz[1]];
    let max_p = [center_xz[0] + half_xz[0], height, center_xz[1] + half_xz[1]];
    // Dark stone monolith body
    push_aabb_box(
        verts,
        idxs,
        min_p,
        max_p,
        0.0,
        0.55,
        [0.09, 0.10, 0.13],
        0.18,
    );
    // Wide glowing vertical beacon strip on front (+Z) and inner side faces for vivid SSR reflection
    let strip_w = half_xz[0] * 0.62;
    let strip_z = max_p[2] + 0.015;
    push_quad(
        verts,
        idxs,
        [center_xz[0] - strip_w, 0.18, strip_z],
        [center_xz[0] + strip_w, 0.18, strip_z],
        [center_xz[0] + strip_w, height - 0.16, strip_z],
        [center_xz[0] - strip_w, height - 0.16, strip_z],
        [0.0, 0.0, 1.0],
        1.0,
        0.45,
        glow_color,
        0.0,
    );
    // Inner side face beacon strip facing the corridor center (x = 0)
    let inner_x = if center_xz[0] < 0.0 {
        max_p[0] + 0.015
    } else {
        min_p[0] - 0.015
    };
    let inner_n = if center_xz[0] < 0.0 {
        [1.0, 0.0, 0.0]
    } else {
        [-1.0, 0.0, 0.0]
    };
    let strip_d = half_xz[1] * 0.56;
    if center_xz[0] < 0.0 {
        push_quad(
            verts,
            idxs,
            [inner_x, 0.25, center_xz[1] + strip_d],
            [inner_x, 0.25, center_xz[1] - strip_d],
            [inner_x, height - 0.25, center_xz[1] - strip_d],
            [inner_x, height - 0.25, center_xz[1] + strip_d],
            inner_n,
            1.0,
            0.45,
            glow_color,
            0.0,
        );
    } else {
        push_quad(
            verts,
            idxs,
            [inner_x, 0.25, center_xz[1] - strip_d],
            [inner_x, 0.25, center_xz[1] + strip_d],
            [inner_x, height - 0.25, center_xz[1] + strip_d],
            [inner_x, height - 0.25, center_xz[1] - strip_d],
            inner_n,
            1.0,
            0.45,
            glow_color,
            0.0,
        );
    }
}

/// Builds the reflective wet-stone sanctuary scene with 6 glowing colored monoliths,
/// 4 overhead colonnade light-shaft beams, and 8 AABB shadow occluders.
#[must_use]
pub fn build_m7_volumetric_ssr_scene() -> VolumetricSsrSceneData {
    let mut vertices = Vec::with_capacity(2048);
    let mut indices = Vec::with_capacity(4096);

    // 1. Wet/glossy dark stone reflective floor (`y = 0.0`, 16 x 18 tiles across [-8, 8] x [-13, 5])
    let nx_tiles = 16usize;
    let nz_tiles = 18usize;
    for tz in 0..nz_tiles {
        for tx in 0..nx_tiles {
            let x0 = -8.0 + (tx as f32) * 1.0;
            let x1 = x0 + 1.0;
            let z0 = -13.0 + (tz as f32) * 1.0;
            let z1 = z0 + 1.0;
            let puddle = ((tx * 3 + tz * 5) % 4) != 0;
            let (rough, alb, spec) = if puddle {
                (0.05, [0.032, 0.040, 0.056], 0.35)
            } else {
                (0.14, [0.055, 0.064, 0.082], 0.22)
            };
            push_quad(
                &mut vertices,
                &mut indices,
                [x0, 0.0, z1],
                [x1, 0.0, z1],
                [x1, 0.0, z0],
                [x0, 0.0, z0],
                [0.0, 1.0, 0.0],
                0.0,
                rough,
                alb,
                spec,
            );
        }
    }

    // 2. Six tall glowing colored monolith pillars flanking the wet sanctuary floor
    push_monolith_with_beacon(
        &mut vertices,
        &mut indices,
        [-2.05, -0.8],
        [0.52, 0.52],
        3.6,
        [0.18, 3.6, 5.4], // Cyan
    );
    push_monolith_with_beacon(
        &mut vertices,
        &mut indices,
        [2.05, -0.8],
        [0.52, 0.52],
        3.6,
        [5.4, 2.5, 0.28], // Amber Gold
    );
    push_monolith_with_beacon(
        &mut vertices,
        &mut indices,
        [-2.85, -4.0],
        [0.58, 0.58],
        4.1,
        [4.5, 0.55, 4.9], // Magenta Violet
    );
    push_monolith_with_beacon(
        &mut vertices,
        &mut indices,
        [2.85, -4.0],
        [0.58, 0.58],
        4.1,
        [0.35, 4.7, 1.85], // Emerald Mint
    );
    push_monolith_with_beacon(
        &mut vertices,
        &mut indices,
        [-1.45, -7.4],
        [0.55, 0.55],
        4.4,
        [5.1, 1.15, 0.45], // Coral Crimson
    );
    push_monolith_with_beacon(
        &mut vertices,
        &mut indices,
        [1.45, -7.4],
        [0.55, 0.55],
        4.4,
        [0.48, 1.75, 5.6], // Electric Blue
    );

    // 3. Overhead colonnade stone beams creating alternating light shafts & shadowed fog bands
    let beams: [([f32; 3], [f32; 3]); 4] = [
        ([-6.5, 3.65, -0.35], [6.5, 4.45, 0.55]),
        ([-6.5, 3.65, -3.05], [6.5, 4.45, -2.05]),
        ([-6.5, 3.65, -5.85], [6.5, 4.45, -4.85]),
        ([-6.5, 3.65, -8.85], [6.5, 4.45, -7.85]),
    ];
    for &(bmin, bmax) in &beams {
        push_aabb_box(
            &mut vertices,
            &mut indices,
            bmin,
            bmax,
            0.0,
            0.65,
            [0.08, 0.09, 0.12],
            0.12,
        );
    }

    // 4. Eight AABB shadow occluders matching the overhead beams + front/mid monoliths
    let occ_min = [
        [beams[0].0[0], beams[0].0[1], beams[0].0[2], 0.0],
        [beams[1].0[0], beams[1].0[1], beams[1].0[2], 0.0],
        [beams[2].0[0], beams[2].0[1], beams[2].0[2], 0.0],
        [beams[3].0[0], beams[3].0[1], beams[3].0[2], 0.0],
        [-2.57, 0.0, -1.32, 0.0],
        [1.53, 0.0, -1.32, 0.0],
        [-3.43, 0.0, -4.58, 0.0],
        [2.27, 0.0, -4.58, 0.0],
    ];
    let occ_max = [
        [beams[0].1[0], beams[0].1[1], beams[0].1[2], 0.0],
        [beams[1].1[0], beams[1].1[1], beams[1].1[2], 0.0],
        [beams[2].1[0], beams[2].1[1], beams[2].1[2], 0.0],
        [beams[3].1[0], beams[3].1[1], beams[3].1[2], 0.0],
        [-1.53, 3.6, -0.28, 0.0],
        [2.57, 3.6, -0.28, 0.0],
        [-2.27, 4.1, -3.42, 0.0],
        [3.43, 4.1, -3.42, 0.0],
    ];

    let depth_ref_points = vec![
        [-2.05, 1.5, -0.27], // front-left monolith (closest)
        [-2.32, 1.5, -3.41], // mid-left monolith (unoccluded inner face)
        [-1.45, 1.5, -6.84], // far-left monolith (farthest)
    ];

    VolumetricSsrSceneData {
        vertices,
        indices,
        occ_min,
        occ_max,
        depth_ref_points,
    }
}

fn default_uniforms(
    width: u32,
    height: u32,
    scene: &VolumetricSsrSceneData,
) -> VolumetricSsrUniforms {
    let eye = [0.0f32, 1.75, 4.95];
    let target = [0.0f32, 1.35, -3.5];
    let near = 0.1f32;
    let far = 60.0f32;
    let cam = build_camera_matrices(
        eye,
        target,
        52.0,
        (width as f32) / (height as f32),
        near,
        far,
    );
    let sun_dir = normalize3([0.36, 0.76, -0.54]);
    let spot0_dir = normalize3([-0.14, -0.96, 0.24]);
    let spot1_dir = normalize3([0.14, -0.96, 0.24]);

    VolumetricSsrUniforms {
        vp: cam.vp,
        inv_vp: cam.inv_vp,
        view: cam.view,
        proj: cam.proj,
        inv_proj: cam.inv_proj,
        cam_pos_near: [eye[0], eye[1], eye[2], near],
        grid_far: [width as f32, height as f32, far, 0.135],
        sun_dir_g: [sun_dir[0], sun_dir[1], sun_dir[2], 0.72],
        sun_col_fog_dens: [3.4, 2.55, 1.65, 0.055],
        fog_params: [0.24, 0.92, 0.96, 22.0],
        spot0_pos_cos_in: [-0.95, 5.2, -1.6, 0.94],
        spot0_dir_cos_out: [spot0_dir[0], spot0_dir[1], spot0_dir[2], 0.80],
        spot0_col_int: [0.35, 1.35, 2.20, 14.0],
        spot1_pos_cos_in: [0.95, 5.2, -4.2, 0.94],
        spot1_dir_cos_out: [spot1_dir[0], spot1_dir[1], spot1_dir[2], 0.80],
        spot1_col_int: [2.25, 1.25, 0.42, 14.0],
        occ_min: scene.occ_min,
        occ_max: scene.occ_max,
    }
}

// ============================================================================
// Pure-Rust CPU Reference Oracle (Exact Pass 2 SSR + Pass 3 Volumetric Fog/ACES)
// ============================================================================

#[inline]
fn ray_aabb_occluded_cpu(
    ro: [f32; 3],
    rd: [f32; 3],
    occ_min: &[[f32; 4]; M7_OCCLUDER_COUNT],
    occ_max: &[[f32; 4]; M7_OCCLUDER_COUNT],
) -> bool {
    let inv_dx = if rd[0].abs() > 1e-5 {
        1.0 / rd[0]
    } else {
        1e5 * rd[0].signum()
    };
    let inv_dy = if rd[1].abs() > 1e-5 {
        1.0 / rd[1]
    } else {
        1e5 * rd[1].signum()
    };
    let inv_dz = if rd[2].abs() > 1e-5 {
        1.0 / rd[2]
    } else {
        1e5 * rd[2].signum()
    };
    for i in 0..M7_OCCLUDER_COUNT {
        let tx0 = (occ_min[i][0] - ro[0]) * inv_dx;
        let tx1 = (occ_max[i][0] - ro[0]) * inv_dx;
        let ty0 = (occ_min[i][1] - ro[1]) * inv_dy;
        let ty1 = (occ_max[i][1] - ro[1]) * inv_dy;
        let tz0 = (occ_min[i][2] - ro[2]) * inv_dz;
        let tz1 = (occ_max[i][2] - ro[2]) * inv_dz;

        let tmin = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1));
        let tmax = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1));
        if tmax > tmin.max(0.01) {
            return true;
        }
    }
    false
}

#[inline]
fn hg_phase_cpu(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = (1.0 + g2 - 2.0 * g * cos_theta).max(1e-4);
    (1.0 - g2) / (4.0 * std::f32::consts::PI * denom * denom.sqrt())
}

#[inline]
fn linear_depth_cpu(d: f32, near: f32, far: f32) -> f32 {
    (near * far) / (far - d * (far - near)).max(1e-5)
}

#[inline]
fn aces_filmic_channel(x: f32) -> f32 {
    let num = x * (2.51 * x + 0.03);
    let den = x * (2.43 * x + 0.59) + 0.14;
    (num / den).clamp(0.0, 1.0)
}

fn sample_rgba16f_bilinear_cpu(buf: &[u16], width: u32, height: u32, uv: [f32; 2]) -> [f32; 3] {
    let w_f = width as f32;
    let h_f = height as f32;
    let fx = (uv[0] * w_f - 0.5).clamp(0.0, w_f - 1.0);
    let fy = (uv[1] * h_f - 0.5).clamp(0.0, h_f - 1.0);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = fx - (x0 as f32);
    let ty = fy - (y0 as f32);

    let read_px = |x: u32, y: u32| -> [f32; 3] {
        let idx = ((y * width + x) as usize) * 4;
        [
            f16_to_f32(buf[idx]),
            f16_to_f32(buf[idx + 1]),
            f16_to_f32(buf[idx + 2]),
        ]
    };
    let c00 = read_px(x0, y0);
    let c10 = read_px(x1, y0);
    let c01 = read_px(x0, y1);
    let c11 = read_px(x1, y1);
    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let a = c00[ch] + (c10[ch] - c00[ch]) * tx;
        let b = c01[ch] + (c11[ch] - c01[ch]) * tx;
        out[ch] = a + (b - a) * ty;
    }
    out
}

/// CPU Reference Oracle for Pass 2 (SSR) + Pass 3 (32-step Volumetric Fog + HG Shafts + ACES).
pub fn reference_m7_volumetric_ssr_cpu(
    width: u32,
    height: u32,
    u: &VolumetricSsrUniforms,
    g_color_f16: &[u16],
    g_norm_rough_f16: &[u16],
    g_depth_f32: &[f32],
) -> (Vec<u8>, usize) {
    let pixel_count = (width * height) as usize;
    let mut ssr_buf = vec![[0.0f32; 3]; pixel_count];
    let mut ssr_hits = 0usize;

    let near = u.cam_pos_near[3];
    let far = u.grid_far[2];
    let step_size = u.grid_far[3];

    // Pass 2 CPU Oracle: View-Space SSR Raymarching
    for py in 0..height {
        for px in 0..width {
            let pid = (py * width + px) as usize;
            let d = g_depth_f32[pid];
            let nr_idx = pid * 4;
            let nw = [
                f16_to_f32(g_norm_rough_f16[nr_idx]),
                f16_to_f32(g_norm_rough_f16[nr_idx + 1]),
                f16_to_f32(g_norm_rough_f16[nr_idx + 2]),
            ];
            let roughness = f16_to_f32(g_norm_rough_f16[nr_idx + 3]);
            if d >= 0.9999 || roughness >= 0.35 {
                continue;
            }
            let rough_fade = (1.0 - roughness / 0.35).clamp(0.0, 1.0);
            let ndc_x = ((px as f32) + 0.5) / (width as f32) * 2.0 - 1.0;
            let ndc_y = ((py as f32) + 0.5) / (height as f32) * 2.0 - 1.0;
            let vh = mat4_mul_vec4(&u.inv_proj, [ndc_x, ndc_y, d, 1.0]);
            let p_view = [vh[0] / vh[3], vh[1] / vh[3], vh[2] / vh[3]];
            let nv_raw = mat4_mul_vec4(&u.view, [nw[0], nw[1], nw[2], 0.0]);
            let n_view = normalize3([nv_raw[0], nv_raw[1], nv_raw[2]]);
            let v_view = normalize3(p_view);
            let ndotv = dot3([-v_view[0], -v_view[1], -v_view[2]], n_view).clamp(0.0, 1.0);
            let two_dn = 2.0 * dot3(v_view, n_view);
            let r_view = normalize3([
                v_view[0] - two_dn * n_view[0],
                v_view[1] - two_dn * n_view[1],
                v_view[2] - two_dn * n_view[2],
            ]);

            let mut t_prev = 0.08f32;
            let mut hit_found = false;
            let mut hit_t_lo = 0.0f32;
            let mut hit_t_hi = 0.0f32;
            let mut hit_uv = [0.0f32; 2];

            for step in 1..=M7_SSR_MAX_STEPS {
                let t = 0.08 + (step as f32) * step_size;
                let ray_p = [
                    p_view[0] + r_view[0] * t,
                    p_view[1] + r_view[1] * t,
                    p_view[2] + r_view[2] * t,
                ];
                let clip = mat4_mul_vec4(&u.proj, [ray_p[0], ray_p[1], ray_p[2], 1.0]);
                if clip[3] <= 0.05 {
                    break;
                }
                let rx = clip[0] / clip[3];
                let ry = clip[1] / clip[3];
                let rz = clip[2] / clip[3];
                if rx.abs() >= 1.0 || ry.abs() >= 1.0 || rz <= 0.0 || rz >= 1.0 {
                    break;
                }
                let uvx = rx * 0.5 + 0.5;
                let uvy = ry * 0.5 + 0.5;
                let sx = ((uvx * (width as f32)) as i32).clamp(0, (width as i32) - 1) as u32;
                let sy = ((uvy * (height as f32)) as i32).clamp(0, (height as i32) - 1) as u32;
                let scene_d = g_depth_f32[(sy * width + sx) as usize];
                let ray_dist = -ray_p[2];
                let surf_dist = linear_depth_cpu(scene_d, near, far);
                if scene_d < 0.9999 && ray_dist > surf_dist + 0.025 && ray_dist < surf_dist + 0.55 {
                    hit_found = true;
                    hit_t_lo = t_prev;
                    hit_t_hi = t;
                    hit_uv = [uvx, uvy];
                    break;
                }
                t_prev = t;
            }

            if hit_found {
                let mut lo = hit_t_lo;
                let mut hi = hit_t_hi;
                for _ in 0..4 {
                    let mid = 0.5 * (lo + hi);
                    let ray_p = [
                        p_view[0] + r_view[0] * mid,
                        p_view[1] + r_view[1] * mid,
                        p_view[2] + r_view[2] * mid,
                    ];
                    let clip = mat4_mul_vec4(&u.proj, [ray_p[0], ray_p[1], ray_p[2], 1.0]);
                    if clip[3] > 0.05 {
                        let uvx = (clip[0] / clip[3]) * 0.5 + 0.5;
                        let uvy = (clip[1] / clip[3]) * 0.5 + 0.5;
                        if (0.0..1.0).contains(&uvx) && (0.0..1.0).contains(&uvy) {
                            let sx =
                                ((uvx * (width as f32)) as i32).clamp(0, (width as i32) - 1) as u32;
                            let sy = ((uvy * (height as f32)) as i32).clamp(0, (height as i32) - 1)
                                as u32;
                            let scene_d = g_depth_f32[(sy * width + sx) as usize];
                            let ray_dist = -ray_p[2];
                            let surf_dist = linear_depth_cpu(scene_d, near, far);
                            if ray_dist > surf_dist + 0.015 {
                                hi = mid;
                                hit_uv = [uvx, uvy];
                            } else {
                                lo = mid;
                            }
                        } else {
                            lo = mid;
                        }
                    } else {
                        lo = mid;
                    }
                }
                let refl_col = sample_rgba16f_bilinear_cpu(g_color_f16, width, height, hit_uv);
                let edge_x = (1.0 - (hit_uv[0] * 2.0 - 1.0).abs()).clamp(0.0, 1.0);
                let edge_y = (1.0 - (hit_uv[1] * 2.0 - 1.0).abs()).clamp(0.0, 1.0);
                let edge_fade = (edge_x.min(edge_y) * 8.0).clamp(0.0, 1.0);
                let fresnel = 0.14 + 0.84 * (1.0 - ndotv).powf(4.0);
                let weight = fresnel * rough_fade * edge_fade;
                ssr_buf[pid] = [
                    refl_col[0] * weight,
                    refl_col[1] * weight,
                    refl_col[2] * weight,
                ];
                ssr_hits += 1;
            }
        }
    }

    // Pass 3 CPU Oracle: 32-Step Volumetric Fog + Henyey-Greenstein Light Shafts + ACES Filmic
    let cam_pos = [u.cam_pos_near[0], u.cam_pos_near[1], u.cam_pos_near[2]];
    let sun_dir = [u.sun_dir_g[0], u.sun_dir_g[1], u.sun_dir_g[2]];
    let hg_g = u.sun_dir_g[3];
    let sun_col = [
        u.sun_col_fog_dens[0],
        u.sun_col_fog_dens[1],
        u.sun_col_fog_dens[2],
    ];
    let fog_density = u.sun_col_fog_dens[3];
    let height_falloff = u.fog_params[0];
    let sigma_s = u.fog_params[1];
    let sigma_t = u.fog_params[2];
    let max_march = u.fog_params[3];

    let mut out_rgba8 = vec![0u8; pixel_count * 4];
    for py in 0..height {
        for px in 0..width {
            let pid = (py * width + px) as usize;
            let c_idx = pid * 4;
            let base_col = [
                f16_to_f32(g_color_f16[c_idx]),
                f16_to_f32(g_color_f16[c_idx + 1]),
                f16_to_f32(g_color_f16[c_idx + 2]),
            ];
            let ssr_col = ssr_buf[pid];
            let d = g_depth_f32[pid];

            let ndc_x = ((px as f32) + 0.5) / (width as f32) * 2.0 - 1.0;
            let ndc_y = ((py as f32) + 0.5) / (height as f32) * 2.0 - 1.0;
            let wh = mat4_mul_vec4(&u.inv_vp, [ndc_x, ndc_y, d.min(0.9999), 1.0]);
            let world_pos = [wh[0] / wh[3], wh[1] / wh[3], wh[2] / wh[3]];
            let rv = [
                world_pos[0] - cam_pos[0],
                world_pos[1] - cam_pos[1],
                world_pos[2] - cam_pos[2],
            ];
            let rlen = dot3(rv, rv).sqrt().max(1e-4);
            let rdir = [rv[0] / rlen, rv[1] / rlen, rv[2] / rlen];
            let march_dist = if d >= 0.9999 {
                max_march
            } else {
                rlen.min(max_march)
            };
            let dt = march_dist / (M7_VOL_FOG_STEPS as f32);

            // Deterministic interleaved gradient jitter
            let j_arg = 0.067_110_56 * (px as f32) + 0.005_837_15 * (py as f32);
            let j_f0 = j_arg - j_arg.floor();
            let j_arg2 = 52.982_918 * j_f0;
            let jitter = j_arg2 - j_arg2.floor();

            let hg_sun = hg_phase_cpu(dot3(rdir, sun_dir), hg_g);
            let mut transmittance = 1.0f32;
            let mut inscatter = [0.0f32; 3];

            for step in 0..M7_VOL_FOG_STEPS {
                let t = ((step as f32) + jitter) * dt;
                let p = [
                    cam_pos[0] + rdir[0] * t,
                    cam_pos[1] + rdir[1] * t,
                    cam_pos[2] + rdir[2] * t,
                ];
                let dens = fog_density * (-p[1].max(0.0) * height_falloff).exp();
                let sun_vis = if ray_aabb_occluded_cpu(p, sun_dir, &u.occ_min, &u.occ_max) {
                    0.0
                } else {
                    1.0
                };

                // Spotlight 0 & 1 shafts
                let eval_spot = |spos: [f32; 4], sdir: [f32; 4], scol: [f32; 4]| -> [f32; 3] {
                    let to_l = [spos[0] - p[0], spos[1] - p[1], spos[2] - p[2]];
                    let d2 = dot3(to_l, to_l).max(0.05);
                    let d_len = d2.sqrt();
                    let l_vec = [to_l[0] / d_len, to_l[1] / d_len, to_l[2] / d_len];
                    let cos_a = dot3(
                        [-l_vec[0], -l_vec[1], -l_vec[2]],
                        [sdir[0], sdir[1], sdir[2]],
                    );
                    let cone_t =
                        ((cos_a - sdir[3]) / (spos[3] - sdir[3]).max(1e-4)).clamp(0.0, 1.0);
                    let cone = cone_t * cone_t * (3.0 - 2.0 * cone_t);
                    let atten = scol[3] / (1.0 + 0.14 * d2);
                    let hg_sp = hg_phase_cpu(dot3(rdir, l_vec), hg_g);
                    let scale = cone * atten * hg_sp;
                    [scol[0] * scale, scol[1] * scale, scol[2] * scale]
                };
                let sp0 = eval_spot(u.spot0_pos_cos_in, u.spot0_dir_cos_out, u.spot0_col_int);
                let sp1 = eval_spot(u.spot1_pos_cos_in, u.spot1_dir_cos_out, u.spot1_col_int);

                let ambient_fog = [0.035, 0.048, 0.085];
                let mut light_sum = [0.0f32; 3];
                for ch in 0..3 {
                    light_sum[ch] =
                        sun_vis * hg_sun * sun_col[ch] + sp0[ch] + sp1[ch] + ambient_fog[ch];
                    inscatter[ch] += transmittance * dens * sigma_s * light_sum[ch] * dt;
                }
                transmittance *= (-dens * sigma_t * dt).exp();
            }

            let inv_gamma = 1.0 / 2.2;
            let o_idx = pid * 4;
            for ch in 0..3 {
                let hdr_v = (base_col[ch] + ssr_col[ch]) * transmittance + inscatter[ch];
                let tm = aces_filmic_channel(hdr_v.max(0.0));
                let srgb = tm.powf(inv_gamma);
                out_rgba8[o_idx + ch] = (srgb * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
            out_rgba8[o_idx + 3] = 255;
        }
    }

    (out_rgba8, ssr_hits)
}

// ============================================================================
// Hand-Written SPIR-V 1.5 Shaders (Pass 1 Geometry, Pass 2 SSR, Pass 3 Fog+ACES)
// ============================================================================

struct SpvHelper {
    s: SpirvBuilder,
    fn_words: Vec<u32>,
    in_fn: bool,
    glsl: u32,
    t_void: u32,
    t_fn: u32,
    t_bool: u32,
    t_u32: u32,
    t_i32: u32,
    t_f32: u32,
    t_v2f: u32,
    t_v3f: u32,
    t_v4f: u32,
    t_v2i: u32,
    t_v3u: u32,
    t_arr_ubo: u32,
    t_ubo: u32,
    t_ptr_ubo: u32,
    t_ptr_ubo_v4f: u32,
    f_cache: BTreeMap<u32, u32>,
    u_cache: BTreeMap<u32, u32>,
    i_cache: BTreeMap<i32, u32>,
    b_false_id: Option<u32>,
    b_true_id: Option<u32>,
}

impl SpvHelper {
    fn new() -> Self {
        let mut s = SpirvBuilder::new();
        s.emit(17, &[1]); // Capability Shader MUST precede OpExtInstImport
        let glsl = s.ext_inst_import("GLSL.std.450");
        let t_void = s.id();
        let t_fn = s.id();
        let t_bool = s.id();
        let t_u32 = s.id();
        let t_i32 = s.id();
        let t_f32 = s.id();
        let t_v2f = s.id();
        let t_v3f = s.id();
        let t_v4f = s.id();
        let t_v2i = s.id();
        let t_v3u = s.id();
        let t_arr_ubo = s.id();
        let t_ubo = s.id();
        let t_ptr_ubo = s.id();
        let t_ptr_ubo_v4f = s.id();
        Self {
            s,
            fn_words: Vec::new(),
            in_fn: false,
            glsl,
            t_void,
            t_fn,
            t_bool,
            t_u32,
            t_i32,
            t_f32,
            t_v2f,
            t_v3f,
            t_v4f,
            t_v2i,
            t_v3u,
            t_arr_ubo,
            t_ubo,
            t_ptr_ubo,
            t_ptr_ubo_v4f,
            f_cache: BTreeMap::new(),
            u_cache: BTreeMap::new(),
            i_cache: BTreeMap::new(),
            b_false_id: None,
            b_true_id: None,
        }
    }

    fn begin_fn(&mut self) {
        self.in_fn = true;
    }

    fn emit(&mut self, opcode: u16, operands: &[u32]) {
        if self.in_fn {
            let wc = (operands.len() + 1) as u32;
            self.fn_words.push((wc << 16) | u32::from(opcode));
            self.fn_words.extend_from_slice(operands);
        } else {
            self.s.emit(opcode, operands);
        }
    }

    fn finish(mut self) -> Vec<u32> {
        self.s.extend_raw_words(&self.fn_words);
        self.s.finish()
    }

    fn b_false(&mut self) -> u32 {
        if let Some(id) = self.b_false_id {
            return id;
        }
        let id = self.s.id();
        self.s.emit(42, &[self.t_bool, id]);
        self.b_false_id = Some(id);
        id
    }

    fn b_true(&mut self) -> u32 {
        if let Some(id) = self.b_true_id {
            return id;
        }
        let id = self.s.id();
        self.s.emit(41, &[self.t_bool, id]);
        self.b_true_id = Some(id);
        id
    }

    fn emit_core_types(&mut self) {
        self.s.emit(71, &[self.t_ubo, 2]);
        self.s.emit(72, &[self.t_ubo, 0, 35, 0]);
        self.s.emit(71, &[self.t_arr_ubo, 6, 16]);
        self.s.emit(19, &[self.t_void]);
        self.s.emit(33, &[self.t_fn, self.t_void]);
        self.s.emit(20, &[self.t_bool]);
        self.s.emit(21, &[self.t_u32, 32, 0]);
        self.s.emit(21, &[self.t_i32, 32, 1]);
        self.s.emit(22, &[self.t_f32, 32]);
        self.s.emit(23, &[self.t_v2f, self.t_f32, 2]);
        self.s.emit(23, &[self.t_v3f, self.t_f32, 3]);
        self.s.emit(23, &[self.t_v4f, self.t_f32, 4]);
        self.s.emit(23, &[self.t_v2i, self.t_i32, 2]);
        self.s.emit(23, &[self.t_v3u, self.t_u32, 3]);
        let c_len = self.u(UBO_VEC4_COUNT as u32);
        self.s.emit(28, &[self.t_arr_ubo, self.t_v4f, c_len]);
        self.s.emit(30, &[self.t_ubo, self.t_arr_ubo]);
        self.s.emit(32, &[self.t_ptr_ubo, 2, self.t_ubo]);
        self.s.emit(32, &[self.t_ptr_ubo_v4f, 2, self.t_v4f]);
    }

    fn f(&mut self, v: f32) -> u32 {
        let b = v.to_bits();
        if let Some(&id) = self.f_cache.get(&b) {
            return id;
        }
        let id = self.s.id();
        self.s.emit(43, &[self.t_f32, id, b]);
        self.f_cache.insert(b, id);
        id
    }

    fn u(&mut self, v: u32) -> u32 {
        if let Some(&id) = self.u_cache.get(&v) {
            return id;
        }
        let id = self.s.id();
        self.s.emit(43, &[self.t_u32, id, v]);
        self.u_cache.insert(v, id);
        id
    }

    fn i(&mut self, v: i32) -> u32 {
        if let Some(&id) = self.i_cache.get(&v) {
            return id;
        }
        let id = self.s.id();
        self.s.emit(43, &[self.t_i32, id, v as u32]);
        self.i_cache.insert(v, id);
        id
    }

    fn vec3(&mut self, x: u32, y: u32, z: u32) -> u32 {
        let id = self.s.id();
        self.emit(80, &[self.t_v3f, id, x, y, z]);
        id
    }

    fn vec4(&mut self, x: u32, y: u32, z: u32, w: u32) -> u32 {
        let id = self.s.id();
        self.emit(80, &[self.t_v4f, id, x, y, z, w]);
        id
    }

    fn ext_f(&mut self, vec: u32, comp: u32) -> u32 {
        let id = self.s.id();
        self.emit(81, &[self.t_f32, id, vec, comp]);
        id
    }

    fn xyz(&mut self, v4: u32) -> u32 {
        let x = self.ext_f(v4, 0);
        let y = self.ext_f(v4, 1);
        let z = self.ext_f(v4, 2);
        self.vec3(x, y, z)
    }

    fn fadd(&mut self, a: u32, b: u32) -> u32 {
        let id = self.s.id();
        self.emit(129, &[self.t_f32, id, a, b]);
        id
    }

    fn fsub(&mut self, a: u32, b: u32) -> u32 {
        let id = self.s.id();
        self.emit(131, &[self.t_f32, id, a, b]);
        id
    }

    fn fmul(&mut self, a: u32, b: u32) -> u32 {
        let id = self.s.id();
        self.emit(133, &[self.t_f32, id, a, b]);
        id
    }

    fn fdiv(&mut self, a: u32, b: u32) -> u32 {
        let id = self.s.id();
        self.emit(136, &[self.t_f32, id, a, b]);
        id
    }

    fn fneg(&mut self, a: u32) -> u32 {
        let id = self.s.id();
        self.emit(127, &[self.t_f32, id, a]);
        id
    }

    fn v3add(&mut self, a: u32, b: u32) -> u32 {
        let id = self.s.id();
        self.emit(129, &[self.t_v3f, id, a, b]);
        id
    }

    fn v3sub(&mut self, a: u32, b: u32) -> u32 {
        let id = self.s.id();
        self.emit(131, &[self.t_v3f, id, a, b]);
        id
    }

    fn v3mul(&mut self, a: u32, b: u32) -> u32 {
        let id = self.s.id();
        self.emit(133, &[self.t_v3f, id, a, b]);
        id
    }

    fn v3scale(&mut self, v: u32, s_val: u32) -> u32 {
        let id = self.s.id();
        self.emit(142, &[self.t_v3f, id, v, s_val]);
        id
    }

    fn v4scale(&mut self, v: u32, s_val: u32) -> u32 {
        let id = self.s.id();
        self.emit(142, &[self.t_v4f, id, v, s_val]);
        id
    }

    fn v4add(&mut self, a: u32, b: u32) -> u32 {
        let id = self.s.id();
        self.emit(129, &[self.t_v4f, id, a, b]);
        id
    }

    fn dot3(&mut self, a: u32, b: u32) -> u32 {
        let id = self.s.id();
        self.emit(148, &[self.t_f32, id, a, b]);
        id
    }

    fn norm3(&mut self, v: u32) -> u32 {
        let f_tiny = self.f(1e-12);
        let d = self.dot3(v, v);
        let safe = self.fmax(d, f_tiny);
        let inv = self.s.id();
        self.emit(12, &[self.t_f32, inv, self.glsl, GLSL_INVERSE_SQRT, safe]);
        self.v3scale(v, inv)
    }

    fn fmin(&mut self, a: u32, b: u32) -> u32 {
        let id = self.s.id();
        self.emit(12, &[self.t_f32, id, self.glsl, GLSL_FMIN, a, b]);
        id
    }

    fn fmax(&mut self, a: u32, b: u32) -> u32 {
        let id = self.s.id();
        self.emit(12, &[self.t_f32, id, self.glsl, GLSL_FMAX, a, b]);
        id
    }

    fn fclamp(&mut self, x: u32, lo: u32, hi: u32) -> u32 {
        let id = self.s.id();
        self.emit(12, &[self.t_f32, id, self.glsl, GLSL_FCLAMP, x, lo, hi]);
        id
    }

    fn fabs(&mut self, x: u32) -> u32 {
        let id = self.s.id();
        self.emit(12, &[self.t_f32, id, self.glsl, GLSL_FABS, x]);
        id
    }

    fn ffloor(&mut self, x: u32) -> u32 {
        let id = self.s.id();
        self.emit(12, &[self.t_f32, id, self.glsl, GLSL_FLOOR, x]);
        id
    }

    fn fsqrt(&mut self, x: u32) -> u32 {
        let id = self.s.id();
        self.emit(12, &[self.t_f32, id, self.glsl, GLSL_SQRT, x]);
        id
    }

    fn fexp(&mut self, x: u32) -> u32 {
        let id = self.s.id();
        self.emit(12, &[self.t_f32, id, self.glsl, GLSL_EXP, x]);
        id
    }

    fn fpow(&mut self, x: u32, y: u32) -> u32 {
        let id = self.s.id();
        self.emit(12, &[self.t_f32, id, self.glsl, GLSL_POW, x, y]);
        id
    }

    fn sclamp(&mut self, x: u32, lo: u32, hi: u32) -> u32 {
        let id = self.s.id();
        self.emit(12, &[self.t_i32, id, self.glsl, GLSL_SCLAMP, x, lo, hi]);
        id
    }

    fn ubo_v4(&mut self, ubo_var: u32, idx: u32) -> u32 {
        let c0 = self.u(0);
        let ci = self.u(idx);
        let p = self.s.id();
        let v = self.s.id();
        self.emit(65, &[self.t_ptr_ubo_v4f, p, ubo_var, c0, ci]);
        self.emit(61, &[self.t_v4f, v, p]);
        v
    }

    fn mul_mat4_ubo(&mut self, ubo_var: u32, base_idx: u32, v4: u32) -> u32 {
        let c0 = self.ubo_v4(ubo_var, base_idx);
        let c1 = self.ubo_v4(ubo_var, base_idx + 1);
        let c2 = self.ubo_v4(ubo_var, base_idx + 2);
        let c3 = self.ubo_v4(ubo_var, base_idx + 3);
        let x = self.ext_f(v4, 0);
        let y = self.ext_f(v4, 1);
        let z = self.ext_f(v4, 2);
        let w = self.ext_f(v4, 3);
        let t0 = self.v4scale(c0, x);
        let t1 = self.v4scale(c1, y);
        let t2 = self.v4scale(c2, z);
        let t3 = self.v4scale(c3, w);
        let s01 = self.v4add(t0, t1);
        let s23 = self.v4add(t2, t3);
        self.v4add(s01, s23)
    }

    fn ray_aabb_vis(&mut self, ubo_var: u32, ro: u32, rd: u32) -> u32 {
        let f0 = self.f(0.0);
        let f1 = self.f(1.0);
        let f_eps = self.f(1e-5);
        let f_big = self.f(1e5);
        let f_min_t = self.f(0.01);

        let inv_axis = |h: &mut Self, comp: u32| -> u32 {
            let d = h.ext_f(rd, comp);
            let ad = h.fabs(d);
            let is_nz = h.s.id();
            h.emit(186, &[h.t_bool, is_nz, ad, f_eps]); // FOrdGreaterThan
            let safe_d = h.s.id();
            h.emit(169, &[h.t_f32, safe_d, is_nz, d, f_eps]);
            let inv = h.fdiv(f1, safe_d);
            let pos_cond = h.s.id();
            h.emit(190, &[h.t_bool, pos_cond, d, f0]); // FOrdGreaterThanEqual
            let f_neg_big = h.f(-1e5);
            let fallback = h.s.id();
            h.emit(169, &[h.t_f32, fallback, pos_cond, f_big, f_neg_big]);
            let out = h.s.id();
            h.emit(169, &[h.t_f32, out, is_nz, inv, fallback]);
            out
        };
        let ix = inv_axis(self, 0);
        let iy = inv_axis(self, 1);
        let iz = inv_axis(self, 2);
        let rox = self.ext_f(ro, 0);
        let roy = self.ext_f(ro, 1);
        let roz = self.ext_f(ro, 2);

        let mut occluded = self.b_false();

        for idx in 0..M7_OCCLUDER_COUNT {
            let bmin = self.ubo_v4(ubo_var, 31 + idx as u32);
            let bmax = self.ubo_v4(ubo_var, 39 + idx as u32);
            let slab =
                |h: &mut Self, bmn: u32, bmx: u32, r_o: u32, inv_d: u32, c: u32| -> (u32, u32) {
                    let mn = h.ext_f(bmn, c);
                    let mx = h.ext_f(bmx, c);
                    let d0 = h.fsub(mn, r_o);
                    let d1 = h.fsub(mx, r_o);
                    let t0 = h.fmul(d0, inv_d);
                    let t1 = h.fmul(d1, inv_d);
                    let lo = h.fmin(t0, t1);
                    let hi = h.fmax(t0, t1);
                    (lo, hi)
                };
            let (tx0, tx1) = slab(self, bmin, bmax, rox, ix, 0);
            let (ty0, ty1) = slab(self, bmin, bmax, roy, iy, 1);
            let (tz0, tz1) = slab(self, bmin, bmax, roz, iz, 2);
            let mn0 = self.fmax(tx0, ty0);
            let tmin = self.fmax(mn0, tz0);
            let mx0 = self.fmin(tx1, ty1);
            let tmax = self.fmin(mx0, tz1);
            let tmin_c = self.fmax(tmin, f_min_t);
            let hit = self.s.id();
            self.emit(186, &[self.t_bool, hit, tmax, tmin_c]); // FOrdGreaterThan
            let next_occ = self.s.id();
            self.emit(166, &[self.t_bool, next_occ, occluded, hit]); // LogicalOr
            occluded = next_occ;
        }
        let vis = self.s.id();
        self.emit(169, &[self.t_f32, vis, occluded, f0, f1]);
        vis
    }

    fn hg_phase(&mut self, cos_theta: u32, g: u32) -> u32 {
        let f1 = self.f(1.0);
        let f2 = self.f(2.0);
        let f4pi = self.f(4.0 * std::f32::consts::PI);
        let f_tiny = self.f(1e-4);
        let g2 = self.fmul(g, g);
        let num = self.fsub(f1, g2);
        let two_g = self.fmul(f2, g);
        let two_g_c = self.fmul(two_g, cos_theta);
        let op_g2 = self.fadd(f1, g2);
        let den_raw = self.fsub(op_g2, two_g_c);
        let den = self.fmax(den_raw, f_tiny);
        let sq = self.fsqrt(den);
        let p32 = self.fmul(den, sq);
        let full_den = self.fmul(f4pi, p32);
        self.fdiv(num, full_den)
    }
}

/// Pass 1 Vertex SPIR-V 1.5 shader (`VertexVolSsr3d` -> `gl_Position`, `world_pos_em`, `normal_rough`, `albedo_spec`).
#[must_use]
pub fn build_m7_vol_ssr_geom_vert_spv() -> Vec<u32> {
    let mut h = SpvHelper::new();
    let main_id = h.s.id();
    let in_pos = h.s.id();
    let in_norm = h.s.id();
    let in_alb = h.s.id();
    let gl_pos = h.s.id();
    let out_wpos = h.s.id();
    let out_norm = h.s.id();
    let out_alb = h.s.id();
    let ubo_var = h.s.id();

    let t_ptr_in_v4 = h.s.id();
    let t_ptr_out_v4 = h.s.id();

    h.s.emit(14, &[0, 1]);
    h.s.entry_point(
        0,
        main_id,
        "main",
        &[
            in_pos, in_norm, in_alb, gl_pos, out_wpos, out_norm, out_alb, ubo_var,
        ],
    );

    h.s.emit(71, &[gl_pos, 11, 0]);
    h.s.emit(71, &[in_pos, 30, 0]);
    h.s.emit(71, &[in_norm, 30, 1]);
    h.s.emit(71, &[in_alb, 30, 2]);
    h.s.emit(71, &[out_wpos, 30, 0]);
    h.s.emit(71, &[out_norm, 30, 1]);
    h.s.emit(71, &[out_alb, 30, 2]);
    h.s.emit(71, &[ubo_var, 34, 0]);
    h.s.emit(71, &[ubo_var, 33, 0]);

    h.emit_core_types();
    h.s.emit(32, &[t_ptr_in_v4, 1, h.t_v4f]);
    h.s.emit(32, &[t_ptr_out_v4, 3, h.t_v4f]);

    let f1 = h.f(1.0);
    h.s.emit(59, &[t_ptr_in_v4, in_pos, 1]);
    h.s.emit(59, &[t_ptr_in_v4, in_norm, 1]);
    h.s.emit(59, &[t_ptr_in_v4, in_alb, 1]);
    h.s.emit(59, &[t_ptr_out_v4, gl_pos, 3]);
    h.s.emit(59, &[t_ptr_out_v4, out_wpos, 3]);
    h.s.emit(59, &[t_ptr_out_v4, out_norm, 3]);
    h.s.emit(59, &[t_ptr_out_v4, out_alb, 3]);
    h.s.emit(59, &[h.t_ptr_ubo, ubo_var, 2]);

    let entry_lbl = h.s.id();
    h.begin_fn();
    h.emit(54, &[h.t_void, main_id, 0, h.t_fn]);
    h.emit(248, &[entry_lbl]);

    let v_pos = h.s.id();
    let v_norm = h.s.id();
    let v_alb = h.s.id();
    h.emit(61, &[h.t_v4f, v_pos, in_pos]);
    h.emit(61, &[h.t_v4f, v_norm, in_norm]);
    h.emit(61, &[h.t_v4f, v_alb, in_alb]);

    let px = h.ext_f(v_pos, 0);
    let py = h.ext_f(v_pos, 1);
    let pz = h.ext_f(v_pos, 2);
    let p4 = h.vec4(px, py, pz, f1);
    let clip = h.mul_mat4_ubo(ubo_var, 0, p4);

    h.emit(62, &[gl_pos, clip]);
    h.emit(62, &[out_wpos, v_pos]);
    h.emit(62, &[out_norm, v_norm]);
    h.emit(62, &[out_alb, v_alb]);
    h.emit(253, &[]);
    h.emit(56, &[]);
    h.finish()
}

/// Pass 1 Fragment SPIR-V 1.5 shader outputting `g_color` (`RGBA16F`) & `g_normal_rough` (`RGBA16F`).
#[must_use]
pub fn build_m7_vol_ssr_geom_frag_spv() -> Vec<u32> {
    let mut h = SpvHelper::new();
    let main_id = h.s.id();
    let in_wpos = h.s.id();
    let in_norm = h.s.id();
    let in_alb = h.s.id();
    let out_color = h.s.id();
    let out_norm_rough = h.s.id();
    let ubo_var = h.s.id();

    let t_ptr_in_v4 = h.s.id();
    let t_ptr_out_v4 = h.s.id();

    h.s.emit(14, &[0, 1]);
    h.s.entry_point(
        4,
        main_id,
        "main",
        &[in_wpos, in_norm, in_alb, out_color, out_norm_rough, ubo_var],
    );
    h.s.emit(16, &[main_id, 7]); // OriginUpperLeft

    h.s.emit(71, &[in_wpos, 30, 0]);
    h.s.emit(71, &[in_norm, 30, 1]);
    h.s.emit(71, &[in_alb, 30, 2]);
    h.s.emit(71, &[out_color, 30, 0]);
    h.s.emit(71, &[out_norm_rough, 30, 1]);
    h.s.emit(71, &[ubo_var, 34, 0]);
    h.s.emit(71, &[ubo_var, 33, 0]);

    h.emit_core_types();
    h.s.emit(32, &[t_ptr_in_v4, 1, h.t_v4f]);
    h.s.emit(32, &[t_ptr_out_v4, 3, h.t_v4f]);

    let f0 = h.f(0.0);
    let f1 = h.f(1.0);
    let f_half = h.f(0.5);
    let f_bias = h.f(0.02);
    let f_spec_pow = h.f(48.0);
    let f_spec_k = h.f(0.35);
    let f_amb_r = h.f(0.032);
    let f_amb_g = h.f(0.038);
    let f_amb_b = h.f(0.056);

    h.s.emit(59, &[t_ptr_in_v4, in_wpos, 1]);
    h.s.emit(59, &[t_ptr_in_v4, in_norm, 1]);
    h.s.emit(59, &[t_ptr_in_v4, in_alb, 1]);
    h.s.emit(59, &[t_ptr_out_v4, out_color, 3]);
    h.s.emit(59, &[t_ptr_out_v4, out_norm_rough, 3]);
    h.s.emit(59, &[h.t_ptr_ubo, ubo_var, 2]);

    let entry_lbl = h.s.id();
    h.begin_fn();
    h.emit(54, &[h.t_void, main_id, 0, h.t_fn]);
    h.emit(248, &[entry_lbl]);

    let v_wpos = h.s.id();
    let v_norm = h.s.id();
    let v_alb = h.s.id();
    h.emit(61, &[h.t_v4f, v_wpos, in_wpos]);
    h.emit(61, &[h.t_v4f, v_norm, in_norm]);
    h.emit(61, &[h.t_v4f, v_alb, in_alb]);

    let wpos = h.xyz(v_wpos);
    let emissive = h.ext_f(v_wpos, 3);
    let n_raw = h.xyz(v_norm);
    let n = h.norm3(n_raw);
    let roughness = h.ext_f(v_norm, 3);
    let albedo = h.xyz(v_alb);
    let spec_f0 = h.ext_f(v_alb, 3);

    let cam4 = h.ubo_v4(ubo_var, 20);
    let cam = h.xyz(cam4);
    let sun4 = h.ubo_v4(ubo_var, 22);
    let sun_dir = h.xyz(sun4);
    let sun_col4 = h.ubo_v4(ubo_var, 23);
    let sun_col = h.xyz(sun_col4);

    // Shadowed sun lighting on world geometry
    let ro_off = h.v3scale(n, f_bias);
    let ro = h.v3add(wpos, ro_off);
    let sun_vis = h.ray_aabb_vis(ubo_var, ro, sun_dir);
    let ndotl_raw = h.dot3(n, sun_dir);
    let ndotl = h.fmax(ndotl_raw, f0);
    let to_cam = h.v3sub(cam, wpos);
    let v_dir = h.norm3(to_cam);
    let half_raw = h.v3add(sun_dir, v_dir);
    let half_v = h.norm3(half_raw);
    let ndoth_raw = h.dot3(n, half_v);
    let ndoth = h.fmax(ndoth_raw, f0);
    let sp_pow = h.fpow(ndoth, f_spec_pow);
    let sp_w = h.fmul(sp_pow, spec_f0);
    let sp_k = h.fmul(sp_w, f_spec_k);

    let diff_term = h.v3scale(albedo, ndotl);
    let spec_term = h.vec3(sp_k, sp_k, sp_k);
    let ds_sum = h.v3add(diff_term, spec_term);
    let sun_lit = h.v3mul(ds_sum, sun_col);
    let sun_sh = h.v3scale(sun_lit, sun_vis);

    // Two subtle monolith bounce lights so the wet floor picks up cyan/amber ground glow
    let mut add_glow = |pos: [f32; 3], col: [f32; 3]| -> u32 {
        let lx = h.f(pos[0]);
        let ly = h.f(pos[1]);
        let lz = h.f(pos[2]);
        let lpos = h.vec3(lx, ly, lz);
        let to_l = h.v3sub(lpos, wpos);
        let d2 = h.dot3(to_l, to_l);
        let d2_safe = h.fadd(d2, f1);
        let atten = h.fdiv(f1, d2_safe);
        let ldir = h.norm3(to_l);
        let nl_r = h.dot3(n, ldir);
        let nl = h.fmax(nl_r, f0);
        let w = h.fmul(nl, atten);
        let cr = h.f(col[0]);
        let cg = h.f(col[1]);
        let cb = h.f(col[2]);
        let lc = h.vec3(cr, cg, cb);
        let diff_g = h.v3mul(albedo, lc);
        h.v3scale(diff_g, w)
    };
    let g0 = add_glow([-2.05, 1.4, -0.8], [0.25, 1.8, 2.6]);
    let g1 = add_glow([2.05, 1.4, -0.8], [2.6, 1.3, 0.25]);
    let amb = h.vec3(f_amb_r, f_amb_g, f_amb_b);
    let amb_alb = h.v3mul(albedo, amb);

    let l0 = h.v3add(sun_sh, amb_alb);
    let l1 = h.v3add(l0, g0);
    let lit_col = h.v3add(l1, g1);

    let is_em = h.s.id();
    h.emit(186, &[h.t_bool, is_em, emissive, f_half]);
    let t_bv3 = h.s.id();
    h.s.emit(23, &[t_bv3, h.t_bool, 3]);
    let is_em3 = h.s.id();
    h.emit(80, &[t_bv3, is_em3, is_em, is_em, is_em]);
    let final3 = h.s.id();
    h.emit(169, &[h.t_v3f, final3, is_em3, albedo, lit_col]);

    let fr = h.ext_f(final3, 0);
    let fg = h.ext_f(final3, 1);
    let fb = h.ext_f(final3, 2);
    let col4 = h.vec4(fr, fg, fb, f1);

    let nx = h.ext_f(n, 0);
    let ny = h.ext_f(n, 1);
    let nz = h.ext_f(n, 2);
    let nr4 = h.vec4(nx, ny, nz, roughness);

    h.emit(62, &[out_color, col4]);
    h.emit(62, &[out_norm_rough, nr4]);
    h.emit(253, &[]);
    h.emit(56, &[]);
    h.finish()
}

/// Pass 2 Compute `16x16` SPIR-V 1.5 shader: View-Space SSR Raymarching against `D32_SFLOAT` depth.
#[must_use]
pub fn build_m7_ssr_comp_spv() -> Vec<u32> {
    let mut h = SpvHelper::new();
    let main_id = h.s.id();
    let gl_gid = h.s.id();
    let col_var = h.s.id();
    let nr_var = h.s.id();
    let depth_var = h.s.id();
    let samp_var = h.s.id();
    let ssr_var = h.s.id();
    let ubo_var = h.s.id();

    let t_sampled_img = h.s.id();
    let t_sampler = h.s.id();
    let t_combined = h.s.id();
    let t_storage_hdr = h.s.id();
    let t_ptr_in_v3u = h.s.id();
    let t_ptr_sampled = h.s.id();
    let t_ptr_sampler = h.s.id();
    let t_ptr_storage_hdr = h.s.id();
    let t_ptr_fn_f32 = h.s.id();
    let t_ptr_fn_u32 = h.s.id();
    let t_ptr_fn_bool = h.s.id();
    let t_ptr_fn_v2f = h.s.id();

    h.s.emit(14, &[0, 1]);
    h.s.entry_point(5, main_id, "main", &[gl_gid]);
    h.s.emit(16, &[main_id, 17, 16, 16, 1]);

    h.s.emit(71, &[gl_gid, 11, 28]);
    h.s.emit(71, &[col_var, 34, 0]);
    h.s.emit(71, &[col_var, 33, 0]);
    h.s.emit(71, &[nr_var, 34, 0]);
    h.s.emit(71, &[nr_var, 33, 1]);
    h.s.emit(71, &[depth_var, 34, 0]);
    h.s.emit(71, &[depth_var, 33, 2]);
    h.s.emit(71, &[samp_var, 34, 0]);
    h.s.emit(71, &[samp_var, 33, 3]);
    h.s.emit(71, &[ssr_var, 34, 0]);
    h.s.emit(71, &[ssr_var, 33, 4]);
    h.s.emit(71, &[ssr_var, 25]); // NonReadable
    h.s.emit(71, &[ubo_var, 34, 0]);
    h.s.emit(71, &[ubo_var, 33, 5]);

    h.emit_core_types();
    h.s.emit(25, &[t_sampled_img, h.t_f32, 1, 0, 0, 0, 1, 0]);
    h.s.emit(26, &[t_sampler]);
    h.s.emit(27, &[t_combined, t_sampled_img]);
    h.s.emit(25, &[t_storage_hdr, h.t_f32, 1, 0, 0, 0, 2, 2]); // Rgba16f

    h.s.emit(32, &[t_ptr_in_v3u, 1, h.t_v3u]);
    h.s.emit(32, &[t_ptr_sampled, 0, t_sampled_img]);
    h.s.emit(32, &[t_ptr_sampler, 0, t_sampler]);
    h.s.emit(32, &[t_ptr_storage_hdr, 0, t_storage_hdr]);
    h.s.emit(32, &[t_ptr_fn_f32, 7, h.t_f32]);
    h.s.emit(32, &[t_ptr_fn_u32, 7, h.t_u32]);
    h.s.emit(32, &[t_ptr_fn_bool, 7, h.t_bool]);
    h.s.emit(32, &[t_ptr_fn_v2f, 7, h.t_v2f]);

    let c0_u = h.u(0);
    let c1_u = h.u(1);
    let c_max_steps = h.u(M7_SSR_MAX_STEPS + 1);
    let c4_u = h.u(4);
    let c0_i = h.i(0);
    let c1_i = h.i(1);

    let f0 = h.f(0.0);
    let f_half = h.f(0.5);
    let f1 = h.f(1.0);
    let f2 = h.f(2.0);
    let f4 = h.f(4.0);
    let f8 = h.f(8.0);
    let f_tiny = h.f(1e-5);
    let f_sky_d = h.f(0.9999);
    let f_max_rough = h.f(0.35);
    let f_t0 = h.f(0.08);
    let f_min_w = h.f(0.05);
    let f_bias_lo = h.f(0.025);
    let f_bias_hi = h.f(0.55);
    let f_bias_ref = h.f(0.015);
    let f_f0 = h.f(0.14);
    let f_fres = h.f(0.84);

    h.s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    h.s.emit(59, &[t_ptr_sampled, col_var, 0]);
    h.s.emit(59, &[t_ptr_sampled, nr_var, 0]);
    h.s.emit(59, &[t_ptr_sampled, depth_var, 0]);
    h.s.emit(59, &[t_ptr_sampler, samp_var, 0]);
    h.s.emit(59, &[t_ptr_storage_hdr, ssr_var, 0]);
    h.s.emit(59, &[h.t_ptr_ubo, ubo_var, 2]);

    let entry_lbl = h.s.id();
    let in_bounds_lbl = h.s.id();
    let do_march_lbl = h.s.id();
    let skip_march_lbl = h.s.id();
    let should_march_merge = h.s.id();
    let march_hdr = h.s.id();
    let march_body = h.s.id();
    let march_in_view = h.s.id();
    let march_hit_blk = h.s.id();
    let march_hit_merge = h.s.id();
    let march_view_merge = h.s.id();
    let march_cont = h.s.id();
    let march_exit = h.s.id();
    let refine_blk = h.s.id();
    let ref_hdr = h.s.id();
    let ref_body = h.s.id();
    let ref_in_w = h.s.id();
    let ref_in_uv = h.s.id();
    let ref_hit = h.s.id();
    let ref_hit_miss = h.s.id();
    let ref_uv_miss = h.s.id();
    let ref_w_miss = h.s.id();
    let ref_hit_merge = h.s.id();
    let ref_uv_merge = h.s.id();
    let ref_w_merge = h.s.id();
    let ref_cont = h.s.id();
    let ref_exit = h.s.id();
    let miss_lbl = h.s.id();
    let refine_merge = h.s.id();
    let done_lbl = h.s.id();

    h.begin_fn();
    h.emit(54, &[h.t_void, main_id, 0, h.t_fn]);
    h.emit(248, &[entry_lbl]);

    let var_step = h.s.id();
    let var_t_prev = h.s.id();
    let var_hit = h.s.id();
    let var_lo = h.s.id();
    let var_hi = h.s.id();
    let var_uv = h.s.id();
    let var_ref_i = h.s.id();
    h.emit(59, &[t_ptr_fn_u32, var_step, 7]);
    h.emit(59, &[t_ptr_fn_f32, var_t_prev, 7]);
    h.emit(59, &[t_ptr_fn_bool, var_hit, 7]);
    h.emit(59, &[t_ptr_fn_f32, var_lo, 7]);
    h.emit(59, &[t_ptr_fn_f32, var_hi, 7]);
    h.emit(59, &[t_ptr_fn_v2f, var_uv, 7]);
    h.emit(59, &[t_ptr_fn_u32, var_ref_i, 7]);

    let gid = h.s.id();
    let gx = h.s.id();
    let gy = h.s.id();
    h.emit(61, &[h.t_v3u, gid, gl_gid]);
    h.emit(81, &[h.t_u32, gx, gid, 0]);
    h.emit(81, &[h.t_u32, gy, gid, 1]);

    let grid_v = h.ubo_v4(ubo_var, 21);
    let wf = h.ext_f(grid_v, 0);
    let hf = h.ext_f(grid_v, 1);
    let far_v = h.ext_f(grid_v, 2);
    let step_sz = h.ext_f(grid_v, 3);
    let cam4 = h.ubo_v4(ubo_var, 20);
    let near_v = h.ext_f(cam4, 3);

    let wu = h.s.id();
    let hu = h.s.id();
    h.emit(110, &[h.t_u32, wu, wf]); // ConvertFToU
    h.emit(110, &[h.t_u32, hu, hf]);
    let ok_x = h.s.id();
    let ok_y = h.s.id();
    let in_b = h.s.id();
    h.emit(176, &[h.t_bool, ok_x, gx, wu]);
    h.emit(176, &[h.t_bool, ok_y, gy, hu]);
    h.emit(167, &[h.t_bool, in_b, ok_x, ok_y]);
    h.emit(247, &[done_lbl, 0]);
    h.emit(250, &[in_b, in_bounds_lbl, done_lbl]);

    h.emit(248, &[in_bounds_lbl]);
    let ix = h.s.id();
    let iy = h.s.id();
    let coord = h.s.id();
    h.emit(124, &[h.t_i32, ix, gx]);
    h.emit(124, &[h.t_i32, iy, gy]);
    h.emit(80, &[h.t_v2i, coord, ix, iy]);

    let d_img = h.s.id();
    let nr_img = h.s.id();
    let c_img = h.s.id();
    let s_obj = h.s.id();
    let c_comb = h.s.id();
    let ssr_out = h.s.id();
    h.emit(61, &[t_sampled_img, d_img, depth_var]);
    h.emit(61, &[t_sampled_img, nr_img, nr_var]);
    h.emit(61, &[t_sampled_img, c_img, col_var]);
    h.emit(61, &[t_sampler, s_obj, samp_var]);
    h.emit(86, &[t_combined, c_comb, c_img, s_obj]);
    h.emit(61, &[t_storage_hdr, ssr_out, ssr_var]);

    let d_fetch = h.s.id();
    let nr_fetch = h.s.id();
    h.emit(95, &[h.t_v4f, d_fetch, d_img, coord, 0x2, c0_i]);
    h.emit(95, &[h.t_v4f, nr_fetch, nr_img, coord, 0x2, c0_i]);
    let d_val = h.ext_f(d_fetch, 0);
    let nw = h.xyz(nr_fetch);
    let rough = h.ext_f(nr_fetch, 3);

    let zero4 = h.vec4(f0, f0, f0, f0);
    let d_ok = h.s.id();
    let r_ok = h.s.id();
    let should_march = h.s.id();
    h.emit(184, &[h.t_bool, d_ok, d_val, f_sky_d]); // FOrdLessThan
    h.emit(184, &[h.t_bool, r_ok, rough, f_max_rough]);
    h.emit(167, &[h.t_bool, should_march, d_ok, r_ok]);
    h.emit(247, &[should_march_merge, 0]);
    h.emit(250, &[should_march, do_march_lbl, skip_march_lbl]);

    h.emit(248, &[skip_march_lbl]);
    h.emit(99, &[ssr_out, coord, zero4]);
    h.emit(249, &[should_march_merge]);

    h.emit(248, &[do_march_lbl]);
    let r_ratio = h.fdiv(rough, f_max_rough);
    let rf_raw = h.fsub(f1, r_ratio);
    let rough_fade = h.fclamp(rf_raw, f0, f1);

    let gxf = h.s.id();
    let gyf = h.s.id();
    h.emit(111, &[h.t_f32, gxf, gx]);
    h.emit(111, &[h.t_f32, gyf, gy]);
    let gxp = h.fadd(gxf, f_half);
    let gyp = h.fadd(gyf, f_half);
    let ux = h.fdiv(gxp, wf);
    let uy = h.fdiv(gyp, hf);
    let ux2 = h.fmul(ux, f2);
    let uy2 = h.fmul(uy, f2);
    let ndc_x = h.fsub(ux2, f1);
    let ndc_y = h.fsub(uy2, f1);
    let clip_in = h.vec4(ndc_x, ndc_y, d_val, f1);
    let vh = h.mul_mat4_ubo(ubo_var, 16, clip_in);
    let vhw = h.ext_f(vh, 3);
    let inv_vhw = h.fdiv(f1, vhw);
    let vh3 = h.xyz(vh);
    let p_view = h.v3scale(vh3, inv_vhw);

    let nwx = h.ext_f(nw, 0);
    let nwy = h.ext_f(nw, 1);
    let nwz = h.ext_f(nw, 2);
    let nw4 = h.vec4(nwx, nwy, nwz, f0);
    let nv4 = h.mul_mat4_ubo(ubo_var, 8, nw4);
    let nv3 = h.xyz(nv4);
    let n_view = h.norm3(nv3);
    let v_view = h.norm3(p_view);
    let f_neg1 = h.f(-1.0);
    let neg_v = h.v3scale(v_view, f_neg1);
    let ndotv_r = h.dot3(neg_v, n_view);
    let ndotv = h.fclamp(ndotv_r, f0, f1);

    let vn_dot = h.dot3(v_view, n_view);
    let two_vn = h.fmul(f2, vn_dot);
    let n_scaled = h.v3scale(n_view, two_vn);
    let r_raw = h.v3sub(v_view, n_scaled);
    let r_view = h.norm3(r_raw);

    let wi = h.s.id();
    let hi_v = h.s.id();
    h.emit(109, &[h.t_i32, wi, wf]); // ConvertFToS
    h.emit(109, &[h.t_i32, hi_v, hf]);
    let max_xi = h.s.id();
    let max_yi = h.s.id();
    h.emit(130, &[h.t_i32, max_xi, wi, c1_i]);
    h.emit(130, &[h.t_i32, max_yi, hi_v, c1_i]);

    let linearize_d = |h: &mut SpvHelper, sd: u32| -> u32 {
        let nf = h.fmul(near_v, far_v);
        let fmn = h.fsub(far_v, near_v);
        let dfmn = h.fmul(sd, fmn);
        let den_r = h.fsub(far_v, dfmn);
        let den = h.fmax(den_r, f_tiny);
        h.fdiv(nf, den)
    };

    let c_false = h.b_false();
    let c_true = h.b_true();
    let v2_zero = h.s.id();
    h.emit(80, &[h.t_v2f, v2_zero, f0, f0]);

    h.emit(62, &[var_step, c1_u]);
    h.emit(62, &[var_t_prev, f_t0]);
    h.emit(62, &[var_hit, c_false]);
    h.emit(62, &[var_lo, f0]);
    h.emit(62, &[var_hi, f0]);
    h.emit(62, &[var_uv, v2_zero]);
    h.emit(249, &[march_hdr]);

    h.emit(248, &[march_hdr]);
    let st_v = h.s.id();
    let hit_now = h.s.id();
    let not_hit = h.s.id();
    let st_lt = h.s.id();
    let keep_go = h.s.id();
    h.emit(61, &[h.t_u32, st_v, var_step]);
    h.emit(61, &[h.t_bool, hit_now, var_hit]);
    h.emit(168, &[h.t_bool, not_hit, hit_now]); // LogicalNot
    h.emit(176, &[h.t_bool, st_lt, st_v, c_max_steps]);
    h.emit(167, &[h.t_bool, keep_go, st_lt, not_hit]);
    h.emit(246, &[march_exit, march_cont, 0]);
    h.emit(250, &[keep_go, march_body, march_exit]);

    h.emit(248, &[march_body]);
    let st_f = h.s.id();
    h.emit(111, &[h.t_f32, st_f, st_v]);
    let st_d = h.fmul(st_f, step_sz);
    let t_cur = h.fadd(f_t0, st_d);
    let r_step = h.v3scale(r_view, t_cur);
    let ray_p = h.v3add(p_view, r_step);
    let rpx = h.ext_f(ray_p, 0);
    let rpy = h.ext_f(ray_p, 1);
    let rpz = h.ext_f(ray_p, 2);
    let rp4 = h.vec4(rpx, rpy, rpz, f1);
    let clip = h.mul_mat4_ubo(ubo_var, 12, rp4);
    let cw = h.ext_f(clip, 3);
    let w_ok = h.s.id();
    h.emit(186, &[h.t_bool, w_ok, cw, f_min_w]);
    let inv_cw = h.fdiv(f1, cw);
    let c0x = h.ext_f(clip, 0);
    let c1y = h.ext_f(clip, 1);
    let c2z = h.ext_f(clip, 2);
    let rx = h.fmul(c0x, inv_cw);
    let ry = h.fmul(c1y, inv_cw);
    let rz = h.fmul(c2z, inv_cw);
    let arx = h.fabs(rx);
    let ary = h.fabs(ry);
    let bx = h.s.id();
    let by = h.s.id();
    let bz0 = h.s.id();
    let bz1 = h.s.id();
    let bxy = h.s.id();
    let bz = h.s.id();
    let b_all = h.s.id();
    let in_fr = h.s.id();
    h.emit(184, &[h.t_bool, bx, arx, f1]);
    h.emit(184, &[h.t_bool, by, ary, f1]);
    h.emit(186, &[h.t_bool, bz0, rz, f0]);
    h.emit(184, &[h.t_bool, bz1, rz, f1]);
    h.emit(167, &[h.t_bool, bxy, bx, by]);
    h.emit(167, &[h.t_bool, bz, bz0, bz1]);
    h.emit(167, &[h.t_bool, b_all, bxy, bz]);
    h.emit(167, &[h.t_bool, in_fr, w_ok, b_all]);
    h.emit(247, &[march_view_merge, 0]);
    h.emit(250, &[in_fr, march_in_view, march_view_merge]);

    h.emit(248, &[march_in_view]);
    let uvx_h = h.fmul(rx, f_half);
    let uvy_h = h.fmul(ry, f_half);
    let uvx = h.fadd(uvx_h, f_half);
    let uvy = h.fadd(uvy_h, f_half);
    let sxf = h.fmul(uvx, wf);
    let syf = h.fmul(uvy, hf);
    let sxi_r = h.s.id();
    let syi_r = h.s.id();
    h.emit(109, &[h.t_i32, sxi_r, sxf]);
    h.emit(109, &[h.t_i32, syi_r, syf]);
    let sxi = h.sclamp(sxi_r, c0_i, max_xi);
    let syi = h.sclamp(syi_r, c0_i, max_yi);
    let scrd = h.s.id();
    h.emit(80, &[h.t_v2i, scrd, sxi, syi]);
    let sd_fetch = h.s.id();
    h.emit(95, &[h.t_v4f, sd_fetch, d_img, scrd, 0x2, c0_i]);
    let sd = h.ext_f(sd_fetch, 0);
    let ray_dist = h.fneg(rpz);
    let surf_dist = linearize_d(&mut h, sd);
    let sd_geom = h.s.id();
    let s_lo = h.fadd(surf_dist, f_bias_lo);
    let s_hi = h.fadd(surf_dist, f_bias_hi);
    let c_lo = h.s.id();
    let c_hi = h.s.id();
    let c_both = h.s.id();
    let is_hit = h.s.id();
    h.emit(184, &[h.t_bool, sd_geom, sd, f_sky_d]);
    h.emit(186, &[h.t_bool, c_lo, ray_dist, s_lo]);
    h.emit(184, &[h.t_bool, c_hi, ray_dist, s_hi]);
    h.emit(167, &[h.t_bool, c_both, c_lo, c_hi]);
    h.emit(167, &[h.t_bool, is_hit, sd_geom, c_both]);
    h.emit(247, &[march_hit_merge, 0]);
    h.emit(250, &[is_hit, march_hit_blk, march_hit_merge]);

    h.emit(248, &[march_hit_blk]);
    let tp_v = h.s.id();
    let uv2 = h.s.id();
    h.emit(61, &[h.t_f32, tp_v, var_t_prev]);
    h.emit(80, &[h.t_v2f, uv2, uvx, uvy]);
    h.emit(62, &[var_hit, c_true]);
    h.emit(62, &[var_lo, tp_v]);
    h.emit(62, &[var_hi, t_cur]);
    h.emit(62, &[var_uv, uv2]);
    h.emit(249, &[march_hit_merge]);

    h.emit(248, &[march_hit_merge]);
    h.emit(62, &[var_t_prev, t_cur]);
    h.emit(249, &[march_view_merge]);

    h.emit(248, &[march_view_merge]);
    // If out of frustum, terminate march early by setting var_step = c_max_steps
    let next_step_ok = h.s.id();
    h.emit(128, &[h.t_u32, next_step_ok, st_v, c1_u]);
    let next_step_sel = h.s.id();
    h.emit(
        169,
        &[h.t_u32, next_step_sel, in_fr, next_step_ok, c_max_steps],
    );
    h.emit(62, &[var_step, next_step_sel]);
    h.emit(249, &[march_cont]);

    h.emit(248, &[march_cont]);
    h.emit(249, &[march_hdr]);

    h.emit(248, &[march_exit]);
    let hit_final = h.s.id();
    h.emit(61, &[h.t_bool, hit_final, var_hit]);
    h.emit(247, &[refine_merge, 0]);
    h.emit(250, &[hit_final, refine_blk, miss_lbl]);

    // 4-step binary search refinement + sample g_color + Fresnel + edge fade
    h.emit(248, &[refine_blk]);
    h.emit(62, &[var_ref_i, c0_u]);
    h.emit(249, &[ref_hdr]);

    h.emit(248, &[ref_hdr]);
    let ri = h.s.id();
    let r_cond = h.s.id();
    h.emit(61, &[h.t_u32, ri, var_ref_i]);
    h.emit(176, &[h.t_bool, r_cond, ri, c4_u]);
    h.emit(246, &[ref_exit, ref_cont, 0]);
    h.emit(250, &[r_cond, ref_body, ref_exit]);

    h.emit(248, &[ref_body]);
    let lo_v = h.s.id();
    let hi_v = h.s.id();
    h.emit(61, &[h.t_f32, lo_v, var_lo]);
    h.emit(61, &[h.t_f32, hi_v, var_hi]);
    let lo_hi = h.fadd(lo_v, hi_v);
    let mid_t = h.fmul(lo_hi, f_half);
    let r_mid = h.v3scale(r_view, mid_t);
    let rp_m = h.v3add(p_view, r_mid);
    let rpm0 = h.ext_f(rp_m, 0);
    let rpm1 = h.ext_f(rp_m, 1);
    let rpm2 = h.ext_f(rp_m, 2);
    let rpm4 = h.vec4(rpm0, rpm1, rpm2, f1);
    let rclip = h.mul_mat4_ubo(ubo_var, 12, rpm4);
    let rcw = h.ext_f(rclip, 3);
    let rw_ok = h.s.id();
    h.emit(186, &[h.t_bool, rw_ok, rcw, f_min_w]);
    h.emit(247, &[ref_w_merge, 0]);
    h.emit(250, &[rw_ok, ref_in_w, ref_w_miss]);

    h.emit(248, &[ref_in_w]);
    let r_invw = h.fdiv(f1, rcw);
    let rc0 = h.ext_f(rclip, 0);
    let rc1 = h.ext_f(rclip, 1);
    let r_ndcx = h.fmul(rc0, r_invw);
    let r_ndcy = h.fmul(rc1, r_invw);
    let r_hx = h.fmul(r_ndcx, f_half);
    let r_hy = h.fmul(r_ndcy, f_half);
    let r_uvx = h.fadd(r_hx, f_half);
    let r_uvy = h.fadd(r_hy, f_half);
    let u0_ok = h.s.id();
    let u1_ok = h.s.id();
    let v0_ok = h.s.id();
    let v1_ok = h.s.id();
    let u_ok = h.s.id();
    let v_ok = h.s.id();
    let r_uv_ok = h.s.id();
    h.emit(190, &[h.t_bool, u0_ok, r_uvx, f0]);
    h.emit(184, &[h.t_bool, u1_ok, r_uvx, f1]);
    h.emit(190, &[h.t_bool, v0_ok, r_uvy, f0]);
    h.emit(184, &[h.t_bool, v1_ok, r_uvy, f1]);
    h.emit(167, &[h.t_bool, u_ok, u0_ok, u1_ok]);
    h.emit(167, &[h.t_bool, v_ok, v0_ok, v1_ok]);
    h.emit(167, &[h.t_bool, r_uv_ok, u_ok, v_ok]);
    h.emit(247, &[ref_uv_merge, 0]);
    h.emit(250, &[r_uv_ok, ref_in_uv, ref_uv_miss]);

    h.emit(248, &[ref_in_uv]);
    let rsx_r = h.s.id();
    let rsy_r = h.s.id();
    let r_fx = h.fmul(r_uvx, wf);
    let r_fy = h.fmul(r_uvy, hf);
    h.emit(109, &[h.t_i32, rsx_r, r_fx]);
    h.emit(109, &[h.t_i32, rsy_r, r_fy]);
    let rsx = h.sclamp(rsx_r, c0_i, max_xi);
    let rsy = h.sclamp(rsy_r, c0_i, max_yi);
    let rscrd = h.s.id();
    h.emit(80, &[h.t_v2i, rscrd, rsx, rsy]);
    let rsd_f = h.s.id();
    h.emit(95, &[h.t_v4f, rsd_f, d_img, rscrd, 0x2, c0_i]);
    let rsd = h.ext_f(rsd_f, 0);
    let rp_mz = h.ext_f(rp_m, 2);
    let r_rdist = h.fneg(rp_mz);
    let r_sdist = linearize_d(&mut h, rsd);
    let r_sdist_b = h.fadd(r_sdist, f_bias_ref);
    let r_hit = h.s.id();
    h.emit(186, &[h.t_bool, r_hit, r_rdist, r_sdist_b]);
    h.emit(247, &[ref_hit_merge, 0]);
    h.emit(250, &[r_hit, ref_hit, ref_hit_miss]);

    h.emit(248, &[ref_hit]);
    let r_uv2 = h.s.id();
    h.emit(80, &[h.t_v2f, r_uv2, r_uvx, r_uvy]);
    h.emit(62, &[var_hi, mid_t]);
    h.emit(62, &[var_uv, r_uv2]);
    h.emit(249, &[ref_hit_merge]);

    h.emit(248, &[ref_hit_miss]);
    h.emit(62, &[var_lo, mid_t]);
    h.emit(249, &[ref_hit_merge]);

    h.emit(248, &[ref_hit_merge]);
    h.emit(249, &[ref_uv_merge]);

    h.emit(248, &[ref_uv_miss]);
    h.emit(62, &[var_lo, mid_t]);
    h.emit(249, &[ref_uv_merge]);

    h.emit(248, &[ref_uv_merge]);
    h.emit(249, &[ref_w_merge]);

    h.emit(248, &[ref_w_miss]);
    h.emit(62, &[var_lo, mid_t]);
    h.emit(249, &[ref_w_merge]);

    h.emit(248, &[ref_w_merge]);
    let ri_next = h.s.id();
    h.emit(128, &[h.t_u32, ri_next, ri, c1_u]);
    h.emit(62, &[var_ref_i, ri_next]);
    h.emit(249, &[ref_cont]);

    h.emit(248, &[ref_cont]);
    h.emit(249, &[ref_hdr]);

    h.emit(248, &[ref_exit]);
    let final_uv = h.s.id();
    h.emit(61, &[h.t_v2f, final_uv, var_uv]);
    let refl_s = h.s.id();
    h.emit(88, &[h.t_v4f, refl_s, c_comb, final_uv, 0x2, f0]); // OpImageSampleExplicitLod

    let fu = h.ext_f(final_uv, 0);
    let fv = h.ext_f(final_uv, 1);
    let fu2 = h.fmul(fu, f2);
    let fv2 = h.fmul(fv, f2);
    let fu2_m = h.fsub(fu2, f1);
    let fv2_m = h.fsub(fv2, f1);
    let fu_d = h.fabs(fu2_m);
    let fv_d = h.fabs(fv2_m);
    let ex_raw = h.fsub(f1, fu_d);
    let ey_raw = h.fsub(f1, fv_d);
    let ex = h.fclamp(ex_raw, f0, f1);
    let ey = h.fclamp(ey_raw, f0, f1);
    let e_min = h.fmin(ex, ey);
    let e_sc = h.fmul(e_min, f8);
    let edge_fade = h.fclamp(e_sc, f0, f1);

    let one_m_nv = h.fsub(f1, ndotv);
    let fres_p = h.fpow(one_m_nv, f4);
    let fres_s = h.fmul(f_fres, fres_p);
    let fres = h.fadd(f_f0, fres_s);
    let fr_rg = h.fmul(fres, rough_fade);
    let weight = h.fmul(fr_rg, edge_fade);
    let refl3 = h.xyz(refl_s);
    let r_w = h.v3scale(refl3, weight);
    let rw0 = h.ext_f(r_w, 0);
    let rw1 = h.ext_f(r_w, 1);
    let rw2 = h.ext_f(r_w, 2);
    let ssr4 = h.vec4(rw0, rw1, rw2, f1);
    h.emit(99, &[ssr_out, coord, ssr4]);
    h.emit(249, &[refine_merge]);

    h.emit(248, &[miss_lbl]);
    h.emit(99, &[ssr_out, coord, zero4]);
    h.emit(249, &[refine_merge]);

    h.emit(248, &[refine_merge]);
    h.emit(249, &[should_march_merge]);

    h.emit(248, &[should_march_merge]);
    h.emit(249, &[done_lbl]);

    h.emit(248, &[done_lbl]);
    h.emit(253, &[]);
    h.emit(56, &[]);
    h.finish()
}

/// Pass 3 Compute `16x16` SPIR-V 1.5 shader: 32-Step Volumetric Fog + Henyey-Greenstein Light Shafts +
/// SSR Composite + ACES Filmic & sRGB Tone-Mapping.
#[must_use]
pub fn build_m7_vol_fog_comp_spv() -> Vec<u32> {
    let mut h = SpvHelper::new();
    let main_id = h.s.id();
    let gl_gid = h.s.id();
    let col_var = h.s.id();
    let ssr_var = h.s.id();
    let depth_var = h.s.id();
    let hdr_out_var = h.s.id();
    let ldr_out_var = h.s.id();
    let ubo_var = h.s.id();

    let t_sampled_img = h.s.id();
    let t_storage_hdr = h.s.id();
    let t_storage_ldr = h.s.id();
    let t_ptr_in_v3u = h.s.id();
    let t_ptr_sampled = h.s.id();
    let t_ptr_storage_hdr = h.s.id();
    let t_ptr_storage_ldr = h.s.id();
    let t_ptr_fn_u32 = h.s.id();
    let t_ptr_fn_f32 = h.s.id();
    let t_ptr_fn_v3f = h.s.id();

    h.s.emit(14, &[0, 1]);
    h.s.entry_point(5, main_id, "main", &[gl_gid]);
    h.s.emit(16, &[main_id, 17, 16, 16, 1]);

    h.s.emit(71, &[gl_gid, 11, 28]);
    for (var, b) in [
        (col_var, 0),
        (ssr_var, 1),
        (depth_var, 2),
        (hdr_out_var, 3),
        (ldr_out_var, 4),
        (ubo_var, 5),
    ] {
        h.s.emit(71, &[var, 34, 0]);
        h.s.emit(71, &[var, 33, b]);
    }
    h.s.emit(71, &[hdr_out_var, 25]); // NonReadable
    h.s.emit(71, &[ldr_out_var, 25]); // NonReadable

    h.emit_core_types();
    h.s.emit(25, &[t_sampled_img, h.t_f32, 1, 0, 0, 0, 1, 0]);
    h.s.emit(25, &[t_storage_hdr, h.t_f32, 1, 0, 0, 0, 2, 2]); // Rgba16f
    h.s.emit(25, &[t_storage_ldr, h.t_f32, 1, 0, 0, 0, 2, 4]); // Rgba8

    h.s.emit(32, &[t_ptr_in_v3u, 1, h.t_v3u]);
    h.s.emit(32, &[t_ptr_sampled, 0, t_sampled_img]);
    h.s.emit(32, &[t_ptr_storage_hdr, 0, t_storage_hdr]);
    h.s.emit(32, &[t_ptr_storage_ldr, 0, t_storage_ldr]);
    h.s.emit(32, &[t_ptr_fn_u32, 7, h.t_u32]);
    h.s.emit(32, &[t_ptr_fn_f32, 7, h.t_f32]);
    h.s.emit(32, &[t_ptr_fn_v3f, 7, h.t_v3f]);

    let c0_u = h.u(0);
    let c1_u = h.u(1);
    let c_steps = h.u(M7_VOL_FOG_STEPS);
    let c0_i = h.i(0);

    let f0 = h.f(0.0);
    let f1 = h.f(1.0);
    let f2 = h.f(2.0);
    let f3 = h.f(3.0);
    let f_half = h.f(0.5);
    let f_tiny = h.f(1e-4);
    let f_sky_d = h.f(0.9999);
    let f_d2_min = h.f(0.05);
    let f_sp_atten = h.f(0.14);
    let f_j0 = h.f(0.067_110_56);
    let f_j1 = h.f(0.005_837_15);
    let f_j2 = h.f(52.982_918);
    let f_amb_r = h.f(0.035);
    let f_amb_g = h.f(0.048);
    let f_amb_b = h.f(0.085);
    let f_aces_a = h.f(2.51);
    let f_aces_b = h.f(0.03);
    let f_aces_c = h.f(2.43);
    let f_aces_d = h.f(0.59);
    let f_aces_e = h.f(0.14);
    let f_gamma = h.f(1.0 / 2.2);

    h.s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    h.s.emit(59, &[t_ptr_sampled, col_var, 0]);
    h.s.emit(59, &[t_ptr_sampled, ssr_var, 0]);
    h.s.emit(59, &[t_ptr_sampled, depth_var, 0]);
    h.s.emit(59, &[t_ptr_storage_hdr, hdr_out_var, 0]);
    h.s.emit(59, &[t_ptr_storage_ldr, ldr_out_var, 0]);
    h.s.emit(59, &[h.t_ptr_ubo, ubo_var, 2]);

    let entry_lbl = h.s.id();
    let in_b_lbl = h.s.id();
    let loop_hdr = h.s.id();
    let loop_body = h.s.id();
    let loop_cont = h.s.id();
    let loop_exit = h.s.id();
    let done_lbl = h.s.id();

    h.begin_fn();
    h.emit(54, &[h.t_void, main_id, 0, h.t_fn]);
    h.emit(248, &[entry_lbl]);

    let var_step = h.s.id();
    let var_trans = h.s.id();
    let var_insc = h.s.id();
    h.emit(59, &[t_ptr_fn_u32, var_step, 7]);
    h.emit(59, &[t_ptr_fn_f32, var_trans, 7]);
    h.emit(59, &[t_ptr_fn_v3f, var_insc, 7]);

    let gid = h.s.id();
    let gx = h.s.id();
    let gy = h.s.id();
    h.emit(61, &[h.t_v3u, gid, gl_gid]);
    h.emit(81, &[h.t_u32, gx, gid, 0]);
    h.emit(81, &[h.t_u32, gy, gid, 1]);

    let grid_v = h.ubo_v4(ubo_var, 21);
    let wf = h.ext_f(grid_v, 0);
    let hf = h.ext_f(grid_v, 1);
    let wu = h.s.id();
    let hu = h.s.id();
    h.emit(110, &[h.t_u32, wu, wf]);
    h.emit(110, &[h.t_u32, hu, hf]);
    let ok_x = h.s.id();
    let ok_y = h.s.id();
    let in_b = h.s.id();
    h.emit(176, &[h.t_bool, ok_x, gx, wu]);
    h.emit(176, &[h.t_bool, ok_y, gy, hu]);
    h.emit(167, &[h.t_bool, in_b, ok_x, ok_y]);
    h.emit(247, &[done_lbl, 0]);
    h.emit(250, &[in_b, in_b_lbl, done_lbl]);

    h.emit(248, &[in_b_lbl]);
    let ix = h.s.id();
    let iy = h.s.id();
    let coord = h.s.id();
    h.emit(124, &[h.t_i32, ix, gx]);
    h.emit(124, &[h.t_i32, iy, gy]);
    h.emit(80, &[h.t_v2i, coord, ix, iy]);

    let c_img = h.s.id();
    let s_img = h.s.id();
    let d_img = h.s.id();
    let out_hdr = h.s.id();
    let out_ldr = h.s.id();
    h.emit(61, &[t_sampled_img, c_img, col_var]);
    h.emit(61, &[t_sampled_img, s_img, ssr_var]);
    h.emit(61, &[t_sampled_img, d_img, depth_var]);
    h.emit(61, &[t_storage_hdr, out_hdr, hdr_out_var]);
    h.emit(61, &[t_storage_ldr, out_ldr, ldr_out_var]);

    let c_fetch = h.s.id();
    let s_fetch = h.s.id();
    let d_fetch = h.s.id();
    h.emit(95, &[h.t_v4f, c_fetch, c_img, coord, 0x2, c0_i]);
    h.emit(95, &[h.t_v4f, s_fetch, s_img, coord, 0x2, c0_i]);
    h.emit(95, &[h.t_v4f, d_fetch, d_img, coord, 0x2, c0_i]);
    let base_col = h.xyz(c_fetch);
    let ssr_col = h.xyz(s_fetch);
    let d_val = h.ext_f(d_fetch, 0);

    let gxf = h.s.id();
    let gyf = h.s.id();
    h.emit(111, &[h.t_f32, gxf, gx]);
    h.emit(111, &[h.t_f32, gyf, gy]);
    let gxf_h = h.fadd(gxf, f_half);
    let gyf_h = h.fadd(gyf, f_half);
    let ux = h.fdiv(gxf_h, wf);
    let uy = h.fdiv(gyf_h, hf);
    let ux2 = h.fmul(ux, f2);
    let uy2 = h.fmul(uy, f2);
    let ndc_x = h.fsub(ux2, f1);
    let ndc_y = h.fsub(uy2, f1);
    let d_cl = h.fmin(d_val, f_sky_d);
    let clip_in = h.vec4(ndc_x, ndc_y, d_cl, f1);
    let wh = h.mul_mat4_ubo(ubo_var, 4, clip_in);
    let whw = h.ext_f(wh, 3);
    let inv_whw = h.fdiv(f1, whw);
    let wh3 = h.xyz(wh);
    let world_pos = h.v3scale(wh3, inv_whw);

    let cam4 = h.ubo_v4(ubo_var, 20);
    let cam_pos = h.xyz(cam4);
    let sun4 = h.ubo_v4(ubo_var, 22);
    let sun_dir = h.xyz(sun4);
    let hg_g = h.ext_f(sun4, 3);
    let sun_col4 = h.ubo_v4(ubo_var, 23);
    let sun_col = h.xyz(sun_col4);
    let fog_dens = h.ext_f(sun_col4, 3);
    let fog_p = h.ubo_v4(ubo_var, 24);
    let h_falloff = h.ext_f(fog_p, 0);
    let sigma_s = h.ext_f(fog_p, 1);
    let sigma_t = h.ext_f(fog_p, 2);
    let max_march = h.ext_f(fog_p, 3);

    let rv = h.v3sub(world_pos, cam_pos);
    let rlen2 = h.dot3(rv, rv);
    let rlen_sq = h.fsqrt(rlen2);
    let rlen = h.fmax(rlen_sq, f_tiny);
    let inv_rlen = h.fdiv(f1, rlen);
    let rdir = h.v3scale(rv, inv_rlen);
    let is_sky = h.s.id();
    h.emit(190, &[h.t_bool, is_sky, d_val, f_sky_d]);
    let m_geom = h.fmin(rlen, max_march);
    let march_dist = h.s.id();
    h.emit(169, &[h.t_f32, march_dist, is_sky, max_march, m_geom]);
    let f_steps = h.f(M7_VOL_FOG_STEPS as f32);
    let dt = h.fdiv(march_dist, f_steps);

    let j_x = h.fmul(f_j0, gxf);
    let j_y = h.fmul(f_j1, gyf);
    let j_arg = h.fadd(j_x, j_y);
    let j_fl = h.ffloor(j_arg);
    let j_f0 = h.fsub(j_arg, j_fl);
    let j_arg2 = h.fmul(f_j2, j_f0);
    let j_fl2 = h.ffloor(j_arg2);
    let jitter = h.fsub(j_arg2, j_fl2);
    let rs_dot = h.dot3(rdir, sun_dir);
    let hg_sun = h.hg_phase(rs_dot, hg_g);
    let amb_fog = h.vec3(f_amb_r, f_amb_g, f_amb_b);

    let v3_zero = h.vec3(f0, f0, f0);
    h.emit(62, &[var_step, c0_u]);
    h.emit(62, &[var_trans, f1]);
    h.emit(62, &[var_insc, v3_zero]);
    h.emit(249, &[loop_hdr]);

    h.emit(248, &[loop_hdr]);
    let st_v = h.s.id();
    let st_cond = h.s.id();
    h.emit(61, &[h.t_u32, st_v, var_step]);
    h.emit(176, &[h.t_bool, st_cond, st_v, c_steps]);
    h.emit(246, &[loop_exit, loop_cont, 0]);
    h.emit(250, &[st_cond, loop_body, loop_exit]);

    h.emit(248, &[loop_body]);
    let st_f = h.s.id();
    h.emit(111, &[h.t_f32, st_f, st_v]);
    let st_j = h.fadd(st_f, jitter);
    let t_s = h.fmul(st_j, dt);
    let rd_t = h.v3scale(rdir, t_s);
    let p = h.v3add(cam_pos, rd_t);
    let py_raw = h.ext_f(p, 1);
    let py_pos = h.fmax(py_raw, f0);
    let py_hf = h.fmul(py_pos, h_falloff);
    let py_neg = h.fneg(py_hf);
    let py_exp = h.fexp(py_neg);
    let dens = h.fmul(fog_dens, py_exp);
    let sun_vis = h.ray_aabb_vis(ubo_var, p, sun_dir);
    let sv_hg = h.fmul(sun_vis, hg_sun);
    let sun_contrib = h.v3scale(sun_col, sv_hg);

    let mut eval_spot = |base_idx: u32| -> u32 {
        let sp_p = h.ubo_v4(ubo_var, base_idx);
        let sp_d = h.ubo_v4(ubo_var, base_idx + 1);
        let sp_c = h.ubo_v4(ubo_var, base_idx + 2);
        let spos = h.xyz(sp_p);
        let cos_in = h.ext_f(sp_p, 3);
        let sdir = h.xyz(sp_d);
        let cos_out = h.ext_f(sp_d, 3);
        let scol = h.xyz(sp_c);
        let sint = h.ext_f(sp_c, 3);

        let to_l = h.v3sub(spos, p);
        let d2_raw = h.dot3(to_l, to_l);
        let d2 = h.fmax(d2_raw, f_d2_min);
        let d_len = h.fsqrt(d2);
        let inv_dl = h.fdiv(f1, d_len);
        let l_vec = h.v3scale(to_l, inv_dl);
        let f_neg1 = h.f(-1.0);
        let neg_l = h.v3scale(l_vec, f_neg1);
        let cos_a = h.dot3(neg_l, sdir);
        let ci_co = h.fsub(cos_in, cos_out);
        let c_span = h.fmax(ci_co, f_tiny);
        let ca_co = h.fsub(cos_a, cos_out);
        let ct_raw = h.fdiv(ca_co, c_span);
        let cone_t = h.fclamp(ct_raw, f0, f1);
        let ct2 = h.fmul(cone_t, cone_t);
        let two_ct = h.fmul(f2, cone_t);
        let three_m = h.fsub(f3, two_ct);
        let cone = h.fmul(ct2, three_m);
        let sp_d2 = h.fmul(f_sp_atten, d2);
        let atten_d = h.fadd(f1, sp_d2);
        let atten = h.fdiv(sint, atten_d);
        let rl_dot = h.dot3(rdir, l_vec);
        let hg_sp = h.hg_phase(rl_dot, hg_g);
        let ca = h.fmul(cone, atten);
        let sc = h.fmul(ca, hg_sp);
        h.v3scale(scol, sc)
    };
    let sp0 = eval_spot(25);
    let sp1 = eval_spot(28);

    let l_a = h.v3add(sun_contrib, sp0);
    let l_b = h.v3add(sp1, amb_fog);
    let l_sum = h.v3add(l_a, l_b);
    let trans_v = h.s.id();
    let insc_v = h.s.id();
    h.emit(61, &[h.t_f32, trans_v, var_trans]);
    h.emit(61, &[h.t_v3f, insc_v, var_insc]);
    let td = h.fmul(trans_v, dens);
    let sig_dt = h.fmul(sigma_s, dt);
    let step_w = h.fmul(td, sig_dt);
    let l_sc = h.v3scale(l_sum, step_w);
    let new_insc = h.v3add(insc_v, l_sc);
    let d_st = h.fmul(dens, sigma_t);
    let d_st_dt = h.fmul(d_st, dt);
    let d_st_neg = h.fneg(d_st_dt);
    let step_ext = h.fexp(d_st_neg);
    let new_trans = h.fmul(trans_v, step_ext);

    let st_next = h.s.id();
    h.emit(128, &[h.t_u32, st_next, st_v, c1_u]);
    h.emit(62, &[var_insc, new_insc]);
    h.emit(62, &[var_trans, new_trans]);
    h.emit(62, &[var_step, st_next]);
    h.emit(249, &[loop_cont]);

    h.emit(248, &[loop_cont]);
    h.emit(249, &[loop_hdr]);

    h.emit(248, &[loop_exit]);
    let fin_trans = h.s.id();
    let fin_insc = h.s.id();
    h.emit(61, &[h.t_f32, fin_trans, var_trans]);
    h.emit(61, &[h.t_v3f, fin_insc, var_insc]);

    let scene_plus_ssr = h.v3add(base_col, ssr_col);
    let scene_att = h.v3scale(scene_plus_ssr, fin_trans);
    let hdr_comp = h.v3add(scene_att, fin_insc);
    let hr = h.ext_f(hdr_comp, 0);
    let hg = h.ext_f(hdr_comp, 1);
    let hb = h.ext_f(hdr_comp, 2);
    let hdr4 = h.vec4(hr, hg, hb, f1);
    h.emit(99, &[out_hdr, coord, hdr4]);

    let mut aces_srgb = |x_in: u32| -> u32 {
        let x = h.fmax(x_in, f0);
        let ax = h.fmul(f_aces_a, x);
        let ax_b = h.fadd(ax, f_aces_b);
        let num = h.fmul(x, ax_b);
        let cx = h.fmul(f_aces_c, x);
        let cx_d = h.fadd(cx, f_aces_d);
        let x_cxd = h.fmul(x, cx_d);
        let den = h.fadd(x_cxd, f_aces_e);
        let q = h.fdiv(num, den);
        let cl = h.fclamp(q, f0, f1);
        h.fpow(cl, f_gamma)
    };
    let lr = aces_srgb(hr);
    let lg = aces_srgb(hg);
    let lb = aces_srgb(hb);
    let ldr4 = h.vec4(lr, lg, lb, f1);
    h.emit(99, &[out_ldr, coord, ldr4]);
    h.emit(249, &[done_lbl]);

    h.emit(248, &[done_lbl]);
    h.emit(253, &[]);
    h.emit(56, &[]);
    h.finish()
}

// ============================================================================
// Vulkan Helpers & Live Multi-Pass Execution
// ============================================================================

struct OwnedImage {
    image: VkImage,
    memory: VkDeviceMemory,
    view: VkImageView,
}

unsafe fn create_image_2d(
    vk_dev: &VulkanDevice,
    width: u32,
    height: u32,
    format: u32,
    usage: VkFlags,
    aspect_mask: VkFlags,
) -> Result<OwnedImage, AlError> {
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
    let mut image: VkImage = VK_NULL_HANDLE;
    let res =
        (vk_dev.device_fns().create_image)(vk_dev.vk_device(), &info, ptr::null(), &mut image);
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::volumetric_ssr",
            format!("vkCreateImage failed: {res}"),
        ));
    }
    let mut reqs = VkMemoryRequirements {
        size: 0,
        alignment: 0,
        memory_type_bits: 0,
    };
    (vk_dev.device_fns().get_image_memory_requirements)(vk_dev.vk_device(), image, &mut reqs);
    let mem_type = vk_dev
        .find_memory_type(
            reqs.memory_type_bits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )
        .ok_or_else(|| {
            (vk_dev.device_fns().destroy_image)(vk_dev.vk_device(), image, ptr::null());
            AlError::new(
                ErrorKind::BackendFailure,
                "rhi::volumetric_ssr",
                "no DEVICE_LOCAL memory type for image",
            )
        })?;
    let alloc_info = crate::vulkan::VkMemoryAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        p_next: ptr::null(),
        allocation_size: reqs.size,
        memory_type_index: mem_type,
    };
    let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
    let res = (vk_dev.device_fns().allocate_memory)(
        vk_dev.vk_device(),
        &alloc_info,
        ptr::null(),
        &mut memory,
    );
    if res != VK_SUCCESS {
        (vk_dev.device_fns().destroy_image)(vk_dev.vk_device(), image, ptr::null());
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::volumetric_ssr",
            format!("vkAllocateMemory failed: {res}"),
        ));
    }
    let res = (vk_dev.device_fns().bind_image_memory)(vk_dev.vk_device(), image, memory, 0);
    if res != VK_SUCCESS {
        (vk_dev.device_fns().free_memory)(vk_dev.vk_device(), memory, ptr::null());
        (vk_dev.device_fns().destroy_image)(vk_dev.vk_device(), image, ptr::null());
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::volumetric_ssr",
            format!("vkBindImageMemory failed: {res}"),
        ));
    }
    let view = create_view_2d(vk_dev, image, format, aspect_mask, 1)?;
    Ok(OwnedImage {
        image,
        memory,
        view,
    })
}

unsafe fn destroy_image_2d(vk_dev: &VulkanDevice, img: OwnedImage) {
    if img.view != VK_NULL_HANDLE {
        (vk_dev.device_fns().destroy_image_view)(vk_dev.vk_device(), img.view, ptr::null());
    }
    if img.image != VK_NULL_HANDLE {
        (vk_dev.device_fns().destroy_image)(vk_dev.vk_device(), img.image, ptr::null());
    }
    if img.memory != VK_NULL_HANDLE {
        (vk_dev.device_fns().free_memory)(vk_dev.vk_device(), img.memory, ptr::null());
    }
}

unsafe fn create_shader_mod(
    vk_dev: &VulkanDevice,
    code: &[u32],
) -> Result<VkShaderModule, AlError> {
    let info = VkShaderModuleCreateInfo {
        s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        code_size: std::mem::size_of_val(code),
        p_code: code.as_ptr(),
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
            "rhi::volumetric_ssr",
            format!("vkCreateShaderModule failed: {res}"),
        ));
    }
    Ok(module)
}

#[allow(clippy::too_many_arguments)]
fn emit_img_barrier(
    vk_dev: &VulkanDevice,
    gfns: &GraphVkFns,
    cmd: VkCommandBuffer,
    image: VkImage,
    aspect_mask: VkFlags,
    src_stage: u64,
    src_access: u64,
    dst_stage: u64,
    dst_access: u64,
    old_layout: u32,
    new_layout: u32,
) {
    let qfi = vk_dev.graphics_queue_family();
    let barrier = VkImageMemoryBarrier2 {
        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        p_next: ptr::null(),
        src_stage_mask: src_stage,
        src_access_mask: src_access,
        dst_stage_mask: dst_stage,
        dst_access_mask: dst_access,
        old_layout,
        new_layout,
        src_queue_family_index: qfi,
        dst_queue_family_index: qfi,
        image,
        subresource_range: VkImageSubresourceRange {
            aspect_mask,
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
    unsafe {
        (gfns.cmd_pipeline_barrier2)(cmd, &dep);
    }
}

fn project_world_to_pixel(
    vp: &[[f32; 4]; 4],
    p: [f32; 3],
    width: u32,
    height: u32,
) -> Option<(u32, u32)> {
    let c = mat4_mul_vec4(vp, [p[0], p[1], p[2], 1.0]);
    if c[3] <= 0.05 {
        return None;
    }
    let nx = c[0] / c[3];
    let ny = c[1] / c[3];
    if nx.abs() >= 1.0 || ny.abs() >= 1.0 {
        return None;
    }
    let px = ((nx * 0.5 + 0.5) * (width as f32)) as i32;
    let py = ((ny * 0.5 + 0.5) * (height as f32)) as i32;
    if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
        Some((px as u32, py as u32))
    } else {
        None
    }
}

/// Executes the Stage 8 (`M7`) Vulkan 1.4 3-pass Volumetric Fog / Light-Shaft Raymarching +
/// Screen-Space Reflections (`SSR`) + ACES Filmic Composite pipeline on live GPU hardware.
pub fn execute_m7_volumetric_ssr(
    vk_dev: &mut VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M7VolumetricSsrRunResult, AlError> {
    if !vk_dev.dynamic_rendering_enabled() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::volumetric_ssr",
            "Vulkan 1.3/1.4 dynamicRendering required for volumetric SSR pipeline",
        ));
    }
    let wall_start = Instant::now();
    let width = M7_VOL_SSR_WIDTH;
    let height = M7_VOL_SSR_HEIGHT;
    let gfns = unsafe { GraphVkFns::load(vk_dev)? };

    // Declarative RenderGraph modeling the 3-pass pipeline
    let mut graph = RenderGraph::new();
    let g_col = graph.add_color_image("m7_g_color_rgba16f", width, height);
    let g_nr = graph.add_color_image("m7_g_normal_rough_rgba16f", width, height);
    let g_depth = graph.add_depth_image("m7_g_depth_d32", width, height);
    let px_bytes_8 = u64::from(width) * u64::from(height) * 8;
    let px_bytes_4 = u64::from(width) * u64::from(height) * 4;
    let g_ssr = graph.add_buffer("m7_ssr_rgba16f", px_bytes_8);
    let g_hdr = graph.add_buffer("m7_out_hdr_rgba16f", px_bytes_8);
    let g_ldr = graph.add_buffer("m7_out_ldr_rgba8", px_bytes_4);

    let p1 = graph.add_pass(
        "pass1_reflective_floor_monoliths_mrt",
        PassKind::Graphics,
        Vec::new(),
        vec![
            PassResourceAccess {
                resource: g_col,
                access: GraphAccessState::ColorAttachmentWrite,
            },
            PassResourceAccess {
                resource: g_nr,
                access: GraphAccessState::ColorAttachmentWrite,
            },
            PassResourceAccess {
                resource: g_depth,
                access: GraphAccessState::DepthAttachmentWrite,
            },
        ],
        Vec::new(),
    );
    let p2 = graph.add_pass(
        "pass2_compute_ssr_raymarch",
        PassKind::Compute,
        vec![
            PassResourceAccess {
                resource: g_col,
                access: GraphAccessState::FragmentShaderRead,
            },
            PassResourceAccess {
                resource: g_nr,
                access: GraphAccessState::FragmentShaderRead,
            },
            PassResourceAccess {
                resource: g_depth,
                access: GraphAccessState::FragmentShaderRead,
            },
        ],
        vec![PassResourceAccess {
            resource: g_ssr,
            access: GraphAccessState::ComputeWrite,
        }],
        vec![p1],
    );
    let _p3 = graph.add_pass(
        "pass3_compute_volumetric_hg_fog_aces",
        PassKind::Compute,
        vec![
            PassResourceAccess {
                resource: g_col,
                access: GraphAccessState::FragmentShaderRead,
            },
            PassResourceAccess {
                resource: g_ssr,
                access: GraphAccessState::FragmentShaderRead,
            },
            PassResourceAccess {
                resource: g_depth,
                access: GraphAccessState::FragmentShaderRead,
            },
        ],
        vec![
            PassResourceAccess {
                resource: g_hdr,
                access: GraphAccessState::ComputeWrite,
            },
            PassResourceAccess {
                resource: g_ldr,
                access: GraphAccessState::ComputeWrite,
            },
        ],
        vec![p2],
    );
    let compiled = graph.compile()?;

    let scene = build_m7_volumetric_ssr_scene();
    let ubo_data = default_uniforms(width, height, &scene);
    let _ = allocator;

    unsafe {
        let vb_bytes = std::mem::size_of_val(scene.vertices.as_slice()) as u64;
        let (geom_vb, geom_vb_mem) = vk_dev.create_buffer_with_memory(
            vb_bytes,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        upload_host_slice(vk_dev, geom_vb_mem, &scene.vertices)?;

        let ib_bytes = std::mem::size_of_val(scene.indices.as_slice()) as u64;
        let (geom_ib, geom_ib_mem) = vk_dev.create_buffer_with_memory(
            ib_bytes,
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        upload_host_slice(vk_dev, geom_ib_mem, &scene.indices)?;

        let ubo_bytes = size_of::<VolumetricSsrUniforms>() as u64;
        let (ubo_buf, ubo_mem) = vk_dev.create_buffer_with_memory(
            ubo_bytes,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        upload_host_slice(vk_dev, ubo_mem, &[ubo_data])?;

        let px_count = u64::from(width) * u64::from(height);
        let rb_rgba16f_bytes = px_count * 8;
        let rb_f32_bytes = px_count * 4;
        let rb_rgba8_bytes = px_count * 4;
        let mk_rb = |bytes: u64| {
            vk_dev.create_buffer_with_memory(
                bytes,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                    | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            )
        };
        let (col_rb, col_rb_mem) = mk_rb(rb_rgba16f_bytes)?;
        let (nr_rb, nr_rb_mem) = mk_rb(rb_rgba16f_bytes)?;
        let (depth_rb, depth_rb_mem) = mk_rb(rb_f32_bytes)?;
        let (ssr_rb, ssr_rb_mem) = mk_rb(rb_rgba16f_bytes)?;
        let (hdr_rb, hdr_rb_mem) = mk_rb(rb_rgba16f_bytes)?;
        let (ldr_rb, ldr_rb_mem) = mk_rb(rb_rgba8_bytes)?;

        let img_col = create_image_2d(
            vk_dev,
            width,
            height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        let img_nr = create_image_2d(
            vk_dev,
            width,
            height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        let img_depth = create_image_2d(
            vk_dev,
            width,
            height,
            VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT,
        )?;
        let img_ssr = create_image_2d(
            vk_dev,
            width,
            height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        let img_hdr = create_image_2d(
            vk_dev,
            width,
            height,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        let img_ldr = create_image_2d(
            vk_dev,
            width,
            height,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;

        let samp_ci = VkSamplerCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            mag_filter: VK_FILTER_LINEAR,
            min_filter: VK_FILTER_LINEAR,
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
        let mut sampler: VkSampler = VK_NULL_HANDLE;
        let r = (gfns.create_sampler)(vk_dev.vk_device(), &samp_ci, ptr::null(), &mut sampler);
        if r != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::volumetric_ssr",
                format!("vkCreateSampler failed: {r}"),
            ));
        }

        let geom_vs = create_shader_mod(vk_dev, &build_m7_vol_ssr_geom_vert_spv())?;
        let geom_fs = create_shader_mod(vk_dev, &build_m7_vol_ssr_geom_frag_spv())?;
        let ssr_cs = create_shader_mod(vk_dev, &build_m7_ssr_comp_spv())?;
        let fog_cs = create_shader_mod(vk_dev, &build_m7_vol_fog_comp_spv())?;

        // Descriptor Set Layouts
        let mk_dsl = |bindings: &[VkDescriptorSetLayoutBinding]| -> VkDescriptorSetLayout {
            let ci = VkDescriptorSetLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                binding_count: bindings.len() as u32,
                p_bindings: bindings.as_ptr(),
            };
            let mut dsl = VK_NULL_HANDLE;
            (gfns.create_descriptor_set_layout)(vk_dev.vk_device(), &ci, ptr::null(), &mut dsl);
            dsl
        };
        let bnd = |binding: u32, ty: u32, stages: VkFlags| VkDescriptorSetLayoutBinding {
            binding,
            descriptor_type: ty,
            descriptor_count: 1,
            stage_flags: stages,
            p_immutable_samplers: ptr::null(),
        };
        let gfx_dsl = mk_dsl(&[bnd(
            0,
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        )]);
        let ssr_dsl = mk_dsl(&[
            bnd(
                0,
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                VK_SHADER_STAGE_COMPUTE_BIT,
            ),
            bnd(
                1,
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                VK_SHADER_STAGE_COMPUTE_BIT,
            ),
            bnd(
                2,
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                VK_SHADER_STAGE_COMPUTE_BIT,
            ),
            bnd(3, VK_DESCRIPTOR_TYPE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
            bnd(
                4,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                VK_SHADER_STAGE_COMPUTE_BIT,
            ),
            bnd(
                5,
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                VK_SHADER_STAGE_COMPUTE_BIT,
            ),
        ]);
        let fog_dsl = mk_dsl(&[
            bnd(
                0,
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                VK_SHADER_STAGE_COMPUTE_BIT,
            ),
            bnd(
                1,
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                VK_SHADER_STAGE_COMPUTE_BIT,
            ),
            bnd(
                2,
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                VK_SHADER_STAGE_COMPUTE_BIT,
            ),
            bnd(
                3,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                VK_SHADER_STAGE_COMPUTE_BIT,
            ),
            bnd(
                4,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                VK_SHADER_STAGE_COMPUTE_BIT,
            ),
            bnd(
                5,
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                VK_SHADER_STAGE_COMPUTE_BIT,
            ),
        ]);

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 4,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 8,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 2,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: 4,
            },
        ];
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 3,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool = VK_NULL_HANDLE;
        (gfns.create_descriptor_pool)(vk_dev.vk_device(), &dp_ci, ptr::null(), &mut desc_pool);

        let dsls = [gfx_dsl, ssr_dsl, fog_dsl];
        let alloc_ds = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 3,
            p_set_layouts: dsls.as_ptr(),
        };
        let mut sets = [VK_NULL_HANDLE; 3];
        (gfns.allocate_descriptor_sets)(vk_dev.vk_device(), &alloc_ds, sets.as_mut_ptr());
        let (gfx_set, ssr_set, fog_set) = (sets[0], sets[1], sets[2]);

        let ubo_bi = VkDescriptorBufferInfo {
            buffer: ubo_buf,
            offset: 0,
            range: ubo_bytes,
        };
        let ii_ro = |view: VkImageView| VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let ii_gen = |view: VkImageView| VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: view,
            image_layout: VK_IMAGE_LAYOUT_GENERAL,
        };
        let ii_samp = VkDescriptorImageInfo {
            sampler,
            image_view: VK_NULL_HANDLE,
            image_layout: 0,
        };
        let wr_buf = |dst_set, dst_binding| VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set,
            dst_binding,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            p_image_info: ptr::null(),
            p_buffer_info: &ubo_bi,
            p_texel_buffer_view: ptr::null(),
        };
        let wr_img =
            |dst_set, dst_binding, ty, p_img: *const VkDescriptorImageInfo| VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set,
                dst_binding,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: ty,
                p_image_info: p_img,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            };

        let col_ii = ii_ro(img_col.view);
        let nr_ii = ii_ro(img_nr.view);
        let dep_ii = ii_ro(img_depth.view);
        let ssr_ro_ii = ii_ro(img_ssr.view);
        let ssr_gen_ii = ii_gen(img_ssr.view);
        let hdr_gen_ii = ii_gen(img_hdr.view);
        let ldr_gen_ii = ii_gen(img_ldr.view);

        let writes = [
            wr_buf(gfx_set, 0),
            wr_img(ssr_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &col_ii),
            wr_img(ssr_set, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &nr_ii),
            wr_img(ssr_set, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &dep_ii),
            wr_img(ssr_set, 3, VK_DESCRIPTOR_TYPE_SAMPLER, &ii_samp),
            wr_img(ssr_set, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ssr_gen_ii),
            wr_buf(ssr_set, 5),
            wr_img(fog_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &col_ii),
            wr_img(fog_set, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ssr_ro_ii),
            wr_img(fog_set, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &dep_ii),
            wr_img(fog_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &hdr_gen_ii),
            wr_img(fog_set, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ldr_gen_ii),
            wr_buf(fog_set, 5),
        ];
        (gfns.update_descriptor_sets)(
            vk_dev.vk_device(),
            writes.len() as u32,
            writes.as_ptr(),
            0,
            ptr::null(),
        );

        let mk_pl = |dsl: VkDescriptorSetLayout| -> VkPipelineLayout {
            let ci = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &dsl,
                push_constant_range_count: 0,
                p_push_constant_ranges: ptr::null(),
            };
            let mut pl = VK_NULL_HANDLE;
            (vk_dev.device_fns().create_pipeline_layout)(
                vk_dev.vk_device(),
                &ci,
                ptr::null(),
                &mut pl,
            );
            pl
        };
        let gfx_pl = mk_pl(gfx_dsl);
        let ssr_pl = mk_pl(ssr_dsl);
        let fog_pl = mk_pl(fog_dsl);

        let entry_name = b"main\0";
        let mrt_fmts = [VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT];
        let ren_ci = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 2,
            p_color_attachment_formats: mrt_fmts.as_ptr(),
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let geom_bind = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<VertexVolSsr3d>() as u32,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let geom_attrs = [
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
        let geom_vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &geom_bind,
            vertex_attribute_description_count: 3,
            p_vertex_attribute_descriptions: geom_attrs.as_ptr(),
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
            front_face: VK_FRONT_FACE_COUNTER_CLOCKWISE,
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
        let dummy_stencil = VkStencilOpState {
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
            front: dummy_stencil,
            back: dummy_stencil,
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
                module: geom_vs,
                p_name: entry_name.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: geom_fs,
                p_name: entry_name.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
        ];
        let gfx_pipe_ci = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const ren_ci).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: gfx_stages.as_ptr(),
            p_vertex_input_state: &geom_vi,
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
        let mut gfx_pipe = VK_NULL_HANDLE;
        let r = (vk_dev.device_fns().create_graphics_pipelines)(
            vk_dev.vk_device(),
            VK_NULL_HANDLE,
            1,
            &gfx_pipe_ci,
            ptr::null(),
            &mut gfx_pipe,
        );
        if r != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::volumetric_ssr",
                format!("graphics pipeline creation failed: {r}"),
            ));
        }

        let mk_cmp_pipe =
            |module: VkShaderModule, layout: VkPipelineLayout| -> Result<VkPipeline, AlError> {
                let ci = VkComputePipelineCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VkPipelineShaderStageCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                        p_next: ptr::null(),
                        flags: 0,
                        stage: VK_SHADER_STAGE_COMPUTE_BIT,
                        module,
                        p_name: entry_name.as_ptr().cast(),
                        p_specialization_info: ptr::null(),
                    },
                    layout,
                    base_pipeline_handle: VK_NULL_HANDLE,
                    base_pipeline_index: -1,
                };
                let mut p = VK_NULL_HANDLE;
                let res = (gfns.create_compute_pipelines)(
                    vk_dev.vk_device(),
                    VK_NULL_HANDLE,
                    1,
                    &ci,
                    ptr::null(),
                    &mut p,
                );
                if res != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::volumetric_ssr",
                        format!("compute pipeline creation failed: {res}"),
                    ));
                }
                Ok(p)
            };
        let ssr_pipe = mk_cmp_pipe(ssr_cs, ssr_pl)?;
        let fog_pipe = mk_cmp_pipe(fog_cs, fog_pl)?;

        // Record & Execute 3-Pass GPU Pipeline
        let gpu_t0 = Instant::now();
        let cmd = vk_dev.alloc_and_begin_cmd()?;

        emit_img_barrier(
            vk_dev,
            &gfns,
            cmd,
            img_col.image,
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
            img_nr.image,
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
            img_depth.image,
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
                image_view: img_col.view,
                image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                resolve_mode: 0,
                resolve_image_view: VK_NULL_HANDLE,
                resolve_image_layout: 0,
                load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                clear_value: VkClearValue {
                    color: VkClearColorValue {
                        float32: [0.012, 0.018, 0.036, 1.0],
                    },
                },
            },
            VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: img_nr.view,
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
            },
        ];
        let depth_att = VkRenderingAttachmentInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
            p_next: ptr::null(),
            image_view: img_depth.view,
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
        let zero_off: u64 = 0;

        // Pass 1: Geometry + Depth + World Normals + Roughness
        (vk_dev.device_fns().cmd_begin_rendering)(cmd, &ren_info);
        (vk_dev.device_fns().cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
        (vk_dev.device_fns().cmd_set_viewport)(cmd, 0, 1, &vp);
        (vk_dev.device_fns().cmd_set_scissor)(cmd, 0, 1, &sc);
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
        (vk_dev.device_fns().cmd_bind_vertex_buffers)(cmd, 0, 1, &geom_vb, &zero_off);
        (vk_dev.device_fns().cmd_bind_index_buffer)(cmd, geom_ib, 0, VK_INDEX_TYPE_UINT16);
        (vk_dev.device_fns().cmd_draw_indexed)(cmd, scene.indices.len() as u32, 1, 0, 0, 0);
        (vk_dev.device_fns().cmd_end_rendering)(cmd);

        // Transition Pass 1 MRT -> SHADER_READ_ONLY_OPTIMAL
        emit_img_barrier(
            vk_dev,
            &gfns,
            cmd,
            img_col.image,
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
            img_nr.image,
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
            img_depth.image,
            VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        );

        // Pass 2: Compute SSR Raymarch
        let dispatch_x = width.div_ceil(16);
        let dispatch_y = height.div_ceil(16);
        emit_img_barrier(
            vk_dev,
            &gfns,
            cmd,
            img_ssr.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
        );
        (vk_dev.device_fns().cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ssr_pipe);
        (gfns.cmd_bind_descriptor_sets)(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            ssr_pl,
            0,
            1,
            &ssr_set,
            0,
            ptr::null(),
        );
        (gfns.cmd_dispatch)(cmd, dispatch_x, dispatch_y, 1);

        // Transition img_ssr -> SHADER_READ_ONLY_OPTIMAL; img_hdr & img_ldr -> GENERAL
        emit_img_barrier(
            vk_dev,
            &gfns,
            cmd,
            img_ssr.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        );
        emit_img_barrier(
            vk_dev,
            &gfns,
            cmd,
            img_hdr.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
        );
        emit_img_barrier(
            vk_dev,
            &gfns,
            cmd,
            img_ldr.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
        );

        // Pass 3: Compute Volumetric Fog & HG Light Shafts + ACES Composite
        (vk_dev.device_fns().cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fog_pipe);
        (gfns.cmd_bind_descriptor_sets)(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            fog_pl,
            0,
            1,
            &fog_set,
            0,
            ptr::null(),
        );
        (gfns.cmd_dispatch)(cmd, dispatch_x, dispatch_y, 1);

        // Transition all targets -> TRANSFER_SRC_OPTIMAL and chunked copy to readback buffers
        let to_xfer =
            |img: VkImage, aspect: VkFlags, old_layout: u32, src_stage: u64, src_acc: u64| {
                emit_img_barrier(
                    vk_dev,
                    &gfns,
                    cmd,
                    img,
                    aspect,
                    src_stage,
                    src_acc,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT,
                    old_layout,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                );
            };
        to_xfer(
            img_col.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        );
        to_xfer(
            img_nr.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        );
        to_xfer(
            img_depth.image,
            VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        );
        to_xfer(
            img_ssr.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        );
        to_xfer(
            img_hdr.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        );
        to_xfer(
            img_ldr.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        );

        let copy_chunked = |img: VkImage, dst: VkBuffer, aspect: VkFlags, bpp: u64| {
            let mut y = 0u32;
            while y < height {
                let rows = M4_3D_READBACK_CHUNK_ROWS.min(height - y);
                let reg = VkBufferImageCopy {
                    buffer_offset: u64::from(y) * u64::from(width) * bpp,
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
                (vk_dev.device_fns().cmd_copy_image_to_buffer)(
                    cmd,
                    img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    dst,
                    1,
                    &reg,
                );
                y += rows;
            }
        };
        copy_chunked(img_col.image, col_rb, VK_IMAGE_ASPECT_COLOR_BIT, 8);
        copy_chunked(img_nr.image, nr_rb, VK_IMAGE_ASPECT_COLOR_BIT, 8);
        copy_chunked(img_depth.image, depth_rb, VK_IMAGE_ASPECT_DEPTH_BIT, 4);
        copy_chunked(img_ssr.image, ssr_rb, VK_IMAGE_ASPECT_COLOR_BIT, 8);
        copy_chunked(img_hdr.image, hdr_rb, VK_IMAGE_ASPECT_COLOR_BIT, 8);
        copy_chunked(img_ldr.image, ldr_rb, VK_IMAGE_ASPECT_COLOR_BIT, 4);

        vk_dev.submit_and_wait(cmd)?;
        let gpu_us = gpu_t0.elapsed().as_micros();

        // Read back GPU buffers
        let px_total = (width * height) as usize;
        let g_col_f16: Vec<u16> = readback_host_vec(vk_dev, col_rb_mem, px_total * 4)?;
        let g_nr_f16: Vec<u16> = readback_host_vec(vk_dev, nr_rb_mem, px_total * 4)?;
        let g_depth_f32: Vec<f32> = readback_host_vec(vk_dev, depth_rb_mem, px_total)?;
        let g_ssr_f16: Vec<u16> = readback_host_vec(vk_dev, ssr_rb_mem, px_total * 4)?;
        let out_hdr_f16: Vec<u16> = readback_host_vec(vk_dev, hdr_rb_mem, px_total * 4)?;
        let out_ldr_rgba8: Vec<u8> = readback_host_vec(vk_dev, ldr_rb_mem, px_total * 4)?;

        // Cleanup Vulkan objects
        let dev = vk_dev.vk_device();
        let dfns = vk_dev.device_fns();
        (dfns.destroy_pipeline)(dev, gfx_pipe, ptr::null());
        (dfns.destroy_pipeline)(dev, ssr_pipe, ptr::null());
        (dfns.destroy_pipeline)(dev, fog_pipe, ptr::null());
        (dfns.destroy_pipeline_layout)(dev, gfx_pl, ptr::null());
        (dfns.destroy_pipeline_layout)(dev, ssr_pl, ptr::null());
        (dfns.destroy_pipeline_layout)(dev, fog_pl, ptr::null());
        (gfns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        (gfns.destroy_descriptor_set_layout)(dev, gfx_dsl, ptr::null());
        (gfns.destroy_descriptor_set_layout)(dev, ssr_dsl, ptr::null());
        (gfns.destroy_descriptor_set_layout)(dev, fog_dsl, ptr::null());
        (dfns.destroy_shader_module)(dev, geom_vs, ptr::null());
        (dfns.destroy_shader_module)(dev, geom_fs, ptr::null());
        (dfns.destroy_shader_module)(dev, ssr_cs, ptr::null());
        (dfns.destroy_shader_module)(dev, fog_cs, ptr::null());
        (gfns.destroy_sampler)(dev, sampler, ptr::null());

        for img in [img_col, img_nr, img_depth, img_ssr, img_hdr, img_ldr] {
            destroy_image_2d(vk_dev, img);
        }
        for (buf, mem) in [
            (geom_vb, geom_vb_mem),
            (geom_ib, geom_ib_mem),
            (ubo_buf, ubo_mem),
            (col_rb, col_rb_mem),
            (nr_rb, nr_rb_mem),
            (depth_rb, depth_rb_mem),
            (ssr_rb, ssr_rb_mem),
            (hdr_rb, hdr_rb_mem),
            (ldr_rb, ldr_rb_mem),
        ] {
            (dfns.destroy_buffer)(dev, buf, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }

        // Verification & Oracle Comparison
        let mut nan_inf_pixels = 0usize;
        let mut peak_hdr_luma = 0.0f32;
        for (pid, &depth_val) in g_depth_f32.iter().enumerate().take(px_total) {
            let idx = pid * 4;
            let r = f16_to_f32(out_hdr_f16[idx]);
            let g = f16_to_f32(out_hdr_f16[idx + 1]);
            let b = f16_to_f32(out_hdr_f16[idx + 2]);
            let sr = f16_to_f32(g_ssr_f16[idx]);
            let sg = f16_to_f32(g_ssr_f16[idx + 1]);
            let sb = f16_to_f32(g_ssr_f16[idx + 2]);
            if !r.is_finite()
                || !g.is_finite()
                || !b.is_finite()
                || !sr.is_finite()
                || !sg.is_finite()
                || !sb.is_finite()
                || !depth_val.is_finite()
            {
                nan_inf_pixels += 1;
            } else {
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                if luma > peak_hdr_luma {
                    peak_hdr_luma = luma;
                }
            }
        }

        let mut ssr_hit_pixels = 0usize;
        let mut ssr_luma_sum = 0.0f64;
        for pid in 0..px_total {
            let idx = pid * 4;
            let a = f16_to_f32(g_ssr_f16[idx + 3]);
            if a > 0.5 {
                ssr_hit_pixels += 1;
                let r = f16_to_f32(g_ssr_f16[idx]);
                let g = f16_to_f32(g_ssr_f16[idx + 1]);
                let b = f16_to_f32(g_ssr_f16[idx + 2]);
                ssr_luma_sum += f64::from(0.2126 * r + 0.7152 * g + 0.0722 * b);
            }
        }
        let ssr_mean_luma = (ssr_luma_sum / (ssr_hit_pixels.max(1) as f64)) as f32;

        // Depth sorting check across front -> mid -> far monoliths
        let mut depth_occlusion_inversions = 0usize;
        if let (Some((x0, y0)), Some((x1, y1)), Some((x2, y2))) = (
            project_world_to_pixel(&ubo_data.vp, scene.depth_ref_points[0], width, height),
            project_world_to_pixel(&ubo_data.vp, scene.depth_ref_points[1], width, height),
            project_world_to_pixel(&ubo_data.vp, scene.depth_ref_points[2], width, height),
        ) {
            let d0 = g_depth_f32[(y0 * width + x0) as usize];
            let d1 = g_depth_f32[(y1 * width + x1) as usize];
            let d2 = g_depth_f32[(y2 * width + x2) as usize];
            if !(d0 < d1 && d1 < d2) {
                depth_occlusion_inversions += 1;
            }
        }

        // Measure volumetric light-shaft contrast: bright spotlight/sunlit air corridor vs
        // adjacent beam-shadowed upper sky / corridor column
        let read_hdr_luma = |px: u32, py: u32| -> f64 {
            let idx = ((py * width + px) as usize) * 4;
            let r = f16_to_f32(out_hdr_f16[idx]);
            let g = f16_to_f32(out_hdr_f16[idx + 1]);
            let b = f16_to_f32(out_hdr_f16[idx + 2]);
            f64::from(0.2126 * r + 0.7152 * g + 0.0722 * b)
        };
        // Sample upper-center sky gaps (illuminated shaft) vs shadowed beam underside/far corner
        let mut lit_sum = 0.0f64;
        let mut lit_cnt = 0usize;
        let mut sh_sum = 0.0f64;
        let mut sh_cnt = 0usize;
        for py in 90..360 {
            for px in 420..860 {
                let pid = (py * width + px) as usize;
                if g_depth_f32[pid] >= 0.9999 {
                    let l = read_hdr_luma(px, py);
                    // Pixels inside the spotlight/sun shafts are noticeably brighter than shadowed sky
                    if l > 0.045 {
                        lit_sum += l;
                        lit_cnt += 1;
                    } else {
                        sh_sum += l;
                        sh_cnt += 1;
                    }
                }
            }
        }
        // Fallback band comparison if sky was mostly one side
        let (volumetric_shaft_lit_luma, volumetric_shaft_shadow_luma) =
            if lit_cnt > 100 && sh_cnt > 100 {
                (
                    (lit_sum / (lit_cnt as f64)) as f32,
                    (sh_sum / (sh_cnt as f64)) as f32,
                )
            } else {
                // Compare central spotlight corridor vs outer corner shadowed sky
                let mut c_sum = 0.0f64;
                let mut c_n = 0usize;
                for py in 180..320 {
                    for px in 540..740 {
                        if g_depth_f32[(py * width + px) as usize] >= 0.9999 {
                            c_sum += read_hdr_luma(px, py);
                            c_n += 1;
                        }
                    }
                }
                let mut o_sum = 0.0f64;
                let mut o_n = 0usize;
                for py in 40..160 {
                    for px in 20..180 {
                        if g_depth_f32[(py * width + px) as usize] >= 0.9999 {
                            o_sum += read_hdr_luma(px, py);
                            o_n += 1;
                        }
                    }
                }
                (
                    (c_sum / (c_n.max(1) as f64)) as f32,
                    (o_sum / (o_n.max(1) as f64)) as f32,
                )
            };
        let volumetric_shaft_contrast_ratio = f64::from(volumetric_shaft_lit_luma)
            / f64::from(volumetric_shaft_shadow_luma.max(1e-4));

        let (oracle_rgba8, ssr_hit_pixels_oracle) = reference_m7_volumetric_ssr_cpu(
            width,
            height,
            &ubo_data,
            &g_col_f16,
            &g_nr_f16,
            &g_depth_f32,
        );
        let ssim_vs_oracle = compute_ssim_rgba8(&out_ldr_rgba8, &oracle_rgba8, width, height);
        let (diff_pixels_vs_oracle, max_channel_diff_vs_oracle) =
            diff_rgba8(&out_ldr_rgba8, &oracle_rgba8);

        let fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&out_ldr_rgba8));
        let sha256_hex_str = sha256_hex(&out_ldr_rgba8);
        let oracle_sha256_hex = sha256_hex(&oracle_rgba8);
        let total_wall_time_us = wall_start.elapsed().as_micros();

        if let Some(rec) = recorder {
            let mut fields = BTreeMap::new();
            fields.insert("width".to_owned(), TelemetryValue::U64(u64::from(width)));
            fields.insert("height".to_owned(), TelemetryValue::U64(u64::from(height)));
            fields.insert(
                "ssr_hit_pixels".to_owned(),
                TelemetryValue::U64(ssr_hit_pixels as u64),
            );
            fields.insert(
                "volumetric_shaft_contrast".to_owned(),
                TelemetryValue::F64(volumetric_shaft_contrast_ratio),
            );
            fields.insert(
                "ssim_vs_oracle".to_owned(),
                TelemetryValue::F64(ssim_vs_oracle),
            );
            fields.insert(
                "nan_inf_pixels".to_owned(),
                TelemetryValue::U64(nan_inf_pixels as u64),
            );
            fields.insert("gpu_us".to_owned(), TelemetryValue::U64(gpu_us as u64));
            rec.emit_event(
                SubsystemDomain::Rhi,
                "rhi.m7_volumetric_ssr",
                Some(total_wall_time_us as u64),
                format!(
                    "M7 Volumetric+SSR {width}x{height} ({M7_VOL_FOG_STEPS} fog steps): SSIM={ssim_vs_oracle:.6}, ssr_hits={ssr_hit_pixels}, shaft_contrast={volumetric_shaft_contrast_ratio:.2}x, gpu={gpu_us}us"
                ),
                fields,
            );
        }

        Ok(M7VolumetricSsrRunResult {
            width,
            height,
            volumetric_steps: M7_VOL_FOG_STEPS,
            ssr_max_steps: M7_SSR_MAX_STEPS,
            triangle_count: scene.indices.len() / 3,
            ssr_hit_pixels,
            ssr_hit_pixels_oracle,
            ssr_mean_luma,
            volumetric_shaft_lit_luma,
            volumetric_shaft_shadow_luma,
            volumetric_shaft_contrast_ratio,
            peak_hdr_luma,
            ssim_vs_oracle,
            diff_pixels_vs_oracle,
            max_channel_diff_vs_oracle,
            nan_inf_pixels,
            depth_occlusion_inversions,
            pass_count: compiled.passes.len(),
            raw_barriers: compiled.raw_barrier_count,
            emitted_barriers: compiled.emitted_barrier_count,
            gpu_us,
            total_wall_time_us,
            fnv1a_64_hex,
            sha256_hex: sha256_hex_str,
            oracle_sha256_hex,
            framebuffer_rgba8: out_ldr_rgba8,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volumetric_ssr_scene_and_uniforms_build_cleanly() {
        let scene = build_m7_volumetric_ssr_scene();
        assert!(scene.vertices.len() > 1000);
        assert_eq!(scene.indices.len() % 3, 0);
        assert!(scene.vertices.iter().any(|v| v.pos_emissive[3] > 0.5));
        assert!(scene.vertices.iter().any(|v| v.normal_rough[3] < 0.1));
        let u = default_uniforms(M7_VOL_SSR_WIDTH, M7_VOL_SSR_HEIGHT, &scene);
        assert!(u.cam_pos_near[3] > 0.0);
        assert_eq!(u.occ_min.len(), M7_OCCLUDER_COUNT);
    }

    #[test]
    fn volumetric_ssr_spirv_shaders_emit_valid_headers() {
        for spv in [
            build_m7_vol_ssr_geom_vert_spv(),
            build_m7_vol_ssr_geom_frag_spv(),
            build_m7_ssr_comp_spv(),
            build_m7_vol_fog_comp_spv(),
        ] {
            assert!(spv.len() > 20);
            assert_eq!(spv[0], 0x0723_0203);
            assert_eq!(spv[1], 0x0001_0500);
        }
    }

    #[test]
    fn volumetric_ssr_cpu_oracle_hg_and_aabb_shadow_behave_physically() {
        let scene = build_m7_volumetric_ssr_scene();
        let u = default_uniforms(64, 64, &scene);
        let fwd = hg_phase_cpu(0.95, 0.72);
        let back = hg_phase_cpu(-0.95, 0.72);
        assert!(fwd > back * 10.0);

        let sun = [u.sun_dir_g[0], u.sun_dir_g[1], u.sun_dir_g[2]];
        // Under beam 0 ([-6.5..6.5, 3.65..4.45, -0.35..0.55]) -> occluded
        assert!(ray_aabb_occluded_cpu(
            [0.0, 2.5, 0.5],
            sun,
            &u.occ_min,
            &u.occ_max
        ));
        // Open sky far above beams -> unoccluded
        assert!(!ray_aabb_occluded_cpu(
            [0.0, 6.0, 0.0],
            sun,
            &u.occ_min,
            &u.occ_max
        ));
    }
}
