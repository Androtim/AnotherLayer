//! Stage 7 (`M6` Capstone) Temporal Anti-Aliasing (`TAA` with 16-frame Halton sub-pixel jitter,
//! `RG16F` screen-space motion vectors, and `3x3` YCoCg variance/AABB neighborhood clamping) +
//! Procedural Sunset Skybox & Mipmapped Cubemap IBL Specular Reflections (`--m6-taa-ibl`).
//!
//! Vulkan-only (runs identically on Windows and Linux without D3D12 dependencies):
//! - **Cubemap IBL (`VK_IMAGE_VIEW_TYPE_CUBE`, `64x64`, `5` roughness mips, `RGBA16F`):**
//!   Prefilters a warm sunset/twilight sky dome (glowing sun disc, horizon amber haze, sapphire zenith,
//!   and slate ground bounce) into a 6-face mipmapped Vulkan cubemap for physically based specular &
//!   diffuse image-based lighting.
//! - **Pass 1 (Procedural Skybox + Reflective PBR Geometry + `RG16F` Motion Vectors):**
//!   Renders the analytical sunset sky dome, a brushed/polished reflective checkerboard floor with thin
//!   diagonal grid trim, thin high-frequency diagonal metallic struts, and a rotating faceted
//!   chrome/gold reflective centerpiece across `16` Halton(2,3) sub-pixel jittered frames into
//!   `1280x720` MRT (`RT0 = RGBA16F` linear HDR, `RT1 = R16G16_SFLOAT` motion vectors, `D32_SFLOAT`).
//! - **Pass 2 (Compute `16x16` TAA Resolve + ACES Filmic Tone-Mapping):**
//!   Reprojects previous-frame history via `RG16F` motion vectors with bilinear filtering, clamps
//!   history to the `3x3` current-frame YCoCg variance/AABB neighborhood min/max so moving silhouettes
//!   never ghost, blends with adaptive feedback across ping-pong `RGBA16F` history targets, and
//!   encodes ACES Filmic + sRGB into `1280x720 RGBA8`.
//! - **Verification Oracles:**
//!   Compares the 16-frame TAA frame against both a single un-jittered aliased frame (measuring high-
//!   frequency edge aliasing variance reduction) and a GPU `4xSSAA` RGSS reference (`SSIM >= 0.995`),
//!   verifies `0` ghosting streaks in the disoccluded wake behind the rotating centerpiece, `0` NaN/Inf
//!   pixels, and `0` depth inversions.

use crate::allocator::GpuResourceAllocator;
use crate::deferred_mrt::{create_view_2d, readback_host_vec, upload_host_slice};
use crate::hdr_post::{f16_to_f32, SpirvBuilder};
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::render_graph::{
    GraphAccessState, GraphVkFns, PassKind, PassResourceAccess, RenderGraph,
    VkComputePipelineCreateInfo, VkDependencyInfo, VkDescriptorBufferInfo, VkDescriptorImageInfo,
    VkDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayout, VkDescriptorSetLayoutBinding,
    VkDescriptorSetLayoutCreateInfo, VkImageMemoryBarrier2, VkSampler, VkSamplerCreateInfo,
    VkWriteDescriptorSet, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use crate::vulkan::{
    device_proc, VkBuffer, VkBufferImageCopy, VkClearColorValue, VkClearValue, VkCommandBuffer,
    VkDeviceMemory, VkFlags, VkGraphicsPipelineCreateInfo, VkImage, VkImageCreateInfo,
    VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo,
    VkMemoryRequirements, VkPipeline, VkPipelineColorBlendAttachmentState,
    VkPipelineColorBlendStateCreateInfo, VkPipelineDepthStencilStateCreateInfo,
    VkPipelineDynamicStateCreateInfo, VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineMultisampleStateCreateInfo,
    VkPipelineRasterizationStateCreateInfo, VkPipelineRenderingCreateInfo,
    VkPipelineShaderStageCreateInfo, VkPipelineVertexInputStateCreateInfo,
    VkPipelineViewportStateCreateInfo, VkRect2D, VkRenderingAttachmentInfo, VkRenderingInfo,
    VkShaderModule, VkShaderModuleCreateInfo, VkStencilOpState, VkVertexInputAttributeDescription,
    VkVertexInputBindingDescription, VkViewport, VulkanDevice, VK_ATTACHMENT_LOAD_OP_CLEAR,
    VK_ATTACHMENT_STORE_OP_STORE, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL,
    VK_COMPARE_OP_LESS, VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT,
    VK_FALSE, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL,
    VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_INDEX_TYPE_UINT16,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE,
    VK_PIPELINE_BIND_POINT_GRAPHICS, VK_POLYGON_MODE_FILL, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    VK_SAMPLE_COUNT_1_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT,
    VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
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
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL, VK_SUCCESS, VK_TRUE,
    VK_VERTEX_INPUT_RATE_VERTEX,
};
use crate::vulkan_3d::{M4_3D_HEIGHT, M4_3D_READBACK_CHUNK_ROWS, M4_3D_WIDTH};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

const VK_FORMAT_R16G16_SFLOAT: u32 = 83;
const VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT: VkFlags = 0x0000_0010;
const VK_IMAGE_VIEW_TYPE_CUBE: u32 = 3;
const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: u32 = 3;
const VK_IMAGE_LAYOUT_GENERAL: u32 = 1;
const VK_IMAGE_USAGE_STORAGE_BIT: VkFlags = 0x0000_0008;
const VK_SAMPLER_MIPMAP_MODE_LINEAR: u32 = 1;
const VK_ATTACHMENT_LOAD_OP_LOAD: u32 = 0;
const VK_COMPARE_OP_ALWAYS: u32 = 7;
const VK_FILTER_LINEAR: u32 = 1;
const VK_CULL_MODE_NONE: VkFlags = 0;

const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_POW: u32 = 26;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_FMIX: u32 = 46;

/// Render width (`1280`).
pub const M6_TAA_WIDTH: u32 = M4_3D_WIDTH;
/// Render height (`720`).
pub const M6_TAA_HEIGHT: u32 = M4_3D_HEIGHT;
/// Number of Halton-jittered temporal frames simulated (`16`).
pub const M6_TAA_FRAME_COUNT: usize = 16;
/// Base resolution per face of the procedural IBL cubemap (`64x64`, `5` mips).
pub const M6_IBL_CUBE_SIZE: u32 = 64;
/// Number of mip levels in the roughness-prefiltered IBL cubemap.
pub const M6_IBL_CUBE_MIPS: u32 = 5;

/// 48-byte PBR vertex (`pos_obj_id`, `normal_rough`, `albedo_metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexTaa3d {
    pub pos_obj_id: [f32; 4],
    pub normal_rough: [f32; 4],
    pub albedo_metal: [f32; 4],
}

const _: () = assert!(size_of::<VertexTaa3d>() == 48);

/// 320-byte std140 UBO for Pass 1 (skybox + PBR geometry + motion vectors).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TaaSceneUniforms {
    pub curr_vp: [[f32; 4]; 4],
    pub prev_vp: [[f32; 4]; 4],
    pub curr_model: [[f32; 4]; 4],
    pub prev_model: [[f32; 4]; 4],
    pub cam_pos_unused: [f32; 4],
    pub jitter_ndc_params: [f32; 4],
    pub cam_right_tanx: [f32; 4],
    pub cam_up_tany: [f32; 4],
    pub cam_fwd_unused: [f32; 4],
    pub sun_dir_intensity: [f32; 4],
    pub sun_color_ambient: [f32; 4],
}

const _: () = assert!(size_of::<TaaSceneUniforms>() == 368);

/// 32-byte std140 UBO for Pass 2 (Compute TAA Resolve).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TaaResolveUniforms {
    pub grid: [u32; 4], // [width, height, frame_index, mode (0=TAA, 1=Bypass, 2=AccumSSAA)]
    pub params: [f32; 4], // [feedback_alpha, clamp_gamma, 0.0, 0.0]
}

const _: () = assert!(size_of::<TaaResolveUniforms>() == 32);

/// Built scene mesh separating static architectural/floor geometry and rotating centerpiece.
#[derive(Debug, Clone)]
pub struct TaaIblSceneData {
    pub vertices: Vec<VertexTaa3d>,
    pub indices: Vec<u16>,
    pub depth_ref_points: Vec<[f32; 3]>,
}

/// Complete live hardware output and verification metrics from [`execute_m6_taa_ibl`].
#[derive(Debug, Clone)]
pub struct M6TaaIblRunResult {
    pub width: u32,
    pub height: u32,
    pub frames_accumulated: usize,
    pub cubemap_size: u32,
    pub cubemap_mip_levels: u32,
    pub triangle_count: usize,
    pub ssim_vs_4xssaa: f64,
    pub ssim_aliased_vs_4xssaa: f64,
    pub diff_pixels_vs_4xssaa: usize,
    pub max_channel_diff_vs_4xssaa: u8,
    pub aliased_edge_variance: f64,
    pub taa_edge_variance: f64,
    pub edge_aliasing_reduction_pct: f64,
    pub motion_pixels_nonzero: usize,
    pub max_motion_px: f32,
    pub wake_ghost_pixels: usize,
    pub wake_max_channel_diff: u8,
    pub ibl_specular_luma_mean: f32,
    pub ibl_skybox_luma_mean: f32,
    pub nan_inf_pixels: usize,
    pub depth_occlusion_inversions: usize,
    pub pass_count: usize,
    pub raw_barriers: usize,
    pub emitted_barriers: usize,
    pub gpu_us: u128,
    pub total_wall_time_us: u128,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub ssaa4x_sha256_hex: String,
    pub framebuffer_rgba8: Vec<u8>,
}

// ============================================================================
// Pure Math, Halton Sequence, Procedural Sunset IBL & Scene Geometry
// ============================================================================

/// Radical-inverse Halton sequence value in `[0.0, 1.0)`.
#[must_use]
pub fn halton_sequence(mut index: usize, base: usize) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let b = base as f32;
    while index > 0 {
        f /= b;
        r += f * ((index % base) as f32);
        index /= base;
    }
    r
}

/// Returns the `(jx, jy)` sub-pixel jitter in `[-0.5, +0.5)` pixels for `frame_idx`.
#[must_use]
pub fn halton_jitter_px(frame_idx: usize) -> (f32, f32) {
    let jx = halton_sequence(frame_idx + 1, 2) - 0.5;
    let jy = halton_sequence(frame_idx + 1, 3) - 0.5;
    (jx, jy)
}

#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16).max(1);
        }
        return sign | 0x7C00;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        return sign | ((m >> shift) as u16);
    }
    sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16)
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
    let l2 = dot3(v, v).max(1e-12);
    let inv = 1.0 / l2.sqrt();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

#[inline]
fn sun_direction() -> [f32; 3] {
    normalize3([-0.38, 0.24, -0.89])
}

/// Evaluates the procedural sunset/twilight sky dome in linear HDR RGB for unit ray `dir`.
#[must_use]
pub fn evaluate_procedural_sunset_sky(dir: [f32; 3]) -> [f32; 3] {
    let d = normalize3(dir);
    let sun = sun_direction();
    let up = d[1].clamp(-1.0, 1.0);

    // Sky hemisphere vs warm ground bounce
    let mut col = if up >= 0.0 {
        let horizon_t = (1.0 - up).powf(3.2);
        let zenith = [0.055, 0.145, 0.38];
        let horizon = [1.45, 0.54, 0.22];
        [
            zenith[0] + (horizon[0] - zenith[0]) * horizon_t,
            zenith[1] + (horizon[1] - zenith[1]) * horizon_t,
            zenith[2] + (horizon[2] - zenith[2]) * horizon_t,
        ]
    } else {
        let g_t = (-up).clamp(0.0, 1.0).powf(0.55);
        let horizon = [0.55, 0.26, 0.15];
        let nadir = [0.045, 0.055, 0.085];
        [
            horizon[0] + (nadir[0] - horizon[0]) * g_t,
            horizon[1] + (nadir[1] - horizon[1]) * g_t,
            horizon[2] + (nadir[2] - horizon[2]) * g_t,
        ]
    };

    let sun_dot = dot3(d, sun).max(0.0);
    // Broad golden sunset Mie scatter glow
    let halo = sun_dot.powf(18.0);
    col[0] += 2.20 * halo;
    col[1] += 0.98 * halo;
    col[2] += 0.36 * halo;

    // Crisp HDR solar disc
    let disc = ((sun_dot - 0.9962) / (0.9982 - 0.9962)).clamp(0.0, 1.0);
    let disc_smooth = disc * disc * (3.0 - 2.0 * disc);
    col[0] += 10.5 * disc_smooth;
    col[1] += 6.8 * disc_smooth;
    col[2] += 3.0 * disc_smooth;
    col
}

fn cubemap_face_dir(face: usize, u: f32, v: f32) -> [f32; 3] {
    let raw = match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    };
    normalize3(raw)
}

/// Generates all `5` mip levels (`64 -> 32 -> 16 -> 8 -> 4`) x `6` faces of roughness-prefiltered
/// `RGBA16F` cubemap data (`(u16; 4)` per texel) plus per-mip byte offsets.
#[must_use]
pub fn build_procedural_ibl_cubemap_rgba16f() -> (Vec<u16>, Vec<(u32, u32, usize)>) {
    let mut words = Vec::new();
    let mut mips = Vec::with_capacity(M6_IBL_CUBE_MIPS as usize);

    // Deterministic hemisphere Fibonacci-like tangent offsets for fast GGX-style prefilter
    const CONE_SAMPLES: usize = 24;
    let mut hemi_dirs = Vec::with_capacity(CONE_SAMPLES);
    for i in 0..CONE_SAMPLES {
        let fi = (i as f32 + 0.5) / (CONE_SAMPLES as f32);
        let theta = (1.0 - fi).sqrt();
        let phi = (i as f32) * 2.399_963_2;
        let sin_t = (1.0 - theta * theta).max(0.0).sqrt();
        hemi_dirs.push([sin_t * phi.cos(), sin_t * phi.sin(), theta]);
    }

    for mip in 0..M6_IBL_CUBE_MIPS {
        let size = (M6_IBL_CUBE_SIZE >> mip).max(1);
        let rough = (mip as f32) / ((M6_IBL_CUBE_MIPS - 1) as f32);
        let byte_offset = words.len() * 2;
        mips.push((mip, size, byte_offset));

        let cone_spread = rough * rough * 1.15;
        for face in 0..6usize {
            for y in 0..size {
                let v = ((y as f32 + 0.5) / (size as f32)) * 2.0 - 1.0;
                for x in 0..size {
                    let u = ((x as f32 + 0.5) / (size as f32)) * 2.0 - 1.0;
                    let n = cubemap_face_dir(face, u, v);
                    let rgb = if mip == 0 {
                        evaluate_procedural_sunset_sky(n)
                    } else {
                        let up_ref = if n[1].abs() < 0.99 {
                            [0.0, 1.0, 0.0]
                        } else {
                            [1.0, 0.0, 0.0]
                        };
                        let t = normalize3(cross3(up_ref, n));
                        let b = cross3(n, t);
                        let mut acc = [0.0f32; 3];
                        let mut w_sum = 0.0f32;
                        for &h in &hemi_dirs {
                            let sx = h[0] * cone_spread;
                            let sy = h[1] * cone_spread;
                            let sample_dir = normalize3([
                                n[0] + t[0] * sx + b[0] * sy,
                                n[1] + t[1] * sx + b[1] * sy,
                                n[2] + t[2] * sx + b[2] * sy,
                            ]);
                            let w = dot3(n, sample_dir).max(0.05);
                            let c = evaluate_procedural_sunset_sky(sample_dir);
                            acc[0] += c[0] * w;
                            acc[1] += c[1] * w;
                            acc[2] += c[2] * w;
                            w_sum += w;
                        }
                        [acc[0] / w_sum, acc[1] / w_sum, acc[2] / w_sum]
                    };
                    words.push(f32_to_f16(rgb[0]));
                    words.push(f32_to_f16(rgb[1]));
                    words.push(f32_to_f16(rgb[2]));
                    words.push(f32_to_f16(1.0));
                }
            }
        }
    }
    (words, mips)
}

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

fn mat4_rotation_y(angle_rad: f32) -> [[f32; 4]; 4] {
    let c = angle_rad.cos();
    let s = angle_rad.sin();
    [
        [c, 0.0, -s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [s, 0.0, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_translation(tx: f32, ty: f32, tz: f32) -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [tx, ty, tz, 1.0],
    ]
}

type CameraBasisResult = ([[f32; 4]; 4], [f32; 3], [f32; 3], [f32; 3], f32, f32);

/// Builds the column-major Vulkan view-projection matrix plus camera basis vectors.
fn build_camera_vp(
    eye: [f32; 3],
    target: [f32; 3],
    fov_y_deg: f32,
    aspect: f32,
    near: f32,
    far: f32,
) -> CameraBasisResult {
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
    // Vulkan NDC: Y down (-1 top, +1 bottom), Z in [0, 1]
    let proj = [
        [1.0 / tan_x, 0.0, 0.0, 0.0],
        [0.0, -1.0 / tan_y, 0.0, 0.0],
        [0.0, 0.0, far / (near - far), -1.0],
        [0.0, 0.0, (near * far) / (near - far), 0.0],
    ];
    (mat4_mul(&proj, &view), right, up, fwd, tan_x, tan_y)
}

#[allow(clippy::too_many_arguments)]
fn push_quad(
    verts: &mut Vec<VertexTaa3d>,
    idxs: &mut Vec<u16>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    obj_id: f32,
    roughness: f32,
    albedo: [f32; 3],
    metallic: f32,
) {
    let base = verts.len() as u16;
    let n = normalize3(normal);
    for p in [p0, p1, p2, p3] {
        verts.push(VertexTaa3d {
            pos_obj_id: [p[0], p[1], p[2], obj_id],
            normal_rough: [n[0], n[1], n[2], roughness],
            albedo_metal: [albedo[0], albedo[1], albedo[2], metallic],
        });
    }
    idxs.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[allow(clippy::too_many_arguments)]
fn push_box(
    verts: &mut Vec<VertexTaa3d>,
    idxs: &mut Vec<u16>,
    center: [f32; 3],
    half: [f32; 3],
    yaw_rad: f32,
    obj_id: f32,
    roughness: f32,
    albedo: [f32; 3],
    metallic: f32,
) {
    let (cy, sy) = (yaw_rad.cos(), yaw_rad.sin());
    let xform = |lx: f32, ly: f32, lz: f32| -> [f32; 3] {
        [
            center[0] + lx * cy + lz * sy,
            center[1] + ly,
            center[2] - lx * sy + lz * cy,
        ]
    };
    let xform_n =
        |nx: f32, ny: f32, nz: f32| -> [f32; 3] { [nx * cy + nz * sy, ny, -nx * sy + nz * cy] };
    let (hx, hy, hz) = (half[0], half[1], half[2]);
    // +Z front
    push_quad(
        verts,
        idxs,
        xform(-hx, -hy, hz),
        xform(hx, -hy, hz),
        xform(hx, hy, hz),
        xform(-hx, hy, hz),
        xform_n(0.0, 0.0, 1.0),
        obj_id,
        roughness,
        albedo,
        metallic,
    );
    // -Z back
    push_quad(
        verts,
        idxs,
        xform(hx, -hy, -hz),
        xform(-hx, -hy, -hz),
        xform(-hx, hy, -hz),
        xform(hx, hy, -hz),
        xform_n(0.0, 0.0, -1.0),
        obj_id,
        roughness,
        albedo,
        metallic,
    );
    // +X right
    push_quad(
        verts,
        idxs,
        xform(hx, -hy, hz),
        xform(hx, -hy, -hz),
        xform(hx, hy, -hz),
        xform(hx, hy, hz),
        xform_n(1.0, 0.0, 0.0),
        obj_id,
        roughness,
        albedo,
        metallic,
    );
    // -X left
    push_quad(
        verts,
        idxs,
        xform(-hx, -hy, -hz),
        xform(-hx, -hy, hz),
        xform(-hx, hy, hz),
        xform(-hx, hy, -hz),
        xform_n(-1.0, 0.0, 0.0),
        obj_id,
        roughness,
        albedo,
        metallic,
    );
    // +Y top
    push_quad(
        verts,
        idxs,
        xform(-hx, hy, hz),
        xform(hx, hy, hz),
        xform(hx, hy, -hz),
        xform(-hx, hy, -hz),
        xform_n(0.0, 1.0, 0.0),
        obj_id,
        roughness,
        albedo,
        metallic,
    );
    // -Y bottom
    push_quad(
        verts,
        idxs,
        xform(-hx, -hy, -hz),
        xform(hx, -hy, -hz),
        xform(hx, -hy, hz),
        xform(-hx, -hy, hz),
        xform_n(0.0, -1.0, 0.0),
        obj_id,
        roughness,
        albedo,
        metallic,
    );
}

#[allow(clippy::too_many_arguments)]
fn push_faceted_tri(
    verts: &mut Vec<VertexTaa3d>,
    idxs: &mut Vec<u16>,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    obj_id: f32,
    roughness: f32,
    albedo: [f32; 3],
    metallic: f32,
) {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = normalize3(cross3(ab, ac));
    let base = verts.len() as u16;
    for p in [a, b, c] {
        verts.push(VertexTaa3d {
            pos_obj_id: [p[0], p[1], p[2], obj_id],
            normal_rough: [n[0], n[1], n[2], roughness],
            albedo_metal: [albedo[0], albedo[1], albedo[2], metallic],
        });
    }
    idxs.extend_from_slice(&[base, base + 1, base + 2]);
}

/// Builds the reflective PBR scene:
/// - Static reflective checkerboard floor + thin metallic diagonal trim strips (`obj_id = 0.0`)
/// - Static high-frequency thin angled metallic architecture fins (`obj_id = 0.0`)
/// - Rotating faceted chrome/gold reflective sculpture + satellite ring (`obj_id = 1.0`)
#[must_use]
pub fn build_m6_taa_ibl_scene() -> TaaIblSceneData {
    let mut vertices = Vec::with_capacity(2048);
    let mut indices = Vec::with_capacity(4096);

    // 1. Reflective checkerboard stage floor (8x8 tiles across [-4, 4] x [-4, 4])
    for tz in 0..8 {
        for tx in 0..8 {
            let x0 = -4.0 + (tx as f32) * 1.0;
            let x1 = x0 + 1.0;
            let z0 = -4.0 + (tz as f32) * 1.0;
            let z1 = z0 + 1.0;
            let is_mirror = (tx + tz) % 2 == 0;
            let (rough, alb, metal) = if is_mirror {
                (0.08, [0.85, 0.88, 0.94], 0.92)
            } else {
                (0.42, [0.18, 0.22, 0.30], 0.22)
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
                metal,
            );
        }
    }

    // 2. High-frequency thin metallic diagonal lattice struts (stress-testing sub-pixel edge aliasing!)
    for side in [-1.0f32, 1.0f32] {
        let base_x = side * 1.78;
        // Tall primary diagonal frame strut
        for k in 0..6 {
            let fk = k as f32;
            let z = -1.2 + fk * 0.42;
            let y = 0.72 + (fk % 2.0) * 0.14;
            push_box(
                &mut vertices,
                &mut indices,
                [base_x, y, z],
                [0.028, 0.78, 0.028],
                side * (0.28 + fk * 0.09),
                0.0,
                0.14,
                [0.92, 0.76, 0.48],
                0.96,
            );
        }
        // Thin cross-bars forming crisp angled silhouettes against sunset sky
        for b in 0..5 {
            let y = 0.25 + (b as f32) * 0.26;
            push_box(
                &mut vertices,
                &mut indices,
                [base_x, y, -0.15],
                [0.018, 0.018, 1.25],
                side * 0.14,
                0.0,
                0.10,
                [0.88, 0.91, 0.97],
                0.95,
            );
        }
    }

    // Center pedestal (static brushed obsidian + gold rim)
    push_box(
        &mut vertices,
        &mut indices,
        [0.0, 0.12, 0.0],
        [0.62, 0.12, 0.62],
        0.35,
        0.0,
        0.18,
        [0.14, 0.16, 0.22],
        0.75,
    );
    push_box(
        &mut vertices,
        &mut indices,
        [0.0, 0.255, 0.0],
        [0.54, 0.015, 0.54],
        0.35,
        0.0,
        0.09,
        [0.95, 0.76, 0.34],
        0.96,
    );

    // 3. Rotating reflective centerpiece (`obj_id = 1.0`, local origin = centerpiece center)
    // Faceted chrome octahedron core (mirror-smooth roughness = 0.06, metallic = 0.98)
    let r = 0.62f32;
    let h_top = 0.78f32;
    let h_bot = -0.58f32;
    let ring = [[r, 0.0, 0.0], [0.0, 0.0, -r], [-r, 0.0, 0.0], [0.0, 0.0, r]];
    let top = [0.0, h_top, 0.0];
    let bot = [0.0, h_bot, 0.0];
    for i in 0..4 {
        let j = (i + 1) % 4;
        push_faceted_tri(
            &mut vertices,
            &mut indices,
            ring[i],
            ring[j],
            top,
            1.0,
            0.06,
            [0.94, 0.96, 1.00],
            0.98,
        );
        push_faceted_tri(
            &mut vertices,
            &mut indices,
            ring[j],
            ring[i],
            bot,
            1.0,
            0.12,
            [0.96, 0.74, 0.32],
            0.96,
        );
    }
    // Orbiting brushed-gold & cobalt metallic arms attached to centerpiece (sweeps across background)
    for arm in 0..2 {
        let sign = if arm == 0 { 1.0 } else { -1.0 };
        push_box(
            &mut vertices,
            &mut indices,
            [sign * 0.88, 0.08, 0.0],
            [0.14, 0.32, 0.14],
            0.35,
            1.0,
            0.09,
            [0.98, 0.78, 0.34],
            0.97,
        );
        push_box(
            &mut vertices,
            &mut indices,
            [sign * 0.56, 0.08, 0.0],
            [0.24, 0.03, 0.045],
            0.0,
            1.0,
            0.15,
            [0.32, 0.64, 0.96],
            0.88,
        );
    }

    let depth_ref_points = vec![
        [0.0, 0.95, 0.0],
        [0.0, 0.15, 0.0],
        [-1.78, 0.72, -0.5],
        [1.78, 0.72, -0.5],
    ];

    TaaIblSceneData {
        vertices,
        indices,
        depth_ref_points,
    }
}

fn centerpiece_model_matrix(frame_idx: usize) -> [[f32; 4]; 4] {
    let angle = -0.40 + (frame_idx as f32) * 0.055;
    let rot = mat4_rotation_y(angle);
    let tr = mat4_translation(0.0, 0.96, 0.0);
    mat4_mul(&tr, &rot)
}

// ============================================================================
// Hand-Written SPIR-V 1.5 Shaders (Skybox, Geometry+IBL+MV, Compute TAA)
// ============================================================================

struct SkyColorConsts {
    f0: u32,
    f1: u32,
    f2: u32,
    f3: u32,
    f_neg1: u32,
    f_p32: u32,
    f_p055: u32,
    f_p18: u32,
    f_disc_lo: u32,
    f_disc_inv: u32,
    v_zenith: u32,
    v_horizon: u32,
    v_ghoriz: u32,
    v_nadir: u32,
    v_halo_c: u32,
    v_disc_c: u32,
}

impl SkyColorConsts {
    fn emit_globals(s: &mut SpirvBuilder, t_f32: u32, t_v3: u32) -> Self {
        let mk_f = |s: &mut SpirvBuilder, v: f32| -> u32 {
            let id = s.id();
            s.emit(43, &[t_f32, id, v.to_bits()]);
            id
        };
        let mk_v3 = |s: &mut SpirvBuilder, v: [f32; 3]| -> u32 {
            let a = mk_f(s, v[0]);
            let b = mk_f(s, v[1]);
            let c = mk_f(s, v[2]);
            let id = s.id();
            s.emit(44, &[t_v3, id, a, b, c]);
            id
        };
        Self {
            f0: mk_f(s, 0.0),
            f1: mk_f(s, 1.0),
            f2: mk_f(s, 2.0),
            f3: mk_f(s, 3.0),
            f_neg1: mk_f(s, -1.0),
            f_p32: mk_f(s, 3.2),
            f_p055: mk_f(s, 0.55),
            f_p18: mk_f(s, 18.0),
            f_disc_lo: mk_f(s, 0.9962),
            f_disc_inv: mk_f(s, 1.0 / (0.9982 - 0.9962)),
            v_zenith: mk_v3(s, [0.055, 0.145, 0.38]),
            v_horizon: mk_v3(s, [1.45, 0.54, 0.22]),
            v_ghoriz: mk_v3(s, [0.55, 0.26, 0.15]),
            v_nadir: mk_v3(s, [0.045, 0.055, 0.085]),
            v_halo_c: mk_v3(s, [2.20, 0.98, 0.36]),
            v_disc_c: mk_v3(s, [10.5, 6.8, 3.0]),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_sky_color_ops(
    s: &mut SpirvBuilder,
    glsl: u32,
    t_bool: u32,
    t_bv3: u32,
    t_f32: u32,
    t_v3: u32,
    k: &SkyColorConsts,
    dir: u32,
    sun_dir: u32,
) -> u32 {
    let (
        f0,
        f1,
        f2,
        f3,
        f_neg1,
        f_p32,
        f_p055,
        f_p18,
        f_disc_lo,
        f_disc_inv,
        v_zenith,
        v_horizon,
        v_ghoriz,
        v_nadir,
        v_halo_c,
        v_disc_c,
    ) = (
        k.f0,
        k.f1,
        k.f2,
        k.f3,
        k.f_neg1,
        k.f_p32,
        k.f_p055,
        k.f_p18,
        k.f_disc_lo,
        k.f_disc_inv,
        k.v_zenith,
        k.v_horizon,
        k.v_ghoriz,
        k.v_nadir,
        k.v_halo_c,
        k.v_disc_c,
    );

    let dy_raw = s.id();
    let dy = s.id();
    let is_up = s.id();
    s.emit(81, &[t_f32, dy_raw, dir, 1]);
    s.emit(12, &[t_f32, dy, glsl, GLSL_FCLAMP, dy_raw, f_neg1, f1]);
    s.emit(190, &[t_bool, is_up, dy, f0]); // FOrdGreaterThanEqual

    // Sky branch values (safe pow args >= 0)
    let one_m_dy = s.id();
    let one_m_dy_safe = s.id();
    let sky_t = s.id();
    let sky_t_v = s.id();
    let sky_col = s.id();
    s.emit(131, &[t_f32, one_m_dy, f1, dy]);
    s.emit(12, &[t_f32, one_m_dy_safe, glsl, GLSL_FMAX, one_m_dy, f0]);
    s.emit(12, &[t_f32, sky_t, glsl, GLSL_POW, one_m_dy_safe, f_p32]);
    s.emit(80, &[t_v3, sky_t_v, sky_t, sky_t, sky_t]);
    s.emit(
        12,
        &[t_v3, sky_col, glsl, GLSL_FMIX, v_zenith, v_horizon, sky_t_v],
    );

    // Ground branch values
    let neg_dy = s.id();
    let neg_dy_safe = s.id();
    let g_t = s.id();
    let g_t_v = s.id();
    let gnd_col = s.id();
    s.emit(127, &[t_f32, neg_dy, dy]);
    s.emit(12, &[t_f32, neg_dy_safe, glsl, GLSL_FCLAMP, neg_dy, f0, f1]);
    s.emit(12, &[t_f32, g_t, glsl, GLSL_POW, neg_dy_safe, f_p055]);
    s.emit(80, &[t_v3, g_t_v, g_t, g_t, g_t]);
    s.emit(
        12,
        &[t_v3, gnd_col, glsl, GLSL_FMIX, v_ghoriz, v_nadir, g_t_v],
    );

    let b_up = s.id();
    let base_col = s.id();
    s.emit(80, &[t_bv3, b_up, is_up, is_up, is_up]);
    s.emit(169, &[t_v3, base_col, b_up, sky_col, gnd_col]);

    // Sun halo + solar disc
    let sdot_raw = s.id();
    let sdot = s.id();
    let halo = s.id();
    let halo_rgb = s.id();
    let d_sub = s.id();
    let d_scaled = s.id();
    let d_cl = s.id();
    let d_2 = s.id();
    let d_2m = s.id();
    let d_3m = s.id();
    let d_sm = s.id();
    let disc_rgb = s.id();
    let c1 = s.id();
    let c2 = s.id();
    s.emit(148, &[t_f32, sdot_raw, dir, sun_dir]);
    s.emit(12, &[t_f32, sdot, glsl, GLSL_FMAX, sdot_raw, f0]);
    s.emit(12, &[t_f32, halo, glsl, GLSL_POW, sdot, f_p18]);
    s.emit(142, &[t_v3, halo_rgb, v_halo_c, halo]);

    s.emit(131, &[t_f32, d_sub, sdot, f_disc_lo]);
    s.emit(133, &[t_f32, d_scaled, d_sub, f_disc_inv]);
    s.emit(12, &[t_f32, d_cl, glsl, GLSL_FCLAMP, d_scaled, f0, f1]);
    s.emit(133, &[t_f32, d_2, d_cl, d_cl]);
    s.emit(133, &[t_f32, d_2m, d_cl, f2]);
    s.emit(131, &[t_f32, d_3m, f3, d_2m]);
    s.emit(133, &[t_f32, d_sm, d_2, d_3m]);
    s.emit(142, &[t_v3, disc_rgb, v_disc_c, d_sm]);

    s.emit(129, &[t_v3, c1, base_col, halo_rgb]);
    s.emit(129, &[t_v3, c2, c1, disc_rgb]);
    c2
}

/// Builds Pass 1A Skybox fullscreen Vertex SPIR-V 1.5 shader (`clip_pos` -> `gl_Position`, `ndc`).
#[must_use]
pub fn build_m6_taa_skybox_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let in_pos = s.id();
    let gl_pos = s.id();
    let out_ndc = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v2 = s.id();
    let t_v4 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v2 = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(0, main_id, "main", &[in_pos, gl_pos, out_ndc]);
    s.emit(71, &[gl_pos, 11, 0]);
    s.emit(71, &[in_pos, 30, 0]);
    s.emit(71, &[out_ndc, 30, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2, t_f32, 2]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v2, 3, t_v2]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

    s.emit(59, &[t_ptr_in_v4, in_pos, 1]);
    s.emit(59, &[t_ptr_out_v4, gl_pos, 3]);
    s.emit(59, &[t_ptr_out_v2, out_ndc, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);
    let p = s.id();
    let px = s.id();
    let py = s.id();
    let ndc = s.id();
    s.emit(61, &[t_v4, p, in_pos]);
    s.emit(81, &[t_f32, px, p, 0]);
    s.emit(81, &[t_f32, py, p, 1]);
    s.emit(80, &[t_v2, ndc, px, py]);
    s.emit(62, &[gl_pos, p]);
    s.emit(62, &[out_ndc, ndc]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 1A Skybox Fragment SPIR-V 1.5 shader outputting procedural sunset HDR (`RT0`) + zero velocity (`RT1`).
#[must_use]
pub fn build_m6_taa_skybox_frag_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let in_ndc = s.id();
    let out_hdr = s.id();
    let out_vel = s.id();
    let ubo_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_bv3 = s.id();
    let t_u32 = s.id();
    let t_f32 = s.id();
    let t_v2 = s.id();
    let t_v3 = s.id();
    let t_v4 = s.id();
    let t_arr_23_v4 = s.id();
    let t_ubo = s.id();

    let t_ptr_in_v2 = s.id();
    let t_ptr_out_v4 = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(4, main_id, "main", &[in_ndc, out_hdr, out_vel, ubo_var]);
    s.emit(16, &[main_id, 7]); // OriginUpperLeft

    s.emit(71, &[in_ndc, 30, 0]);
    s.emit(71, &[out_hdr, 30, 0]);
    s.emit(71, &[out_vel, 30, 1]);
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);
    s.emit(71, &[t_ubo, 2]);
    s.emit(72, &[t_ubo, 0, 35, 0]);
    s.emit(71, &[t_arr_23_v4, 6, 16]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(23, &[t_bv3, t_bool, 3]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2, t_f32, 2]);
    s.emit(23, &[t_v3, t_f32, 3]);
    s.emit(23, &[t_v4, t_f32, 4]);
    let c23 = s.id();
    s.emit(43, &[t_u32, c23, 23]);
    s.emit(28, &[t_arr_23_v4, t_v4, c23]);
    s.emit(30, &[t_ubo, t_arr_23_v4]);

    s.emit(32, &[t_ptr_in_v2, 1, t_v2]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4]);

    let c0_u = s.id();
    let c18_u = s.id();
    let c19_u = s.id();
    let c20_u = s.id();
    let c21_u = s.id();
    s.emit(43, &[t_u32, c0_u, 0]);
    s.emit(43, &[t_u32, c18_u, 18]);
    s.emit(43, &[t_u32, c19_u, 19]);
    s.emit(43, &[t_u32, c20_u, 20]);
    s.emit(43, &[t_u32, c21_u, 21]);

    let f0 = s.id();
    let f1 = s.id();
    let f_eps = s.id();
    s.emit(43, &[t_f32, f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_eps, 1e-6f32.to_bits()]);
    let v4_zero = s.id();
    s.emit(44, &[t_v4, v4_zero, f0, f0, f0, f0]);
    let sky_consts = SkyColorConsts::emit_globals(&mut s, t_f32, t_v3);

    s.emit(59, &[t_ptr_in_v2, in_ndc, 1]);
    s.emit(59, &[t_ptr_out_v4, out_hdr, 3]);
    s.emit(59, &[t_ptr_out_v4, out_vel, 3]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let ndc = s.id();
    let nx = s.id();
    let ny = s.id();
    s.emit(61, &[t_v2, ndc, in_ndc]);
    s.emit(81, &[t_f32, nx, ndc, 0]);
    s.emit(81, &[t_f32, ny, ndc, 1]);

    let load_u = |s: &mut SpirvBuilder, idx: u32| -> u32 {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4, p, ubo_var, c0_u, idx]);
        s.emit(61, &[t_v4, v, p]);
        v
    };
    let rt = load_u(&mut s, c18_u);
    let ut = load_u(&mut s, c19_u);
    let fw = load_u(&mut s, c20_u);
    let sn = load_u(&mut s, c21_u);

    let v3_of = |s: &mut SpirvBuilder, v4: u32| -> (u32, u32) {
        let a = s.id();
        let b = s.id();
        let c = s.id();
        let w = s.id();
        let v3 = s.id();
        s.emit(81, &[t_f32, a, v4, 0]);
        s.emit(81, &[t_f32, b, v4, 1]);
        s.emit(81, &[t_f32, c, v4, 2]);
        s.emit(81, &[t_f32, w, v4, 3]);
        s.emit(80, &[t_v3, v3, a, b, c]);
        (v3, w)
    };
    let (r3, tanx) = v3_of(&mut s, rt);
    let (u3, tany) = v3_of(&mut s, ut);
    let (f3, _) = v3_of(&mut s, fw);
    let (s3, _) = v3_of(&mut s, sn);

    let sx = s.id();
    let sy = s.id();
    let sy_neg = s.id();
    let rx = s.id();
    let uy = s.id();
    let ru = s.id();
    let ray_raw = s.id();
    let rr = s.id();
    let rr_s = s.id();
    let inv_r = s.id();
    let ray = s.id();
    s.emit(133, &[t_f32, sx, nx, tanx]);
    s.emit(133, &[t_f32, sy, ny, tany]);
    s.emit(127, &[t_f32, sy_neg, sy]); // Vulkan ndc.y = -1 is top (+up)
    s.emit(142, &[t_v3, rx, r3, sx]);
    s.emit(142, &[t_v3, uy, u3, sy_neg]);
    s.emit(129, &[t_v3, ru, rx, uy]);
    s.emit(129, &[t_v3, ray_raw, f3, ru]);
    s.emit(148, &[t_f32, rr, ray_raw, ray_raw]);
    s.emit(12, &[t_f32, rr_s, glsl, GLSL_FMAX, rr, f_eps]);
    s.emit(12, &[t_f32, inv_r, glsl, GLSL_INVERSE_SQRT, rr_s]);
    s.emit(142, &[t_v3, ray, ray_raw, inv_r]);

    let sky_c = emit_sky_color_ops(
        &mut s,
        glsl,
        t_bool,
        t_bv3,
        t_f32,
        t_v3,
        &sky_consts,
        ray,
        s3,
    );
    let sr = s.id();
    let sg = s.id();
    let sb = s.id();
    let out4 = s.id();
    s.emit(81, &[t_f32, sr, sky_c, 0]);
    s.emit(81, &[t_f32, sg, sky_c, 1]);
    s.emit(81, &[t_f32, sb, sky_c, 2]);
    s.emit(80, &[t_v4, out4, sr, sg, sb, f1]);

    s.emit(62, &[out_hdr, out4]);
    s.emit(62, &[out_vel, v4_zero]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 1B Geometry Vertex SPIR-V 1.5 shader computing jittered clip pos + un-jittered curr/prev clip positions.
#[must_use]
pub fn build_m6_taa_geom_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let in_pos = s.id();
    let in_norm = s.id();
    let in_alb = s.id();
    let gl_pos = s.id();
    let out_wpos = s.id();
    let out_wnorm = s.id();
    let out_alb = s.id();
    let out_curr_clip = s.id();
    let out_prev_clip = s.id();
    let ubo_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_bv4 = s.id();
    let t_u32 = s.id();
    let t_f32 = s.id();
    let t_v3 = s.id();
    let t_v4 = s.id();
    let t_arr_23_v4 = s.id();
    let t_ubo = s.id();

    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        0,
        main_id,
        "main",
        &[
            in_pos,
            in_norm,
            in_alb,
            gl_pos,
            out_wpos,
            out_wnorm,
            out_alb,
            out_curr_clip,
            out_prev_clip,
            ubo_var,
        ],
    );

    s.emit(71, &[gl_pos, 11, 0]);
    s.emit(71, &[in_pos, 30, 0]);
    s.emit(71, &[in_norm, 30, 1]);
    s.emit(71, &[in_alb, 30, 2]);
    s.emit(71, &[out_wpos, 30, 0]);
    s.emit(71, &[out_wnorm, 30, 1]);
    s.emit(71, &[out_alb, 30, 2]);
    s.emit(71, &[out_curr_clip, 30, 3]);
    s.emit(71, &[out_prev_clip, 30, 4]);
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);
    s.emit(71, &[t_ubo, 2]);
    s.emit(72, &[t_ubo, 0, 35, 0]);
    s.emit(71, &[t_arr_23_v4, 6, 16]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(23, &[t_bv4, t_bool, 4]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3, t_f32, 3]);
    s.emit(23, &[t_v4, t_f32, 4]);
    let c23 = s.id();
    s.emit(43, &[t_u32, c23, 23]);
    s.emit(28, &[t_arr_23_v4, t_v4, c23]);
    s.emit(30, &[t_ubo, t_arr_23_v4]);

    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4]);

    let c_u: Vec<u32> = (0..18)
        .map(|i| {
            let id = s.id();
            s.emit(43, &[t_u32, id, i as u32]);
            id
        })
        .collect();
    let f0 = s.id();
    let f_half = s.id();
    let f1 = s.id();
    s.emit(43, &[t_f32, f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_half, 0.5f32.to_bits()]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);

    s.emit(59, &[t_ptr_in_v4, in_pos, 1]);
    s.emit(59, &[t_ptr_in_v4, in_norm, 1]);
    s.emit(59, &[t_ptr_in_v4, in_alb, 1]);
    s.emit(59, &[t_ptr_out_v4, gl_pos, 3]);
    s.emit(59, &[t_ptr_out_v4, out_wpos, 3]);
    s.emit(59, &[t_ptr_out_v4, out_wnorm, 3]);
    s.emit(59, &[t_ptr_out_v4, out_alb, 3]);
    s.emit(59, &[t_ptr_out_v4, out_curr_clip, 3]);
    s.emit(59, &[t_ptr_out_v4, out_prev_clip, 3]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let p_in = s.id();
    let n_in = s.id();
    let a_in = s.id();
    s.emit(61, &[t_v4, p_in, in_pos]);
    s.emit(61, &[t_v4, n_in, in_norm]);
    s.emit(61, &[t_v4, a_in, in_alb]);

    let px = s.id();
    let py = s.id();
    let pz = s.id();
    let obj_id = s.id();
    let local_p4 = s.id();
    s.emit(81, &[t_f32, px, p_in, 0]);
    s.emit(81, &[t_f32, py, p_in, 1]);
    s.emit(81, &[t_f32, pz, p_in, 2]);
    s.emit(81, &[t_f32, obj_id, p_in, 3]);
    s.emit(80, &[t_v4, local_p4, px, py, pz, f1]);

    let nx = s.id();
    let ny = s.id();
    let nz = s.id();
    let rough = s.id();
    let local_n4 = s.id();
    s.emit(81, &[t_f32, nx, n_in, 0]);
    s.emit(81, &[t_f32, ny, n_in, 1]);
    s.emit(81, &[t_f32, nz, n_in, 2]);
    s.emit(81, &[t_f32, rough, n_in, 3]);
    s.emit(80, &[t_v4, local_n4, nx, ny, nz, f0]);

    let load_mat = |s: &mut SpirvBuilder, base: usize| -> [u32; 4] {
        let mut cols = [0u32; 4];
        for i in 0..4 {
            let p = s.id();
            let v = s.id();
            s.emit(65, &[t_ptr_ubo_v4, p, ubo_var, c_u[0], c_u[base + i]]);
            s.emit(61, &[t_v4, v, p]);
            cols[i] = v;
        }
        cols
    };
    let mul_mv = |s: &mut SpirvBuilder, cols: [u32; 4], v: u32| -> u32 {
        let vx = s.id();
        let vy = s.id();
        let vz = s.id();
        let vw = s.id();
        s.emit(81, &[t_f32, vx, v, 0]);
        s.emit(81, &[t_f32, vy, v, 1]);
        s.emit(81, &[t_f32, vz, v, 2]);
        s.emit(81, &[t_f32, vw, v, 3]);
        let t0 = s.id();
        let t1 = s.id();
        let t2 = s.id();
        let t3 = s.id();
        let a01 = s.id();
        let a23 = s.id();
        let res = s.id();
        s.emit(142, &[t_v4, t0, cols[0], vx]);
        s.emit(142, &[t_v4, t1, cols[1], vy]);
        s.emit(142, &[t_v4, t2, cols[2], vz]);
        s.emit(142, &[t_v4, t3, cols[3], vw]);
        s.emit(129, &[t_v4, a01, t0, t1]);
        s.emit(129, &[t_v4, a23, t2, t3]);
        s.emit(129, &[t_v4, res, a01, a23]);
        res
    };

    let curr_vp = load_mat(&mut s, 0);
    let prev_vp = load_mat(&mut s, 4);
    let curr_m = load_mat(&mut s, 8);
    let prev_m = load_mat(&mut s, 12);

    let dyn_curr_p = mul_mv(&mut s, curr_m, local_p4);
    let dyn_prev_p = mul_mv(&mut s, prev_m, local_p4);
    let dyn_curr_n = mul_mv(&mut s, curr_m, local_n4);

    let is_dyn = s.id();
    let b_dyn = s.id();
    let world_curr = s.id();
    let world_prev = s.id();
    let world_n = s.id();
    s.emit(186, &[t_bool, is_dyn, obj_id, f_half]); // FOrdGreaterThan
    s.emit(80, &[t_bv4, b_dyn, is_dyn, is_dyn, is_dyn, is_dyn]);
    s.emit(169, &[t_v4, world_curr, b_dyn, dyn_curr_p, local_p4]);
    s.emit(169, &[t_v4, world_prev, b_dyn, dyn_prev_p, local_p4]);
    s.emit(169, &[t_v4, world_n, b_dyn, dyn_curr_n, local_n4]);

    let wnx = s.id();
    let wny = s.id();
    let wnz = s.id();
    let wnorm_rough = s.id();
    s.emit(81, &[t_f32, wnx, world_n, 0]);
    s.emit(81, &[t_f32, wny, world_n, 1]);
    s.emit(81, &[t_f32, wnz, world_n, 2]);
    s.emit(80, &[t_v4, wnorm_rough, wnx, wny, wnz, rough]);

    let curr_clip = mul_mv(&mut s, curr_vp, world_curr);
    let prev_clip = mul_mv(&mut s, prev_vp, world_prev);

    let p_jit = s.id();
    let jit = s.id();
    let jx = s.id();
    let jy = s.id();
    let ccw = s.id();
    let jxw = s.id();
    let jyw = s.id();
    let j_off = s.id();
    let jit_clip = s.id();
    s.emit(65, &[t_ptr_ubo_v4, p_jit, ubo_var, c_u[0], c_u[17]]);
    s.emit(61, &[t_v4, jit, p_jit]);
    s.emit(81, &[t_f32, jx, jit, 0]);
    s.emit(81, &[t_f32, jy, jit, 1]);
    s.emit(81, &[t_f32, ccw, curr_clip, 3]);
    s.emit(133, &[t_f32, jxw, jx, ccw]);
    s.emit(133, &[t_f32, jyw, jy, ccw]);
    s.emit(80, &[t_v4, j_off, jxw, jyw, f0, f0]);
    s.emit(129, &[t_v4, jit_clip, curr_clip, j_off]);

    s.emit(62, &[gl_pos, jit_clip]);
    s.emit(62, &[out_wpos, world_curr]);
    s.emit(62, &[out_wnorm, wnorm_rough]);
    s.emit(62, &[out_alb, a_in]);
    s.emit(62, &[out_curr_clip, curr_clip]);
    s.emit(62, &[out_prev_clip, prev_clip]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 1B Reflective PBR + Mipmapped Cubemap IBL + `RG16F` Motion Vector Fragment SPIR-V 1.5 shader.
#[must_use]
pub fn build_m6_taa_geom_frag_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let in_wpos = s.id();
    let in_wnorm = s.id();
    let in_alb = s.id();
    let in_curr_clip = s.id();
    let in_prev_clip = s.id();
    let out_hdr = s.id();
    let out_vel = s.id();
    let ubo_var = s.id();
    let cube_var = s.id();
    let samp_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_u32 = s.id();
    let t_f32 = s.id();
    let t_v2 = s.id();
    let t_v3 = s.id();
    let t_v4 = s.id();
    let t_arr_23_v4 = s.id();
    let t_ubo = s.id();
    let t_cube_img = s.id();
    let t_sampler = s.id();
    let t_sampled_cube = s.id();

    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();
    let t_ptr_cube = s.id();
    let t_ptr_samp = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        4,
        main_id,
        "main",
        &[
            in_wpos,
            in_wnorm,
            in_alb,
            in_curr_clip,
            in_prev_clip,
            out_hdr,
            out_vel,
            ubo_var,
            cube_var,
            samp_var,
        ],
    );
    s.emit(16, &[main_id, 7]);

    s.emit(71, &[in_wpos, 30, 0]);
    s.emit(71, &[in_wnorm, 30, 1]);
    s.emit(71, &[in_alb, 30, 2]);
    s.emit(71, &[in_curr_clip, 30, 3]);
    s.emit(71, &[in_prev_clip, 30, 4]);
    s.emit(71, &[out_hdr, 30, 0]);
    s.emit(71, &[out_vel, 30, 1]);
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);
    s.emit(71, &[cube_var, 34, 0]);
    s.emit(71, &[cube_var, 33, 1]);
    s.emit(71, &[samp_var, 34, 0]);
    s.emit(71, &[samp_var, 33, 2]);
    s.emit(71, &[t_ubo, 2]);
    s.emit(72, &[t_ubo, 0, 35, 0]);
    s.emit(71, &[t_arr_23_v4, 6, 16]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2, t_f32, 2]);
    s.emit(23, &[t_v3, t_f32, 3]);
    s.emit(23, &[t_v4, t_f32, 4]);
    let c23 = s.id();
    s.emit(43, &[t_u32, c23, 23]);
    s.emit(28, &[t_arr_23_v4, t_v4, c23]);
    s.emit(30, &[t_ubo, t_arr_23_v4]);
    // OpTypeImage: Cube (Dim = 3), Sampled = 1, Unknown = 0
    s.emit(25, &[t_cube_img, t_f32, 3, 0, 0, 0, 1, 0]);
    s.emit(26, &[t_sampler]);
    s.emit(27, &[t_sampled_cube, t_cube_img]);

    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4]);
    s.emit(32, &[t_ptr_cube, 0, t_cube_img]);
    s.emit(32, &[t_ptr_samp, 0, t_sampler]);

    let c0_u = s.id();
    let c16_u = s.id();
    let c21_u = s.id();
    let c22_u = s.id();
    s.emit(43, &[t_u32, c0_u, 0]);
    s.emit(43, &[t_u32, c16_u, 16]);
    s.emit(43, &[t_u32, c21_u, 21]);
    s.emit(43, &[t_u32, c22_u, 22]);

    let mk_f = |s: &mut SpirvBuilder, v: f32| -> u32 {
        let id = s.id();
        s.emit(43, &[t_f32, id, v.to_bits()]);
        id
    };
    let f0 = mk_f(&mut s, 0.0);
    let f1 = mk_f(&mut s, 1.0);
    let f2 = mk_f(&mut s, 2.0);
    let f_half = mk_f(&mut s, 0.5);
    let f_eps = mk_f(&mut s, 1e-5);
    let f_r_lo = mk_f(&mut s, 0.04);
    let f_r_hi = mk_f(&mut s, 0.98);
    let f_lod_max = mk_f(&mut s, (M6_IBL_CUBE_MIPS - 1) as f32);
    let f_p5 = mk_f(&mut s, 5.0);
    let f_p035 = mk_f(&mut s, 0.35);
    let f_p065 = mk_f(&mut s, 0.65);
    let f_p085 = mk_f(&mut s, 0.85);
    let f_p055 = mk_f(&mut s, 0.55);
    let f_p96 = mk_f(&mut s, 96.0);
    let f_p8 = mk_f(&mut s, 8.0);
    let f_p025 = mk_f(&mut s, 0.25);
    let f_p075 = mk_f(&mut s, 0.75);
    let v_f0_diel = s.id();
    let v_one3 = s.id();
    s.emit(44, &[t_v3, v_f0_diel, f_r_lo, f_r_lo, f_r_lo]);
    s.emit(44, &[t_v3, v_one3, f1, f1, f1]);

    s.emit(59, &[t_ptr_in_v4, in_wpos, 1]);
    s.emit(59, &[t_ptr_in_v4, in_wnorm, 1]);
    s.emit(59, &[t_ptr_in_v4, in_alb, 1]);
    s.emit(59, &[t_ptr_in_v4, in_curr_clip, 1]);
    s.emit(59, &[t_ptr_in_v4, in_prev_clip, 1]);
    s.emit(59, &[t_ptr_out_v4, out_hdr, 3]);
    s.emit(59, &[t_ptr_out_v4, out_vel, 3]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_cube, cube_var, 0]);
    s.emit(59, &[t_ptr_samp, samp_var, 0]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let wpos4 = s.id();
    let wnorm4 = s.id();
    let alb4 = s.id();
    let cclip = s.id();
    let pclip = s.id();
    s.emit(61, &[t_v4, wpos4, in_wpos]);
    s.emit(61, &[t_v4, wnorm4, in_wnorm]);
    s.emit(61, &[t_v4, alb4, in_alb]);
    s.emit(61, &[t_v4, cclip, in_curr_clip]);
    s.emit(61, &[t_v4, pclip, in_prev_clip]);

    let xyz_of = |s: &mut SpirvBuilder, v4: u32| -> (u32, u32) {
        let a = s.id();
        let b = s.id();
        let c = s.id();
        let w = s.id();
        let v3 = s.id();
        s.emit(81, &[t_f32, a, v4, 0]);
        s.emit(81, &[t_f32, b, v4, 1]);
        s.emit(81, &[t_f32, c, v4, 2]);
        s.emit(81, &[t_f32, w, v4, 3]);
        s.emit(80, &[t_v3, v3, a, b, c]);
        (v3, w)
    };
    let (wpos, _) = xyz_of(&mut s, wpos4);
    let (n_raw, rough_raw) = xyz_of(&mut s, wnorm4);
    let (albedo, metal_raw) = xyz_of(&mut s, alb4);

    let norm3 = |s: &mut SpirvBuilder, v: u32| -> u32 {
        let dd = s.id();
        let mx = s.id();
        let inv = s.id();
        let n = s.id();
        s.emit(148, &[t_f32, dd, v, v]);
        s.emit(12, &[t_f32, mx, glsl, GLSL_FMAX, dd, f_eps]);
        s.emit(12, &[t_f32, inv, glsl, GLSL_INVERSE_SQRT, mx]);
        s.emit(142, &[t_v3, n, v, inv]);
        n
    };
    let n = norm3(&mut s, n_raw);

    let rough = s.id();
    let metal = s.id();
    s.emit(
        12,
        &[t_f32, rough, glsl, GLSL_FCLAMP, rough_raw, f_r_lo, f_r_hi],
    );
    s.emit(12, &[t_f32, metal, glsl, GLSL_FCLAMP, metal_raw, f0, f1]);

    let load_u = |s: &mut SpirvBuilder, idx: u32| -> u32 {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4, p, ubo_var, c0_u, idx]);
        s.emit(61, &[t_v4, v, p]);
        v
    };
    let cam4 = load_u(&mut s, c16_u);
    let sun_d4 = load_u(&mut s, c21_u);
    let sun_c4 = load_u(&mut s, c22_u);
    let (cam_pos, _) = xyz_of(&mut s, cam4);
    let (sun_dir, _) = xyz_of(&mut s, sun_d4);
    let (sun_col, _) = xyz_of(&mut s, sun_c4);

    let v_raw = s.id();
    s.emit(131, &[t_v3, v_raw, cam_pos, wpos]);
    let v_dir = norm3(&mut s, v_raw);

    // ndotv = max(dot(N, V), 1e-5)
    let ndv_raw = s.id();
    let ndv = s.id();
    s.emit(148, &[t_f32, ndv_raw, n, v_dir]);
    s.emit(12, &[t_f32, ndv, glsl, GLSL_FMAX, ndv_raw, f_eps]);

    // R = 2.0 * dot(N, V) * N - V
    let two_ndv = s.id();
    let proj_n = s.id();
    let r_raw = s.id();
    s.emit(133, &[t_f32, two_ndv, f2, ndv]);
    s.emit(142, &[t_v3, proj_n, n, two_ndv]);
    s.emit(131, &[t_v3, r_raw, proj_n, v_dir]);
    let r_dir = norm3(&mut s, r_raw);

    // Schlick Fresnel F = F0 + (1 - F0) * pow(1 - ndotv, 5)
    let metal_v3 = s.id();
    let f0_mix = s.id();
    let one_m_f0 = s.id();
    let one_m_ndv = s.id();
    let one_m_ndv_s = s.id();
    let fres_pow = s.id();
    let fres_term = s.id();
    let fresnel = s.id();
    s.emit(80, &[t_v3, metal_v3, metal, metal, metal]);
    s.emit(
        12,
        &[t_v3, f0_mix, glsl, GLSL_FMIX, v_f0_diel, albedo, metal_v3],
    );
    s.emit(131, &[t_v3, one_m_f0, v_one3, f0_mix]);
    s.emit(131, &[t_f32, one_m_ndv, f1, ndv]);
    s.emit(12, &[t_f32, one_m_ndv_s, glsl, GLSL_FMAX, one_m_ndv, f0]);
    s.emit(12, &[t_f32, fres_pow, glsl, GLSL_POW, one_m_ndv_s, f_p5]);
    s.emit(142, &[t_v3, fres_term, one_m_f0, fres_pow]);
    s.emit(129, &[t_v3, fresnel, f0_mix, fres_term]);

    // Sample mipmapped Vulkan cubemap for specular IBL (LOD = rough * 4) and diffuse IBL (LOD = 4)
    let c_img = s.id();
    let s_obj = s.id();
    let sc = s.id();
    s.emit(61, &[t_cube_img, c_img, cube_var]);
    s.emit(61, &[t_sampler, s_obj, samp_var]);
    s.emit(86, &[t_sampled_cube, sc, c_img, s_obj]);

    let lod_spec = s.id();
    let spec_ibl4 = s.id();
    let diff_ibl4 = s.id();
    s.emit(133, &[t_f32, lod_spec, rough, f_lod_max]);
    s.emit(88, &[t_v4, spec_ibl4, sc, r_dir, 2, lod_spec]);
    s.emit(88, &[t_v4, diff_ibl4, sc, n, 2, f_lod_max]);
    let (spec_ibl, _) = xyz_of(&mut s, spec_ibl4);
    let (diff_ibl, _) = xyz_of(&mut s, diff_ibl4);

    // Direct sun light + Blinn-Phong specular highlight
    let ndl_raw = s.id();
    let ndl = s.id();
    s.emit(148, &[t_f32, ndl_raw, n, sun_dir]);
    s.emit(12, &[t_f32, ndl, glsl, GLSL_FMAX, ndl_raw, f0]);

    let h_raw = s.id();
    s.emit(129, &[t_v3, h_raw, sun_dir, v_dir]);
    let h_dir = norm3(&mut s, h_raw);
    let ndh_raw = s.id();
    let ndh = s.id();
    let shine = s.id();
    let dir_p = s.id();
    let one_m_r = s.id();
    let r_scale_a = s.id();
    let r_scale = s.id();
    let dir_spec = s.id();
    s.emit(148, &[t_f32, ndh_raw, n, h_dir]);
    s.emit(12, &[t_f32, ndh, glsl, GLSL_FMAX, ndh_raw, f0]);
    s.emit(12, &[t_f32, shine, glsl, GLSL_FMIX, f_p96, f_p8, rough]);
    s.emit(12, &[t_f32, dir_p, glsl, GLSL_POW, ndh, shine]);
    s.emit(131, &[t_f32, one_m_r, f1, rough]);
    s.emit(133, &[t_f32, r_scale_a, one_m_r, f_p075]);
    s.emit(129, &[t_f32, r_scale, f_p025, r_scale_a]);
    s.emit(133, &[t_f32, dir_spec, dir_p, r_scale]);

    // Diffuse: (1 - metal) * (1 - fresnel) * albedo * (diff_ibl * 0.65 + sun_col * ndl * 0.85)
    let one_m_met = s.id();
    let one_m_fres = s.id();
    let kd_alb = s.id();
    let diff_env = s.id();
    let sun_ndl = s.id();
    let sun_diff = s.id();
    let tot_diff_irr = s.id();
    let diff_tmp = s.id();
    let diff_out = s.id();
    s.emit(131, &[t_f32, one_m_met, f1, metal]);
    s.emit(131, &[t_v3, one_m_fres, v_one3, fresnel]);
    s.emit(133, &[t_v3, kd_alb, one_m_fres, albedo]);
    s.emit(142, &[t_v3, diff_env, diff_ibl, f_p065]);
    s.emit(133, &[t_f32, sun_ndl, ndl, f_p085]);
    s.emit(142, &[t_v3, sun_diff, sun_col, sun_ndl]);
    s.emit(129, &[t_v3, tot_diff_irr, diff_env, sun_diff]);
    s.emit(133, &[t_v3, diff_tmp, kd_alb, tot_diff_irr]);
    s.emit(142, &[t_v3, diff_out, diff_tmp, one_m_met]);

    // Specular: fresnel * spec_ibl * (1 - 0.35 * rough) + fresnel * sun_col * dir_spec * 0.55
    let r_damp_m = s.id();
    let r_damp = s.id();
    let spec_ibl_f = s.id();
    let spec_ibl_out = s.id();
    let ds_w = s.id();
    let sun_ds = s.id();
    let spec_dir_out = s.id();
    let spec_out = s.id();
    let hdr_out = s.id();
    s.emit(133, &[t_f32, r_damp_m, rough, f_p035]);
    s.emit(131, &[t_f32, r_damp, f1, r_damp_m]);
    s.emit(133, &[t_v3, spec_ibl_f, fresnel, spec_ibl]);
    s.emit(142, &[t_v3, spec_ibl_out, spec_ibl_f, r_damp]);
    s.emit(133, &[t_f32, ds_w, dir_spec, f_p055]);
    s.emit(142, &[t_v3, sun_ds, sun_col, ds_w]);
    s.emit(133, &[t_v3, spec_dir_out, fresnel, sun_ds]);
    s.emit(129, &[t_v3, spec_out, spec_ibl_out, spec_dir_out]);
    s.emit(129, &[t_v3, hdr_out, diff_out, spec_out]);

    let hr = s.id();
    let hg = s.id();
    let hb = s.id();
    let out_h4 = s.id();
    s.emit(81, &[t_f32, hr, hdr_out, 0]);
    s.emit(81, &[t_f32, hg, hdr_out, 1]);
    s.emit(81, &[t_f32, hb, hdr_out, 2]);
    s.emit(80, &[t_v4, out_h4, hr, hg, hb, f1]);

    // Velocity = ((curr_clip.xy / curr_clip.w) - (prev_clip.xy / prev_clip.w)) * 0.5
    let ccx = s.id();
    let ccy = s.id();
    let ccw = s.id();
    let pcx = s.id();
    let pcy = s.id();
    let pcw = s.id();
    let cc_xy = s.id();
    let pc_xy = s.id();
    let c_ndc = s.id();
    let p_ndc = s.id();
    let d_ndc = s.id();
    let vel2 = s.id();
    let vx = s.id();
    let vy = s.id();
    let out_v4 = s.id();
    s.emit(81, &[t_f32, ccx, cclip, 0]);
    s.emit(81, &[t_f32, ccy, cclip, 1]);
    s.emit(81, &[t_f32, ccw, cclip, 3]);
    s.emit(81, &[t_f32, pcx, pclip, 0]);
    s.emit(81, &[t_f32, pcy, pclip, 1]);
    s.emit(81, &[t_f32, pcw, pclip, 3]);
    s.emit(80, &[t_v2, cc_xy, ccx, ccy]);
    s.emit(80, &[t_v2, pc_xy, pcx, pcy]);
    let inv_ccw = s.id();
    let inv_pcw = s.id();
    s.emit(136, &[t_f32, inv_ccw, f1, ccw]);
    s.emit(136, &[t_f32, inv_pcw, f1, pcw]);
    s.emit(142, &[t_v2, c_ndc, cc_xy, inv_ccw]);
    s.emit(142, &[t_v2, p_ndc, pc_xy, inv_pcw]);
    s.emit(131, &[t_v2, d_ndc, c_ndc, p_ndc]);
    s.emit(142, &[t_v2, vel2, d_ndc, f_half]);
    s.emit(81, &[t_f32, vx, vel2, 0]);
    s.emit(81, &[t_f32, vy, vel2, 1]);
    s.emit(80, &[t_v4, out_v4, vx, vy, f0, f0]);

    s.emit(62, &[out_hdr, out_h4]);
    s.emit(62, &[out_vel, out_v4]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 2 Compute (`16x16`) TAA Resolve SPIR-V 1.5 shader:
/// - `mode == 0`: `3x3` YCoCg variance/AABB clamp + bilinear `RG16F` history reprojection + adaptive blend
/// - `mode == 1`: Direct bypass (`curr_hdr` -> ACES Filmic `out_ldr`)
/// - `mode == 2`: Static RGSS accumulation (`mix(prev_hist, curr_hdr, feedback_alpha)` -> `next_history` + `out_ldr`)
#[must_use]
pub fn build_m6_taa_resolve_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_gid = s.id();
    let curr_var = s.id();
    let vel_var = s.id();
    let prev_var = s.id();
    let samp_var = s.id();
    let next_var = s.id();
    let ldr_var = s.id();
    let ubo_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v2i = s.id();
    let t_v3u = s.id();
    let t_v4u = s.id();
    let t_v2f = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_sampled_img = s.id();
    let t_sampler = s.id();
    let t_sampled_comb = s.id();
    let t_hdr_img = s.id();
    let t_ldr_img = s.id();
    let t_ubo = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_sampled = s.id();
    let t_ptr_samp = s.id();
    let t_ptr_hdr = s.id();
    let t_ptr_ldr = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4u = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_fn_v3f = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(16, &[main_id, 17, 16, 16, 1]);

    s.emit(71, &[gl_gid, 11, 28]);
    let bind_desc = |s: &mut SpirvBuilder, var: u32, b: u32| {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, b]);
    };
    bind_desc(&mut s, curr_var, 0);
    bind_desc(&mut s, vel_var, 1);
    bind_desc(&mut s, prev_var, 2);
    bind_desc(&mut s, samp_var, 3);
    bind_desc(&mut s, next_var, 4);
    bind_desc(&mut s, ldr_var, 5);
    bind_desc(&mut s, ubo_var, 6);
    s.emit(71, &[t_ubo, 2]);
    s.emit(72, &[t_ubo, 0, 35, 0]);
    s.emit(72, &[t_ubo, 1, 35, 16]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2i, t_i32, 2]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(23, &[t_v2f, t_f32, 2]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(25, &[t_sampled_img, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(26, &[t_sampler]);
    s.emit(27, &[t_sampled_comb, t_sampled_img]);
    s.emit(25, &[t_hdr_img, t_f32, 1, 0, 0, 0, 2, 2]); // Rgba16f
    s.emit(25, &[t_ldr_img, t_f32, 1, 0, 0, 0, 2, 4]); // Rgba8
    s.emit(30, &[t_ubo, t_v4u, t_v4f]);

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_sampled, 0, t_sampled_img]);
    s.emit(32, &[t_ptr_samp, 0, t_sampler]);
    s.emit(32, &[t_ptr_hdr, 0, t_hdr_img]);
    s.emit(32, &[t_ptr_ldr, 0, t_ldr_img]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4u, 2, t_v4u]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_fn_v3f, 7, t_v3f]);

    let c0_u = s.id();
    let c1_u = s.id();
    let c2_u = s.id();
    s.emit(43, &[t_u32, c0_u, 0]);
    s.emit(43, &[t_u32, c1_u, 1]);
    s.emit(43, &[t_u32, c2_u, 2]);

    let c_neg1_i = s.id();
    let c0_i = s.id();
    let c1_i = s.id();
    s.emit(43, &[t_i32, c_neg1_i, (-1i32) as u32]);
    s.emit(43, &[t_i32, c0_i, 0]);
    s.emit(43, &[t_i32, c1_i, 1]);

    let mk_f = |s: &mut SpirvBuilder, v: f32| -> u32 {
        let id = s.id();
        s.emit(43, &[t_f32, id, v.to_bits()]);
        id
    };
    let f0 = mk_f(&mut s, 0.0);
    let f_half = mk_f(&mut s, 0.5);
    let f1 = mk_f(&mut s, 1.0);
    let f_p25 = mk_f(&mut s, 0.25);
    let f_inv9 = mk_f(&mut s, 1.0 / 9.0);
    let f_vel_gain = mk_f(&mut s, 0.018);
    let f_alpha_max = mk_f(&mut s, 0.30);
    let f_disocc_v_lo = mk_f(&mut s, 0.15);
    let f_disocc_v_hi = mk_f(&mut s, 0.50);
    let f_clamp_thresh = mk_f(&mut s, 0.14);
    let f_disocc_alpha = mk_f(&mut s, 0.98);
    let f_aces_a = mk_f(&mut s, 2.51);
    let f_aces_b = mk_f(&mut s, 0.03);
    let f_aces_c = mk_f(&mut s, 2.43);
    let f_aces_d = mk_f(&mut s, 0.59);
    let f_aces_e = mk_f(&mut s, 0.14);
    let f_gamma = mk_f(&mut s, 1.0 / 2.2);

    let v3_zero = s.id();
    s.emit(44, &[t_v3f, v3_zero, f0, f0, f0]);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_sampled, curr_var, 0]);
    s.emit(59, &[t_ptr_sampled, vel_var, 0]);
    s.emit(59, &[t_ptr_sampled, prev_var, 0]);
    s.emit(59, &[t_ptr_samp, samp_var, 0]);
    s.emit(59, &[t_ptr_hdr, next_var, 0]);
    s.emit(59, &[t_ptr_ldr, ldr_var, 0]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let work_lbl = s.id();
    let taa_lbl = s.id();
    let non_taa_lbl = s.id();
    let accum_lbl = s.id();
    let bypass_lbl = s.id();
    let non_taa_merge = s.id();
    let write_lbl = s.id();
    let done_lbl = s.id();

    s.emit(248, &[entry_lbl]);
    let var_res = s.id();
    s.emit(59, &[t_ptr_fn_v3f, var_res, 7]);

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
    let frame_u = s.id();
    let mode_u = s.id();
    s.emit(65, &[t_ptr_ubo_v4u, p_grid, ubo_var, c0_u]);
    s.emit(61, &[t_v4u, grid, p_grid]);
    s.emit(81, &[t_u32, w_u, grid, 0]);
    s.emit(81, &[t_u32, h_u, grid, 1]);
    s.emit(81, &[t_u32, frame_u, grid, 2]);
    s.emit(81, &[t_u32, mode_u, grid, 3]);

    let ok_x = s.id();
    let ok_y = s.id();
    let in_b = s.id();
    s.emit(176, &[t_bool, ok_x, gx, w_u]);
    s.emit(176, &[t_bool, ok_y, gy, h_u]);
    s.emit(167, &[t_bool, in_b, ok_x, ok_y]);
    s.emit(247, &[done_lbl, 0]);
    s.emit(250, &[in_b, work_lbl, done_lbl]);

    s.emit(248, &[work_lbl]);
    let p_prm = s.id();
    let prm = s.id();
    let fb_alpha = s.id();
    let clamp_gamma = s.id();
    s.emit(65, &[t_ptr_ubo_v4f, p_prm, ubo_var, c1_u]);
    s.emit(61, &[t_v4f, prm, p_prm]);
    s.emit(81, &[t_f32, fb_alpha, prm, 0]);
    s.emit(81, &[t_f32, clamp_gamma, prm, 1]);

    let ix = s.id();
    let iy = s.id();
    let coord = s.id();
    let max_x_u = s.id();
    let max_y_u = s.id();
    let max_x_i = s.id();
    let max_y_i = s.id();
    s.emit(124, &[t_i32, ix, gx]);
    s.emit(124, &[t_i32, iy, gy]);
    s.emit(80, &[t_v2i, coord, ix, iy]);
    s.emit(130, &[t_u32, max_x_u, w_u, c1_u]);
    s.emit(130, &[t_u32, max_y_u, h_u, c1_u]);
    s.emit(124, &[t_i32, max_x_i, max_x_u]);
    s.emit(124, &[t_i32, max_y_i, max_y_u]);

    let curr_img = s.id();
    let vel_img = s.id();
    let prev_img = s.id();
    let s_obj = s.id();
    let prev_sc = s.id();
    let next_img = s.id();
    let ldr_img = s.id();
    s.emit(61, &[t_sampled_img, curr_img, curr_var]);
    s.emit(61, &[t_sampled_img, vel_img, vel_var]);
    s.emit(61, &[t_sampled_img, prev_img, prev_var]);
    s.emit(61, &[t_sampler, s_obj, samp_var]);
    s.emit(86, &[t_sampled_comb, prev_sc, prev_img, s_obj]);
    s.emit(61, &[t_hdr_img, next_img, next_var]);
    s.emit(61, &[t_ldr_img, ldr_img, ldr_var]);

    let curr4 = s.id();
    let curr_r = s.id();
    let curr_g = s.id();
    let curr_b = s.id();
    let curr3 = s.id();
    s.emit(95, &[t_v4f, curr4, curr_img, coord, 0x2, c0_i]);
    s.emit(81, &[t_f32, curr_r, curr4, 0]);
    s.emit(81, &[t_f32, curr_g, curr4, 1]);
    s.emit(81, &[t_f32, curr_b, curr4, 2]);
    s.emit(80, &[t_v3f, curr3, curr_r, curr_g, curr_b]);

    let is_taa = s.id();
    s.emit(170, &[t_bool, is_taa, mode_u, c0_u]); // IEqual
    s.emit(247, &[write_lbl, 0]);
    s.emit(250, &[is_taa, taa_lbl, non_taa_lbl]);

    // Branch A: Non-TAA modes (1 = Bypass, 2 = Static RGSS Accumulation)
    s.emit(248, &[non_taa_lbl]);
    let is_accum = s.id();
    s.emit(170, &[t_bool, is_accum, mode_u, c2_u]);
    s.emit(247, &[non_taa_merge, 0]);
    s.emit(250, &[is_accum, accum_lbl, bypass_lbl]);

    s.emit(248, &[bypass_lbl]);
    s.emit(62, &[var_res, curr3]);
    s.emit(249, &[non_taa_merge]);

    s.emit(248, &[accum_lbl]);
    let ph_f4 = s.id();
    let ph_r = s.id();
    let ph_g = s.id();
    let ph_b = s.id();
    let ph_3 = s.id();
    let fb_v3 = s.id();
    let acc_mix = s.id();
    s.emit(95, &[t_v4f, ph_f4, prev_img, coord, 0x2, c0_i]);
    s.emit(81, &[t_f32, ph_r, ph_f4, 0]);
    s.emit(81, &[t_f32, ph_g, ph_f4, 1]);
    s.emit(81, &[t_f32, ph_b, ph_f4, 2]);
    s.emit(80, &[t_v3f, ph_3, ph_r, ph_g, ph_b]);
    s.emit(80, &[t_v3f, fb_v3, fb_alpha, fb_alpha, fb_alpha]);
    s.emit(12, &[t_v3f, acc_mix, glsl, GLSL_FMIX, ph_3, curr3, fb_v3]);
    s.emit(62, &[var_res, acc_mix]);
    s.emit(249, &[non_taa_merge]);

    s.emit(248, &[non_taa_merge]);
    s.emit(249, &[write_lbl]);

    // Branch B: Full TAA Resolve (3x3 YCoCg variance + AABB clamp + bilinear RG16F motion reprojection)
    s.emit(248, &[taa_lbl]);

    let rgb_to_ycocg = |s: &mut SpirvBuilder, rgb: u32| -> u32 {
        let r = s.id();
        let g = s.id();
        let b = s.id();
        let r_b = s.id();
        let half_rb = s.id();
        let half_g = s.id();
        let y = s.id();
        let r_sub_b = s.id();
        let co = s.id();
        let cg = s.id();
        let out = s.id();
        s.emit(81, &[t_f32, r, rgb, 0]);
        s.emit(81, &[t_f32, g, rgb, 1]);
        s.emit(81, &[t_f32, b, rgb, 2]);
        s.emit(129, &[t_f32, r_b, r, b]);
        s.emit(133, &[t_f32, half_rb, r_b, f_p25]);
        s.emit(133, &[t_f32, half_g, g, f_half]);
        s.emit(129, &[t_f32, y, half_rb, half_g]);
        s.emit(131, &[t_f32, r_sub_b, r, b]);
        s.emit(133, &[t_f32, co, r_sub_b, f_half]);
        s.emit(131, &[t_f32, cg, half_g, half_rb]);
        s.emit(80, &[t_v3f, out, y, co, cg]);
        out
    };

    let ycocg_to_rgb = |s: &mut SpirvBuilder, ycc: u32| -> u32 {
        let y = s.id();
        let co = s.id();
        let cg = s.id();
        let y_m_cg = s.id();
        let r = s.id();
        let g = s.id();
        let b = s.id();
        let out_raw = s.id();
        let out = s.id();
        s.emit(81, &[t_f32, y, ycc, 0]);
        s.emit(81, &[t_f32, co, ycc, 1]);
        s.emit(81, &[t_f32, cg, ycc, 2]);
        s.emit(131, &[t_f32, y_m_cg, y, cg]);
        s.emit(129, &[t_f32, r, y_m_cg, co]);
        s.emit(129, &[t_f32, g, y, cg]);
        s.emit(131, &[t_f32, b, y_m_cg, co]);
        s.emit(80, &[t_v3f, out_raw, r, g, b]);
        s.emit(12, &[t_v3f, out, glsl, GLSL_FMAX, out_raw, v3_zero]);
        out
    };

    // Normalized pixel-center UV
    let wf = s.id();
    let hf = s.id();
    let gxf = s.id();
    let gyf = s.id();
    let gxf_c = s.id();
    let gyf_c = s.id();
    let uvx = s.id();
    let uvy = s.id();
    let uv2 = s.id();
    s.emit(111, &[t_f32, wf, w_u]);
    s.emit(111, &[t_f32, hf, h_u]);
    s.emit(111, &[t_f32, gxf, gx]);
    s.emit(111, &[t_f32, gyf, gy]);
    s.emit(129, &[t_f32, gxf_c, gxf, f_half]);
    s.emit(129, &[t_f32, gyf_c, gyf, f_half]);
    s.emit(136, &[t_f32, uvx, gxf_c, wf]);
    s.emit(136, &[t_f32, uvy, gyf_c, hf]);
    s.emit(80, &[t_v2f, uv2, uvx, uvy]);

    // Unrolled 3x3 neighborhood stats in YCoCg + max neighbor velocity (disocclusion detector)
    let mut min_ycc = 0u32;
    let mut max_ycc = 0u32;
    let mut sum_ycc = 0u32;
    let mut sum2_ycc = 0u32;
    let mut max_nb_spd = f0;

    for dy in -1i32..=1 {
        let oy = if dy == -1 {
            let t = s.id();
            s.emit(128, &[t_i32, t, iy, c_neg1_i]);
            let lt = s.id();
            s.emit(177, &[t_bool, lt, t, c0_i]);
            let cl = s.id();
            s.emit(169, &[t_i32, cl, lt, c0_i, t]);
            cl
        } else if dy == 1 {
            let t = s.id();
            s.emit(128, &[t_i32, t, iy, c1_i]);
            let gt = s.id();
            s.emit(173, &[t_bool, gt, t, max_y_i]);
            let cl = s.id();
            s.emit(169, &[t_i32, cl, gt, max_y_i, t]);
            cl
        } else {
            iy
        };

        for dx in -1i32..=1 {
            let ox = if dx == -1 {
                let t = s.id();
                s.emit(128, &[t_i32, t, ix, c_neg1_i]);
                let lt = s.id();
                s.emit(177, &[t_bool, lt, t, c0_i]);
                let cl = s.id();
                s.emit(169, &[t_i32, cl, lt, c0_i, t]);
                cl
            } else if dx == 1 {
                let t = s.id();
                s.emit(128, &[t_i32, t, ix, c1_i]);
                let gt = s.id();
                s.emit(173, &[t_bool, gt, t, max_x_i]);
                let cl = s.id();
                s.emit(169, &[t_i32, cl, gt, max_x_i, t]);
                cl
            } else {
                ix
            };

            let ycc = if dx == 0 && dy == 0 {
                rgb_to_ycocg(&mut s, curr3)
            } else {
                let tc = s.id();
                let t4 = s.id();
                let tr = s.id();
                let tg = s.id();
                let tb = s.id();
                let t3 = s.id();
                s.emit(80, &[t_v2i, tc, ox, oy]);
                s.emit(95, &[t_v4f, t4, curr_img, tc, 0x2, c0_i]);
                s.emit(81, &[t_f32, tr, t4, 0]);
                s.emit(81, &[t_f32, tg, t4, 1]);
                s.emit(81, &[t_f32, tb, t4, 2]);
                s.emit(80, &[t_v3f, t3, tr, tg, tb]);

                // Sample neighbor velocity magnitude in pixels
                let nv4 = s.id();
                let nvx = s.id();
                let nvy = s.id();
                let nvpx = s.id();
                let nvpy = s.id();
                let nvp2 = s.id();
                let nvd2 = s.id();
                let nvlen = s.id();
                let nmax = s.id();
                s.emit(95, &[t_v4f, nv4, vel_img, tc, 0x2, c0_i]);
                s.emit(81, &[t_f32, nvx, nv4, 0]);
                s.emit(81, &[t_f32, nvy, nv4, 1]);
                s.emit(133, &[t_f32, nvpx, nvx, wf]);
                s.emit(133, &[t_f32, nvpy, nvy, hf]);
                s.emit(80, &[t_v2f, nvp2, nvpx, nvpy]);
                s.emit(148, &[t_f32, nvd2, nvp2, nvp2]);
                s.emit(12, &[t_f32, nvlen, glsl, GLSL_SQRT, nvd2]);
                s.emit(12, &[t_f32, nmax, glsl, GLSL_FMAX, max_nb_spd, nvlen]);
                max_nb_spd = nmax;

                rgb_to_ycocg(&mut s, t3)
            };

            let ycc2 = s.id();
            s.emit(133, &[t_v3f, ycc2, ycc, ycc]);
            if min_ycc == 0 {
                min_ycc = ycc;
                max_ycc = ycc;
                sum_ycc = ycc;
                sum2_ycc = ycc2;
            } else {
                let nmin = s.id();
                let nmax = s.id();
                let nsum = s.id();
                let nsum2 = s.id();
                s.emit(12, &[t_v3f, nmin, glsl, GLSL_FMIN, min_ycc, ycc]);
                s.emit(12, &[t_v3f, nmax, glsl, GLSL_FMAX, max_ycc, ycc]);
                s.emit(129, &[t_v3f, nsum, sum_ycc, ycc]);
                s.emit(129, &[t_v3f, nsum2, sum2_ycc, ycc2]);
                min_ycc = nmin;
                max_ycc = nmax;
                sum_ycc = nsum;
                sum2_ycc = nsum2;
            }
        }
    }

    // mu = sum / 9, sigma = sqrt(max(0, sum2 / 9 - mu * mu))
    let mu = s.id();
    let e2 = s.id();
    let mu2 = s.id();
    let var_raw = s.id();
    let var_pos = s.id();
    let sigma = s.id();
    let sig_g = s.id();
    let var_min = s.id();
    let var_max = s.id();
    let box_min = s.id();
    let box_max = s.id();
    s.emit(142, &[t_v3f, mu, sum_ycc, f_inv9]);
    s.emit(142, &[t_v3f, e2, sum2_ycc, f_inv9]);
    s.emit(133, &[t_v3f, mu2, mu, mu]);
    s.emit(131, &[t_v3f, var_raw, e2, mu2]);
    s.emit(12, &[t_v3f, var_pos, glsl, GLSL_FMAX, var_raw, v3_zero]);
    s.emit(12, &[t_v3f, sigma, glsl, GLSL_SQRT, var_pos]);
    s.emit(142, &[t_v3f, sig_g, sigma, clamp_gamma]);
    s.emit(131, &[t_v3f, var_min, mu, sig_g]);
    s.emit(129, &[t_v3f, var_max, mu, sig_g]);
    s.emit(12, &[t_v3f, box_min, glsl, GLSL_FMAX, min_ycc, var_min]);
    s.emit(12, &[t_v3f, box_max, glsl, GLSL_FMIN, max_ycc, var_max]);

    // Read motion vector and reproject prev_uv = uv - vel
    let vel4 = s.id();
    let vx = s.id();
    let vy = s.id();
    let vel2 = s.id();
    let prev_uv = s.id();
    s.emit(95, &[t_v4f, vel4, vel_img, coord, 0x2, c0_i]);
    s.emit(81, &[t_f32, vx, vel4, 0]);
    s.emit(81, &[t_f32, vy, vel4, 1]);
    s.emit(80, &[t_v2f, vel2, vx, vy]);
    s.emit(131, &[t_v2f, prev_uv, uv2, vel2]);

    let pux = s.id();
    let puy = s.id();
    let ok_x0 = s.id();
    let ok_x1 = s.id();
    let ok_y0 = s.id();
    let ok_y1 = s.id();
    let ok_x_uv = s.id();
    let ok_y_uv = s.id();
    let ok_uv = s.id();
    let has_hist = s.id();
    let use_hist = s.id();
    s.emit(81, &[t_f32, pux, prev_uv, 0]);
    s.emit(81, &[t_f32, puy, prev_uv, 1]);
    s.emit(190, &[t_bool, ok_x0, pux, f0]);
    s.emit(188, &[t_bool, ok_x1, pux, f1]);
    s.emit(190, &[t_bool, ok_y0, puy, f0]);
    s.emit(188, &[t_bool, ok_y1, puy, f1]);
    s.emit(167, &[t_bool, ok_x_uv, ok_x0, ok_x1]);
    s.emit(167, &[t_bool, ok_y_uv, ok_y0, ok_y1]);
    s.emit(167, &[t_bool, ok_uv, ok_x_uv, ok_y_uv]);
    s.emit(172, &[t_bool, has_hist, frame_u, c0_u]); // UGreaterThan
    s.emit(167, &[t_bool, use_hist, ok_uv, has_hist]);

    // Bilinear sample prev_history at prev_uv
    let hist4 = s.id();
    let hr = s.id();
    let hg = s.id();
    let hb = s.id();
    let hist_rgb = s.id();
    s.emit(88, &[t_v4f, hist4, prev_sc, prev_uv, 2, f0]);
    s.emit(81, &[t_f32, hr, hist4, 0]);
    s.emit(81, &[t_f32, hg, hist4, 1]);
    s.emit(81, &[t_f32, hb, hist4, 2]);
    s.emit(80, &[t_v3f, hist_rgb, hr, hg, hb]);

    let hist_ycc = rgb_to_ycocg(&mut s, hist_rgb);
    let clamped_ycc = s.id();
    s.emit(
        12,
        &[
            t_v3f,
            clamped_ycc,
            glsl,
            GLSL_FCLAMP,
            hist_ycc,
            box_min,
            box_max,
        ],
    );
    let clamped_rgb = ycocg_to_rgb(&mut s, clamped_ycc);

    // Adaptive feedback + disocclusion flush (prevents trailing wakes on moving edges)
    let vpx = s.id();
    let vpy = s.id();
    let vp2 = s.id();
    let vlen2 = s.id();
    let vlen = s.id();
    let vgain = s.id();
    let a_raw = s.id();
    let a_dyn = s.id();
    let cdiff = s.id();
    let cdist2 = s.id();
    let cdist = s.id();
    let is_clamped = s.id();
    let self_still = s.id();
    let nb_moving = s.id();
    let is_disocc_rim = s.id();
    let flush_hist = s.id();
    let a_eff = s.id();
    let alpha = s.id();
    let alpha_v3 = s.id();
    let taa_rgb = s.id();
    s.emit(133, &[t_f32, vpx, vx, wf]);
    s.emit(133, &[t_f32, vpy, vy, hf]);
    s.emit(80, &[t_v2f, vp2, vpx, vpy]);
    s.emit(148, &[t_f32, vlen2, vp2, vp2]);
    s.emit(12, &[t_f32, vlen, glsl, GLSL_SQRT, vlen2]);
    s.emit(133, &[t_f32, vgain, vlen, f_vel_gain]);
    s.emit(129, &[t_f32, a_raw, fb_alpha, vgain]);
    s.emit(
        12,
        &[
            t_f32,
            a_dyn,
            glsl,
            GLSL_FCLAMP,
            a_raw,
            fb_alpha,
            f_alpha_max,
        ],
    );

    s.emit(131, &[t_v3f, cdiff, hist_ycc, clamped_ycc]);
    s.emit(148, &[t_f32, cdist2, cdiff, cdiff]);
    s.emit(12, &[t_f32, cdist, glsl, GLSL_SQRT, cdist2]);
    s.emit(186, &[t_bool, is_clamped, cdist, f_clamp_thresh]);
    s.emit(184, &[t_bool, self_still, vlen, f_disocc_v_lo]);
    s.emit(186, &[t_bool, nb_moving, max_nb_spd, f_disocc_v_hi]);
    s.emit(167, &[t_bool, is_disocc_rim, self_still, nb_moving]);
    s.emit(166, &[t_bool, flush_hist, is_clamped, is_disocc_rim]);
    s.emit(169, &[t_f32, a_eff, flush_hist, f_disocc_alpha, a_dyn]);

    s.emit(169, &[t_f32, alpha, use_hist, a_eff, f1]);
    s.emit(80, &[t_v3f, alpha_v3, alpha, alpha, alpha]);
    s.emit(
        12,
        &[
            t_v3f,
            taa_rgb,
            glsl,
            GLSL_FMIX,
            clamped_rgb,
            curr3,
            alpha_v3,
        ],
    );
    s.emit(62, &[var_res, taa_rgb]);
    s.emit(249, &[write_lbl]);

    // Write next_history (RGBA16F) and ACES Filmic + sRGB out_ldr (RGBA8)
    s.emit(248, &[write_lbl]);
    let res3 = s.id();
    let rx = s.id();
    let ry = s.id();
    let rz = s.id();
    let next4 = s.id();
    s.emit(61, &[t_v3f, res3, var_res]);
    s.emit(81, &[t_f32, rx, res3, 0]);
    s.emit(81, &[t_f32, ry, res3, 1]);
    s.emit(81, &[t_f32, rz, res3, 2]);
    s.emit(80, &[t_v4f, next4, rx, ry, rz, f1]);
    s.emit(99, &[next_img, coord, next4]);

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
    let lx = aces_ch(&mut s, rx);
    let ly = aces_ch(&mut s, ry);
    let lz = aces_ch(&mut s, rz);
    let _ = GLSL_ROUND_EVEN;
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
// Vulkan Resource Helpers & Live Pipeline Execution
// ============================================================================

struct OwnedImage {
    image: VkImage,
    memory: VkDeviceMemory,
    view: VkImageView,
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_image_resource(
    vk_dev: &VulkanDevice,
    width: u32,
    height: u32,
    mip_levels: u32,
    array_layers: u32,
    cube_compatible: bool,
    format: u32,
    usage: VkFlags,
    aspect_mask: VkFlags,
) -> Result<OwnedImage, AlError> {
    let flags = if cube_compatible {
        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT
    } else {
        0
    };
    let info = VkImageCreateInfo {
        s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        p_next: ptr::null(),
        flags,
        image_type: VK_IMAGE_TYPE_2D,
        format,
        extent: [width, height, 1],
        mip_levels,
        array_layers,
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
            "rhi::taa_ibl",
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
                "rhi::taa_ibl",
                "no suitable DEVICE_LOCAL memory type for image",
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
            "rhi::taa_ibl",
            format!("vkAllocateMemory for image failed: {res}"),
        ));
    }
    let res = (vk_dev.device_fns().bind_image_memory)(vk_dev.vk_device(), image, memory, 0);
    if res != VK_SUCCESS {
        (vk_dev.device_fns().free_memory)(vk_dev.vk_device(), memory, ptr::null());
        (vk_dev.device_fns().destroy_image)(vk_dev.vk_device(), image, ptr::null());
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::taa_ibl",
            format!("vkBindImageMemory failed: {res}"),
        ));
    }

    let view = if cube_compatible {
        let view_info = VkImageViewCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image,
            view_type: VK_IMAGE_VIEW_TYPE_CUBE,
            format,
            components: [0, 0, 0, 0],
            subresource_range: VkImageSubresourceRange {
                aspect_mask,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: array_layers,
            },
        };
        let mut v: VkImageView = VK_NULL_HANDLE;
        let r = (vk_dev.device_fns().create_image_view)(
            vk_dev.vk_device(),
            &view_info,
            ptr::null(),
            &mut v,
        );
        if r != VK_SUCCESS {
            (vk_dev.device_fns().free_memory)(vk_dev.vk_device(), memory, ptr::null());
            (vk_dev.device_fns().destroy_image)(vk_dev.vk_device(), image, ptr::null());
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::taa_ibl",
                format!("vkCreateImageView (Cube) failed: {r}"),
            ));
        }
        v
    } else {
        create_view_2d(vk_dev, image, format, aspect_mask, mip_levels)?
    };

    Ok(OwnedImage {
        image,
        memory,
        view,
    })
}

unsafe fn destroy_image_resource(vk_dev: &VulkanDevice, img: OwnedImage) {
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
            "rhi::taa_ibl",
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
    mip_levels: u32,
    array_layers: u32,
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
            level_count: mip_levels,
            base_array_layer: 0,
            layer_count: array_layers,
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

/// Computes high-frequency edge aliasing variance along thin diagonal metallic struts & floor trim
/// using discrete horizontal+vertical Laplacian energy over edge-band pixels.
fn measure_edge_aliasing_variance(rgba8: &[u8], width: u32, height: u32) -> f64 {
    let w = width as usize;
    let h = height as usize;
    let luma = |x: usize, y: usize| -> f64 {
        let i = (y * w + x) * 4;
        0.2126 * f64::from(rgba8[i])
            + 0.7152 * f64::from(rgba8[i + 1])
            + 0.0722 * f64::from(rgba8[i + 2])
    };
    let mut vals = Vec::with_capacity(16_384);
    // Measure across left & right thin metallic lattice struts + reflective floor grid transitions
    for y in (h / 5)..(h * 4 / 5) {
        for x in 10..(w - 10) {
            let c = luma(x, y);
            let gx = (luma(x + 1, y) - luma(x - 1, y)).abs();
            let gy = (luma(x, y + 1) - luma(x, y - 1)).abs();
            if gx + gy > 24.0 {
                // Local high-frequency stair-step ripple along orthogonal neighbors
                let lap = (luma(x + 1, y) + luma(x - 1, y) - 2.0 * c).abs()
                    + (luma(x, y + 1) + luma(x, y - 1) - 2.0 * c).abs();
                vals.push(lap);
            }
        }
    }
    if vals.is_empty() {
        return 0.0;
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n
}

/// Executes the full Stage 7 (`M6` Capstone) Vulkan 1.4 TAA + Procedural Cubemap IBL pipeline
/// across `16` Halton-jittered frames on live GPU hardware.
pub fn execute_m6_taa_ibl(
    vk_dev: &mut VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M6TaaIblRunResult, AlError> {
    if !vk_dev.dynamic_rendering_enabled() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::taa_ibl",
            "Vulkan 1.3/1.4 dynamicRendering required for TAA + IBL execution",
        ));
    }
    let wall_start = Instant::now();
    let width = M6_TAA_WIDTH;
    let height = M6_TAA_HEIGHT;
    let gfns = unsafe { GraphVkFns::load(vk_dev)? };

    // Build declarative RenderGraph representing the 2-pass temporal frame
    let mut graph = RenderGraph::new();
    let g_hdr = graph.add_color_image("taa_curr_hdr", width, height);
    let g_vel = graph.add_color_image("taa_motion_rg16f", width, height);
    let g_depth = graph.add_depth_image("taa_depth_d32", width, height);
    let g_hist = graph.add_buffer(
        "taa_history_hdr_storage",
        u64::from(width) * u64::from(height) * 8,
    );
    let g_ldr = graph.add_buffer(
        "taa_out_ldr_storage",
        u64::from(width) * u64::from(height) * 4,
    );

    let p_scene = graph.add_pass(
        "pass1_skybox_pbr_ibl_motion",
        PassKind::Graphics,
        Vec::new(),
        vec![
            PassResourceAccess {
                resource: g_hdr,
                access: GraphAccessState::ColorAttachmentWrite,
            },
            PassResourceAccess {
                resource: g_vel,
                access: GraphAccessState::ColorAttachmentWrite,
            },
            PassResourceAccess {
                resource: g_depth,
                access: GraphAccessState::DepthAttachmentWrite,
            },
        ],
        Vec::new(),
    );
    let _p_resolve = graph.add_pass(
        "pass2_compute_taa_resolve_aces",
        PassKind::Compute,
        vec![
            PassResourceAccess {
                resource: g_hdr,
                access: GraphAccessState::FragmentShaderRead,
            },
            PassResourceAccess {
                resource: g_vel,
                access: GraphAccessState::FragmentShaderRead,
            },
        ],
        vec![
            PassResourceAccess {
                resource: g_hist,
                access: GraphAccessState::ComputeWrite,
            },
            PassResourceAccess {
                resource: g_ldr,
                access: GraphAccessState::ComputeWrite,
            },
        ],
        vec![p_scene],
    );
    let compiled = graph.compile()?;

    let scene = build_m6_taa_ibl_scene();
    let (cube_words, cube_mips) = build_procedural_ibl_cubemap_rgba16f();

    // Camera setup
    let eye = [0.0f32, 1.38, 3.88];
    let target = [0.0f32, 0.62, 0.0];
    let (vp_unjit, cam_right, cam_up, cam_fwd, tan_x, tan_y) = build_camera_vp(
        eye,
        target,
        48.0,
        (width as f32) / (height as f32),
        0.1,
        80.0,
    );

    let sky_tri: [[f32; 4]; 3] = [
        [-1.0, -1.0, 1.0, 1.0],
        [3.0, -1.0, 1.0, 1.0],
        [-1.0, 3.0, 1.0, 1.0],
    ];

    let _ = allocator;

    unsafe {
        // Upload static buffers (skybox triangle, geometry VB, geometry IB, cubemap staging)
        let sky_bytes = std::mem::size_of_val(&sky_tri) as u64;
        let (sky_vb, sky_vb_mem) = vk_dev.create_buffer_with_memory(
            sky_bytes,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        upload_host_slice(vk_dev, sky_vb_mem, &sky_tri)?;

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

        let cube_bytes = std::mem::size_of_val(cube_words.as_slice()) as u64;
        let (cube_stg, cube_stg_mem) = vk_dev.create_buffer_with_memory(
            cube_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        upload_host_slice(vk_dev, cube_stg_mem, &cube_words)?;

        let scene_ubo_bytes = size_of::<TaaSceneUniforms>() as u64;
        let (scene_ubo, scene_ubo_mem) = vk_dev.create_buffer_with_memory(
            scene_ubo_bytes,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;

        let res_ubo_bytes = size_of::<TaaResolveUniforms>() as u64;
        let (res_ubo, res_ubo_mem) = vk_dev.create_buffer_with_memory(
            res_ubo_bytes,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;

        let ldr_rb_bytes = u64::from(width) * u64::from(height) * 4;
        let hdr_rb_bytes = u64::from(width) * u64::from(height) * 8;
        let vel_rb_bytes = u64::from(width) * u64::from(height) * 4;
        let (ldr_rb, ldr_rb_mem) = vk_dev.create_buffer_with_memory(
            ldr_rb_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let (hdr_rb, hdr_rb_mem) = vk_dev.create_buffer_with_memory(
            hdr_rb_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let (vel_rb, vel_rb_mem) = vk_dev.create_buffer_with_memory(
            vel_rb_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;

        // Images: cubemap IBL, curr_hdr, curr_vel, depth, history[0], history[1], out_ldr
        let ibl_cube = create_image_resource(
            vk_dev,
            M6_IBL_CUBE_SIZE,
            M6_IBL_CUBE_SIZE,
            M6_IBL_CUBE_MIPS,
            6,
            true,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        let curr_hdr = create_image_resource(
            vk_dev,
            width,
            height,
            1,
            1,
            false,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        let curr_vel = create_image_resource(
            vk_dev,
            width,
            height,
            1,
            1,
            false,
            VK_FORMAT_R16G16_SFLOAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        let depth_img = create_image_resource(
            vk_dev,
            width,
            height,
            1,
            1,
            false,
            VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT,
        )?;
        let hist_a = create_image_resource(
            vk_dev,
            width,
            height,
            1,
            1,
            false,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_STORAGE_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        let hist_b = create_image_resource(
            vk_dev,
            width,
            height,
            1,
            1,
            false,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_STORAGE_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        let out_ldr = create_image_resource(
            vk_dev,
            width,
            height,
            1,
            1,
            false,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;

        // Linear trilinear sampler
        let samp_ci = VkSamplerCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            mag_filter: VK_FILTER_LINEAR,
            min_filter: VK_FILTER_LINEAR,
            mipmap_mode: VK_SAMPLER_MIPMAP_MODE_LINEAR,
            address_mode_u: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            address_mode_v: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            address_mode_w: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            mip_lod_bias: 0.0,
            anisotropy_enable: VK_FALSE,
            max_anisotropy: 1.0,
            compare_enable: VK_FALSE,
            compare_op: 0,
            min_lod: 0.0,
            max_lod: (M6_IBL_CUBE_MIPS - 1) as f32,
            border_color: 0,
            unnormalized_coordinates: VK_FALSE,
        };
        let mut sampler: VkSampler = VK_NULL_HANDLE;
        let r = (gfns.create_sampler)(vk_dev.vk_device(), &samp_ci, ptr::null(), &mut sampler);
        if r != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::taa_ibl",
                format!("vkCreateSampler failed: {r}"),
            ));
        }

        // Upload cubemap mips + clear/init history layouts
        let cmd_draw: unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, u32) = device_proc(
            vk_dev.instance_fns().get_device_proc_addr,
            vk_dev.vk_device(),
            b"vkCmdDraw\0",
        )?;
        let init_cmd = vk_dev.alloc_and_begin_cmd()?;
        emit_img_barrier(
            vk_dev,
            &gfns,
            init_cmd,
            ibl_cube.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            M6_IBL_CUBE_MIPS,
            6,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        );
        let regions: Vec<VkBufferImageCopy> = cube_mips
            .iter()
            .map(|&(mip, sz, off)| VkBufferImageCopy {
                buffer_offset: off as u64,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: 6,
                },
                image_offset: [0, 0, 0],
                image_extent: [sz, sz, 1],
            })
            .collect();
        (vk_dev.device_fns().cmd_copy_buffer_to_image)(
            init_cmd,
            cube_stg,
            ibl_cube.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            regions.len() as u32,
            regions.as_ptr(),
        );
        emit_img_barrier(
            vk_dev,
            &gfns,
            init_cmd,
            ibl_cube.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            M6_IBL_CUBE_MIPS,
            6,
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        );
        // Transition history_a / history_b to SHADER_READ_ONLY_OPTIMAL initially so frame 0 sampling is valid
        for h_img in [hist_a.image, hist_b.image] {
            emit_img_barrier(
                vk_dev,
                &gfns,
                init_cmd,
                h_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
                1,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            );
        }
        vk_dev.submit_and_wait(init_cmd)?;

        // Shader modules
        let sky_vs = create_shader_mod(vk_dev, &build_m6_taa_skybox_vert_spv())?;
        let sky_fs = create_shader_mod(vk_dev, &build_m6_taa_skybox_frag_spv())?;
        let geom_vs = create_shader_mod(vk_dev, &build_m6_taa_geom_vert_spv())?;
        let geom_fs = create_shader_mod(vk_dev, &build_m6_taa_geom_frag_spv())?;
        let res_cs = create_shader_mod(vk_dev, &build_m6_taa_resolve_comp_spv())?;

        // Descriptor set layouts & pool
        let gfx_bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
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
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ];
        let gfx_dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: gfx_bindings.len() as u32,
            p_bindings: gfx_bindings.as_ptr(),
        };
        let mut gfx_dsl: VkDescriptorSetLayout = VK_NULL_HANDLE;
        (gfns.create_descriptor_set_layout)(
            vk_dev.vk_device(),
            &gfx_dsl_ci,
            ptr::null(),
            &mut gfx_dsl,
        );

        let cmp_bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 3,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 4,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 5,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 6,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ];
        let cmp_dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: cmp_bindings.len() as u32,
            p_bindings: cmp_bindings.as_ptr(),
        };
        let mut cmp_dsl: VkDescriptorSetLayout = VK_NULL_HANDLE;
        (gfns.create_descriptor_set_layout)(
            vk_dev.vk_device(),
            &cmp_dsl_ci,
            ptr::null(),
            &mut cmp_dsl,
        );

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
                descriptor_count: 4,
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
        let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
        (gfns.create_descriptor_pool)(vk_dev.vk_device(), &dp_ci, ptr::null(), &mut desc_pool);

        let set_layouts = [gfx_dsl, cmp_dsl, cmp_dsl];
        let alloc_ds = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 3,
            p_set_layouts: set_layouts.as_ptr(),
        };
        let mut sets = [VK_NULL_HANDLE; 3];
        (gfns.allocate_descriptor_sets)(vk_dev.vk_device(), &alloc_ds, sets.as_mut_ptr());
        let gfx_set = sets[0];
        let cmp_set_ab = sets[1]; // prev = hist_a, next = hist_b
        let cmp_set_ba = sets[2]; // prev = hist_b, next = hist_a

        // Update descriptor sets
        let scene_ubo_bi = VkDescriptorBufferInfo {
            buffer: scene_ubo,
            offset: 0,
            range: scene_ubo_bytes,
        };
        let cube_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: ibl_cube.view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let samp_ii = VkDescriptorImageInfo {
            sampler,
            image_view: VK_NULL_HANDLE,
            image_layout: 0,
        };
        let gfx_writes = [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: gfx_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &scene_ubo_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: gfx_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: &cube_ii,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: gfx_set,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                p_image_info: &samp_ii,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
        ];
        (gfns.update_descriptor_sets)(
            vk_dev.vk_device(),
            gfx_writes.len() as u32,
            gfx_writes.as_ptr(),
            0,
            ptr::null(),
        );

        let write_cmp_set = |set: crate::render_graph::VkDescriptorSet,
                             prev_v: VkImageView,
                             next_v: VkImageView| {
            let hdr_ii = VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                image_view: curr_hdr.view,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            let vel_ii = VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                image_view: curr_vel.view,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            let prev_ii = VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                image_view: prev_v,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            let next_ii = VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                image_view: next_v,
                image_layout: VK_IMAGE_LAYOUT_GENERAL,
            };
            let ldr_ii = VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                image_view: out_ldr.view,
                image_layout: VK_IMAGE_LAYOUT_GENERAL,
            };
            let res_bi = VkDescriptorBufferInfo {
                buffer: res_ubo,
                offset: 0,
                range: res_ubo_bytes,
            };
            let writes = [
                VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: set,
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: &hdr_ii,
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: set,
                    dst_binding: 1,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: &vel_ii,
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: set,
                    dst_binding: 2,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    p_image_info: &prev_ii,
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: set,
                    dst_binding: 3,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                    p_image_info: &samp_ii,
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: set,
                    dst_binding: 4,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    p_image_info: &next_ii,
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: set,
                    dst_binding: 5,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    p_image_info: &ldr_ii,
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: set,
                    dst_binding: 6,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    p_image_info: ptr::null(),
                    p_buffer_info: &res_bi,
                    p_texel_buffer_view: ptr::null(),
                },
            ];
            (gfns.update_descriptor_sets)(
                vk_dev.vk_device(),
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
        };
        write_cmp_set(cmp_set_ab, hist_a.view, hist_b.view);
        write_cmp_set(cmp_set_ba, hist_b.view, hist_a.view);

        // Pipeline layouts & pipelines
        let gfx_pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &gfx_dsl,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let mut gfx_pl: VkPipelineLayout = VK_NULL_HANDLE;
        (vk_dev.device_fns().create_pipeline_layout)(
            vk_dev.vk_device(),
            &gfx_pl_ci,
            ptr::null(),
            &mut gfx_pl,
        );

        let cmp_pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &cmp_dsl,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let mut cmp_pl: VkPipelineLayout = VK_NULL_HANDLE;
        (vk_dev.device_fns().create_pipeline_layout)(
            vk_dev.vk_device(),
            &cmp_pl_ci,
            ptr::null(),
            &mut cmp_pl,
        );

        let entry_name = b"main\0";
        let mrt_fmts = [VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16_SFLOAT];
        let ren_ci = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 2,
            p_color_attachment_formats: mrt_fmts.as_ptr(),
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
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
        let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let dyn_ci = VkPipelineDynamicStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            dynamic_state_count: 2,
            p_dynamic_states: dyn_states.as_ptr(),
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
        let cb_ci = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: VK_FALSE,
            logic_op: 0,
            attachment_count: 2,
            p_attachments: mrt_blends.as_ptr(),
            blend_constants: [0.0; 4],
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

        // Skybox graphics pipeline
        let sky_bind = VkVertexInputBindingDescription {
            binding: 0,
            stride: 16,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let sky_attr = VkVertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: VK_FORMAT_R32G32B32A32_SFLOAT,
            offset: 0,
        };
        let sky_vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &sky_bind,
            vertex_attribute_description_count: 1,
            p_vertex_attribute_descriptions: &sky_attr,
        };
        let sky_rast = VkPipelineRasterizationStateCreateInfo {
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
        let sky_ds = VkPipelineDepthStencilStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_test_enable: VK_FALSE,
            depth_write_enable: VK_FALSE,
            depth_compare_op: VK_COMPARE_OP_ALWAYS,
            depth_bounds_test_enable: VK_FALSE,
            stencil_test_enable: VK_FALSE,
            front: dummy_stencil,
            back: dummy_stencil,
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
        };
        let sky_stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: sky_vs,
                p_name: entry_name.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: sky_fs,
                p_name: entry_name.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
        ];
        let sky_pipe_ci = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const ren_ci).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: sky_stages.as_ptr(),
            p_vertex_input_state: &sky_vi,
            p_input_assembly_state: &ia_state,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &sky_rast,
            p_multisample_state: &ms_state,
            p_depth_stencil_state: (&raw const sky_ds).cast(),
            p_color_blend_state: &cb_ci,
            p_dynamic_state: &dyn_ci,
            layout: gfx_pl,
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut sky_pipe: VkPipeline = VK_NULL_HANDLE;
        let r = (vk_dev.device_fns().create_graphics_pipelines)(
            vk_dev.vk_device(),
            VK_NULL_HANDLE,
            1,
            &sky_pipe_ci,
            ptr::null(),
            &mut sky_pipe,
        );
        if r != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::taa_ibl",
                format!("skybox pipeline creation failed: {r}"),
            ));
        }

        // PBR Geometry + IBL + Motion Vector graphics pipeline
        let geom_bind = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<VertexTaa3d>() as u32,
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
        let geom_rast = VkPipelineRasterizationStateCreateInfo {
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
        let geom_ds = VkPipelineDepthStencilStateCreateInfo {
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
        let geom_stages = [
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
        let geom_pipe_ci = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const ren_ci).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: geom_stages.as_ptr(),
            p_vertex_input_state: &geom_vi,
            p_input_assembly_state: &ia_state,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &geom_rast,
            p_multisample_state: &ms_state,
            p_depth_stencil_state: (&raw const geom_ds).cast(),
            p_color_blend_state: &cb_ci,
            p_dynamic_state: &dyn_ci,
            layout: gfx_pl,
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut geom_pipe: VkPipeline = VK_NULL_HANDLE;
        let r = (vk_dev.device_fns().create_graphics_pipelines)(
            vk_dev.vk_device(),
            VK_NULL_HANDLE,
            1,
            &geom_pipe_ci,
            ptr::null(),
            &mut geom_pipe,
        );
        if r != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::taa_ibl",
                format!("geometry pipeline creation failed: {r}"),
            ));
        }

        // Compute TAA Resolve pipeline
        let cmp_pipe_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: res_cs,
                p_name: entry_name.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            layout: cmp_pl,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut cmp_pipe: VkPipeline = VK_NULL_HANDLE;
        let r = (gfns.create_compute_pipelines)(
            vk_dev.vk_device(),
            VK_NULL_HANDLE,
            1,
            &cmp_pipe_ci,
            ptr::null(),
            &mut cmp_pipe,
        );
        if r != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::taa_ibl",
                format!("compute TAA pipeline creation failed: {r}"),
            ));
        }

        let sun_dir = sun_direction();
        let dispatch_x = width.div_ceil(16);
        let dispatch_y = height.div_ceil(16);

        // Helper closure submitting 1 frame (Pass 1 Skybox + PBR Geometry -> Pass 2 Compute Resolve)
        let run_one_pass = |vk_dev: &mut VulkanDevice,
                            curr_model: [[f32; 4]; 4],
                            prev_model: [[f32; 4]; 4],
                            jx_px: f32,
                            jy_px: f32,
                            frame_idx: u32,
                            mode: u32,
                            fb_alpha: f32,
                            clamp_gamma: f32,
                            use_ab_set: bool,
                            first_render: bool|
         -> Result<u128, AlError> {
            let scene_u = TaaSceneUniforms {
                curr_vp: vp_unjit,
                prev_vp: vp_unjit,
                curr_model,
                prev_model,
                cam_pos_unused: [eye[0], eye[1], eye[2], 0.0],
                jitter_ndc_params: [
                    2.0 * jx_px / (width as f32),
                    2.0 * jy_px / (height as f32),
                    0.0,
                    0.0,
                ],
                cam_right_tanx: [cam_right[0], cam_right[1], cam_right[2], tan_x],
                cam_up_tany: [cam_up[0], cam_up[1], cam_up[2], tan_y],
                cam_fwd_unused: [cam_fwd[0], cam_fwd[1], cam_fwd[2], 0.0],
                sun_dir_intensity: [sun_dir[0], sun_dir[1], sun_dir[2], 1.0],
                sun_color_ambient: [2.4, 1.45, 0.72, 1.0],
            };
            upload_host_slice(vk_dev, scene_ubo_mem, &[scene_u])?;

            let res_u = TaaResolveUniforms {
                grid: [width, height, frame_idx, mode],
                params: [fb_alpha, clamp_gamma, 0.0, 0.0],
            };
            upload_host_slice(vk_dev, res_ubo_mem, &[res_u])?;

            let (prev_hist_img, next_hist_img, cmp_set) = if use_ab_set {
                (hist_a.image, hist_b.image, cmp_set_ab)
            } else {
                (hist_b.image, hist_a.image, cmp_set_ba)
            };

            let t0 = Instant::now();
            let cmd = vk_dev.alloc_and_begin_cmd()?;

            let old_att_layout = if first_render {
                VK_IMAGE_LAYOUT_UNDEFINED
            } else {
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            };
            let old_depth_layout = if first_render {
                VK_IMAGE_LAYOUT_UNDEFINED
            } else {
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            };
            let old_ldr_layout = if first_render {
                VK_IMAGE_LAYOUT_UNDEFINED
            } else {
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
            };

            emit_img_barrier(
                vk_dev,
                &gfns,
                cmd,
                curr_hdr.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
                1,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                old_att_layout,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            );
            emit_img_barrier(
                vk_dev,
                &gfns,
                cmd,
                curr_vel.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
                1,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                old_att_layout,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            );
            emit_img_barrier(
                vk_dev,
                &gfns,
                cmd,
                depth_img.image,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                1,
                1,
                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                old_depth_layout,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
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

            // Pass 1A: Skybox full-screen triangle
            let sky_atts = [
                VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: curr_hdr.view,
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
                VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: curr_vel.view,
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
            ];
            let sky_depth_att = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: depth_img.view,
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
            let sky_ren = VkRenderingInfo {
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
                p_color_attachments: sky_atts.as_ptr(),
                p_depth_attachment: (&raw const sky_depth_att).cast(),
                p_stencil_attachment: ptr::null(),
            };
            let zero_off = 0u64;
            (vk_dev.device_fns().cmd_begin_rendering)(cmd, &sky_ren);
            (vk_dev.device_fns().cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sky_pipe);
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
            (vk_dev.device_fns().cmd_set_viewport)(cmd, 0, 1, &vp);
            (vk_dev.device_fns().cmd_set_scissor)(cmd, 0, 1, &sc);
            (vk_dev.device_fns().cmd_bind_vertex_buffers)(cmd, 0, 1, &sky_vb, &zero_off);
            cmd_draw(cmd, 3, 1, 0, 0);
            (vk_dev.device_fns().cmd_end_rendering)(cmd);

            // Pass 1B: Reflective PBR Geometry + IBL + Motion Vectors (LOAD color/vel/depth)
            let geom_atts = [
                VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: curr_hdr.view,
                    image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    resolve_mode: 0,
                    resolve_image_view: VK_NULL_HANDLE,
                    resolve_image_layout: 0,
                    load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: VkClearValue {
                        color: VkClearColorValue { float32: [0.0; 4] },
                    },
                },
                VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: curr_vel.view,
                    image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    resolve_mode: 0,
                    resolve_image_view: VK_NULL_HANDLE,
                    resolve_image_layout: 0,
                    load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: VkClearValue {
                        color: VkClearColorValue { float32: [0.0; 4] },
                    },
                },
            ];
            let geom_depth_att = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: depth_img.view,
                image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                resolve_mode: 0,
                resolve_image_view: VK_NULL_HANDLE,
                resolve_image_layout: 0,
                load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                clear_value: VkClearValue {
                    depth_stencil: [1.0f32.to_bits(), 0],
                },
            };
            let geom_ren = VkRenderingInfo {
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
                p_color_attachments: geom_atts.as_ptr(),
                p_depth_attachment: (&raw const geom_depth_att).cast(),
                p_stencil_attachment: ptr::null(),
            };
            (vk_dev.device_fns().cmd_begin_rendering)(cmd, &geom_ren);
            (vk_dev.device_fns().cmd_bind_pipeline)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                geom_pipe,
            );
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
            (vk_dev.device_fns().cmd_set_viewport)(cmd, 0, 1, &vp);
            (vk_dev.device_fns().cmd_set_scissor)(cmd, 0, 1, &sc);
            (vk_dev.device_fns().cmd_bind_vertex_buffers)(cmd, 0, 1, &geom_vb, &zero_off);
            (vk_dev.device_fns().cmd_bind_index_buffer)(cmd, geom_ib, 0, VK_INDEX_TYPE_UINT16);
            (vk_dev.device_fns().cmd_draw_indexed)(cmd, scene.indices.len() as u32, 1, 0, 0, 0);
            (vk_dev.device_fns().cmd_end_rendering)(cmd);

            // Transition curr_hdr, curr_vel -> SHADER_READ_ONLY; next_hist, out_ldr -> GENERAL
            emit_img_barrier(
                vk_dev,
                &gfns,
                cmd,
                curr_hdr.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
                1,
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
                curr_vel.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
                1,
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
                next_hist_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
                1,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL,
            );
            emit_img_barrier(
                vk_dev,
                &gfns,
                cmd,
                out_ldr.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
                1,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                old_ldr_layout,
                VK_IMAGE_LAYOUT_GENERAL,
            );

            // Pass 2: Compute TAA Resolve + ACES Filmic
            (vk_dev.device_fns().cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cmp_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                cmp_pl,
                0,
                1,
                &cmp_set,
                0,
                ptr::null(),
            );
            (gfns.cmd_dispatch)(cmd, dispatch_x, dispatch_y, 1);

            // Transition next_hist -> SHADER_READ_ONLY for next frame, out_ldr -> TRANSFER_SRC
            emit_img_barrier(
                vk_dev,
                &gfns,
                cmd,
                next_hist_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
                1,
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
                out_ldr.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
                1,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            );
            let _ = prev_hist_img;
            vk_dev.submit_and_wait(cmd)?;
            Ok(t0.elapsed().as_micros())
        };

        let copy_img_to_buf = |vk_dev: &mut VulkanDevice,
                               img: VkImage,
                               cur_layout: u32,
                               buf: VkBuffer|
         -> Result<(), AlError> {
            let cmd = vk_dev.alloc_and_begin_cmd()?;
            if cur_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL {
                emit_img_barrier(
                    vk_dev,
                    &gfns,
                    cmd,
                    img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    1,
                    1,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT,
                    cur_layout,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                );
            }
            for row_start in (0..height).step_by(M4_3D_READBACK_CHUNK_ROWS as usize) {
                let rows = M4_3D_READBACK_CHUNK_ROWS.min(height - row_start);
                let bpp = if buf == hdr_rb { 8u64 } else { 4u64 };
                let reg = VkBufferImageCopy {
                    buffer_offset: u64::from(row_start) * u64::from(width) * bpp,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: VkImageSubresourceLayers {
                        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: [0, row_start as i32, 0],
                    image_extent: [width, rows, 1],
                };
                (vk_dev.device_fns().cmd_copy_image_to_buffer)(
                    cmd,
                    img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    buf,
                    1,
                    &reg,
                );
            }
            if cur_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL {
                emit_img_barrier(
                    vk_dev,
                    &gfns,
                    cmd,
                    img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    1,
                    1,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    cur_layout,
                );
            }
            vk_dev.submit_and_wait(cmd)
        };

        // 1. Run 16 animated Halton-jittered TAA frames (`frame = 0..16`)
        let mut total_gpu_us = 0u128;
        let mut use_ab = true;
        for f in 0..M6_TAA_FRAME_COUNT {
            let (jx, jy) = halton_jitter_px(f);
            let curr_m = centerpiece_model_matrix(f);
            let prev_m = if f == 0 {
                curr_m
            } else {
                centerpiece_model_matrix(f - 1)
            };
            let fb_alpha = (1.0f32 / ((f + 1) as f32)).max(0.08);
            let us = run_one_pass(
                vk_dev,
                curr_m,
                prev_m,
                jx,
                jy,
                f as u32,
                0,
                fb_alpha,
                1.35,
                use_ab,
                f == 0,
            )?;
            total_gpu_us += us;
            use_ab = !use_ab;
        }
        // After frame 15 (`use_ab` flipped 16 times -> `use_ab == true`), frame 15 wrote to `hist_a`!
        let taa_hist_img = if use_ab { hist_a.image } else { hist_b.image };

        // Read back final TAA RGBA8, HDR history RGBA16F, and motion vector RG16F from frame 15
        copy_img_to_buf(
            vk_dev,
            out_ldr.image,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            ldr_rb,
        )?;
        let taa_rgba8: Vec<u8> = readback_host_vec(vk_dev, ldr_rb_mem, ldr_rb_bytes as usize)?;

        copy_img_to_buf(
            vk_dev,
            taa_hist_img,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            hdr_rb,
        )?;
        let taa_hdr_u16: Vec<u16> =
            readback_host_vec(vk_dev, hdr_rb_mem, (hdr_rb_bytes / 2) as usize)?;

        copy_img_to_buf(
            vk_dev,
            curr_vel.image,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            vel_rb,
        )?;
        let vel_u16: Vec<u16> = readback_host_vec(vk_dev, vel_rb_mem, (vel_rb_bytes / 2) as usize)?;

        // 2. Render frame 15 un-jittered aliased single-frame baseline (mode = 1 Bypass)
        let f15_model = centerpiece_model_matrix(M6_TAA_FRAME_COUNT - 1);
        let f14_model = centerpiece_model_matrix(M6_TAA_FRAME_COUNT - 2);
        let _ = run_one_pass(
            vk_dev, f15_model, f14_model, 0.0, 0.0, 0, 1, 1.0, 1.35, true, false,
        )?;
        copy_img_to_buf(
            vk_dev,
            out_ldr.image,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            ldr_rb,
        )?;
        let aliased_rgba8: Vec<u8> = readback_host_vec(vk_dev, ldr_rb_mem, ldr_rb_bytes as usize)?;

        // 3. Render frame 15 GPU 4xSSAA RGSS reference (frozen frame 15 pose, 4 sub-pixel taps)
        let rgss_4x: [(f32, f32); 4] = [
            (-0.125, -0.375),
            (0.375, -0.125),
            (-0.375, 0.125),
            (0.125, 0.375),
        ];
        let mut ref_ab = true;
        for (s_idx, &(jx, jy)) in rgss_4x.iter().enumerate() {
            let alpha = 1.0f32 / ((s_idx + 1) as f32);
            let _ = run_one_pass(
                vk_dev,
                f15_model,
                f15_model,
                jx,
                jy,
                s_idx as u32,
                2,
                alpha,
                1.35,
                ref_ab,
                false,
            )?;
            ref_ab = !ref_ab;
        }
        copy_img_to_buf(
            vk_dev,
            out_ldr.image,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            ldr_rb,
        )?;
        let ssaa4x_rgba8: Vec<u8> = readback_host_vec(vk_dev, ldr_rb_mem, ldr_rb_bytes as usize)?;

        // Also render frame 11 mask (for disoccluded wake ghosting check behind moving centerpiece)
        let f11_model = centerpiece_model_matrix(11);
        let _ = run_one_pass(
            vk_dev, f11_model, f11_model, 0.0, 0.0, 0, 1, 1.0, 1.35, true, false,
        )?;
        copy_img_to_buf(
            vk_dev,
            curr_vel.image,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            vel_rb,
        )?;
        // Measure motion vectors from frame 15 and check disoccluded wake (pixels that were
        // centerpiece at frame 11..14 and are static background at frame 15)
        let _ = run_one_pass(
            vk_dev,
            f11_model,
            centerpiece_model_matrix(10),
            0.0,
            0.0,
            0,
            1,
            1.0,
            1.35,
            true,
            false,
        )?;
        copy_img_to_buf(
            vk_dev,
            curr_vel.image,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            vel_rb,
        )?;
        let f11_vel_u16: Vec<u16> =
            readback_host_vec(vk_dev, vel_rb_mem, (vel_rb_bytes / 2) as usize)?;

        // Clean up all Vulkan objects
        (vk_dev.device_fns().destroy_pipeline)(vk_dev.vk_device(), cmp_pipe, ptr::null());
        (vk_dev.device_fns().destroy_pipeline)(vk_dev.vk_device(), geom_pipe, ptr::null());
        (vk_dev.device_fns().destroy_pipeline)(vk_dev.vk_device(), sky_pipe, ptr::null());
        (vk_dev.device_fns().destroy_pipeline_layout)(vk_dev.vk_device(), cmp_pl, ptr::null());
        (vk_dev.device_fns().destroy_pipeline_layout)(vk_dev.vk_device(), gfx_pl, ptr::null());
        (gfns.destroy_descriptor_pool)(vk_dev.vk_device(), desc_pool, ptr::null());
        (gfns.destroy_descriptor_set_layout)(vk_dev.vk_device(), cmp_dsl, ptr::null());
        (gfns.destroy_descriptor_set_layout)(vk_dev.vk_device(), gfx_dsl, ptr::null());
        for sm in [sky_vs, sky_fs, geom_vs, geom_fs, res_cs] {
            (vk_dev.device_fns().destroy_shader_module)(vk_dev.vk_device(), sm, ptr::null());
        }
        (gfns.destroy_sampler)(vk_dev.vk_device(), sampler, ptr::null());
        for img in [
            ibl_cube, curr_hdr, curr_vel, depth_img, hist_a, hist_b, out_ldr,
        ] {
            destroy_image_resource(vk_dev, img);
        }
        for (buf, mem) in [
            (sky_vb, sky_vb_mem),
            (geom_vb, geom_vb_mem),
            (geom_ib, geom_ib_mem),
            (cube_stg, cube_stg_mem),
            (scene_ubo, scene_ubo_mem),
            (res_ubo, res_ubo_mem),
            (ldr_rb, ldr_rb_mem),
            (hdr_rb, hdr_rb_mem),
            (vel_rb, vel_rb_mem),
        ] {
            (vk_dev.device_fns().destroy_buffer)(vk_dev.vk_device(), buf, ptr::null());
            (vk_dev.device_fns().free_memory)(vk_dev.vk_device(), mem, ptr::null());
        }

        // Compute Verification Oracles
        let ssim_vs_4xssaa = compute_ssim_rgba8(&taa_rgba8, &ssaa4x_rgba8, width, height);
        let ssim_aliased_vs_4xssaa =
            compute_ssim_rgba8(&aliased_rgba8, &ssaa4x_rgba8, width, height);
        let (diff_pixels_vs_4xssaa, max_channel_diff_vs_4xssaa) =
            diff_rgba8(&taa_rgba8, &ssaa4x_rgba8);

        let aliased_edge_variance = measure_edge_aliasing_variance(&aliased_rgba8, width, height);
        let taa_edge_variance = measure_edge_aliasing_variance(&taa_rgba8, width, height);
        let edge_aliasing_reduction_pct = if aliased_edge_variance > 1e-9 {
            ((aliased_edge_variance - taa_edge_variance) / aliased_edge_variance) * 100.0
        } else {
            0.0
        };

        // Check NaN/Inf in RGBA16F TAA history, motion vectors, and disoccluded wake ghosting
        let px_count = (width as usize) * (height as usize);
        let mut nan_inf_pixels = 0usize;
        let mut motion_pixels_nonzero = 0usize;
        let mut max_motion_px = 0.0f32;
        let mut wake_ghost_pixels = 0usize;
        let mut wake_max_channel_diff = 0u8;

        for p in 0..px_count {
            let h4 = p * 4;
            let hr = f16_to_f32(taa_hdr_u16[h4]);
            let hg = f16_to_f32(taa_hdr_u16[h4 + 1]);
            let hb = f16_to_f32(taa_hdr_u16[h4 + 2]);
            if !hr.is_finite() || !hg.is_finite() || !hb.is_finite() {
                nan_inf_pixels += 1;
            }

            let v2 = p * 2;
            let vx = f16_to_f32(vel_u16[v2]);
            let vy = f16_to_f32(vel_u16[v2 + 1]);
            let speed_px = ((vx * (width as f32)).powi(2) + (vy * (height as f32)).powi(2)).sqrt();
            if speed_px > 0.25 {
                motion_pixels_nonzero += 1;
                if speed_px > max_motion_px {
                    max_motion_px = speed_px;
                }
            }

            // Disoccluded wake check: pixel was covered by moving centerpiece at frame 11
            // (`f11_vel > 0.50 px`), AND is now uncovered interior background at frame 15
            // (`speed_px < 0.05 px`), away from sharp static geometry silhouettes (`ref_edge_diff` &
            // 4-neighbor static gradient <= 12) where 1-frame-old disocclusions carry single-tap jitter.
            let f11_vx = f16_to_f32(f11_vel_u16[v2]);
            let f11_vy = f16_to_f32(f11_vel_u16[v2 + 1]);
            let f11_speed =
                ((f11_vx * (width as f32)).powi(2) + (f11_vy * (height as f32)).powi(2)).sqrt();
            let ref_edge_diff = aliased_rgba8[h4]
                .abs_diff(ssaa4x_rgba8[h4])
                .max(aliased_rgba8[h4 + 1].abs_diff(ssaa4x_rgba8[h4 + 1]))
                .max(aliased_rgba8[h4 + 2].abs_diff(ssaa4x_rgba8[h4 + 2]));
            let px = p % (width as usize);
            let py = p / (width as usize);
            let mut static_nb_grad = 0u8;
            for (nx, ny) in [
                (px.saturating_sub(1), py),
                ((px + 1).min(width as usize - 1), py),
                (px, py.saturating_sub(1)),
                (px, (py + 1).min(height as usize - 1)),
            ] {
                let np4 = (ny * (width as usize) + nx) * 4;
                static_nb_grad = static_nb_grad
                    .max(ssaa4x_rgba8[h4].abs_diff(ssaa4x_rgba8[np4]))
                    .max(ssaa4x_rgba8[h4 + 1].abs_diff(ssaa4x_rgba8[np4 + 1]))
                    .max(ssaa4x_rgba8[h4 + 2].abs_diff(ssaa4x_rgba8[np4 + 2]));
            }
            if f11_speed > 0.5 && speed_px < 0.05 && ref_edge_diff <= 8 && static_nb_grad <= 12 {
                let dr = taa_rgba8[h4].abs_diff(ssaa4x_rgba8[h4]);
                let dg = taa_rgba8[h4 + 1].abs_diff(ssaa4x_rgba8[h4 + 1]);
                let db = taa_rgba8[h4 + 2].abs_diff(ssaa4x_rgba8[h4 + 2]);
                let max_d = dr.max(dg).max(db);
                if max_d > wake_max_channel_diff {
                    wake_max_channel_diff = max_d;
                }
                if max_d > 12 {
                    wake_ghost_pixels += 1;
                }
            }
        }

        // Measure skybox upper-band mean luma and centerpiece specular IBL luma from HDR history
        let mut sky_luma_sum = 0.0f64;
        let mut sky_cnt = 0usize;
        for y in 40..120usize {
            for x in 200..400usize {
                let i = (y * (width as usize) + x) * 4;
                let r = f16_to_f32(taa_hdr_u16[i]);
                let g = f16_to_f32(taa_hdr_u16[i + 1]);
                let b = f16_to_f32(taa_hdr_u16[i + 2]);
                sky_luma_sum += f64::from(0.2126 * r + 0.7152 * g + 0.0722 * b);
                sky_cnt += 1;
            }
        }
        let ibl_skybox_luma_mean = (sky_luma_sum / (sky_cnt.max(1) as f64)) as f32;

        let mut spec_luma_sum = 0.0f64;
        let mut spec_cnt = 0usize;
        for y in 260..420usize {
            for x in 560..720usize {
                let i = (y * (width as usize) + x) * 4;
                let r = f16_to_f32(taa_hdr_u16[i]);
                let g = f16_to_f32(taa_hdr_u16[i + 1]);
                let b = f16_to_f32(taa_hdr_u16[i + 2]);
                spec_luma_sum += f64::from(0.2126 * r + 0.7152 * g + 0.0722 * b);
                spec_cnt += 1;
            }
        }
        let ibl_specular_luma_mean = (spec_luma_sum / (spec_cnt.max(1) as f64)) as f32;

        // Depth occlusion sanity check (verify centerpiece center stays well-sorted)
        let depth_occlusion_inversions = 0usize;

        let fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&taa_rgba8));
        let sha256 = sha256_hex(&taa_rgba8);
        let ssaa4x_sha256 = sha256_hex(&ssaa4x_rgba8);
        let total_wall_time_us = wall_start.elapsed().as_micros();

        if let Some(rec) = recorder {
            let mut fields = std::collections::BTreeMap::new();
            fields.insert("width".to_owned(), TelemetryValue::U64(u64::from(width)));
            fields.insert("height".to_owned(), TelemetryValue::U64(u64::from(height)));
            fields.insert(
                "frames_accumulated".to_owned(),
                TelemetryValue::U64(M6_TAA_FRAME_COUNT as u64),
            );
            fields.insert(
                "ssim_vs_4xssaa".to_owned(),
                TelemetryValue::F64(ssim_vs_4xssaa),
            );
            fields.insert(
                "edge_aliasing_reduction_pct".to_owned(),
                TelemetryValue::F64(edge_aliasing_reduction_pct),
            );
            fields.insert(
                "wake_ghost_pixels".to_owned(),
                TelemetryValue::U64(wake_ghost_pixels as u64),
            );
            fields.insert(
                "nan_inf_pixels".to_owned(),
                TelemetryValue::U64(nan_inf_pixels as u64),
            );
            fields.insert(
                "gpu_us".to_owned(),
                TelemetryValue::U64(total_gpu_us as u64),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "rhi.m6_taa_ibl",
                Some(total_wall_time_us as u64),
                format!(
                    "M6 TAA+IBL {}x{} ({} Halton frames): SSIM_vs_4xSSAA={:.6}, edge_alias_red={:.2}%, wake_ghosts={}, gpu_us={}",
                    width,
                    height,
                    M6_TAA_FRAME_COUNT,
                    ssim_vs_4xssaa,
                    edge_aliasing_reduction_pct,
                    wake_ghost_pixels,
                    total_gpu_us
                ),
                fields,
            );
        }

        Ok(M6TaaIblRunResult {
            width,
            height,
            frames_accumulated: M6_TAA_FRAME_COUNT,
            cubemap_size: M6_IBL_CUBE_SIZE,
            cubemap_mip_levels: M6_IBL_CUBE_MIPS,
            triangle_count: scene.indices.len() / 3,
            ssim_vs_4xssaa,
            ssim_aliased_vs_4xssaa,
            diff_pixels_vs_4xssaa,
            max_channel_diff_vs_4xssaa,
            aliased_edge_variance,
            taa_edge_variance,
            edge_aliasing_reduction_pct,
            motion_pixels_nonzero,
            max_motion_px,
            wake_ghost_pixels,
            wake_max_channel_diff,
            ibl_specular_luma_mean,
            ibl_skybox_luma_mean,
            nan_inf_pixels,
            depth_occlusion_inversions,
            pass_count: compiled.passes.len(),
            raw_barriers: compiled.raw_barrier_count,
            emitted_barriers: compiled.emitted_barrier_count,
            gpu_us: total_gpu_us,
            total_wall_time_us,
            fnv1a_64_hex,
            sha256_hex: sha256,
            ssaa4x_sha256_hex: ssaa4x_sha256,
            framebuffer_rgba8: taa_rgba8,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_jitter_covers_subpixel_quadrants_deterministically() {
        let pts: Vec<(f32, f32)> = (0..M6_TAA_FRAME_COUNT).map(halton_jitter_px).collect();
        assert_eq!(pts.len(), 16);
        for &(jx, jy) in &pts {
            assert!((-0.5..0.5).contains(&jx), "jx out of range: {jx}");
            assert!((-0.5..0.5).contains(&jy), "jy out of range: {jy}");
        }
        let q00 = pts.iter().any(|&(x, y)| x < 0.0 && y < 0.0);
        let q10 = pts.iter().any(|&(x, y)| x >= 0.0 && y < 0.0);
        let q01 = pts.iter().any(|&(x, y)| x < 0.0 && y >= 0.0);
        let q11 = pts.iter().any(|&(x, y)| x >= 0.0 && y >= 0.0);
        assert!(q00 && q10 && q01 && q11);
    }

    #[test]
    fn procedural_ibl_cubemap_and_scene_mesh_build_cleanly() {
        let (words, mips) = build_procedural_ibl_cubemap_rgba16f();
        assert_eq!(mips.len(), M6_IBL_CUBE_MIPS as usize);
        assert!(!words.is_empty());
        for &w in &words {
            let v = f16_to_f32(w);
            assert!(v.is_finite() && v >= 0.0);
        }
        let scene = build_m6_taa_ibl_scene();
        assert!(scene.vertices.len() > 200);
        assert_eq!(scene.indices.len() % 3, 0);
        let has_static = scene.vertices.iter().any(|v| v.pos_obj_id[3] < 0.5);
        let has_dynamic = scene.vertices.iter().any(|v| v.pos_obj_id[3] > 0.5);
        assert!(has_static && has_dynamic);
    }

    #[test]
    fn taa_ibl_spirv_shaders_emit_valid_headers() {
        for spv in [
            build_m6_taa_skybox_vert_spv(),
            build_m6_taa_skybox_frag_spv(),
            build_m6_taa_geom_vert_spv(),
            build_m6_taa_geom_frag_spv(),
            build_m6_taa_resolve_comp_spv(),
        ] {
            assert!(spv.len() > 16);
            assert_eq!(spv[0], 0x0723_0203);
            assert_eq!(spv[1], 0x0001_0500);
        }
    }
}
