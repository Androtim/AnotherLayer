//! Stage 7 (`M6`) 2-Cascade Directional Soft Shadow Maps (`CSM` + `3x3 PCF`) &
//! GPU Indirect Compute Dispatch (`vkCmdDispatchIndirect`) (`--m6-csm-indirect`).
//!
//! Vulkan-only (runs identically on Windows and Linux without D3D12 dependencies):
//! - **Pass 0a (Indirect Compute Pre-Clamp):** Clamps raw `VkDispatchIndirectCommand`
//!   entries (`{4, 1, 1}` valid + `{999_999_999, 1, 1}` hostile overflow) against live
//!   `VkPhysicalDeviceLimits.maxComputeWorkGroupCount` intersected with a safety cap.
//! - **Pass 0b (`vkCmdDispatchIndirect`):** Executes real GPU indirect compute dispatches
//!   from the pre-clamped indirect buffer, writing live cascade split/bias/PCF lighting
//!   parameters into a GPU buffer consumed by Pass 3 plus 256 per-invocation proof flags.
//! - **Pass 1 (Near Shadow Cascade, `512x512 D32_SFLOAT`):** Tight high-detail light
//!   orthographic frustum around foreground 3D occluders.
//! - **Pass 2 (Far Shadow Cascade, `512x512 D32_SFLOAT`):** Wide light orthographic
//!   frustum covering distant 3D monolith pillars.
//! - **Pass 3 (Main `1280x720 RGBA8` + `D32_SFLOAT` Lit 3D Scene):** Selects Near vs. Far
//!   cascade from interpolated view-space depth (`view_z <= 3.55`) and applies 9-tap (`3x3`)
//!   Percentage-Closer Filtering (PCF) for smooth soft-shadow penumbra edges.

use crate::allocator::GpuResourceAllocator;
use crate::cmd_translate::{
    preclamp_indirect_compute_args_cpu, validate_and_lower_command_list, DispatchIndirectArgs,
    GuestBarrier, GuestBufferDesc, GuestBufferId, GuestBufferRole, GuestCommand, GuestCommandList,
    GuestPipelineDesc, GuestPipelineId, GuestPipelineKind, GuestResourceState, GuestResourceTarget,
    IndirectComputeBounds,
};
use crate::deferred_mrt::{create_view_2d, readback_host_vec, upload_host_slice};
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::render_graph::{
    GraphAccessState, GraphVkFns, PassKind, PassResourceAccess, RenderGraph,
    VkBufferMemoryBarrier2, VkComputePipelineCreateInfo, VkDependencyInfo, VkDescriptorBufferInfo,
    VkDescriptorImageInfo, VkDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayout, VkDescriptorSetLayoutBinding,
    VkDescriptorSetLayoutCreateInfo, VkImageMemoryBarrier2, VkSampler, VkSamplerCreateInfo,
    VkWriteDescriptorSet, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    VK_ACCESS_2_TRANSFER_READ_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_FILTER_NEAREST, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEPENDENCY_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use crate::vulkan::{
    device_proc, VkBuffer, VkBufferImageCopy, VkClearColorValue, VkClearValue, VkCommandBuffer,
    VkDeviceSize, VkGraphicsPipelineCreateInfo, VkImage, VkImageSubresourceLayers,
    VkImageSubresourceRange, VkImageView, VkPipeline, VkPipelineColorBlendAttachmentState,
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
    VK_FORMAT_D32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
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
    VK_VERTEX_INPUT_RATE_VERTEX, VK_WHOLE_SIZE,
};
use crate::vulkan_3d::{
    check_depth_occlusion_inversions, M4_3D_HEIGHT, M4_3D_READBACK_CHUNK_ROWS, M4_3D_WIDTH,
};
use al_core::{
    AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

/// Resolution (`512x512`) of each shadow cascade (`D32_SFLOAT`).
pub const M6_CSM_SHADOW_SIZE: u32 = 512;
/// Camera view-space depth split separating Near Cascade (`<= 4.10`) and Far Cascade (`> 4.10`).
pub const M6_CSM_SPLIT_VIEW_Z: f32 = 4.10;
/// Depth bias applied when sampling the high-detail Near shadow cascade.
pub const M6_CSM_NEAR_BIAS: f32 = 0.0045;
/// Depth bias applied when sampling the wide Far shadow cascade.
pub const M6_CSM_FAR_BIAS: f32 = 0.0075;
/// Warm bounced-sky ambient illumination floor in full umbra (`0.28`).
pub const M6_CSM_SHADOW_AMBIENT: f32 = 0.28;
/// Valid indirect compute workgroup count (`{4, 1, 1}` = 256 threads).
pub const M6_CSM_VALID_DISPATCH_X: u32 = 4;
/// Hostile overflowed indirect compute workgroup count (`{999_999_999, 1, 1}`).
pub const M6_CSM_HOSTILE_DISPATCH_X: u32 = 999_999_999;
/// Safety cap intersected with `VkPhysicalDeviceLimits.maxComputeWorkGroupCount`.
pub const M6_CSM_SAFETY_CAP: [u32; 3] = [64, 64, 64];
/// Magic canary tag written by `vkCmdDispatchIndirect` into the cascade parameter buffer.
pub const M6_CSM_CANARY_TAG: u32 = 0x4353_4D32;
/// Proof thread count (`4` workgroups * `64` local invocations = `256`).
pub const M6_CSM_PROOF_THREADS: usize = 256;

const CSM_CLEAR_SKY: [f32; 4] = [0.58, 0.74, 0.90, 1.0];

/// 64-byte vertex format for the 2-cascade CSM + 3x3 PCF lit 3D scene.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexCsm3d {
    /// Perspective clip-space `(x, y, z, w)` where `w == view_z`.
    pub clip_pos: [f32; 4],
    /// Near cascade `(u_near, v_near, z_near, view_z)`.
    pub near_shadow: [f32; 4],
    /// Far cascade `(u_far, v_far, z_far, is_receiver)`.
    pub far_shadow: [f32; 4],
    /// Surface `(albedo_r, albedo_g, albedo_b, sun_weight)`.
    pub color_lit: [f32; 4],
}

const _: () = assert!(size_of::<VertexCsm3d>() == 64);

/// Complete mesh & cascade light setup for `--m6-csm-indirect`.
#[derive(Debug, Clone)]
pub struct CsmSceneData {
    pub near_verts: Vec<VertexCsm3d>,
    pub near_indices: Vec<u16>,
    pub far_verts: Vec<VertexCsm3d>,
    pub far_indices: Vec<u16>,
    pub main_verts: Vec<VertexCsm3d>,
    pub main_indices: Vec<u16>,
    pub ground_index_count: u32,
}

/// Complete live hardware metrics returned by [`execute_m6_csm_indirect`].
#[derive(Debug, Clone)]
pub struct M6CsmIndirectRunResult {
    pub width: u32,
    pub height: u32,
    pub shadow_map_size: u32,
    pub cascade_count: u32,
    pub pcf_tap_count: u32,
    pub split_view_z: f32,
    pub device_max_work_group_count: [u32; 3],
    pub safety_clamp_limit: [u32; 3],
    pub raw_indirect_dispatches: [DispatchIndirectArgs; 2],
    pub clamped_indirect_dispatches: [DispatchIndirectArgs; 2],
    pub passed_dispatches: u32,
    pub clamped_dispatches: u32,
    pub indirect_compute_dispatches: u32,
    pub proof_threads_verified: usize,
    pub canary_tag: u32,
    pub pass_count: usize,
    pub pass_order: Vec<String>,
    pub raw_barriers: usize,
    pub emitted_barriers: usize,
    pub coalesced_barriers: usize,
    pub near_cascade_px: usize,
    pub far_cascade_px: usize,
    pub near_shadow_px: usize,
    pub far_shadow_px: usize,
    pub soft_pcf_edge_px: usize,
    pub lit_ground_px: usize,
    pub shadow_contrast_ratio: f64,
    pub covered_pixels: usize,
    pub ssim: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub depth_occlusion_inversions: usize,
    pub readback_chunks: u32,
    pub readback_chunk_bytes: u64,
    pub gpu_exec_time_us: u64,
    pub total_wall_time_us: u64,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub ref_sha256_hex: String,
    pub framebuffer_rgba8: Vec<u8>,
}

#[derive(Clone, Copy)]
struct Mat4([f32; 16]);

impl Mat4 {
    fn mul_vec4(self, v: [f32; 4]) -> [f32; 4] {
        let m = &self.0;
        [
            m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
            m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
            m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
            m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
        ]
    }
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

fn build_csm_camera_vp(aspect: f32) -> Mat4 {
    let eye = [0.0f32, 1.95, -0.55];
    let target = [0.0f32, -0.30, 3.85];
    let up = [0.0f32, 1.0, 0.0];
    let f = normalize3(sub3(target, eye));
    let r = normalize3(cross3(up, f));
    let u = cross3(f, r);

    let fov_y = 54.0f32.to_radians();
    let fy = 1.0 / (fov_y * 0.5).tan();
    let fx = fy / aspect;
    let near = 0.5f32;
    let far = 25.0f32;
    let z_scale = far / (far - near);
    let z_bias = -(far * near) / (far - near);

    let tx = -dot3(r, eye);
    let ty = -dot3(u, eye);
    let tz = -dot3(f, eye);

    Mat4([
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
    ])
}

#[derive(Clone, Copy)]
struct OrthoCascadeProj {
    center: [f32; 3],
    half_extent: f32,
    z_near: f32,
    z_far: f32,
}

impl OrthoCascadeProj {
    fn project(self, world_pos: [f32; 3]) -> [f32; 4] {
        // Directional sun from upper-left-front shining toward lower-right-back.
        let light_dir = normalize3([0.52, -0.78, 0.34]);
        let up = [0.0f32, 1.0, 0.0];
        let r = normalize3(cross3(up, light_dir));
        let u = cross3(light_dir, r);
        let rel = sub3(world_pos, self.center);
        let lx = dot3(rel, r);
        let ly = dot3(rel, u);
        let lz = dot3(rel, light_dir);
        [
            lx / self.half_extent,
            -ly / self.half_extent,
            (lz - self.z_near) / (self.z_far - self.z_near),
            1.0,
        ]
    }
}

const NEAR_CASCADE_PROJ: OrthoCascadeProj = OrthoCascadeProj {
    center: [0.10, -0.15, 2.05],
    half_extent: 2.15,
    z_near: -4.0,
    z_far: 6.0,
};

const FAR_CASCADE_PROJ: OrthoCascadeProj = OrthoCascadeProj {
    center: [0.25, 0.15, 5.45],
    half_extent: 4.85,
    z_near: -8.0,
    z_far: 10.0,
};

fn sun_to_light_dir() -> [f32; 3] {
    normalize3([-0.52, 0.78, -0.34])
}

#[derive(Clone, Copy)]
struct TriMaterial {
    albedo: [f32; 3],
    is_receiver: bool,
    extra_bias: f32,
}

fn push_triangle_ccw(
    verts: &mut Vec<VertexCsm3d>,
    indices: &mut Vec<u16>,
    cam_vp: Mat4,
    tri: [[f32; 3]; 3],
    mat: TriMaterial,
) {
    let [p0, p1, p2] = tri;
    let normal = normalize3(cross3(sub3(p2, p0), sub3(p1, p0)));
    let ndotl = dot3(normal, sun_to_light_dir()).max(0.0);
    let sun_weight = if mat.is_receiver {
        0.55 + 0.45 * ndotl
    } else {
        0.22 + 0.78 * ndotl
    };
    let make_v = |wp: [f32; 3]| -> VertexCsm3d {
        let clip_pos = cam_vp.mul_vec4([wp[0], wp[1], wp[2], 1.0]);
        let nc = NEAR_CASCADE_PROJ.project(wp);
        let fc = FAR_CASCADE_PROJ.project(wp);
        VertexCsm3d {
            clip_pos,
            near_shadow: [
                nc[0] * 0.5 + 0.5,
                nc[1] * 0.5 + 0.5,
                nc[2] - mat.extra_bias,
                clip_pos[3],
            ],
            far_shadow: [
                fc[0] * 0.5 + 0.5,
                fc[1] * 0.5 + 0.5,
                fc[2] - mat.extra_bias,
                if mat.is_receiver { 1.0 } else { 0.0 },
            ],
            color_lit: [mat.albedo[0], mat.albedo[1], mat.albedo[2], sun_weight],
        }
    };
    let base = verts.len() as u16;
    verts.push(make_v(p0));
    verts.push(make_v(p1));
    verts.push(make_v(p2));
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

fn push_shadow_tri(
    verts: &mut Vec<VertexCsm3d>,
    indices: &mut Vec<u16>,
    proj: OrthoCascadeProj,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
) {
    let make_sv = |wp: [f32; 3]| VertexCsm3d {
        clip_pos: proj.project(wp),
        near_shadow: [0.0; 4],
        far_shadow: [0.0; 4],
        color_lit: [1.0; 4],
    };
    let base = verts.len() as u16;
    verts.push(make_sv(p0));
    verts.push(make_sv(p1));
    verts.push(make_sv(p2));
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

struct MeshPair<'a> {
    verts: &'a mut Vec<VertexCsm3d>,
    indices: &'a mut Vec<u16>,
}

fn push_box_ccw(
    main_mesh: &mut MeshPair<'_>,
    shadow_mesh: &mut MeshPair<'_>,
    cam_vp: Mat4,
    proj: OrthoCascadeProj,
    bounds: ([f32; 3], [f32; 3]),
    albedo: [f32; 3],
) {
    let ([x0, y0, z0], [x1, y1, z1]) = bounds;
    let p000 = [x0, y0, z0];
    let p100 = [x1, y0, z0];
    let p110 = [x1, y1, z0];
    let p010 = [x0, y1, z0];
    let p001 = [x0, y0, z1];
    let p101 = [x1, y0, z1];
    let p111 = [x1, y1, z1];
    let p011 = [x0, y1, z1];

    // Outward CCW faces when viewed from outside (+X right, +Y up, +Z forward)
    let quads = [
        // Front (-Z)
        (
            p000,
            p100,
            p110,
            p010,
            [albedo[0] * 0.96, albedo[1] * 0.96, albedo[2] * 0.96],
        ),
        // Back (+Z)
        (
            p101,
            p001,
            p011,
            p111,
            [albedo[0] * 0.80, albedo[1] * 0.80, albedo[2] * 0.80],
        ),
        // Left (-X)
        (
            p001,
            p000,
            p010,
            p011,
            [albedo[0] * 0.90, albedo[1] * 0.90, albedo[2] * 0.90],
        ),
        // Right (+X)
        (
            p100,
            p101,
            p111,
            p110,
            [albedo[0] * 0.72, albedo[1] * 0.72, albedo[2] * 0.72],
        ),
        // Top (+Y)
        (
            p010,
            p110,
            p111,
            p011,
            [albedo[0] * 1.00, albedo[1] * 1.00, albedo[2] * 1.00],
        ),
    ];
    for (a, b, c, d, col) in quads {
        let mat = TriMaterial {
            albedo: col,
            is_receiver: false,
            extra_bias: 0.015,
        };
        push_triangle_ccw(main_mesh.verts, main_mesh.indices, cam_vp, [a, b, c], mat);
        push_triangle_ccw(main_mesh.verts, main_mesh.indices, cam_vp, [a, c, d], mat);
        push_shadow_tri(shadow_mesh.verts, shadow_mesh.indices, proj, a, b, c);
        push_shadow_tri(shadow_mesh.verts, shadow_mesh.indices, proj, a, c, d);
    }
}

/// Builds the 2-cascade shadow & main 3D scene meshes:
/// - **Near Cascade (`<= 4.10` view Z):** floating teal crystal octahedron + coral foreground obelisk
/// - **Far Cascade (`> 4.10` view Z):** three tall distant monolith pillars across the courtyard
#[must_use]
pub fn build_m6_csm_scene_mesh(width: u32, height: u32) -> CsmSceneData {
    let aspect = (width as f32) / (height as f32);
    let cam_vp = build_csm_camera_vp(aspect);

    let mut near_verts = Vec::new();
    let mut near_indices = Vec::new();
    let mut far_verts = Vec::new();
    let mut far_indices = Vec::new();
    let mut main_verts = Vec::new();
    let mut main_indices = Vec::new();

    // 1. Subdivided 10x16 warm sandstone courtyard floor at y = -0.60, x in [-3.4, 3.4], z in [1.15, 8.60]
    let gx_cnt = 10usize;
    let gz_cnt = 16usize;
    let x_min = -3.40f32;
    let x_max = 3.40f32;
    let z_min = 1.15f32;
    let z_max = 8.60f32;
    let y_ground = -0.60f32;
    for gz in 0..gz_cnt {
        for gx in 0..gx_cnt {
            let x0 = x_min + (x_max - x_min) * (gx as f32 / gx_cnt as f32);
            let x1 = x_min + (x_max - x_min) * ((gx + 1) as f32 / gx_cnt as f32);
            let z0 = z_min + (z_max - z_min) * (gz as f32 / gz_cnt as f32);
            let z1 = z_min + (z_max - z_min) * ((gz + 1) as f32 / gz_cnt as f32);
            let checker = ((gx ^ gz) & 1) == 0;
            let rgb = if checker {
                [0.93, 0.89, 0.80]
            } else {
                [0.79, 0.75, 0.67]
            };
            let p0 = [x0, y_ground, z1];
            let p1 = [x0, y_ground, z0];
            let p2 = [x1, y_ground, z0];
            let p3 = [x1, y_ground, z1];
            let mat = TriMaterial {
                albedo: rgb,
                is_receiver: true,
                extra_bias: 0.0,
            };
            push_triangle_ccw(
                &mut main_verts,
                &mut main_indices,
                cam_vp,
                [p0, p1, p2],
                mat,
            );
            push_triangle_ccw(
                &mut main_verts,
                &mut main_indices,
                cam_vp,
                [p0, p2, p3],
                mat,
            );
        }
    }
    let ground_index_count = main_indices.len() as u32;

    // 2. Near-Cascade Occluder A: Floating cyan-teal octahedron crystal at [-0.62, 0.34, 1.72]
    let c = [-0.62f32, 0.34, 1.72];
    let rx = 0.46f32;
    let ry = 0.50f32;
    let rz = 0.46f32;
    let top = [c[0], c[1] + ry, c[2]];
    let bot = [c[0], c[1] - ry, c[2]];
    let front = [c[0], c[1], c[2] - rz];
    let right = [c[0] + rx, c[1], c[2]];
    let back = [c[0], c[1], c[2] + rz];
    let left = [c[0] - rx, c[1], c[2]];
    let oct_faces = [
        (top, left, front, [0.32, 0.90, 0.82]),
        (top, front, right, [0.46, 0.96, 0.90]),
        (top, right, back, [0.24, 0.78, 0.74]),
        (top, back, left, [0.20, 0.66, 0.66]),
        (bot, front, left, [0.16, 0.52, 0.58]),
        (bot, right, front, [0.20, 0.60, 0.64]),
        (bot, back, right, [0.12, 0.40, 0.48]),
        (bot, left, back, [0.10, 0.34, 0.42]),
    ];
    for (p0, p1, p2, col) in oct_faces {
        let mat = TriMaterial {
            albedo: col,
            is_receiver: false,
            extra_bias: 0.015,
        };
        push_triangle_ccw(
            &mut main_verts,
            &mut main_indices,
            cam_vp,
            [p0, p1, p2],
            mat,
        );
        push_shadow_tri(
            &mut near_verts,
            &mut near_indices,
            NEAR_CASCADE_PROJ,
            p0,
            p1,
            p2,
        );
    }

    let mut main_mesh = MeshPair {
        verts: &mut main_verts,
        indices: &mut main_indices,
    };
    let mut near_mesh = MeshPair {
        verts: &mut near_verts,
        indices: &mut near_indices,
    };
    let mut far_mesh = MeshPair {
        verts: &mut far_verts,
        indices: &mut far_indices,
    };

    // 3. Near-Cascade Occluder B: Foreground coral-amber obelisk at x in [0.35..0.85], z in [1.60..2.10]
    push_box_ccw(
        &mut main_mesh,
        &mut near_mesh,
        cam_vp,
        NEAR_CASCADE_PROJ,
        ([0.35, -0.60, 1.60], [0.85, 0.58, 2.10]),
        [0.94, 0.52, 0.34],
    );

    // 4. Far-Cascade Occluders: Three tall distant monoliths (z > 4.4, view_z > 4.10)
    push_box_ccw(
        &mut main_mesh,
        &mut far_mesh,
        cam_vp,
        FAR_CASCADE_PROJ,
        ([-1.95, -0.60, 4.75], [-1.20, 1.35, 5.45]),
        [0.36, 0.48, 0.88],
    );
    push_box_ccw(
        &mut main_mesh,
        &mut far_mesh,
        cam_vp,
        FAR_CASCADE_PROJ,
        ([-0.35, -0.60, 5.55], [0.45, 1.70, 6.30]),
        [0.92, 0.72, 0.28],
    );
    push_box_ccw(
        &mut main_mesh,
        &mut far_mesh,
        cam_vp,
        FAR_CASCADE_PROJ,
        ([1.15, -0.60, 4.55], [1.85, 1.15, 5.20]),
        [0.24, 0.76, 0.52],
    );

    CsmSceneData {
        near_verts,
        near_indices,
        far_verts,
        far_indices,
        main_verts,
        main_indices,
        ground_index_count,
    }
}

#[inline]
fn float_to_unorm8(v: f32) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    ((f64::from(clamped) * 255.0) + 0.5).floor() as u8
}

fn rasterize_shadow_depth(shadow_size: u32, verts: &[VertexCsm3d], indices: &[u16]) -> Vec<f32> {
    let count = (shadow_size as usize) * (shadow_size as usize);
    let mut zbuf = vec![1.0f32; count];
    let swf = shadow_size as f32;
    let shf = shadow_size as f32;
    const SUB: i64 = 256;

    for tri in indices.chunks_exact(3) {
        let v0 = verts[usize::from(tri[0])];
        let v1 = verts[usize::from(tri[1])];
        let v2 = verts[usize::from(tri[2])];
        let iw0 = 1.0 / v0.clip_pos[3];
        let iw1 = 1.0 / v1.clip_pos[3];
        let iw2 = 1.0 / v2.clip_pos[3];

        let sx0 = (v0.clip_pos[0] * iw0 * 0.5 + 0.5) * swf;
        let sy0 = (v0.clip_pos[1] * iw0 * 0.5 + 0.5) * shf;
        let z0 = v0.clip_pos[2] * iw0;
        let sx1 = (v1.clip_pos[0] * iw1 * 0.5 + 0.5) * swf;
        let sy1 = (v1.clip_pos[1] * iw1 * 0.5 + 0.5) * shf;
        let z1 = v1.clip_pos[2] * iw1;
        let sx2 = (v2.clip_pos[0] * iw2 * 0.5 + 0.5) * swf;
        let sy2 = (v2.clip_pos[1] * iw2 * 0.5 + 0.5) * shf;
        let z2 = v2.clip_pos[2] * iw2;

        let qx0 = (f64::from(sx0) * (SUB as f64)).round() as i64;
        let qy0 = (f64::from(sy0) * (SUB as f64)).round() as i64;
        let qx1 = (f64::from(sx1) * (SUB as f64)).round() as i64;
        let qy1 = (f64::from(sy1) * (SUB as f64)).round() as i64;
        let qx2 = (f64::from(sx2) * (SUB as f64)).round() as i64;
        let qy2 = (f64::from(sy2) * (SUB as f64)).round() as i64;

        let area_i = (qx1 - qx0) * (qy2 - qy0) - (qy1 - qy0) * (qx2 - qx0);
        if area_i >= 0 {
            continue;
        }
        let area_f = area_i as f64;
        let is_tl =
            |ax: i64, ay: i64, bx: i64, by: i64| -> bool { (ay == by && bx < ax) || (by > ay) };
        let bias0 = if is_tl(qx1, qy1, qx2, qy2) { 0 } else { -1 };
        let bias1 = if is_tl(qx2, qy2, qx0, qy0) { 0 } else { -1 };
        let bias2 = if is_tl(qx0, qy0, qx1, qy1) { 0 } else { -1 };

        let min_x = ((qx0.min(qx1).min(qx2) >> 8).max(0) as u32).min(shadow_size);
        let min_y = ((qy0.min(qy1).min(qy2) >> 8).max(0) as u32).min(shadow_size);
        let max_x = (((qx0.max(qx1).max(qx2) + SUB - 1) >> 8).max(0) as u32).min(shadow_size);
        let max_y = (((qy0.max(qy1).max(qy2) + SUB - 1) >> 8).max(0) as u32).min(shadow_size);

        for py in min_y..max_y {
            let cy = i64::from(py) * SUB + SUB / 2;
            for px in min_x..max_x {
                let cx = i64::from(px) * SUB + SUB / 2;
                let e0 = -((qx2 - qx1) * (cy - qy1) - (qy2 - qy1) * (cx - qx1));
                let e1 = -((qx0 - qx2) * (cy - qy2) - (qy0 - qy2) * (cx - qx2));
                let e2 = -((qx1 - qx0) * (cy - qy0) - (qy1 - qy0) * (cx - qx0));
                if e0 + bias0 >= 0 && e1 + bias1 >= 0 && e2 + bias2 >= 0 {
                    let b0 = (-(e0 as f64) / area_f) as f32;
                    let b1 = (-(e1 as f64) / area_f) as f32;
                    let b2 = (-(e2 as f64) / area_f) as f32;
                    let depth = b0 * z0 + b1 * z1 + b2 * z2;
                    let pidx = (py as usize) * (shadow_size as usize) + (px as usize);
                    if depth >= 0.0 && depth < zbuf[pidx] {
                        zbuf[pidx] = depth;
                    }
                }
            }
        }
    }
    zbuf
}

fn sample_pcf_3x3(shadow_zbuf: &[f32], shadow_size: u32, u: f32, v: f32, recv_z: f32) -> f32 {
    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
        return 1.0;
    }
    let texel = 1.0 / (shadow_size as f32);
    let max_i = (shadow_size as i32) - 1;
    let mut lit_taps = 0u32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let su = (u + (dx as f32) * texel).clamp(0.0, 0.999_999);
            let sv = (v + (dy as f32) * texel).clamp(0.0, 0.999_999);
            let tx = ((su * (shadow_size as f32)).floor() as i32).clamp(0, max_i) as usize;
            let ty = ((sv * (shadow_size as f32)).floor() as i32).clamp(0, max_i) as usize;
            let d = shadow_zbuf[ty * (shadow_size as usize) + tx];
            if d >= recv_z {
                lit_taps += 1;
            }
        }
    }
    (lit_taps as f32) / 9.0
}

/// CPU reference output for the 2-cascade CSM + 3x3 PCF scene.
pub struct CsmCpuReferenceOutput {
    pub rgba8: Vec<u8>,
    pub z_buffer: Vec<f32>,
    pub covered_pixels: usize,
    pub near_cascade_px: usize,
    pub far_cascade_px: usize,
    pub near_shadow_px: usize,
    pub far_shadow_px: usize,
    pub soft_pcf_edge_px: usize,
    pub lit_ground_px: usize,
    pub shadow_contrast_ratio: f64,
}

/// Pure-Rust 3-pass CPU reference renderer matching Pass 1 (`512x512` Near), Pass 2 (`512x512` Far),
/// and Pass 3 (`1280x720` cascade selection + `3x3 PCF`).
#[must_use]
pub fn reference_m6_csm_pcf_scene_rgba8(
    width: u32,
    height: u32,
    shadow_size: u32,
    scene: &CsmSceneData,
) -> CsmCpuReferenceOutput {
    let near_zbuf = rasterize_shadow_depth(shadow_size, &scene.near_verts, &scene.near_indices);
    let far_zbuf = rasterize_shadow_depth(shadow_size, &scene.far_verts, &scene.far_indices);

    let pixel_count = (width as usize) * (height as usize);
    let clear = [
        float_to_unorm8(CSM_CLEAR_SKY[0]),
        float_to_unorm8(CSM_CLEAR_SKY[1]),
        float_to_unorm8(CSM_CLEAR_SKY[2]),
        255u8,
    ];
    let mut fb = Vec::with_capacity(pixel_count * 4);
    for _ in 0..pixel_count {
        fb.extend_from_slice(&clear);
    }
    let mut zbuf = vec![1.0f32; pixel_count];
    let mut covered = vec![false; pixel_count];
    let mut is_ground = vec![false; pixel_count];
    let mut is_near_cascade = vec![false; pixel_count];
    let mut shadow_vis_map = vec![1.0f32; pixel_count];

    let wf = width as f32;
    let hf = height as f32;
    let ground_tris = (scene.ground_index_count as usize) / 3;
    const SUB: i64 = 256;

    for (tri_idx, tri) in scene.main_indices.chunks_exact(3).enumerate() {
        let tri_is_ground = tri_idx < ground_tris;
        let v0 = scene.main_verts[usize::from(tri[0])];
        let v1 = scene.main_verts[usize::from(tri[1])];
        let v2 = scene.main_verts[usize::from(tri[2])];

        let iw0 = 1.0 / v0.clip_pos[3];
        let iw1 = 1.0 / v1.clip_pos[3];
        let iw2 = 1.0 / v2.clip_pos[3];

        let sx0 = (v0.clip_pos[0] * iw0 * 0.5 + 0.5) * wf;
        let sy0 = (v0.clip_pos[1] * iw0 * 0.5 + 0.5) * hf;
        let z0 = v0.clip_pos[2] * iw0;
        let sx1 = (v1.clip_pos[0] * iw1 * 0.5 + 0.5) * wf;
        let sy1 = (v1.clip_pos[1] * iw1 * 0.5 + 0.5) * hf;
        let z1 = v1.clip_pos[2] * iw1;
        let sx2 = (v2.clip_pos[0] * iw2 * 0.5 + 0.5) * wf;
        let sy2 = (v2.clip_pos[1] * iw2 * 0.5 + 0.5) * hf;
        let z2 = v2.clip_pos[2] * iw2;

        let qx0 = (f64::from(sx0) * (SUB as f64)).round() as i64;
        let qy0 = (f64::from(sy0) * (SUB as f64)).round() as i64;
        let qx1 = (f64::from(sx1) * (SUB as f64)).round() as i64;
        let qy1 = (f64::from(sy1) * (SUB as f64)).round() as i64;
        let qx2 = (f64::from(sx2) * (SUB as f64)).round() as i64;
        let qy2 = (f64::from(sy2) * (SUB as f64)).round() as i64;

        let area_i = (qx1 - qx0) * (qy2 - qy0) - (qy1 - qy0) * (qx2 - qx0);
        if area_i >= 0 {
            continue;
        }
        let area_f = area_i as f64;
        let is_tl =
            |ax: i64, ay: i64, bx: i64, by: i64| -> bool { (ay == by && bx < ax) || (by > ay) };
        let bias0 = if is_tl(qx1, qy1, qx2, qy2) { 0 } else { -1 };
        let bias1 = if is_tl(qx2, qy2, qx0, qy0) { 0 } else { -1 };
        let bias2 = if is_tl(qx0, qy0, qx1, qy1) { 0 } else { -1 };

        let min_x = ((qx0.min(qx1).min(qx2) >> 8).max(0) as u32).min(width);
        let min_y = ((qy0.min(qy1).min(qy2) >> 8).max(0) as u32).min(height);
        let max_x = (((qx0.max(qx1).max(qx2) + SUB - 1) >> 8).max(0) as u32).min(width);
        let max_y = (((qy0.max(qy1).max(qy2) + SUB - 1) >> 8).max(0) as u32).min(height);

        for py in min_y..max_y {
            let cy = i64::from(py) * SUB + SUB / 2;
            for px in min_x..max_x {
                let cx = i64::from(px) * SUB + SUB / 2;
                let e0 = -((qx2 - qx1) * (cy - qy1) - (qy2 - qy1) * (cx - qx1));
                let e1 = -((qx0 - qx2) * (cy - qy2) - (qy0 - qy2) * (cx - qx2));
                let e2 = -((qx1 - qx0) * (cy - qy0) - (qy1 - qy0) * (cx - qx0));
                if e0 + bias0 >= 0 && e1 + bias1 >= 0 && e2 + bias2 >= 0 {
                    let b0 = (-(e0 as f64) / area_f) as f32;
                    let b1 = (-(e1 as f64) / area_f) as f32;
                    let b2 = (-(e2 as f64) / area_f) as f32;
                    let depth = b0 * z0 + b1 * z1 + b2 * z2;
                    let pidx = (py as usize) * (width as usize) + (px as usize);
                    if depth >= 0.0 && depth < zbuf[pidx] {
                        zbuf[pidx] = depth;
                        covered[pidx] = true;
                        is_ground[pidx] = tri_is_ground;

                        let w0 = b0 * iw0;
                        let w1 = b1 * iw1;
                        let w2 = b2 * iw2;
                        let inv_w = w0 + w1 + w2;

                        let interp =
                            |f0: f32, f1: f32, f2: f32| (f0 * w0 + f1 * w1 + f2 * w2) / inv_w;
                        let view_z =
                            interp(v0.near_shadow[3], v1.near_shadow[3], v2.near_shadow[3]);
                        let is_recv = interp(v0.far_shadow[3], v1.far_shadow[3], v2.far_shadow[3]);
                        let use_near = view_z <= M6_CSM_SPLIT_VIEW_Z;
                        is_near_cascade[pidx] = use_near;

                        let shadow_vis = if is_recv <= 0.5 {
                            1.0
                        } else if use_near {
                            let nu =
                                interp(v0.near_shadow[0], v1.near_shadow[0], v2.near_shadow[0]);
                            let nv =
                                interp(v0.near_shadow[1], v1.near_shadow[1], v2.near_shadow[1]);
                            let nz =
                                interp(v0.near_shadow[2], v1.near_shadow[2], v2.near_shadow[2])
                                    - M6_CSM_NEAR_BIAS;
                            sample_pcf_3x3(&near_zbuf, shadow_size, nu, nv, nz)
                        } else {
                            let fu = interp(v0.far_shadow[0], v1.far_shadow[0], v2.far_shadow[0]);
                            let fv = interp(v0.far_shadow[1], v1.far_shadow[1], v2.far_shadow[1]);
                            let fz = interp(v0.far_shadow[2], v1.far_shadow[2], v2.far_shadow[2])
                                - M6_CSM_FAR_BIAS;
                            sample_pcf_3x3(&far_zbuf, shadow_size, fu, fv, fz)
                        };
                        shadow_vis_map[pidx] = shadow_vis;

                        let r = interp(v0.color_lit[0], v1.color_lit[0], v2.color_lit[0]);
                        let g = interp(v0.color_lit[1], v1.color_lit[1], v2.color_lit[1]);
                        let b = interp(v0.color_lit[2], v1.color_lit[2], v2.color_lit[2]);
                        let sun_w = interp(v0.color_lit[3], v1.color_lit[3], v2.color_lit[3]);
                        let light_mul = M6_CSM_SHADOW_AMBIENT
                            + (1.0 - M6_CSM_SHADOW_AMBIENT) * sun_w * shadow_vis;

                        let off = pidx * 4;
                        fb[off] = float_to_unorm8(r * light_mul);
                        fb[off + 1] = float_to_unorm8(g * light_mul);
                        fb[off + 2] = float_to_unorm8(b * light_mul);
                        fb[off + 3] = 255;
                    }
                }
            }
        }
    }

    let mut near_cascade_px = 0usize;
    let mut far_cascade_px = 0usize;
    let mut near_shadow_px = 0usize;
    let mut far_shadow_px = 0usize;
    let mut soft_pcf_edge_px = 0usize;
    let mut lit_ground_px = 0usize;
    let mut shadow_luma_sum = 0.0f64;
    let mut shadow_luma_cnt = 0usize;
    let mut lit_luma_sum = 0.0f64;

    for pidx in 0..pixel_count {
        if !covered[pidx] || !is_ground[pidx] {
            continue;
        }
        if is_near_cascade[pidx] {
            near_cascade_px += 1;
        } else {
            far_cascade_px += 1;
        }
        let vis = shadow_vis_map[pidx];
        let off = pidx * 4;
        let luma = 0.2126 * f64::from(fb[off])
            + 0.7152 * f64::from(fb[off + 1])
            + 0.0722 * f64::from(fb[off + 2]);
        if vis > 0.0 && vis < 1.0 {
            soft_pcf_edge_px += 1;
        }
        if vis < 0.5 {
            if is_near_cascade[pidx] {
                near_shadow_px += 1;
            } else {
                far_shadow_px += 1;
            }
            shadow_luma_sum += luma;
            shadow_luma_cnt += 1;
        } else {
            lit_ground_px += 1;
            lit_luma_sum += luma;
        }
    }

    let shadow_mean = if shadow_luma_cnt > 0 {
        shadow_luma_sum / (shadow_luma_cnt as f64)
    } else {
        1.0
    };
    let lit_mean = if lit_ground_px > 0 {
        lit_luma_sum / (lit_ground_px as f64)
    } else {
        1.0
    };

    CsmCpuReferenceOutput {
        rgba8: fb,
        z_buffer: zbuf,
        covered_pixels: covered.iter().filter(|&&c| c).count(),
        near_cascade_px,
        far_cascade_px,
        near_shadow_px,
        far_shadow_px,
        soft_pcf_edge_px,
        lit_ground_px,
        shadow_contrast_ratio: lit_mean / shadow_mean.max(1e-6),
    }
}

// ============================================================================
// SPIR-V 1.5 Shader Builders (Pre-Clamp Compute, Indirect Compute, Shadow, CSM+PCF)
// ============================================================================

struct CsmSpvAsm {
    words: Vec<u32>,
    next_id: u32,
}

impl CsmSpvAsm {
    fn new() -> Self {
        Self {
            words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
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

    fn ext_inst_import(&mut self, name: &str) -> u32 {
        let id = self.id();
        let mut ops = vec![id];
        Self::push_str(&mut ops, name);
        self.emit(11, &ops);
        id
    }

    fn push_str(dst: &mut Vec<u32>, s: &str) {
        let bytes = s.as_bytes();
        let total = bytes.len() + 1;
        let word_len = total.div_ceil(4);
        for w in 0..word_len {
            let mut buf = [0u8; 4];
            for (b, slot) in buf.iter_mut().enumerate() {
                let idx = w * 4 + b;
                if idx < bytes.len() {
                    *slot = bytes[idx];
                }
            }
            dst.push(u32::from_le_bytes(buf));
        }
    }

    fn entry_point(&mut self, exec_model: u32, fn_id: u32, name: &str, interfaces: &[u32]) {
        let mut ops = vec![exec_model, fn_id];
        Self::push_str(&mut ops, name);
        ops.extend_from_slice(interfaces);
        self.emit(15, &ops);
    }

    fn finish(mut self) -> Vec<u32> {
        crate::hdr_post::fix_spirv_module_layout(&mut self.words);
        self.words[3] = self.next_id;
        self.words
    }
}

/// Builds Pass 0a SPIR-V 1.5 compute shader that pre-clamps raw `VkDispatchIndirectCommand`
/// entries (`binding 0`) against `maxComputeWorkGroupCount` (`binding 3` UBO `[count, max_x, max_y, max_z]`)
/// into `binding 1` (`clamped_indirect`) and increments `stats[0]` (passed) or `stats[1]` (clamped).
#[must_use]
pub fn build_m6_csm_preclamp_comp_spv() -> Vec<u32> {
    let mut s = CsmSpvAsm::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_gid = s.id();

    let raw_var = s.id();
    let clamped_var = s.id();
    let stats_var = s.id();
    let bounds_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_v3u32 = s.id();
    let t_v4u32 = s.id();
    let t_rt_u32 = s.id();
    let t_ssbo = s.id();
    let t_ubo = s.id();

    let t_ptr_in_v3u32 = s.id();
    let t_ptr_in_u32 = s.id();
    let t_ptr_ssbo = s.id();
    let t_ptr_ssbo_u32 = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();

    s.emit(17, &[1]); // Capability Shader
    s.emit(14, &[0, 1]); // Logical, GLSL450
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(16, &[main_id, 17, 64, 1, 1]); // LocalSize 64 1 1

    s.emit(71, &[gl_gid, 11, 28]); // BuiltIn GlobalInvocationId
    s.emit(71, &[t_rt_u32, 6, 4]);
    s.emit(71, &[t_ssbo, 2]);
    s.emit(72, &[t_ssbo, 0, 35, 0]);
    s.emit(71, &[t_ubo, 2]);
    s.emit(72, &[t_ubo, 0, 35, 0]);

    for (var, b) in [
        (raw_var, 0u32),
        (clamped_var, 1),
        (stats_var, 2),
        (bounds_var, 3),
    ] {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, b]);
    }

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(23, &[t_v3u32, t_u32, 3]);
    s.emit(23, &[t_v4u32, t_u32, 4]);
    s.emit(29, &[t_rt_u32, t_u32]);
    s.emit(30, &[t_ssbo, t_rt_u32]);
    s.emit(30, &[t_ubo, t_v4u32]);

    s.emit(32, &[t_ptr_in_v3u32, 1, t_v3u32]);
    s.emit(32, &[t_ptr_in_u32, 1, t_u32]);
    s.emit(32, &[t_ptr_ssbo, 12, t_ssbo]);
    s.emit(32, &[t_ptr_ssbo_u32, 12, t_u32]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4u32]);

    let c_0 = s.id();
    let c_1 = s.id();
    let c_2 = s.id();
    let c_3 = s.id();
    let c_4 = s.id();
    let c_dev = s.id();
    let c_none = s.id();
    s.emit(43, &[t_u32, c_0, 0]);
    s.emit(43, &[t_u32, c_1, 1]);
    s.emit(43, &[t_u32, c_2, 2]);
    s.emit(43, &[t_u32, c_3, 3]);
    s.emit(43, &[t_u32, c_4, 4]);
    s.emit(43, &[t_u32, c_dev, 1]);
    s.emit(43, &[t_u32, c_none, 0]);

    s.emit(59, &[t_ptr_in_v3u32, gl_gid, 1]);
    s.emit(59, &[t_ptr_ssbo, raw_var, 12]);
    s.emit(59, &[t_ptr_ssbo, clamped_var, 12]);
    s.emit(59, &[t_ptr_ssbo, stats_var, 12]);
    s.emit(59, &[t_ptr_ubo, bounds_var, 2]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    s.emit(248, &[entry_lbl]);

    let p_gx = s.id();
    let gx = s.id();
    s.emit(65, &[t_ptr_in_u32, p_gx, gl_gid, c_0]);
    s.emit(61, &[t_u32, gx, p_gx]);

    let p_b = s.id();
    let b = s.id();
    s.emit(65, &[t_ptr_ubo_v4, p_b, bounds_var, c_0]);
    s.emit(61, &[t_v4u32, b, p_b]);
    let cnt = s.id();
    let max_x = s.id();
    let max_y = s.id();
    let max_z = s.id();
    s.emit(81, &[t_u32, cnt, b, 0]);
    s.emit(81, &[t_u32, max_x, b, 1]);
    s.emit(81, &[t_u32, max_y, b, 2]);
    s.emit(81, &[t_u32, max_z, b, 3]);

    let cond = s.id();
    s.emit(176, &[t_bool, cond, gx, cnt]);
    let then_lbl = s.id();
    let merge_lbl = s.id();
    s.emit(247, &[merge_lbl, 0]);
    s.emit(250, &[cond, then_lbl, merge_lbl]);

    s.emit(248, &[then_lbl]);
    let base = s.id();
    let idx1 = s.id();
    let idx2 = s.id();
    let idx3 = s.id();
    s.emit(132, &[t_u32, base, gx, c_4]);
    s.emit(128, &[t_u32, idx1, base, c_1]);
    s.emit(128, &[t_u32, idx2, base, c_2]);
    s.emit(128, &[t_u32, idx3, base, c_3]);

    let pr0 = s.id();
    let pr1 = s.id();
    let pr2 = s.id();
    let pr3 = s.id();
    let rx = s.id();
    let ry = s.id();
    let rz = s.id();
    let pad = s.id();
    for (p, idx, v) in [
        (pr0, base, rx),
        (pr1, idx1, ry),
        (pr2, idx2, rz),
        (pr3, idx3, pad),
    ] {
        s.emit(65, &[t_ptr_ssbo_u32, p, raw_var, c_0, idx]);
        s.emit(61, &[t_u32, v, p]);
    }

    // UMin = 38 in GLSL.std.450
    let cx = s.id();
    let cy = s.id();
    let cz = s.id();
    s.emit(12, &[t_u32, cx, glsl, 38, rx, max_x]);
    s.emit(12, &[t_u32, cy, glsl, 38, ry, max_y]);
    s.emit(12, &[t_u32, cz, glsl, 38, rz, max_z]);

    for (idx, v) in [(base, cx), (idx1, cy), (idx2, cz), (idx3, pad)] {
        let pw = s.id();
        s.emit(65, &[t_ptr_ssbo_u32, pw, clamped_var, c_0, idx]);
        s.emit(62, &[pw, v]);
    }

    let dx_ne = s.id();
    let dy_ne = s.id();
    let dz_ne = s.id();
    let dxy = s.id();
    let any_clamped = s.id();
    s.emit(171, &[t_bool, dx_ne, cx, rx]);
    s.emit(171, &[t_bool, dy_ne, cy, ry]);
    s.emit(171, &[t_bool, dz_ne, cz, rz]);
    s.emit(166, &[t_bool, dxy, dx_ne, dy_ne]);
    s.emit(166, &[t_bool, any_clamped, dxy, dz_ne]);

    let stat_idx = s.id();
    s.emit(169, &[t_u32, stat_idx, any_clamped, c_1, c_0]);
    let p_stat = s.id();
    let old_stat = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_stat, stats_var, c_0, stat_idx]);
    s.emit(234, &[t_u32, old_stat, p_stat, c_dev, c_none, c_1]);

    s.emit(249, &[merge_lbl]);
    s.emit(248, &[merge_lbl]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 0b SPIR-V 1.5 compute shader executed via `vkCmdDispatchIndirect`:
/// - Thread `gid.x == 0` copies `light_cfg` (`binding 0` UBO, 2 vec4s) into `cascade_params`
///   (`binding 1` SSBO) and atomically increments `workgroup_proof[256]`.
/// - Threads `gid.x < 256` write `1u32` into `workgroup_proof[gid.x]` (`binding 2` SSBO).
#[must_use]
pub fn build_m6_csm_indirect_params_comp_spv() -> Vec<u32> {
    let mut s = CsmSpvAsm::new();
    let main_id = s.id();
    let gl_gid = s.id();

    let cfg_var = s.id();
    let params_var = s.id();
    let proof_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_f32 = s.id();
    let t_v3u32 = s.id();
    let t_v4f32 = s.id();
    let t_arr2_v4 = s.id();
    let t_rt_v4 = s.id();
    let t_rt_u32 = s.id();
    let t_ubo = s.id();
    let t_ssbo_v4 = s.id();
    let t_ssbo_u32 = s.id();

    let t_ptr_in_v3u32 = s.id();
    let t_ptr_in_u32 = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();
    let t_ptr_ssbo_v4 = s.id();
    let t_ptr_ssbo_v4_elem = s.id();
    let t_ptr_ssbo_u32 = s.id();
    let t_ptr_ssbo_u32_elem = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(16, &[main_id, 17, 64, 1, 1]);

    s.emit(71, &[gl_gid, 11, 28]);
    s.emit(71, &[t_arr2_v4, 6, 16]);
    s.emit(71, &[t_rt_v4, 6, 16]);
    s.emit(71, &[t_rt_u32, 6, 4]);
    s.emit(71, &[t_ubo, 2]);
    s.emit(72, &[t_ubo, 0, 35, 0]);
    s.emit(71, &[t_ssbo_v4, 2]);
    s.emit(72, &[t_ssbo_v4, 0, 35, 0]);
    s.emit(71, &[t_ssbo_u32, 2]);
    s.emit(72, &[t_ssbo_u32, 0, 35, 0]);

    for (var, b) in [(cfg_var, 0u32), (params_var, 1), (proof_var, 2)] {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, b]);
    }

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3u32, t_u32, 3]);
    s.emit(23, &[t_v4f32, t_f32, 4]);

    let c_0 = s.id();
    let c_1 = s.id();
    let c_2 = s.id();
    let c_256 = s.id();
    s.emit(43, &[t_u32, c_0, 0]);
    s.emit(43, &[t_u32, c_1, 1]);
    s.emit(43, &[t_u32, c_2, 2]);
    s.emit(43, &[t_u32, c_256, M6_CSM_PROOF_THREADS as u32]);

    s.emit(28, &[t_arr2_v4, t_v4f32, c_2]);
    s.emit(29, &[t_rt_v4, t_v4f32]);
    s.emit(29, &[t_rt_u32, t_u32]);
    s.emit(30, &[t_ubo, t_arr2_v4]);
    s.emit(30, &[t_ssbo_v4, t_rt_v4]);
    s.emit(30, &[t_ssbo_u32, t_rt_u32]);

    s.emit(32, &[t_ptr_in_v3u32, 1, t_v3u32]);
    s.emit(32, &[t_ptr_in_u32, 1, t_u32]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4f32]);
    s.emit(32, &[t_ptr_ssbo_v4, 12, t_ssbo_v4]);
    s.emit(32, &[t_ptr_ssbo_v4_elem, 12, t_v4f32]);
    s.emit(32, &[t_ptr_ssbo_u32, 12, t_ssbo_u32]);
    s.emit(32, &[t_ptr_ssbo_u32_elem, 12, t_u32]);

    s.emit(59, &[t_ptr_in_v3u32, gl_gid, 1]);
    s.emit(59, &[t_ptr_ubo, cfg_var, 2]);
    s.emit(59, &[t_ptr_ssbo_v4, params_var, 12]);
    s.emit(59, &[t_ptr_ssbo_u32, proof_var, 12]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    s.emit(248, &[entry_lbl]);

    let p_gx = s.id();
    let gx = s.id();
    s.emit(65, &[t_ptr_in_u32, p_gx, gl_gid, c_0]);
    s.emit(61, &[t_u32, gx, p_gx]);

    // if (gx < 256)
    let in_range = s.id();
    s.emit(176, &[t_bool, in_range, gx, c_256]);
    let range_then = s.id();
    let range_merge = s.id();
    s.emit(247, &[range_merge, 0]);
    s.emit(250, &[in_range, range_then, range_merge]);

    s.emit(248, &[range_then]);
    let p_pf = s.id();
    s.emit(65, &[t_ptr_ssbo_u32_elem, p_pf, proof_var, c_0, gx]);
    s.emit(62, &[p_pf, c_1]);

    // if (gx == 0)
    let is_zero = s.id();
    s.emit(170, &[t_bool, is_zero, gx, c_0]);
    let z_then = s.id();
    let z_merge = s.id();
    s.emit(247, &[z_merge, 0]);
    s.emit(250, &[is_zero, z_then, z_merge]);

    s.emit(248, &[z_then]);
    for c_idx in [c_0, c_1] {
        let p_in = s.id();
        let v_in = s.id();
        let p_out = s.id();
        s.emit(65, &[t_ptr_ubo_v4, p_in, cfg_var, c_0, c_idx]);
        s.emit(61, &[t_v4f32, v_in, p_in]);
        s.emit(65, &[t_ptr_ssbo_v4_elem, p_out, params_var, c_0, c_idx]);
        s.emit(62, &[p_out, v_in]);
    }
    let p_disp_cnt = s.id();
    let old_cnt = s.id();
    s.emit(
        65,
        &[t_ptr_ssbo_u32_elem, p_disp_cnt, proof_var, c_0, c_256],
    );
    s.emit(234, &[t_u32, old_cnt, p_disp_cnt, c_1, c_0, c_1]);

    s.emit(249, &[z_merge]);
    s.emit(248, &[z_merge]);
    s.emit(249, &[range_merge]);
    s.emit(248, &[range_merge]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 1 & Pass 2 depth-only vertex shader (`location 0 = clip_pos`).
#[must_use]
pub fn build_m6_csm_shadow_vert_spv() -> Vec<u32> {
    let mut s = CsmSpvAsm::new();
    let main_id = s.id();
    let in_pos = s.id();
    let gl_pos = s.id();
    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v4 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(0, main_id, "main", &[in_pos, gl_pos]);
    s.emit(71, &[gl_pos, 11, 0]);
    s.emit(71, &[in_pos, 30, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

    s.emit(59, &[t_ptr_in_v4, in_pos, 1]);
    s.emit(59, &[t_ptr_out_v4, gl_pos, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);
    let p = s.id();
    s.emit(61, &[t_v4, p, in_pos]);
    s.emit(62, &[gl_pos, p]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 3 vertex shader forwarding `(clip_pos, near_shadow, far_shadow, color_lit)`.
#[must_use]
pub fn build_m6_csm_main_vert_spv() -> Vec<u32> {
    let mut s = CsmSpvAsm::new();
    let main_id = s.id();
    let in_pos = s.id();
    let in_near = s.id();
    let in_far = s.id();
    let in_col = s.id();
    let gl_pos = s.id();
    let out_near = s.id();
    let out_far = s.id();
    let out_col = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v4 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        0,
        main_id,
        "main",
        &[
            in_pos, in_near, in_far, in_col, gl_pos, out_near, out_far, out_col,
        ],
    );
    s.emit(71, &[gl_pos, 11, 0]);
    s.emit(71, &[in_pos, 30, 0]);
    s.emit(71, &[in_near, 30, 1]);
    s.emit(71, &[in_far, 30, 2]);
    s.emit(71, &[in_col, 30, 3]);
    s.emit(71, &[out_near, 30, 0]);
    s.emit(71, &[out_far, 30, 1]);
    s.emit(71, &[out_col, 30, 2]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

    for v in [in_pos, in_near, in_far, in_col] {
        s.emit(59, &[t_ptr_in_v4, v, 1]);
    }
    for v in [gl_pos, out_near, out_far, out_col] {
        s.emit(59, &[t_ptr_out_v4, v, 3]);
    }

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);
    for (src, dst) in [
        (in_pos, gl_pos),
        (in_near, out_near),
        (in_far, out_far),
        (in_col, out_col),
    ] {
        let val = s.id();
        s.emit(61, &[t_v4, val, src]);
        s.emit(62, &[dst, val]);
    }
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 3 fragment shader: reads `cascade_params` (`binding 3`, written by `vkCmdDispatchIndirect`),
/// selects Near (`binding 0`) vs. Far (`binding 1`) cascade from `view_z`, and computes a 9-tap (`3x3`)
/// PCF soft shadow factor using sampler `binding 2`.
#[must_use]
pub fn build_m6_csm_pcf_frag_spv() -> Vec<u32> {
    let mut s = CsmSpvAsm::new();
    let main_id = s.id();
    let in_near = s.id();
    let in_far = s.id();
    let in_col = s.id();
    let out_col = s.id();

    let near_tex = s.id();
    let far_tex = s.id();
    let samp_var = s.id();
    let params_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_i32 = s.id();
    let t_u32 = s.id();
    let t_f32 = s.id();
    let t_v2 = s.id();
    let t_v4 = s.id();
    let t_img2d = s.id();
    let t_samp = s.id();
    let t_sampled_img = s.id();
    let t_rt_v4 = s.id();
    let t_ssbo_v4 = s.id();

    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();
    let t_ptr_uc_img = s.id();
    let t_ptr_uc_samp = s.id();
    let t_ptr_ssbo = s.id();
    let t_ptr_ssbo_v4 = s.id();
    let t_ptr_fn_f32 = s.id();
    let t_ptr_fn_i32 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        4,
        main_id,
        "main",
        &[
            in_near, in_far, in_col, out_col, near_tex, far_tex, samp_var, params_var,
        ],
    );
    s.emit(16, &[main_id, 7]); // OriginUpperLeft

    s.emit(71, &[in_near, 30, 0]);
    s.emit(71, &[in_far, 30, 1]);
    s.emit(71, &[in_col, 30, 2]);
    s.emit(71, &[out_col, 30, 0]);
    for (var, b) in [
        (near_tex, 0u32),
        (far_tex, 1),
        (samp_var, 2),
        (params_var, 3),
    ] {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, b]);
    }
    s.emit(71, &[t_rt_v4, 6, 16]);
    s.emit(71, &[t_ssbo_v4, 2]);
    s.emit(72, &[t_ssbo_v4, 0, 35, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2, t_f32, 2]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(25, &[t_img2d, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(26, &[t_samp]);
    s.emit(27, &[t_sampled_img, t_img2d]);
    s.emit(29, &[t_rt_v4, t_v4]);
    s.emit(30, &[t_ssbo_v4, t_rt_v4]);

    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);
    s.emit(32, &[t_ptr_uc_img, 0, t_img2d]);
    s.emit(32, &[t_ptr_uc_samp, 0, t_samp]);
    s.emit(32, &[t_ptr_ssbo, 12, t_ssbo_v4]);
    s.emit(32, &[t_ptr_ssbo_v4, 12, t_v4]);
    s.emit(32, &[t_ptr_fn_f32, 7, t_f32]);
    s.emit(32, &[t_ptr_fn_i32, 7, t_i32]);

    let c_u0 = s.id();
    let c_u1 = s.id();
    let c_im1 = s.id();
    let c_i1 = s.id();
    let c_i2 = s.id();
    let c_f0 = s.id();
    let c_f05 = s.id();
    let c_f1 = s.id();
    let c_f9inv = s.id();
    s.emit(43, &[t_u32, c_u0, 0]);
    s.emit(43, &[t_u32, c_u1, 1]);
    s.emit(43, &[t_i32, c_im1, (-1i32) as u32]);
    s.emit(43, &[t_i32, c_i1, 1]);
    s.emit(43, &[t_i32, c_i2, 2]);
    s.emit(43, &[t_f32, c_f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, c_f05, 0.5f32.to_bits()]);
    s.emit(43, &[t_f32, c_f1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, c_f9inv, (1.0f32 / 9.0f32).to_bits()]);

    s.emit(59, &[t_ptr_in_v4, in_near, 1]);
    s.emit(59, &[t_ptr_in_v4, in_far, 1]);
    s.emit(59, &[t_ptr_in_v4, in_col, 1]);
    s.emit(59, &[t_ptr_out_v4, out_col, 3]);
    s.emit(59, &[t_ptr_uc_img, near_tex, 0]);
    s.emit(59, &[t_ptr_uc_img, far_tex, 0]);
    s.emit(59, &[t_ptr_uc_samp, samp_var, 0]);
    s.emit(59, &[t_ptr_ssbo, params_var, 12]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    s.emit(248, &[entry_lbl]);

    let var_vis = s.id();
    let var_sum = s.id();
    let var_dy = s.id();
    let var_dx = s.id();
    s.emit(59, &[t_ptr_fn_f32, var_vis, 7]);
    s.emit(59, &[t_ptr_fn_f32, var_sum, 7]);
    s.emit(59, &[t_ptr_fn_i32, var_dy, 7]);
    s.emit(59, &[t_ptr_fn_i32, var_dx, 7]);

    let vn = s.id();
    let vf = s.id();
    let vc = s.id();
    s.emit(61, &[t_v4, vn, in_near]);
    s.emit(61, &[t_v4, vf, in_far]);
    s.emit(61, &[t_v4, vc, in_col]);

    let p0_ptr = s.id();
    let p1_ptr = s.id();
    let p0 = s.id();
    let p1 = s.id();
    s.emit(65, &[t_ptr_ssbo_v4, p0_ptr, params_var, c_u0, c_u0]);
    s.emit(61, &[t_v4, p0, p0_ptr]);
    s.emit(65, &[t_ptr_ssbo_v4, p1_ptr, params_var, c_u0, c_u1]);
    s.emit(61, &[t_v4, p1, p1_ptr]);

    let split_z = s.id();
    let near_bias = s.id();
    let far_bias = s.id();
    let ambient = s.id();
    let texel = s.id();
    s.emit(81, &[t_f32, split_z, p0, 0]);
    s.emit(81, &[t_f32, near_bias, p0, 1]);
    s.emit(81, &[t_f32, far_bias, p0, 2]);
    s.emit(81, &[t_f32, ambient, p0, 3]);
    s.emit(81, &[t_f32, texel, p1, 0]);

    let nu = s.id();
    let nv = s.id();
    let nz = s.id();
    let view_z = s.id();
    let fu = s.id();
    let fv = s.id();
    let fz = s.id();
    let is_recv = s.id();
    s.emit(81, &[t_f32, nu, vn, 0]);
    s.emit(81, &[t_f32, nv, vn, 1]);
    s.emit(81, &[t_f32, nz, vn, 2]);
    s.emit(81, &[t_f32, view_z, vn, 3]);
    s.emit(81, &[t_f32, fu, vf, 0]);
    s.emit(81, &[t_f32, fv, vf, 1]);
    s.emit(81, &[t_f32, fz, vf, 2]);
    s.emit(81, &[t_f32, is_recv, vf, 3]);

    let use_near = s.id();
    s.emit(188, &[t_bool, use_near, view_z, split_z]); // FOrdLessThanEqual
    let nz_b = s.id();
    let fz_b = s.id();
    s.emit(131, &[t_f32, nz_b, nz, near_bias]);
    s.emit(131, &[t_f32, fz_b, fz, far_bias]);

    let su = s.id();
    let sv = s.id();
    let recv_z = s.id();
    s.emit(169, &[t_f32, su, use_near, nu, fu]);
    s.emit(169, &[t_f32, sv, use_near, nv, fv]);
    s.emit(169, &[t_f32, recv_z, use_near, nz_b, fz_b]);

    let c_ge0 = s.id();
    let c_le1 = s.id();
    let d_ge0 = s.id();
    let d_le1 = s.id();
    let r_gt = s.id();
    let b_u = s.id();
    let b_v = s.id();
    let b_uv = s.id();
    let in_bounds = s.id();
    s.emit(190, &[t_bool, c_ge0, su, c_f0]);
    s.emit(188, &[t_bool, c_le1, su, c_f1]);
    s.emit(190, &[t_bool, d_ge0, sv, c_f0]);
    s.emit(188, &[t_bool, d_le1, sv, c_f1]);
    s.emit(186, &[t_bool, r_gt, is_recv, c_f05]); // FOrdGreaterThan
    s.emit(167, &[t_bool, b_u, c_ge0, c_le1]);
    s.emit(167, &[t_bool, b_v, d_ge0, d_le1]);
    s.emit(167, &[t_bool, b_uv, b_u, b_v]);
    s.emit(167, &[t_bool, in_bounds, b_uv, r_gt]);

    s.emit(62, &[var_vis, c_f1]);
    let b_then = s.id();
    let b_merge = s.id();
    s.emit(247, &[b_merge, 0]);
    s.emit(250, &[in_bounds, b_then, b_merge]);

    s.emit(248, &[b_then]);
    s.emit(62, &[var_sum, c_f0]);
    s.emit(62, &[var_dy, c_im1]);

    // Outer loop: dy = -1..=1
    let dy_hdr = s.id();
    let dy_body = s.id();
    let dy_cont = s.id();
    let dy_exit = s.id();
    s.emit(249, &[dy_hdr]);
    s.emit(248, &[dy_hdr]);
    let dy_cur = s.id();
    let dy_cond = s.id();
    s.emit(61, &[t_i32, dy_cur, var_dy]);
    s.emit(177, &[t_bool, dy_cond, dy_cur, c_i2]); // SLessThan 2
    s.emit(246, &[dy_exit, dy_cont, 0]);
    s.emit(250, &[dy_cond, dy_body, dy_exit]);

    s.emit(248, &[dy_body]);
    s.emit(62, &[var_dx, c_im1]);
    let dx_hdr = s.id();
    let dx_body = s.id();
    let dx_cont = s.id();
    let dx_exit = s.id();
    s.emit(249, &[dx_hdr]);
    s.emit(248, &[dx_hdr]);
    let dx_cur = s.id();
    let dx_cond = s.id();
    s.emit(61, &[t_i32, dx_cur, var_dx]);
    s.emit(177, &[t_bool, dx_cond, dx_cur, c_i2]);
    s.emit(246, &[dx_exit, dx_cont, 0]);
    s.emit(250, &[dx_cond, dx_body, dx_exit]);

    s.emit(248, &[dx_body]);
    let fdx = s.id();
    let fdy = s.id();
    let ox = s.id();
    let oy = s.id();
    let ux = s.id();
    let vy = s.id();
    let uv = s.id();
    s.emit(111, &[t_f32, fdx, dx_cur]); // ConvertSToF
    s.emit(111, &[t_f32, fdy, dy_cur]);
    s.emit(133, &[t_f32, ox, fdx, texel]);
    s.emit(133, &[t_f32, oy, fdy, texel]);
    s.emit(129, &[t_f32, ux, su, ox]);
    s.emit(129, &[t_f32, vy, sv, oy]);
    s.emit(80, &[t_v2, uv, ux, vy]);

    let img_near_ld = s.id();
    let img_far_ld = s.id();
    let samp_ld = s.id();
    let s_near = s.id();
    let s_far = s.id();
    let t_near_v4 = s.id();
    let t_far_v4 = s.id();
    s.emit(61, &[t_img2d, img_near_ld, near_tex]);
    s.emit(61, &[t_img2d, img_far_ld, far_tex]);
    s.emit(61, &[t_samp, samp_ld, samp_var]);
    s.emit(86, &[t_sampled_img, s_near, img_near_ld, samp_ld]);
    s.emit(86, &[t_sampled_img, s_far, img_far_ld, samp_ld]);
    s.emit(88, &[t_v4, t_near_v4, s_near, uv, 0x2, c_f0]);
    s.emit(88, &[t_v4, t_far_v4, s_far, uv, 0x2, c_f0]);

    let d_near = s.id();
    let d_far = s.id();
    let d_tap = s.id();
    s.emit(81, &[t_f32, d_near, t_near_v4, 0]);
    s.emit(81, &[t_f32, d_far, t_far_v4, 0]);
    s.emit(169, &[t_f32, d_tap, use_near, d_near, d_far]);

    let tap_lit = s.id();
    let tap_f = s.id();
    let old_sum = s.id();
    let new_sum = s.id();
    s.emit(190, &[t_bool, tap_lit, d_tap, recv_z]); // FOrdGreaterThanEqual
    s.emit(169, &[t_f32, tap_f, tap_lit, c_f1, c_f0]);
    s.emit(61, &[t_f32, old_sum, var_sum]);
    s.emit(129, &[t_f32, new_sum, old_sum, tap_f]);
    s.emit(62, &[var_sum, new_sum]);

    s.emit(249, &[dx_cont]);
    s.emit(248, &[dx_cont]);
    let dx_next = s.id();
    s.emit(128, &[t_i32, dx_next, dx_cur, c_i1]);
    s.emit(62, &[var_dx, dx_next]);
    s.emit(249, &[dx_hdr]);

    s.emit(248, &[dx_exit]);
    s.emit(249, &[dy_cont]);
    s.emit(248, &[dy_cont]);
    let dy_next = s.id();
    s.emit(128, &[t_i32, dy_next, dy_cur, c_i1]);
    s.emit(62, &[var_dy, dy_next]);
    s.emit(249, &[dy_hdr]);

    s.emit(248, &[dy_exit]);
    let fin_sum = s.id();
    let fin_vis = s.id();
    s.emit(61, &[t_f32, fin_sum, var_sum]);
    s.emit(133, &[t_f32, fin_vis, fin_sum, c_f9inv]);
    s.emit(62, &[var_vis, fin_vis]);

    s.emit(249, &[b_merge]);
    s.emit(248, &[b_merge]);

    let vis = s.id();
    s.emit(61, &[t_f32, vis, var_vis]);
    let cr = s.id();
    let cg = s.id();
    let cb = s.id();
    let sun_w = s.id();
    s.emit(81, &[t_f32, cr, vc, 0]);
    s.emit(81, &[t_f32, cg, vc, 1]);
    s.emit(81, &[t_f32, cb, vc, 2]);
    s.emit(81, &[t_f32, sun_w, vc, 3]);

    let one_m_amb = s.id();
    let sw_vis = s.id();
    let term = s.id();
    let mul = s.id();
    s.emit(131, &[t_f32, one_m_amb, c_f1, ambient]);
    s.emit(133, &[t_f32, sw_vis, sun_w, vis]);
    s.emit(133, &[t_f32, term, one_m_amb, sw_vis]);
    s.emit(129, &[t_f32, mul, ambient, term]);

    let rr = s.id();
    let rg = s.id();
    let rb = s.id();
    let out4 = s.id();
    s.emit(133, &[t_f32, rr, cr, mul]);
    s.emit(133, &[t_f32, rg, cg, mul]);
    s.emit(133, &[t_f32, rb, cb, mul]);
    s.emit(80, &[t_v4, out4, rr, rg, rb, c_f1]);
    s.emit(62, &[out_col, out4]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

type FnCmdDispatchIndirect = unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize);

fn build_csm_render_graph() -> Result<crate::render_graph::CompiledRenderGraph, AlError> {
    let mut g = RenderGraph::new();
    let raw_ind = g.add_buffer("raw_indirect_compute", 32);
    let clamped_ind = g.add_buffer("clamped_indirect_compute", 32);
    let cascade_params = g.add_buffer("cascade_params_ssbo", 32);
    let near_shadow = g.add_depth_image("near_shadow_512", M6_CSM_SHADOW_SIZE, M6_CSM_SHADOW_SIZE);
    let far_shadow = g.add_depth_image("far_shadow_512", M6_CSM_SHADOW_SIZE, M6_CSM_SHADOW_SIZE);
    let main_color = g.add_color_image("csm_main_color_720p", M4_3D_WIDTH, M4_3D_HEIGHT);
    let main_depth = g.add_depth_image("csm_main_depth_720p", M4_3D_WIDTH, M4_3D_HEIGHT);

    let p0a = g.add_pass(
        "pass0a_preclamp_indirect_compute",
        PassKind::Compute,
        vec![PassResourceAccess {
            resource: raw_ind,
            access: GraphAccessState::FragmentShaderRead,
        }],
        vec![PassResourceAccess {
            resource: clamped_ind,
            access: GraphAccessState::ComputeWrite,
        }],
        Vec::new(),
    );
    let p0b = g.add_pass(
        "pass0b_dispatch_indirect_params",
        PassKind::Compute,
        vec![PassResourceAccess {
            resource: clamped_ind,
            access: GraphAccessState::IndirectRead,
        }],
        vec![PassResourceAccess {
            resource: cascade_params,
            access: GraphAccessState::ComputeWrite,
        }],
        vec![p0a],
    );
    let p1 = g.add_pass(
        "pass1_near_shadow_cascade_512",
        PassKind::Graphics,
        Vec::new(),
        vec![PassResourceAccess {
            resource: near_shadow,
            access: GraphAccessState::DepthAttachmentWrite,
        }],
        vec![p0b],
    );
    let p2 = g.add_pass(
        "pass2_far_shadow_cascade_512",
        PassKind::Graphics,
        Vec::new(),
        vec![PassResourceAccess {
            resource: far_shadow,
            access: GraphAccessState::DepthAttachmentWrite,
        }],
        vec![p1],
    );
    let _p3 = g.add_pass(
        "pass3_lit_3d_csm_pcf_3x3",
        PassKind::Graphics,
        vec![
            PassResourceAccess {
                resource: cascade_params,
                access: GraphAccessState::FragmentShaderRead,
            },
            PassResourceAccess {
                resource: near_shadow,
                access: GraphAccessState::FragmentShaderRead,
            },
            PassResourceAccess {
                resource: far_shadow,
                access: GraphAccessState::FragmentShaderRead,
            },
        ],
        vec![
            PassResourceAccess {
                resource: main_color,
                access: GraphAccessState::ColorAttachmentWrite,
            },
            PassResourceAccess {
                resource: main_depth,
                access: GraphAccessState::DepthAttachmentWrite,
            },
        ],
        vec![p2],
    );
    g.mark_export(main_color, GraphAccessState::TransferSrc);
    g.compile()
}

/// Validates [`GuestCommand::DispatchIndirect`] lowering via `GuestCommandList` alongside
/// `IndirectComputeBounds` pre-clamping.
fn validate_csm_indirect_guest_schedule() -> Result<(), AlError> {
    let mut list = GuestCommandList::new();
    list.register_buffer(
        GuestBufferId(1),
        GuestBufferDesc {
            size_bytes: 32,
            element_count: 2,
            stride_bytes: 16,
            role: GuestBufferRole::IndirectArgs,
            initial_state: GuestResourceState::Undefined,
        },
    );
    list.register_buffer(
        GuestBufferId(2),
        GuestBufferDesc {
            size_bytes: 32,
            element_count: 8,
            stride_bytes: 4,
            role: GuestBufferRole::ComputeOutput,
            initial_state: GuestResourceState::Undefined,
        },
    );
    list.register_pipeline(
        GuestPipelineId(1),
        GuestPipelineDesc {
            kind: GuestPipelineKind::Compute,
        },
    );
    list.push(GuestCommand::ResourceBarrier(vec![
        GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: GuestBufferId(1),
                offset: 0,
                size: 32,
            },
            before: GuestResourceState::Undefined,
            after: GuestResourceState::StorageReadWrite,
        },
        GuestBarrier {
            target: GuestResourceTarget::Buffer {
                id: GuestBufferId(2),
                offset: 0,
                size: 32,
            },
            before: GuestResourceState::Undefined,
            after: GuestResourceState::StorageReadWrite,
        },
    ]));
    list.push(GuestCommand::BindComputePipeline(GuestPipelineId(1)));
    list.push(GuestCommand::BindStorageBuffer {
        binding: 1,
        buffer: GuestBufferId(1),
        offset: 0,
        size_bytes: 32,
        writable: true,
    });
    list.push(GuestCommand::DispatchCompute {
        group_count_x: 1,
        group_count_y: 1,
        group_count_z: 1,
    });
    list.push(GuestCommand::ResourceBarrier(vec![GuestBarrier {
        target: GuestResourceTarget::Buffer {
            id: GuestBufferId(1),
            offset: 0,
            size: 32,
        },
        before: GuestResourceState::StorageReadWrite,
        after: GuestResourceState::IndirectBuffer,
    }]));
    list.push(GuestCommand::BindStorageBuffer {
        binding: 1,
        buffer: GuestBufferId(2),
        offset: 0,
        size_bytes: 32,
        writable: true,
    });
    list.push(GuestCommand::DispatchIndirect {
        indirect_buffer: GuestBufferId(1),
        offset: 0,
    });
    list.push(GuestCommand::DispatchIndirect {
        indirect_buffer: GuestBufferId(1),
        offset: 16,
    });
    let sched = validate_and_lower_command_list(&list)?;
    if sched.compute_dispatch_count != 3 {
        return Err(AlError::invalid_input(
            "rhi::csm_indirect",
            "expected 3 compute dispatches (1 direct pre-clamp + 2 indirect)",
        ));
    }
    Ok(())
}

/// Executes the live 4-pass Vulkan 1.4 CSM + 3x3 PCF + `vkCmdDispatchIndirect` pipeline
/// on hardware (`1280x720`), verifying indirect compute pre-clamp, Near/Far cascade shadows,
/// soft PCF penumbra edges, and `SSIM >= 0.999` against the pure-Rust CPU reference.
#[allow(clippy::too_many_lines)]
pub fn execute_m6_csm_indirect(
    vk_dev: &VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M6CsmIndirectRunResult, AlError> {
    if !vk_dev.dynamic_rendering_enabled() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::csm_indirect",
            "dynamicRendering not supported on selected Vulkan device",
        ));
    }
    validate_csm_indirect_guest_schedule()?;

    let wall_start = Instant::now();
    let width = M4_3D_WIDTH;
    let height = M4_3D_HEIGHT;
    let shadow_size = M6_CSM_SHADOW_SIZE;
    let fb_bytes = u64::from(width) * u64::from(height) * 4;
    let chunk_bytes = u64::from(width) * u64::from(M4_3D_READBACK_CHUNK_ROWS) * 4;

    let compiled_graph = build_csm_render_graph()?;
    let pass_order: Vec<String> = compiled_graph
        .passes
        .iter()
        .map(|p| p.name.clone())
        .collect();

    let scene = build_m6_csm_scene_mesh(width, height);
    let cpu_ref = reference_m6_csm_pcf_scene_rgba8(width, height, shadow_size, &scene);
    let ref_sha256_hex = sha256_hex(&cpu_ref.rgba8);

    let device_max = vk_dev.adapter_info().max_compute_work_group_count;
    let bounds = IndirectComputeBounds::from_device_and_cap(device_max, M6_CSM_SAFETY_CAP);
    let raw_args = [
        DispatchIndirectArgs {
            x: M6_CSM_VALID_DISPATCH_X,
            y: 1,
            z: 1,
        },
        DispatchIndirectArgs {
            x: M6_CSM_HOSTILE_DISPATCH_X,
            y: 1,
            z: 1,
        },
    ];
    let (expected_clamped, expected_clamp_rep) =
        preclamp_indirect_compute_args_cpu(&raw_args, bounds);

    // 16-byte stride raw/clamped indirect buffers (2 entries * 4 u32s = 32 B)
    let raw_ind_words: [u32; 8] = [
        raw_args[0].x,
        raw_args[0].y,
        raw_args[0].z,
        0,
        raw_args[1].x,
        raw_args[1].y,
        raw_args[1].z,
        0,
    ];
    let bounds_words: [u32; 4] = [
        2,
        bounds.max_work_group_count[0],
        bounds.max_work_group_count[1],
        bounds.max_work_group_count[2],
    ];
    let zero_stats = [0u32; 2];
    let light_cfg_floats: [f32; 8] = [
        M6_CSM_SPLIT_VIEW_Z,
        M6_CSM_NEAR_BIAS,
        M6_CSM_FAR_BIAS,
        M6_CSM_SHADOW_AMBIENT,
        1.0 / (shadow_size as f32),
        f32::from_bits(M6_CSM_CANARY_TAG),
        f32::from_bits(M6_CSM_PROOF_THREADS as u32),
        1.0,
    ];
    let zero_proof = vec![0u32; M6_CSM_PROOF_THREADS + 4];
    let zero_params = [0.0f32; 8];

    let gfns = unsafe { GraphVkFns::load(vk_dev)? };
    let cmd_dispatch_indirect: FnCmdDispatchIndirect = unsafe {
        device_proc(
            vk_dev.instance_fns().get_device_proc_addr,
            vk_dev.vk_device(),
            b"vkCmdDispatchIndirect\0",
        )?
    };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let _gpu_placed = allocator.alloc_placed(
        TelemetryMemoryClass::DeviceLocal,
        fb_bytes,
        64 * 1024,
        recorder,
    )?;
    let rb_handle = allocator.alloc_readback_buffer(chunk_bytes, recorder)?;

    let (near_shadow_img, near_shadow_mem) = vk_dev.create_image_2d_with_format(
        shadow_size,
        shadow_size,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
    )?;
    let (far_shadow_img, far_shadow_mem) = vk_dev.create_image_2d_with_format(
        shadow_size,
        shadow_size,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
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

    let near_vb_bytes = std::mem::size_of_val(scene.near_verts.as_slice()) as u64;
    let near_ib_bytes = std::mem::size_of_val(scene.near_indices.as_slice()) as u64;
    let far_vb_bytes = std::mem::size_of_val(scene.far_verts.as_slice()) as u64;
    let far_ib_bytes = std::mem::size_of_val(scene.far_indices.as_slice()) as u64;
    let main_vb_bytes = std::mem::size_of_val(scene.main_verts.as_slice()) as u64;
    let main_ib_bytes = std::mem::size_of_val(scene.main_indices.as_slice()) as u64;

    let make_dev_buf = |size: u64, usage: u32| {
        vk_dev.create_buffer_with_memory(
            size.max(64),
            usage,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )
    };
    let make_host_buf = |size: u64, usage: u32| {
        vk_dev.create_buffer_with_memory(
            size.max(64),
            usage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )
    };
    let make_rb_buf = |size: u64| {
        vk_dev.create_buffer_with_memory(
            size.max(64),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )
    };

    let (near_vb_up, near_vb_up_mem) =
        make_host_buf(near_vb_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
    let (near_vb_gpu, near_vb_gpu_mem) = make_dev_buf(
        near_vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
    )?;
    let (near_ib_up, near_ib_up_mem) =
        make_host_buf(near_ib_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
    let (near_ib_gpu, near_ib_gpu_mem) = make_dev_buf(
        near_ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    )?;
    let (far_vb_up, far_vb_up_mem) = make_host_buf(far_vb_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
    let (far_vb_gpu, far_vb_gpu_mem) = make_dev_buf(
        far_vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
    )?;
    let (far_ib_up, far_ib_up_mem) = make_host_buf(far_ib_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
    let (far_ib_gpu, far_ib_gpu_mem) = make_dev_buf(
        far_ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    )?;
    let (main_vb_up, main_vb_up_mem) =
        make_host_buf(main_vb_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
    let (main_vb_gpu, main_vb_gpu_mem) = make_dev_buf(
        main_vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
    )?;
    let (main_ib_up, main_ib_up_mem) =
        make_host_buf(main_ib_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
    let (main_ib_gpu, main_ib_gpu_mem) = make_dev_buf(
        main_ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    )?;

    let (raw_ind_up, raw_ind_up_mem) = make_host_buf(64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
    let (raw_ind_gpu, raw_ind_gpu_mem) = make_dev_buf(
        64,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    )?;
    let (clamped_ind_gpu, clamped_ind_gpu_mem) = make_dev_buf(
        64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    )?;
    let (stats_up, stats_up_mem) = make_host_buf(64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
    let (stats_gpu, stats_gpu_mem) = make_dev_buf(
        64,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    )?;
    let (bounds_ubo, bounds_ubo_mem) = make_host_buf(64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)?;
    let (light_cfg_ubo, light_cfg_ubo_mem) = make_host_buf(64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)?;
    let (params_up, params_up_mem) = make_host_buf(64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
    let (params_gpu, params_gpu_mem) = make_dev_buf(
        64,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    )?;
    let proof_bytes = std::mem::size_of_val(zero_proof.as_slice()) as u64;
    let (proof_up, proof_up_mem) = make_host_buf(proof_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)?;
    let (proof_gpu, proof_gpu_mem) = make_dev_buf(
        proof_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    )?;

    let (ind_rb, ind_rb_mem) = make_rb_buf(64)?;
    let (stats_rb, stats_rb_mem) = make_rb_buf(64)?;
    let (params_rb, params_rb_mem) = make_rb_buf(64)?;
    let (proof_rb, proof_rb_mem) = make_rb_buf(proof_bytes)?;
    let (fb_rb, fb_rb_mem) = make_rb_buf(chunk_bytes)?;

    let mut near_shadow_view = VK_NULL_HANDLE;
    let mut far_shadow_view = VK_NULL_HANDLE;
    let mut color_view = VK_NULL_HANDLE;
    let mut main_depth_view = VK_NULL_HANDLE;
    let mut shadow_sampler: VkSampler = VK_NULL_HANDLE;
    let mut preclamp_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut params_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut shadow_vs_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut main_vs_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut main_fs_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut preclamp_dsl: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut preclamp_pl: VkPipelineLayout = VK_NULL_HANDLE;
    let mut params_dsl: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut params_pl: VkPipelineLayout = VK_NULL_HANDLE;
    let mut shadow_pl: VkPipelineLayout = VK_NULL_HANDLE;
    let mut main_dsl: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut main_pl: VkPipelineLayout = VK_NULL_HANDLE;
    let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
    let mut preclamp_pipe: VkPipeline = VK_NULL_HANDLE;
    let mut params_pipe: VkPipeline = VK_NULL_HANDLE;
    let mut shadow_pipe: VkPipeline = VK_NULL_HANDLE;
    let mut main_pipe: VkPipeline = VK_NULL_HANDLE;

    let mut gpu_exec_time_us = 0u64;

    struct CsmGpuExecOutput {
        clamped_words: [u32; 8],
        stats_out: [u32; 2],
        params_out: [f32; 8],
        proof_out: Vec<u32>,
        fb: Vec<u8>,
        readback_chunks: u32,
    }

    let exec_res = (|| -> Result<CsmGpuExecOutput, AlError> {
        unsafe {
            upload_host_slice(vk_dev, near_vb_up_mem, &scene.near_verts)?;
            upload_host_slice(vk_dev, near_ib_up_mem, &scene.near_indices)?;
            upload_host_slice(vk_dev, far_vb_up_mem, &scene.far_verts)?;
            upload_host_slice(vk_dev, far_ib_up_mem, &scene.far_indices)?;
            upload_host_slice(vk_dev, main_vb_up_mem, &scene.main_verts)?;
            upload_host_slice(vk_dev, main_ib_up_mem, &scene.main_indices)?;
            upload_host_slice(vk_dev, raw_ind_up_mem, &raw_ind_words)?;
            upload_host_slice(vk_dev, stats_up_mem, &zero_stats)?;
            upload_host_slice(vk_dev, bounds_ubo_mem, &bounds_words)?;
            upload_host_slice(vk_dev, light_cfg_ubo_mem, &light_cfg_floats)?;
            upload_host_slice(vk_dev, params_up_mem, &zero_params)?;
            upload_host_slice(vk_dev, proof_up_mem, &zero_proof)?;

            near_shadow_view = create_view_2d(
                vk_dev,
                near_shadow_img,
                VK_FORMAT_D32_SFLOAT,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                1,
            )?;
            far_shadow_view = create_view_2d(
                vk_dev,
                far_shadow_img,
                VK_FORMAT_D32_SFLOAT,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                1,
            )?;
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
        }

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
            anisotropy_enable: 0,
            max_anisotropy: 1.0,
            compare_enable: 0,
            compare_op: 0,
            min_lod: 0.0,
            max_lod: 0.0,
            border_color: 0,
            unnormalized_coordinates: 0,
        };
        if unsafe { (gfns.create_sampler)(dev, &samp_info, ptr::null(), &mut shadow_sampler) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::csm_indirect",
                "vkCreateSampler failed",
            ));
        }

        let make_mod = |words: &[u32]| -> Result<VkShaderModule, AlError> {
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
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::csm_indirect",
                    "vkCreateShaderModule failed",
                ));
            }
            Ok(m)
        };
        preclamp_mod = make_mod(&build_m6_csm_preclamp_comp_spv())?;
        params_mod = make_mod(&build_m6_csm_indirect_params_comp_spv())?;
        shadow_vs_mod = make_mod(&build_m6_csm_shadow_vert_spv())?;
        main_vs_mod = make_mod(&build_m6_csm_main_vert_spv())?;
        main_fs_mod = make_mod(&build_m6_csm_pcf_frag_spv())?;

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
                if unsafe { (gfns.create_descriptor_set_layout)(dev, &info, ptr::null(), &mut dsl) }
                    != VK_SUCCESS
                {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::csm_indirect",
                        "vkCreateDescriptorSetLayout failed",
                    ));
                }
                Ok(dsl)
            };
        let make_pl = |dsl: Option<VkDescriptorSetLayout>| -> Result<VkPipelineLayout, AlError> {
            let info = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: u32::from(dsl.is_some()),
                p_set_layouts: dsl.as_ref().map_or(ptr::null(), |d| d as *const u64),
                push_constant_range_count: 0,
                p_push_constant_ranges: ptr::null(),
            };
            let mut pl = VK_NULL_HANDLE;
            if unsafe { (dfns.create_pipeline_layout)(dev, &info, ptr::null(), &mut pl) }
                != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::csm_indirect",
                    "vkCreatePipelineLayout failed",
                ));
            }
            Ok(pl)
        };

        preclamp_dsl = make_dsl(&[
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
        ])?;
        preclamp_pl = make_pl(Some(preclamp_dsl))?;

        params_dsl = make_dsl(&[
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
        ])?;
        params_pl = make_pl(Some(params_dsl))?;

        shadow_pl = make_pl(None)?;

        main_dsl = make_dsl(&[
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
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 3,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ])?;
        main_pl = make_pl(Some(main_dsl))?;

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 6,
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
                descriptor_count: 1,
            },
        ];
        let dp_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 3,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        if unsafe { (gfns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut desc_pool) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::csm_indirect",
                "vkCreateDescriptorPool failed",
            ));
        }

        let dsls = [preclamp_dsl, params_dsl, main_dsl];
        let alloc_info = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 3,
            p_set_layouts: dsls.as_ptr(),
        };
        let mut dsets = [VK_NULL_HANDLE; 3];
        if unsafe { (gfns.allocate_descriptor_sets)(dev, &alloc_info, dsets.as_mut_ptr()) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::csm_indirect",
                "vkAllocateDescriptorSets failed",
            ));
        }
        let [preclamp_set, params_set, main_set] = dsets;

        let bi = |buffer: VkBuffer, range: u64| VkDescriptorBufferInfo {
            buffer,
            offset: 0,
            range,
        };
        let raw_bi = bi(raw_ind_gpu, 64);
        let clamped_bi = bi(clamped_ind_gpu, 64);
        let stats_bi = bi(stats_gpu, 64);
        let bounds_bi = bi(bounds_ubo, 64);
        let lcfg_bi = bi(light_cfg_ubo, 64);
        let params_bi = bi(params_gpu, 64);
        let proof_bi = bi(proof_gpu, proof_bytes);
        let near_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: near_shadow_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let far_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: far_shadow_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let samp_ii = VkDescriptorImageInfo {
            sampler: shadow_sampler,
            image_view: VK_NULL_HANDLE,
            image_layout: 0,
        };
        let w_buf = |dst_set, dst_binding, descriptor_type, p_buffer_info| VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set,
            dst_binding,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type,
            p_image_info: ptr::null(),
            p_buffer_info,
            p_texel_buffer_view: ptr::null(),
        };
        let w_img = |dst_set, dst_binding, descriptor_type, p_image_info| VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set,
            dst_binding,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type,
            p_image_info,
            p_buffer_info: ptr::null(),
            p_texel_buffer_view: ptr::null(),
        };
        let writes = [
            w_buf(preclamp_set, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &raw_bi),
            w_buf(
                preclamp_set,
                1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                &clamped_bi,
            ),
            w_buf(
                preclamp_set,
                2,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                &stats_bi,
            ),
            w_buf(
                preclamp_set,
                3,
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                &bounds_bi,
            ),
            w_buf(params_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &lcfg_bi),
            w_buf(params_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &params_bi),
            w_buf(params_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &proof_bi),
            w_img(main_set, 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &near_ii),
            w_img(main_set, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &far_ii),
            w_img(main_set, 2, VK_DESCRIPTOR_TYPE_SAMPLER, &samp_ii),
            w_buf(main_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &params_bi),
        ];
        unsafe {
            (gfns.update_descriptor_sets)(dev, writes.len() as u32, writes.as_ptr(), 0, ptr::null())
        };

        let entry = c"main";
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
            if unsafe {
                (gfns.create_compute_pipelines)(dev, VK_NULL_HANDLE, 1, &info, ptr::null(), &mut p)
            } != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::csm_indirect",
                    "vkCreateComputePipelines failed",
                ));
            }
            Ok(p)
        };
        preclamp_pipe = make_cp(preclamp_mod, preclamp_pl)?;
        params_pipe = make_cp(params_mod, params_pl)?;

        let vb_bind = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<VertexCsm3d>() as u32,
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
                format: VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 16,
            },
            VkVertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 32,
            },
            VkVertexInputAttributeDescription {
                location: 3,
                binding: 0,
                format: VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 48,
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
        let empty_stencil = VkStencilOpState::default();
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

        let shadow_stages = [VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_VERTEX_BIT,
            module: shadow_vs_mod,
            p_name: entry.as_ptr().cast(),
            p_specialization_info: ptr::null(),
        }];
        let shadow_vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &vb_bind,
            vertex_attribute_description_count: 1,
            p_vertex_attribute_descriptions: shadow_attrs.as_ptr(),
        };
        let shadow_cb = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: 0,
            logic_op: 0,
            attachment_count: 0,
            p_attachments: ptr::null(),
            blend_constants: [0.0; 4],
        };
        let shadow_dyn_ren = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 0,
            p_color_attachment_formats: ptr::null(),
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let shadow_pipe_info = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const shadow_dyn_ren).cast(),
            flags: 0,
            stage_count: 1,
            p_stages: shadow_stages.as_ptr(),
            p_vertex_input_state: &shadow_vi,
            p_input_assembly_state: &ia,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&raw const ds).cast(),
            p_color_blend_state: &shadow_cb,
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
                &shadow_pipe_info,
                ptr::null(),
                &mut shadow_pipe,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::csm_indirect",
                "vkCreateGraphicsPipelines(shadow) failed",
            ));
        }

        let main_stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: main_vs_mod,
                p_name: entry.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: main_fs_mod,
                p_name: entry.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
        ];
        let main_vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &vb_bind,
            vertex_attribute_description_count: main_attrs.len() as u32,
            p_vertex_attribute_descriptions: main_attrs.as_ptr(),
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
        let main_cb = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: 0,
            logic_op: 0,
            attachment_count: 1,
            p_attachments: &blend_att,
            blend_constants: [0.0; 4],
        };
        let main_color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        let main_dyn_ren = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachment_formats: &main_color_fmt,
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let main_pipe_info = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const main_dyn_ren).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: main_stages.as_ptr(),
            p_vertex_input_state: &main_vi,
            p_input_assembly_state: &ia,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&raw const ds).cast(),
            p_color_blend_state: &main_cb,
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
                &main_pipe_info,
                ptr::null(),
                &mut main_pipe,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::csm_indirect",
                "vkCreateGraphicsPipelines(main) failed",
            ));
        }

        // Record all 4 live passes into one Vulkan command buffer
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(cmd, near_vb_up, near_vb_gpu, 1, &[0, 0, near_vb_bytes]);
            (dfns.cmd_copy_buffer)(cmd, near_ib_up, near_ib_gpu, 1, &[0, 0, near_ib_bytes]);
            (dfns.cmd_copy_buffer)(cmd, far_vb_up, far_vb_gpu, 1, &[0, 0, far_vb_bytes]);
            (dfns.cmd_copy_buffer)(cmd, far_ib_up, far_ib_gpu, 1, &[0, 0, far_ib_bytes]);
            (dfns.cmd_copy_buffer)(cmd, main_vb_up, main_vb_gpu, 1, &[0, 0, main_vb_bytes]);
            (dfns.cmd_copy_buffer)(cmd, main_ib_up, main_ib_gpu, 1, &[0, 0, main_ib_bytes]);
            (dfns.cmd_copy_buffer)(cmd, raw_ind_up, raw_ind_gpu, 1, &[0, 0, 64]);
            (dfns.cmd_copy_buffer)(cmd, stats_up, stats_gpu, 1, &[0, 0, 64]);
            (dfns.cmd_copy_buffer)(cmd, params_up, params_gpu, 1, &[0, 0, 64]);
            (dfns.cmd_copy_buffer)(cmd, proof_up, proof_gpu, 1, &[0, 0, proof_bytes]);
        }

        let buf_barrier =
            |buffer: VkBuffer, src_stage: u64, src_access: u64, dst_stage: u64, dst_access: u64| {
                VkBufferMemoryBarrier2 {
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
                    size: VK_WHOLE_SIZE,
                }
            };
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
        let submit_barriers = |bufs: &[VkBufferMemoryBarrier2], imgs: &[VkImageMemoryBarrier2]| {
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
            unsafe { (gfns.cmd_pipeline_barrier2)(cmd, &dep) };
        };

        // Upload -> Compute/Graphics barriers
        submit_barriers(
            &[
                buf_barrier(
                    raw_ind_gpu,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                ),
                buf_barrier(
                    stats_gpu,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                ),
                buf_barrier(
                    params_gpu,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                ),
                buf_barrier(
                    proof_gpu,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                ),
            ],
            &[
                img_barrier(
                    near_shadow_img,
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
                    far_shadow_img,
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
                    color_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                ),
                img_barrier(
                    main_depth_img,
                    VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                        | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                ),
            ],
        );

        // Pass 0a: Pre-Clamp raw VkDispatchIndirectCommand entries
        unsafe {
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, preclamp_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                preclamp_pl,
                0,
                1,
                &preclamp_set,
                0,
                ptr::null(),
            );
            (gfns.cmd_dispatch)(cmd, 1, 1, 1);
        }

        // Barrier: ComputeWrite -> IndirectRead
        submit_barriers(
            &[buf_barrier(
                clamped_ind_gpu,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
            )],
            &[],
        );

        // Pass 0b: Execute REAL vkCmdDispatchIndirect (valid {4,1,1} at offset 0 AND clamped hostile at offset 16!)
        unsafe {
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, params_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                params_pl,
                0,
                1,
                &params_set,
                0,
                ptr::null(),
            );
            cmd_dispatch_indirect(cmd, clamped_ind_gpu, 0);
            cmd_dispatch_indirect(cmd, clamped_ind_gpu, 16);
        }

        // Barrier: ComputeWrite (cascade_params) -> FragmentShaderRead
        submit_barriers(
            &[buf_barrier(
                params_gpu,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
            )],
            &[],
        );

        // Helper for Pass 1 (Near Shadow) & Pass 2 (Far Shadow)
        let record_shadow_pass =
            |view: VkImageView, vb: VkBuffer, ib: VkBuffer, index_count: u32| {
                let depth_att = VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: view,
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
                let zero_off = 0u64;
                unsafe {
                    (dfns.cmd_begin_rendering)(cmd, &ren);
                    (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipe);
                    (dfns.cmd_set_viewport)(cmd, 0, 1, &vp);
                    (dfns.cmd_set_scissor)(cmd, 0, 1, &sc);
                    (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &vb, &zero_off);
                    (dfns.cmd_bind_index_buffer)(cmd, ib, 0, VK_INDEX_TYPE_UINT16);
                    (dfns.cmd_draw_indexed)(cmd, index_count, 1, 0, 0, 0);
                    (dfns.cmd_end_rendering)(cmd);
                }
            };

        // Pass 1: Near Shadow Cascade (512x512 D32_SFLOAT)
        record_shadow_pass(
            near_shadow_view,
            near_vb_gpu,
            near_ib_gpu,
            scene.near_indices.len() as u32,
        );
        // Pass 2: Far Shadow Cascade (512x512 D32_SFLOAT)
        record_shadow_pass(
            far_shadow_view,
            far_vb_gpu,
            far_ib_gpu,
            scene.far_indices.len() as u32,
        );

        // Transition both shadow cascades DepthAttachmentWrite -> ShaderReadOnlyOptimal
        submit_barriers(
            &[],
            &[
                img_barrier(
                    near_shadow_img,
                    VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                        | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                ),
                img_barrier(
                    far_shadow_img,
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

        // Pass 3: Main 1280x720 Lit 3D Scene (Cascade Selection + 3x3 PCF)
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
                    float32: CSM_CLEAR_SKY,
                },
            },
        };
        let main_depth_att = VkRenderingAttachmentInfo {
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
            p_depth_attachment: (&raw const main_depth_att).cast(),
            p_stencil_attachment: ptr::null(),
        };
        let main_vp = VkViewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let main_sc = VkRect2D {
            offset: [0, 0],
            extent: [width, height],
        };
        let zero_off = 0u64;
        unsafe {
            (dfns.cmd_begin_rendering)(cmd, &main_ren);
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, main_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                main_pl,
                0,
                1,
                &main_set,
                0,
                ptr::null(),
            );
            (dfns.cmd_set_viewport)(cmd, 0, 1, &main_vp);
            (dfns.cmd_set_scissor)(cmd, 0, 1, &main_sc);
            (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &main_vb_gpu, &zero_off);
            (dfns.cmd_bind_index_buffer)(cmd, main_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
            (dfns.cmd_draw_indexed)(cmd, scene.main_indices.len() as u32, 1, 0, 0, 0);
            (dfns.cmd_end_rendering)(cmd);
        }

        // Copy compute buffers + color image to host-visible readback
        submit_barriers(
            &[
                buf_barrier(
                    stats_gpu,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT,
                ),
                buf_barrier(
                    proof_gpu,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT,
                ),
            ],
            &[img_barrier(
                color_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            )],
        );
        unsafe {
            (dfns.cmd_copy_buffer)(cmd, clamped_ind_gpu, ind_rb, 1, &[0, 0, 64]);
            (dfns.cmd_copy_buffer)(cmd, stats_gpu, stats_rb, 1, &[0, 0, 64]);
            (dfns.cmd_copy_buffer)(cmd, params_gpu, params_rb, 1, &[0, 0, 64]);
            (dfns.cmd_copy_buffer)(cmd, proof_gpu, proof_rb, 1, &[0, 0, proof_bytes]);
        }

        let gpu_start = Instant::now();
        vk_dev.submit_and_wait(cmd)?;
        gpu_exec_time_us = gpu_start.elapsed().as_micros() as u64;

        let clamped_words: Vec<u32> = unsafe { readback_host_vec(vk_dev, ind_rb_mem, 8)? };
        let stats_out: Vec<u32> = unsafe { readback_host_vec(vk_dev, stats_rb_mem, 2)? };
        let params_out: Vec<f32> = unsafe { readback_host_vec(vk_dev, params_rb_mem, 8)? };
        let proof_out: Vec<u32> =
            unsafe { readback_host_vec(vk_dev, proof_rb_mem, zero_proof.len())? };

        let mut clamped_fixed = [0u32; 8];
        clamped_fixed.copy_from_slice(&clamped_words);
        let mut stats_fixed = [0u32; 2];
        stats_fixed.copy_from_slice(&stats_out);
        let mut params_fixed = [0.0f32; 8];
        params_fixed.copy_from_slice(&params_out);

        // Chunked PCIe WC-safe readback of 1280x720 framebuffer
        let mut fb = vec![0u8; fb_bytes as usize];
        let mut readback_chunks = 0u32;
        let mut y = 0u32;
        while y < height {
            let rows = M4_3D_READBACK_CHUNK_ROWS.min(height - y);
            let slice_bytes = (width as usize) * (rows as usize) * 4;
            let ccmd = vk_dev.alloc_and_begin_cmd()?;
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
                image_offset: [0, y as i32, 0],
                image_extent: [width, rows, 1],
            };
            unsafe {
                (dfns.cmd_copy_image_to_buffer)(
                    ccmd,
                    color_img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    fb_rb,
                    1,
                    &region,
                );
            }
            vk_dev.submit_and_wait(ccmd)?;
            let mut p: *mut c_void = ptr::null_mut();
            if unsafe { (dfns.map_memory)(dev, fb_rb_mem, 0, slice_bytes as u64, 0, &mut p) }
                != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::csm_indirect",
                    "vkMapMemory failed during CSM framebuffer readback",
                ));
            }
            let dst_off = (y as usize) * (width as usize) * 4;
            unsafe {
                ptr::copy_nonoverlapping(p.cast::<u8>(), fb[dst_off..].as_mut_ptr(), slice_bytes);
                (dfns.unmap_memory)(dev, fb_rb_mem);
            }
            readback_chunks += 1;
            y += rows;
        }

        Ok(CsmGpuExecOutput {
            clamped_words: clamped_fixed,
            stats_out: stats_fixed,
            params_out: params_fixed,
            proof_out,
            fb,
            readback_chunks,
        })
    })();

    // Clean up all Vulkan handles before checking result
    unsafe {
        for p in [preclamp_pipe, params_pipe, shadow_pipe, main_pipe] {
            if p != VK_NULL_HANDLE {
                (dfns.destroy_pipeline)(dev, p, ptr::null());
            }
        }
        if desc_pool != VK_NULL_HANDLE {
            (gfns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        for pl in [preclamp_pl, params_pl, shadow_pl, main_pl] {
            if pl != VK_NULL_HANDLE {
                (dfns.destroy_pipeline_layout)(dev, pl, ptr::null());
            }
        }
        for dsl in [preclamp_dsl, params_dsl, main_dsl] {
            if dsl != VK_NULL_HANDLE {
                (gfns.destroy_descriptor_set_layout)(dev, dsl, ptr::null());
            }
        }
        for m in [
            preclamp_mod,
            params_mod,
            shadow_vs_mod,
            main_vs_mod,
            main_fs_mod,
        ] {
            if m != VK_NULL_HANDLE {
                (dfns.destroy_shader_module)(dev, m, ptr::null());
            }
        }
        if shadow_sampler != VK_NULL_HANDLE {
            (gfns.destroy_sampler)(dev, shadow_sampler, ptr::null());
        }
        for v in [
            near_shadow_view,
            far_shadow_view,
            color_view,
            main_depth_view,
        ] {
            if v != VK_NULL_HANDLE {
                (dfns.destroy_image_view)(dev, v, ptr::null());
            }
        }
        for (img, mem) in [
            (near_shadow_img, near_shadow_mem),
            (far_shadow_img, far_shadow_mem),
            (color_img, color_mem),
            (main_depth_img, main_depth_mem),
        ] {
            (dfns.destroy_image)(dev, img, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }
        for (buf, mem) in [
            (near_vb_up, near_vb_up_mem),
            (near_vb_gpu, near_vb_gpu_mem),
            (near_ib_up, near_ib_up_mem),
            (near_ib_gpu, near_ib_gpu_mem),
            (far_vb_up, far_vb_up_mem),
            (far_vb_gpu, far_vb_gpu_mem),
            (far_ib_up, far_ib_up_mem),
            (far_ib_gpu, far_ib_gpu_mem),
            (main_vb_up, main_vb_up_mem),
            (main_vb_gpu, main_vb_gpu_mem),
            (main_ib_up, main_ib_up_mem),
            (main_ib_gpu, main_ib_gpu_mem),
            (raw_ind_up, raw_ind_up_mem),
            (raw_ind_gpu, raw_ind_gpu_mem),
            (clamped_ind_gpu, clamped_ind_gpu_mem),
            (stats_up, stats_up_mem),
            (stats_gpu, stats_gpu_mem),
            (bounds_ubo, bounds_ubo_mem),
            (light_cfg_ubo, light_cfg_ubo_mem),
            (params_up, params_up_mem),
            (params_gpu, params_gpu_mem),
            (proof_up, proof_up_mem),
            (proof_gpu, proof_gpu_mem),
            (ind_rb, ind_rb_mem),
            (stats_rb, stats_rb_mem),
            (params_rb, params_rb_mem),
            (proof_rb, proof_rb_mem),
            (fb_rb, fb_rb_mem),
        ] {
            (dfns.destroy_buffer)(dev, buf, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }
    }
    let _ = allocator.free_dma_buffer(rb_handle.id, recorder);

    let CsmGpuExecOutput {
        clamped_words,
        stats_out,
        params_out,
        proof_out,
        fb,
        readback_chunks,
    } = exec_res?;

    let clamped_gpu = [
        DispatchIndirectArgs {
            x: clamped_words[0],
            y: clamped_words[1],
            z: clamped_words[2],
        },
        DispatchIndirectArgs {
            x: clamped_words[4],
            y: clamped_words[5],
            z: clamped_words[6],
        },
    ];
    if clamped_gpu[0] != expected_clamped[0] || clamped_gpu[1] != expected_clamped[1] {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::csm_indirect",
            format!("GPU indirect pre-clamp mismatch: got {clamped_gpu:?}, expected {expected_clamped:?}"),
        ));
    }
    if stats_out[0] != expected_clamp_rep.passed_dispatches
        || stats_out[1] != expected_clamp_rep.clamped_dispatches
    {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::csm_indirect",
            format!("GPU indirect pre-clamp counters mismatch: {stats_out:?}"),
        ));
    }
    let proof_threads_verified = proof_out[..M6_CSM_PROOF_THREADS]
        .iter()
        .filter(|&&v| v == 1)
        .count();
    let indirect_compute_dispatches = proof_out[M6_CSM_PROOF_THREADS];
    let canary_tag = params_out[5].to_bits();
    if canary_tag != M6_CSM_CANARY_TAG || proof_threads_verified != M6_CSM_PROOF_THREADS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::csm_indirect",
            format!(
                "vkCmdDispatchIndirect output verification failed (canary=0x{canary_tag:08x}, proof={proof_threads_verified}/{M6_CSM_PROOF_THREADS})"
            ),
        ));
    }

    let ssim = compute_ssim_rgba8(&fb, &cpu_ref.rgba8, width, height);
    let (diff_pixels, max_channel_diff) = diff_rgba8(&fb, &cpu_ref.rgba8);
    let depth_occlusion_inversions =
        check_depth_occlusion_inversions(&fb, &cpu_ref.rgba8, width, height);

    let total_wall_time_us = wall_start.elapsed().as_micros() as u64;
    let fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&fb));
    let sha256_hex_val = sha256_hex(&fb);

    if let Some(rec) = recorder {
        let mut fields = std::collections::BTreeMap::new();
        fields.insert("ssim".to_owned(), TelemetryValue::F64(ssim));
        fields.insert(
            "indirect_compute_dispatches".to_owned(),
            TelemetryValue::U64(u64::from(indirect_compute_dispatches)),
        );
        fields.insert(
            "clamped_dispatches".to_owned(),
            TelemetryValue::U64(u64::from(stats_out[1])),
        );
        fields.insert(
            "near_shadow_px".to_owned(),
            TelemetryValue::U64(cpu_ref.near_shadow_px as u64),
        );
        fields.insert(
            "far_shadow_px".to_owned(),
            TelemetryValue::U64(cpu_ref.far_shadow_px as u64),
        );
        fields.insert(
            "soft_pcf_edge_px".to_owned(),
            TelemetryValue::U64(cpu_ref.soft_pcf_edge_px as u64),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "rhi.m6_csm_indirect",
            Some(gpu_exec_time_us),
            format!(
                "M6 2-Cascade CSM + 3x3 PCF + vkCmdDispatchIndirect (SSIM={ssim:.6}, indirect={indirect_compute_dispatches}, clamped={}, near_sh={}, far_sh={}, pcf_edges={})",
                stats_out[1], cpu_ref.near_shadow_px, cpu_ref.far_shadow_px, cpu_ref.soft_pcf_edge_px
            ),
            fields,
        );
    }

    Ok(M6CsmIndirectRunResult {
        width,
        height,
        shadow_map_size: shadow_size,
        cascade_count: 2,
        pcf_tap_count: 9,
        split_view_z: M6_CSM_SPLIT_VIEW_Z,
        device_max_work_group_count: device_max,
        safety_clamp_limit: bounds.max_work_group_count,
        raw_indirect_dispatches: raw_args,
        clamped_indirect_dispatches: clamped_gpu,
        passed_dispatches: stats_out[0],
        clamped_dispatches: stats_out[1],
        indirect_compute_dispatches,
        proof_threads_verified,
        canary_tag,
        pass_count: compiled_graph.passes.len(),
        pass_order,
        raw_barriers: compiled_graph.raw_barrier_count,
        emitted_barriers: compiled_graph.emitted_barrier_count,
        coalesced_barriers: compiled_graph.coalesced_barrier_count,
        near_cascade_px: cpu_ref.near_cascade_px,
        far_cascade_px: cpu_ref.far_cascade_px,
        near_shadow_px: cpu_ref.near_shadow_px,
        far_shadow_px: cpu_ref.far_shadow_px,
        soft_pcf_edge_px: cpu_ref.soft_pcf_edge_px,
        lit_ground_px: cpu_ref.lit_ground_px,
        shadow_contrast_ratio: cpu_ref.shadow_contrast_ratio,
        covered_pixels: cpu_ref.covered_pixels,
        ssim,
        diff_pixels,
        max_channel_diff,
        depth_occlusion_inversions,
        readback_chunks,
        readback_chunk_bytes: chunk_bytes,
        gpu_exec_time_us,
        total_wall_time_us,
        fnv1a_64_hex,
        sha256_hex: sha256_hex_val,
        ref_sha256_hex,
        framebuffer_rgba8: fb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csm_indirect_spirv_modules_validate_cleanly() {
        for (name, words, expected_model) in [
            (
                "preclamp_comp",
                build_m6_csm_preclamp_comp_spv(),
                al_shader::EXEC_MODEL_GL_COMPUTE,
            ),
            (
                "indirect_params_comp",
                build_m6_csm_indirect_params_comp_spv(),
                al_shader::EXEC_MODEL_GL_COMPUTE,
            ),
            (
                "shadow_vert",
                build_m6_csm_shadow_vert_spv(),
                al_shader::EXEC_MODEL_VERTEX,
            ),
            (
                "main_vert",
                build_m6_csm_main_vert_spv(),
                al_shader::EXEC_MODEL_VERTEX,
            ),
            (
                "pcf_frag",
                build_m6_csm_pcf_frag_spv(),
                al_shader::EXEC_MODEL_FRAGMENT,
            ),
        ] {
            let rep = al_shader::validate_spirv(&words)
                .unwrap_or_else(|e| panic!("{name} SPIR-V validation failed: {e}"));
            assert_eq!(
                rep.execution_model, expected_model,
                "{name} execution model"
            );
        }
    }

    #[test]
    fn csm_cpu_reference_casts_near_far_and_soft_pcf_shadows() {
        let scene = build_m6_csm_scene_mesh(M4_3D_WIDTH, M4_3D_HEIGHT);
        let ref_out =
            reference_m6_csm_pcf_scene_rgba8(M4_3D_WIDTH, M4_3D_HEIGHT, M6_CSM_SHADOW_SIZE, &scene);
        assert!(
            ref_out.near_cascade_px > 50_000,
            "near_cascade_px={}",
            ref_out.near_cascade_px
        );
        assert!(
            ref_out.far_cascade_px > 50_000,
            "far_cascade_px={}",
            ref_out.far_cascade_px
        );
        assert!(
            ref_out.near_shadow_px > 5_000,
            "near_shadow_px={}",
            ref_out.near_shadow_px
        );
        assert!(
            ref_out.far_shadow_px > 5_000,
            "far_shadow_px={}",
            ref_out.far_shadow_px
        );
        assert!(
            ref_out.soft_pcf_edge_px > 500,
            "soft_pcf_edge_px={}",
            ref_out.soft_pcf_edge_px
        );
        assert!(
            ref_out.shadow_contrast_ratio > 2.0,
            "contrast={}",
            ref_out.shadow_contrast_ratio
        );

        let graph = build_csm_render_graph().expect("CSM render graph compiles");
        assert_eq!(graph.passes.len(), 5);
        assert!(validate_csm_indirect_guest_schedule().is_ok());
    }
}
