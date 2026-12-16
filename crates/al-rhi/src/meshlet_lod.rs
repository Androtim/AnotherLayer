//! Stage 8 (`M7`) GPU Meshlet Cluster Culling, Distance Auto-LOD & Indirect Draw Compaction (`--m7-meshlet-lod`).
//!
//! Vulkan-only (runs identically on Windows and Linux without D3D12 dependencies):
//! - **Procedural Multi-LOD Meshlet Authoring:** Builds `3` procedural 3D mesh archetypes
//!   (Sphere, Torus, Fluted Pillar) across `3` LOD tiers (`LOD0` high detail, `LOD1` mid,
//!   `LOD2` far), partitioned into spatial surface patches with tight bounding spheres and
//!   normal cones (`cone_axis`, `cone_cutoff = sin(alpha) + eps`), instanced across `40` placed
//!   3D objects (`>= 32`) spanning near, mid, far, and off-frustum planes.
//! - **Pass 1 (Compute Meshlet LOD + Frustum + Normal-Cone Backface Culling & Compaction):**
//!   Evaluates distance LOD selection, 6-plane frustum bounds, and perspective normal-cone
//!   backface culling on GPU, atomically compacting surviving clusters into a live
//!   `VkDrawIndexedIndirectCommand` batch (`DrawCountBuf[0]`), alongside a same-LOD unculled
//!   reference batch (`DrawCountBuf[1]`).
//! - **Pass 2 (`vkCmdDrawIndexedIndirectCount` + Same-LOD Parity Audit):** Draws surviving
//!   meshlets into `1280x720 RGBA8` + `D32_SFLOAT` with smooth lighting + subtle depth coloring
//!   and compares pixel-for-pixel against the unculled same-LOD reference (`SSIM >= 0.999`,
//!   `>= 40%` triangle savings, `0` missing front-facing triangles, `0` NaN/Inf).

use crate::allocator::GpuResourceAllocator;
use crate::deferred_mrt::{create_view_2d, readback_host_vec, upload_host_slice};
use crate::hdr_post::SpirvBuilder;
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::render_graph::{
    DrawIndexedIndirectArgs, GraphAccessState, GraphVkFns, PassKind, PassResourceAccess,
    RenderGraph, VkBufferMemoryBarrier2, VkComputePipelineCreateInfo, VkDependencyInfo,
    VkDescriptorBufferInfo, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayout, VkDescriptorSetLayoutBinding,
    VkDescriptorSetLayoutCreateInfo, VkImageMemoryBarrier2, VkWriteDescriptorSet,
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    VK_ACCESS_2_TRANSFER_READ_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_PIPELINE_BIND_POINT_COMPUTE,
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
    VkBuffer, VkBufferImageCopy, VkClearColorValue, VkClearValue, VkCommandBuffer, VkDevice,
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
    VK_FORMAT_D32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_INDEX_TYPE_UINT16, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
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
use crate::vulkan_3d::{
    check_depth_occlusion_inversions, M4_3D_HEIGHT, M4_3D_READBACK_CHUNK_ROWS, M4_3D_WIDTH,
};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

const VK_ACCESS_2_SHADER_STORAGE_READ_BIT: u64 = 0x0000_0002_0000_0000;
const VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT: u64 = 0x0000_0008;

const GLSL_LENGTH: u32 = 66;
const GLSL_NORMALIZE: u32 = 69;
const GLSL_FCLAMP: u32 = 43;
const GLSL_MIX: u32 = 46;
const GLSL_POW: u32 = 26;
const GLSL_REFLECT: u32 = 71;
const GLSL_FMAX: u32 = 40;

/// Framebuffer width (`1280`).
pub const M7_MESHLET_WIDTH: u32 = M4_3D_WIDTH;
/// Framebuffer height (`720`).
pub const M7_MESHLET_HEIGHT: u32 = M4_3D_HEIGHT;
/// Total placed 3D objects (`>= 32`).
pub const M7_MESHLET_OBJECT_COUNT: usize = 42;
/// Distance threshold (`<= 14.5`) selecting `LOD0`.
pub const M7_LOD0_MAX_DIST: f32 = 14.5;
/// Distance threshold (`<= 24.5`) selecting `LOD1`; beyond selects `LOD2`.
pub const M7_LOD1_MAX_DIST: f32 = 24.5;

const MESHLET_SKY_CLEAR: [f32; 4] = [0.09, 0.12, 0.17, 1.0];

type FnCmdDrawIndexedIndirectCount =
    unsafe extern "system" fn(VkCommandBuffer, VkBuffer, u64, VkBuffer, u64, u32, u32);

/// 32-byte procedural 3D vertex (`pos`, `normal`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexMeshlet3d {
    pub pos: [f32; 4],
    pub normal: [f32; 4],
}

const _: () = assert!(size_of::<VertexMeshlet3d>() == 32);

/// 32-byte placed object descriptor (`pos + scale`, `albedo + shininess`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectDescGpu {
    pub pos_scale: [f32; 4],
    pub color_mat: [f32; 4],
}

const _: () = assert!(size_of::<ObjectDescGpu>() == 32);

/// 64-byte GPU meshlet cluster descriptor with world bounding sphere & normal cone.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshletDescGpu {
    pub sphere_center_r: [f32; 4],
    pub cone_axis_cutoff: [f32; 4],
    pub draw_params: [u32; 4],
    pub meta: [u32; 4],
}

const _: () = assert!(size_of::<MeshletDescGpu>() == 64);

/// 208-byte camera + frustum + LOD uniform buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MeshletUniforms {
    vp_cols: [[f32; 4]; 4],
    frustum_planes: [[f32; 4]; 6],
    cam_pos: [f32; 4],
    lod_params: [f32; 4],
    counts: [u32; 4],
}

const _: () = assert!(size_of::<MeshletUniforms>() == 208);

/// Complete authored meshlet scene assets ready for GPU upload.
#[derive(Debug, Clone)]
pub struct MeshletSceneData {
    pub vertices: Vec<VertexMeshlet3d>,
    pub indices: Vec<u16>,
    pub objects: Vec<ObjectDescGpu>,
    pub meshlets: Vec<MeshletDescGpu>,
    pub uniforms_vp: [f32; 16],
    pub frustum_planes: [[f32; 4]; 6],
    pub cam_pos: [f32; 3],
    pub all_lod0_baseline_tris: u32,
}

/// Live Vulkan execution report for Stage 8 (`M7`) Meshlet Cluster + Auto-LOD Pipeline.
#[derive(Debug, Clone)]
pub struct M7MeshletLodRunResult {
    pub width: u32,
    pub height: u32,
    pub object_count: u32,
    pub total_meshlets_authored: u32,
    pub active_lod_meshlets: u32,
    pub lod_rejected_meshlets: u32,
    pub lod0_clusters_active: u32,
    pub lod1_clusters_active: u32,
    pub lod2_clusters_active: u32,
    pub frustum_culled_clusters: u32,
    pub backface_culled_clusters: u32,
    pub surviving_meshlets_drawn: u32,
    pub indirect_draw_count: u32,
    pub ref_indirect_draw_count: u32,
    pub all_lod0_baseline_tris: u32,
    pub active_lod_tris: u32,
    pub frustum_culled_tris: u32,
    pub backface_culled_tris: u32,
    pub surviving_drawn_tris: u32,
    pub triangle_savings_vs_lod0_pct: f64,
    pub triangle_savings_vs_active_lod_pct: f64,
    pub used_draw_indirect_count: bool,
    pub ssim_vs_unculled: f64,
    pub diff_pixels_vs_unculled: usize,
    pub max_channel_diff_vs_unculled: u8,
    pub nan_inf_pixels: usize,
    pub depth_occlusion_inversions: usize,
    pub pass_count: usize,
    pub raw_barriers: usize,
    pub emitted_barriers: usize,
    pub gpu_us: u64,
    pub total_wall_time_us: u64,
    pub fb_fnv1a_64: u64,
    pub fb_sha256: String,
    pub ref_sha256: String,
    pub framebuffer_rgba8: Vec<u8>,
}

#[derive(Debug, Clone)]
struct LocalMeshletPatch {
    first_index: u32,
    index_count: u32,
    vertex_offset: u32,
    local_center: [f32; 3],
    local_radius: f32,
    cone_axis: [f32; 3],
    cone_cutoff: f32,
    tri_count: u32,
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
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
fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = len3(v);
    if l > 1e-6 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Builds a right-handed Vulkan `[0, 1]` depth camera `VP` matrix with `-Y` clip flip so
/// `VK_FRONT_FACE_COUNTER_CLOCKWISE` matches right-handed `(v1 - v0) x (v2 - v0)` normals.
fn build_meshlet_camera_vp(aspect: f32) -> ([f32; 16], [f32; 3], [[f32; 4]; 6]) {
    let eye = [0.0f32, 4.2, 11.2];
    let target = [0.0f32, 0.5, -10.0];
    let up = [0.0f32, 1.0, 0.0];

    let f = normalize3(sub3(target, eye));
    let r = normalize3(cross3(f, up));
    let u = cross3(r, f);

    let fov_y = 54.0f32.to_radians();
    let fy = 1.0 / (fov_y * 0.5).tan();
    let fx = fy / aspect;
    let near = 0.3f32;
    let far = 56.0f32;
    let z_scale = far / (far - near);
    let z_bias = -(far * near) / (far - near);

    let tx = -dot3(r, eye);
    let ty = -dot3(u, eye);
    let tz = -dot3(f, eye);

    // Note: camera forward in right-handed view space is `-f` -> `w_clip = -dot(f, p - eye)`?
    // Wait: using `w_clip = dot(f, p - eye)` and `x = dot(r, p - eye)*fx`, `y = -dot(u, p - eye)*fy`:
    // check front-face winding when p is in front of eye along +f:
    // Let eye=(0,0,5), target=(0,0,0): f=(0,0,-1), r=(+1,0,0), u=(0,+1,0).
    // For v0=(-1,-1,0), v1=(+1,-1,0), v2=(+1,+1,0):
    // x0=-fx, y0=+fy; x1=+fx, y1=+fy; x2=+fx, y2=-fy -> (x1-x0)*(y2-y0) - (x2-x0)*(y1-y0) < 0 -> CCW!
    // And 3D cross (v1-v0)x(v2-v0) = (+2,0,0)x(+2,+2,0) = (0,0,+4) = +Z (toward eye)!
    let vp = [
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
    ];

    let row = |i: usize| -> [f32; 4] { [vp[i], vp[4 + i], vp[8 + i], vp[12 + i]] };
    let r0 = row(0);
    let r1 = row(1);
    let r2 = row(2);
    let r3 = row(3);

    let norm_plane = |p: [f32; 4]| -> [f32; 4] {
        let inv = 1.0 / (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-6);
        [p[0] * inv, p[1] * inv, p[2] * inv, p[3] * inv]
    };
    let add4 = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let sub4 = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];

    let planes = [
        norm_plane(add4(r3, r0)), // Left
        norm_plane(sub4(r3, r0)), // Right
        norm_plane(add4(r3, r1)), // Bottom
        norm_plane(sub4(r3, r1)), // Top
        norm_plane(r2),           // Near (Vulkan z >= 0)
        norm_plane(sub4(r3, r2)), // Far (Vulkan z <= w)
    ];

    (vp, eye, planes)
}

/// Computes exact bounding sphere (center, radius) and conservative normal cone
/// `(cone_axis, sin(max_half_angle) + eps)` from a meshlet patch's triangles.
fn finalize_meshlet_patch(
    vertices: &[VertexMeshlet3d],
    indices: &[u16],
    vertex_offset: u32,
    first_index: u32,
    index_count: u32,
) -> LocalMeshletPatch {
    let base_v = vertex_offset as usize;
    let slice = &indices[first_index as usize..(first_index + index_count) as usize];

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    let mut avg_n = [0.0f32; 3];
    let mut tri_normals = Vec::with_capacity(slice.len() / 3);

    for tri in slice.chunks_exact(3) {
        let p0 = [
            vertices[base_v + tri[0] as usize].pos[0],
            vertices[base_v + tri[0] as usize].pos[1],
            vertices[base_v + tri[0] as usize].pos[2],
        ];
        let p1 = [
            vertices[base_v + tri[1] as usize].pos[0],
            vertices[base_v + tri[1] as usize].pos[1],
            vertices[base_v + tri[1] as usize].pos[2],
        ];
        let p2 = [
            vertices[base_v + tri[2] as usize].pos[0],
            vertices[base_v + tri[2] as usize].pos[1],
            vertices[base_v + tri[2] as usize].pos[2],
        ];
        for p in [p0, p1, p2] {
            for k in 0..3 {
                min_p[k] = min_p[k].min(p[k]);
                max_p[k] = max_p[k].max(p[k]);
            }
        }
        let fnrm = cross3(sub3(p1, p0), sub3(p2, p0));
        if len3(fnrm) > 1e-8 {
            let n = normalize3(fnrm);
            avg_n = add3(avg_n, n);
            tri_normals.push(n);
        }
    }

    let center = mul3(add3(min_p, max_p), 0.5);
    let mut radius = 0.0f32;
    for &idx in slice {
        let p = [
            vertices[base_v + idx as usize].pos[0],
            vertices[base_v + idx as usize].pos[1],
            vertices[base_v + idx as usize].pos[2],
        ];
        radius = radius.max(len3(sub3(p, center)));
    }
    radius += 1e-4;

    let axis = if len3(avg_n) > 1e-6 {
        normalize3(avg_n)
    } else {
        [0.0, 1.0, 0.0]
    };
    let mut min_dot = 1.0f32;
    for &n in &tri_normals {
        min_dot = min_dot.min(dot3(n, axis));
    }
    let cone_cutoff = if min_dot <= 0.0 {
        // Cone spans >= 90 deg half-angle: mark un-cullable.
        2.0
    } else {
        let sin_alpha = (1.0 - min_dot * min_dot).max(0.0).sqrt();
        (sin_alpha + 0.002).min(0.999)
    };

    LocalMeshletPatch {
        first_index,
        index_count,
        vertex_offset,
        local_center: center,
        local_radius: radius,
        cone_axis: axis,
        cone_cutoff,
        tri_count: index_count / 3,
    }
}

/// Appends a UV-sphere partitioned into `(lon_patches x lat_patches)` meshlets.
fn append_sphere_lod(
    vertices: &mut Vec<VertexMeshlet3d>,
    indices: &mut Vec<u16>,
    radius: f32,
    lon_patches: usize,
    lat_patches: usize,
    segs_per_lon_patch: usize,
    rings_per_lat_patch: usize,
) -> Vec<LocalMeshletPatch> {
    let total_lon = lon_patches * segs_per_lon_patch;
    let total_lat = lat_patches * rings_per_lat_patch;
    let vertex_offset = vertices.len() as u32;
    let stride = total_lon + 1;

    for iy in 0..=total_lat {
        let v = (iy as f32) / (total_lat as f32);
        let phi = -std::f32::consts::FRAC_PI_2 + v * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for ix in 0..=total_lon {
            let u = (ix as f32) / (total_lon as f32);
            let theta = u * std::f32::consts::TAU;
            // Right-handed outward CCW: (x, y, z) = (cp*cos(theta), sp, -cp*sin(theta))
            let (st, ct) = theta.sin_cos();
            let nx = cp * ct;
            let ny = sp;
            let nz = -cp * st;
            vertices.push(VertexMeshlet3d {
                pos: [nx * radius, ny * radius, nz * radius, 1.0],
                normal: [nx, ny, nz, 0.0],
            });
        }
    }

    let mut patches = Vec::with_capacity(lon_patches * lat_patches);
    for py in 0..lat_patches {
        for px in 0..lon_patches {
            let first_index = indices.len() as u32;
            let y0 = py * rings_per_lat_patch;
            let x0 = px * segs_per_lon_patch;
            for ry in 0..rings_per_lat_patch {
                for rx in 0..segs_per_lon_patch {
                    let i0 = ((y0 + ry) * stride + (x0 + rx)) as u16;
                    let i1 = ((y0 + ry) * stride + (x0 + rx + 1)) as u16;
                    let i2 = ((y0 + ry + 1) * stride + (x0 + rx + 1)) as u16;
                    let i3 = ((y0 + ry + 1) * stride + (x0 + rx)) as u16;
                    if y0 + ry > 0 {
                        indices.extend_from_slice(&[i0, i1, i2]);
                    }
                    if y0 + ry + 1 < total_lat {
                        indices.extend_from_slice(&[i0, i2, i3]);
                    }
                }
            }
            let index_count = (indices.len() as u32) - first_index;
            if index_count > 0 {
                patches.push(finalize_meshlet_patch(
                    vertices,
                    indices,
                    vertex_offset,
                    first_index,
                    index_count,
                ));
            }
        }
    }
    patches
}

struct PatchGrid {
    u_patches: usize,
    v_patches: usize,
    segs_per_u: usize,
    segs_per_v: usize,
}

/// Appends a torus partitioned into `(maj_patches x min_patches)` meshlets.
fn append_torus_lod(
    vertices: &mut Vec<VertexMeshlet3d>,
    indices: &mut Vec<u16>,
    major_r: f32,
    minor_r: f32,
    grid: PatchGrid,
) -> Vec<LocalMeshletPatch> {
    let maj_patches = grid.u_patches;
    let min_patches = grid.v_patches;
    let segs_per_maj = grid.segs_per_u;
    let segs_per_min = grid.segs_per_v;
    let total_maj = maj_patches * segs_per_maj;
    let total_min = min_patches * segs_per_min;
    let vertex_offset = vertices.len() as u32;
    let stride = total_maj + 1;

    for imin in 0..=total_min {
        let v = (imin as f32) / (total_min as f32) * std::f32::consts::TAU;
        let (sv, cv) = v.sin_cos();
        for imaj in 0..=total_maj {
            let u = (imaj as f32) / (total_maj as f32) * std::f32::consts::TAU;
            let (su, cu) = u.sin_cos();
            let ring_r = major_r + minor_r * cv;
            let px = ring_r * cu;
            let py = minor_r * sv;
            let pz = -ring_r * su;
            let nx = cv * cu;
            let ny = sv;
            let nz = -cv * su;
            vertices.push(VertexMeshlet3d {
                pos: [px, py, pz, 1.0],
                normal: [nx, ny, nz, 0.0],
            });
        }
    }

    let mut patches = Vec::with_capacity(maj_patches * min_patches);
    for pmin in 0..min_patches {
        for pmaj in 0..maj_patches {
            let first_index = indices.len() as u32;
            let y0 = pmin * segs_per_min;
            let x0 = pmaj * segs_per_maj;
            for ry in 0..segs_per_min {
                for rx in 0..segs_per_maj {
                    let i0 = ((y0 + ry) * stride + (x0 + rx)) as u16;
                    let i1 = ((y0 + ry) * stride + (x0 + rx + 1)) as u16;
                    let i2 = ((y0 + ry + 1) * stride + (x0 + rx + 1)) as u16;
                    let i3 = ((y0 + ry + 1) * stride + (x0 + rx)) as u16;
                    indices.extend_from_slice(&[i0, i1, i2, i0, i2, i3]);
                }
            }
            let index_count = (indices.len() as u32) - first_index;
            patches.push(finalize_meshlet_patch(
                vertices,
                indices,
                vertex_offset,
                first_index,
                index_count,
            ));
        }
    }
    patches
}

/// Appends a fluted tapered pillar with top & bottom caps partitioned into tight meshlets.
fn append_pillar_lod(
    vertices: &mut Vec<VertexMeshlet3d>,
    indices: &mut Vec<u16>,
    radii_half_h: [f32; 3],
    grid: PatchGrid,
    flute_amp: f32,
) -> Vec<LocalMeshletPatch> {
    let [r_bot, r_top, half_h] = radii_half_h;
    let rad_patches = grid.u_patches;
    let v_patches = grid.v_patches;
    let segs_per_rad = grid.segs_per_u;
    let segs_per_v = grid.segs_per_v;
    let total_rad = rad_patches * segs_per_rad;
    let total_v = v_patches * segs_per_v;
    let vertex_offset = vertices.len() as u32;
    let stride = total_rad + 1;

    for iv in 0..=total_v {
        let t = (iv as f32) / (total_v as f32);
        let y = -half_h + t * (2.0 * half_h);
        let base_r = r_bot + (r_top - r_bot) * t;
        for ir in 0..=total_rad {
            let theta = (ir as f32) / (total_rad as f32) * std::f32::consts::TAU;
            let flute = 1.0 + flute_amp * (theta * 8.0).cos();
            let r = base_r * flute;
            let (st, ct) = theta.sin_cos();
            let px = r * ct;
            let pz = -r * st;
            let slope = (r_bot - r_top) / (2.0 * half_h);
            let n = normalize3([ct, slope, -st]);
            vertices.push(VertexMeshlet3d {
                pos: [px, y, pz, 1.0],
                normal: [n[0], n[1], n[2], 0.0],
            });
        }
    }

    let mut patches = Vec::with_capacity(rad_patches * v_patches + 2);
    for pv in 0..v_patches {
        for pr in 0..rad_patches {
            let first_index = indices.len() as u32;
            let y0 = pv * segs_per_v;
            let x0 = pr * segs_per_rad;
            for ry in 0..segs_per_v {
                for rx in 0..segs_per_rad {
                    let i0 = ((y0 + ry) * stride + (x0 + rx)) as u16;
                    let i1 = ((y0 + ry) * stride + (x0 + rx + 1)) as u16;
                    let i2 = ((y0 + ry + 1) * stride + (x0 + rx + 1)) as u16;
                    let i3 = ((y0 + ry + 1) * stride + (x0 + rx)) as u16;
                    indices.extend_from_slice(&[i0, i1, i2, i0, i2, i3]);
                }
            }
            let index_count = (indices.len() as u32) - first_index;
            patches.push(finalize_meshlet_patch(
                vertices,
                indices,
                vertex_offset,
                first_index,
                index_count,
            ));
        }
    }

    // Top (+Y) & bottom (-Y) cap meshlets (flat normals -> cone_cutoff ~ 0.002!)
    for (is_top, y, r_cap) in [(true, half_h, r_top), (false, -half_h, r_bot)] {
        let cap_v_off = vertices.len() as u32;
        let ny = if is_top { 1.0 } else { -1.0 };
        vertices.push(VertexMeshlet3d {
            pos: [0.0, y, 0.0, 1.0],
            normal: [0.0, ny, 0.0, 0.0],
        });
        for ir in 0..=total_rad {
            let theta = (ir as f32) / (total_rad as f32) * std::f32::consts::TAU;
            let flute = 1.0 + flute_amp * (theta * 8.0).cos();
            let (st, ct) = theta.sin_cos();
            vertices.push(VertexMeshlet3d {
                pos: [r_cap * flute * ct, y, -r_cap * flute * st, 1.0],
                normal: [0.0, ny, 0.0, 0.0],
            });
        }
        let first_index = indices.len() as u32;
        for ir in 0..total_rad {
            let a = (ir + 1) as u16;
            let b = (ir + 2) as u16;
            if is_top {
                indices.extend_from_slice(&[0, a, b]);
            } else {
                indices.extend_from_slice(&[0, b, a]);
            }
        }
        let index_count = (indices.len() as u32) - first_index;
        patches.push(finalize_meshlet_patch(
            vertices,
            indices,
            cap_v_off,
            first_index,
            index_count,
        ));
    }

    patches
}

/// Builds the deterministic 40-object, 3-archetype, 3-LOD meshlet scene.
#[must_use]
pub fn build_m7_meshlet_scene() -> MeshletSceneData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    // 3 archetypes x 3 LODs = 9 local meshlet patch lists
    let sphere_lods = [
        append_sphere_lod(&mut vertices, &mut indices, 0.92, 10, 6, 2, 2), // LOD0: 60 meshlets, tight cones
        append_sphere_lod(&mut vertices, &mut indices, 0.92, 6, 2, 2, 4),  // LOD1: 12 meshlets
        append_sphere_lod(&mut vertices, &mut indices, 0.92, 4, 2, 2, 2),  // LOD2: 8 meshlets
    ];
    let torus_lods = [
        append_torus_lod(
            &mut vertices,
            &mut indices,
            0.85,
            0.34,
            PatchGrid {
                u_patches: 10,
                v_patches: 6,
                segs_per_u: 3,
                segs_per_v: 2,
            },
        ), // LOD0: 60 meshlets, tight cones
        append_torus_lod(
            &mut vertices,
            &mut indices,
            0.85,
            0.34,
            PatchGrid {
                u_patches: 6,
                v_patches: 2,
                segs_per_u: 2,
                segs_per_v: 3,
            },
        ), // LOD1: 12 meshlets
        append_torus_lod(
            &mut vertices,
            &mut indices,
            0.85,
            0.34,
            PatchGrid {
                u_patches: 4,
                v_patches: 2,
                segs_per_u: 2,
                segs_per_v: 2,
            },
        ), // LOD2: 8 meshlets
    ];
    let pillar_lods = [
        append_pillar_lod(
            &mut vertices,
            &mut indices,
            [0.58, 0.46, 1.15],
            PatchGrid {
                u_patches: 8,
                v_patches: 2,
                segs_per_u: 3,
                segs_per_v: 4,
            },
            0.05,
        ), // LOD0: 18 meshlets
        append_pillar_lod(
            &mut vertices,
            &mut indices,
            [0.58, 0.46, 1.15],
            PatchGrid {
                u_patches: 6,
                v_patches: 2,
                segs_per_u: 2,
                segs_per_v: 2,
            },
            0.04,
        ), // LOD1: 14 meshlets
        append_pillar_lod(
            &mut vertices,
            &mut indices,
            [0.58, 0.46, 1.15],
            PatchGrid {
                u_patches: 4,
                v_patches: 1,
                segs_per_u: 2,
                segs_per_v: 2,
            },
            0.0,
        ), // LOD2: 6 meshlets
    ];
    let archetypes = [sphere_lods, torus_lods, pillar_lods];

    let (vp, cam_pos, frustum_planes) =
        build_meshlet_camera_vp((M7_MESHLET_WIDTH as f32) / (M7_MESHLET_HEIGHT as f32));

    let palette = [
        [0.18, 0.76, 0.86, 0.45], // teal ceramic
        [0.92, 0.42, 0.30, 0.35], // coral terracotta
        [0.95, 0.76, 0.24, 0.55], // amber gold
        [0.26, 0.58, 0.94, 0.50], // cobalt blue
        [0.24, 0.80, 0.48, 0.40], // emerald jade
        [0.74, 0.52, 0.94, 0.48], // amethyst violet
    ];

    let mut placements: Vec<([f32; 3], f32, usize, [f32; 4])> = Vec::with_capacity(40);

    // 1) 12 Foreground objects (LOD0: dist < 14.5) spanning left-to-right arc in front of camera
    for i in 0..12usize {
        let row = (i / 6) as f32;
        let col = (i % 6) as f32 - 2.5;
        let x = col * 1.95 + if i / 6 == 1 { 0.45 } else { 0.0 };
        let z = 3.2 - row * 3.1;
        let y = if i % 3 == 2 {
            0.65
        } else {
            0.35 + (i % 2) as f32 * 0.55
        };
        let scale = if i % 3 == 2 { 0.82 } else { 0.88 };
        placements.push(([x, y, z], scale, i % 3, palette[i % palette.len()]));
    }

    // 2) 12 Midground objects (LOD1: 14.5 <= dist < 24.5)
    for i in 0..12usize {
        let row = (i / 6) as f32;
        let col = (i % 6) as f32 - 2.5;
        let x = col * 2.85;
        let z = -5.5 - row * 4.2;
        let y = 1.15 + ((i + 1) % 3) as f32 * 0.65;
        let scale = 1.08;
        placements.push((
            [x, y, z],
            scale,
            (i + 1) % 3,
            palette[(i + 2) % palette.len()],
        ));
    }

    // 3) 8 Far background objects (LOD2: dist >= 24.5)
    for i in 0..8usize {
        let col = (i as f32) - 3.5;
        let x = col * 3.85;
        let z = -16.5 - ((i % 2) as f32) * 4.5;
        let y = 2.0 + ((i % 3) as f32) * 0.75;
        let scale = 1.32;
        placements.push((
            [x, y, z],
            scale,
            (i + 2) % 3,
            palette[(i + 4) % palette.len()],
        ));
    }

    // 4) 10 Off-frustum objects (left/right outside FOV, behind camera, beyond far plane)
    for i in 0..10usize {
        let (x, y, z) = match i {
            0 => (-19.0, 1.0, 2.0),
            1 => (19.0, 1.0, 2.0),
            2 => (-26.0, 1.5, -5.0),
            3 => (26.0, 1.5, -5.0),
            4 => (-4.0, 1.0, 18.5),  // behind camera (+Z)
            5 => (4.0, 1.0, 18.5),   // behind camera (+Z)
            6 => (-8.0, 2.0, -55.0), // beyond far plane
            7 => (8.0, 2.0, -55.0),  // beyond far plane
            8 => (-16.0, 1.5, 4.5),  // left outside FOV
            _ => (16.0, 1.5, 4.5),   // right outside FOV
        };
        placements.push(([x, y, z], 0.95, i % 3, palette[i % palette.len()]));
    }

    assert_eq!(placements.len(), M7_MESHLET_OBJECT_COUNT);

    let mut objects = Vec::with_capacity(placements.len());
    let mut meshlets = Vec::with_capacity(placements.len() * 44);
    let mut all_lod0_baseline_tris = 0u32;

    for (obj_id, (pos, scale, arch_id, color_mat)) in placements.into_iter().enumerate() {
        objects.push(ObjectDescGpu {
            pos_scale: [pos[0], pos[1], pos[2], scale],
            color_mat,
        });
        for (lod_level, lod_patches) in archetypes[arch_id].iter().enumerate() {
            for p in lod_patches {
                if lod_level == 0 {
                    all_lod0_baseline_tris += p.tri_count;
                }
                let world_center = [
                    p.local_center[0] * scale + pos[0],
                    p.local_center[1] * scale + pos[1],
                    p.local_center[2] * scale + pos[2],
                ];
                meshlets.push(MeshletDescGpu {
                    sphere_center_r: [
                        world_center[0],
                        world_center[1],
                        world_center[2],
                        p.local_radius * scale,
                    ],
                    cone_axis_cutoff: [
                        p.cone_axis[0],
                        p.cone_axis[1],
                        p.cone_axis[2],
                        p.cone_cutoff,
                    ],
                    draw_params: [p.index_count, p.first_index, p.vertex_offset, obj_id as u32],
                    meta: [lod_level as u32, p.tri_count, arch_id as u32, 0],
                });
            }
        }
    }

    MeshletSceneData {
        vertices,
        indices,
        objects,
        meshlets,
        uniforms_vp: vp,
        frustum_planes,
        cam_pos,
        all_lod0_baseline_tris,
    }
}

/// Builds Pass 1 Compute SPIR-V 1.5 shader performing:
/// 1. Distance LOD selection (`LOD0` < `lod0_dist`, `LOD1` < `lod1_dist`, else `LOD2`)
/// 2. 6-plane Frustum sphere culling
/// 3. Perspective Normal-Cone backface cluster culling
/// 4. Atomic compaction into `IndirectCmds[]` + `DrawCountBuf[0]` and unculled same-LOD `RefIndirectCmds[]` + `DrawCountBuf[1]`.
#[must_use]
pub fn build_m7_meshlet_cull_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_gid = s.id();

    let ubo_var = s.id(); // binding 0: MeshletUniforms (12 vec4 + 1 uvec4)
    let meshlets_var = s.id(); // binding 1: readonly MeshletDescGpu[]
    let objects_var = s.id(); // binding 2: readonly ObjectDescGpu[]
    let ind_var = s.id(); // binding 3: write VkDrawIndexedIndirectCommand[] as u32[]
    let ref_ind_var = s.id(); // binding 4: write Ref VkDrawIndexedIndirectCommand[] as u32[]
    let count_var = s.id(); // binding 5: DrawCountBuf (u32[4])
    let stats_var = s.id(); // binding 6: CullStatsBuf (u32[16])

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_f32 = s.id();
    let t_v3u = s.id();
    let t_v4u = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_ubo = s.id();
    let t_meshlet = s.id();
    let t_rt_meshlet = s.id();
    let t_ssbo_meshlet = s.id();
    let t_object = s.id();
    let t_rt_object = s.id();
    let t_ssbo_object = s.id();
    let t_rt_u32 = s.id();
    let t_ssbo_u32 = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_ubo_v4u = s.id();
    let t_ptr_ssbo_meshlet = s.id();
    let t_ptr_ssbo_object = s.id();
    let t_ptr_ssbo_v4f = s.id();
    let t_ptr_ssbo_v4u = s.id();
    let t_ptr_ssbo_u32_buf = s.id();
    let t_ptr_ssbo_u32 = s.id();

    s.emit(17, &[1]); // Capability Shader
    s.emit(14, &[0, 1]); // Logical GLSL450
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(16, &[main_id, 17, 64, 1, 1]); // LocalSize 64 1 1

    s.emit(71, &[gl_gid, 11, 28]); // BuiltIn GlobalInvocationId
    s.emit(71, &[t_ubo, 2]); // Block
    for idx in 0..13u32 {
        s.emit(72, &[t_ubo, idx, 35, idx * 16]);
    }
    for m in 0..4u32 {
        s.emit(72, &[t_meshlet, m, 35, m * 16]);
    }
    s.emit(71, &[t_rt_meshlet, 6, 64]); // ArrayStride 64
    s.emit(71, &[t_ssbo_meshlet, 2]);
    s.emit(72, &[t_ssbo_meshlet, 0, 35, 0]);

    s.emit(72, &[t_object, 0, 35, 0]);
    s.emit(72, &[t_object, 1, 35, 16]);
    s.emit(71, &[t_rt_object, 6, 32]); // ArrayStride 32
    s.emit(71, &[t_ssbo_object, 2]);
    s.emit(72, &[t_ssbo_object, 0, 35, 0]);

    s.emit(71, &[t_rt_u32, 6, 4]); // ArrayStride 4
    s.emit(71, &[t_ssbo_u32, 2]);
    s.emit(72, &[t_ssbo_u32, 0, 35, 0]);

    for (var, b) in [
        (ubo_var, 0u32),
        (meshlets_var, 1),
        (objects_var, 2),
        (ind_var, 3),
        (ref_ind_var, 4),
        (count_var, 5),
        (stats_var, 6),
    ] {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, b]);
    }
    s.emit(71, &[meshlets_var, 24]); // NonWritable
    s.emit(71, &[objects_var, 24]); // NonWritable

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(
        30,
        &[
            t_ubo, t_v4f, t_v4f, t_v4f, t_v4f, // vp 0..3
            t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, // frustum planes 4..9
            t_v4f, t_v4f, t_v4u, // cam_pos 10, lod_params 11, counts 12
        ],
    );
    s.emit(30, &[t_meshlet, t_v4f, t_v4f, t_v4u, t_v4u]);
    s.emit(29, &[t_rt_meshlet, t_meshlet]);
    s.emit(30, &[t_ssbo_meshlet, t_rt_meshlet]);
    s.emit(30, &[t_object, t_v4f, t_v4f]);
    s.emit(29, &[t_rt_object, t_object]);
    s.emit(30, &[t_ssbo_object, t_rt_object]);
    s.emit(29, &[t_rt_u32, t_u32]);
    s.emit(30, &[t_ssbo_u32, t_rt_u32]);

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_ubo_v4u, 2, t_v4u]);
    s.emit(32, &[t_ptr_ssbo_meshlet, 12, t_ssbo_meshlet]);
    s.emit(32, &[t_ptr_ssbo_object, 12, t_ssbo_object]);
    s.emit(32, &[t_ptr_ssbo_v4f, 12, t_v4f]);
    s.emit(32, &[t_ptr_ssbo_v4u, 12, t_v4u]);
    s.emit(32, &[t_ptr_ssbo_u32_buf, 12, t_ssbo_u32]);
    s.emit(32, &[t_ptr_ssbo_u32, 12, t_u32]);

    let mut cu = Vec::with_capacity(14);
    for val in 0..14u32 {
        let id = s.id();
        s.emit(43, &[t_u32, id, val]);
        cu.push(id);
    }

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_ssbo_meshlet, meshlets_var, 12]);
    s.emit(59, &[t_ptr_ssbo_object, objects_var, 12]);
    s.emit(59, &[t_ptr_ssbo_u32_buf, ind_var, 12]);
    s.emit(59, &[t_ptr_ssbo_u32_buf, ref_ind_var, 12]);
    s.emit(59, &[t_ptr_ssbo_u32_buf, count_var, 12]);
    s.emit(59, &[t_ptr_ssbo_u32_buf, stats_var, 12]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let work_lbl = s.id();
    let lod_ok_lbl = s.id();
    let lod_rej_lbl = s.id();
    let frustum_ok_lbl = s.id();
    let frustum_rej_lbl = s.id();
    let survive_lbl = s.id();
    let cone_rej_lbl = s.id();
    let cone_merge_lbl = s.id();
    let frustum_merge_lbl = s.id();
    let lod_merge_lbl = s.id();
    let after_bounds_lbl = s.id();

    let emit_atomic_add_stat = |s: &mut SpirvBuilder, stat_idx: u32, delta: u32| {
        let p = s.id();
        let old = s.id();
        s.emit(
            65,
            &[t_ptr_ssbo_u32, p, stats_var, cu[0], cu[stat_idx as usize]],
        );
        s.emit(234, &[t_u32, old, p, cu[1], cu[0], delta]);
    };

    let emit_write_indirect = |s: &mut SpirvBuilder,
                               buf_var: u32,
                               slot: u32,
                               idx_cnt: u32,
                               first_idx: u32,
                               v_off: u32,
                               first_inst: u32| {
        let base = s.id();
        s.emit(132, &[t_u32, base, slot, cu[5]]);
        for (off_i, val_id) in [idx_cnt, cu[1], first_idx, v_off, first_inst]
            .into_iter()
            .enumerate()
        {
            let idx = if off_i == 0 {
                base
            } else {
                let t = s.id();
                s.emit(128, &[t_u32, t, base, cu[off_i]]);
                t
            };
            let ptr_id = s.id();
            s.emit(65, &[t_ptr_ssbo_u32, ptr_id, buf_var, cu[0], idx]);
            s.emit(62, &[ptr_id, val_id]);
        }
    };

    s.emit(248, &[entry_lbl]);
    let gid = s.id();
    let idx_u = s.id();
    s.emit(61, &[t_v3u, gid, gl_gid]);
    s.emit(81, &[t_u32, idx_u, gid, 0]);

    let p_cnt = s.id();
    let cnt_v = s.id();
    let total_u = s.id();
    s.emit(65, &[t_ptr_ubo_v4u, p_cnt, ubo_var, cu[12]]);
    s.emit(61, &[t_v4u, cnt_v, p_cnt]);
    s.emit(81, &[t_u32, total_u, cnt_v, 0]);

    let in_bounds = s.id();
    s.emit(176, &[t_bool, in_bounds, idx_u, total_u]);
    s.emit(247, &[after_bounds_lbl, 0]);
    s.emit(250, &[in_bounds, work_lbl, after_bounds_lbl]);

    s.emit(248, &[work_lbl]);
    emit_atomic_add_stat(&mut s, 0, cu[1]); // stats[0] = total_evaluated

    // Load MeshletDescGpu
    let p_sph = s.id();
    let p_cone = s.id();
    let p_dp = s.id();
    let p_meta = s.id();
    let sph = s.id();
    let cone = s.id();
    let dp = s.id();
    let meta = s.id();
    s.emit(
        65,
        &[t_ptr_ssbo_v4f, p_sph, meshlets_var, cu[0], idx_u, cu[0]],
    );
    s.emit(
        65,
        &[t_ptr_ssbo_v4f, p_cone, meshlets_var, cu[0], idx_u, cu[1]],
    );
    s.emit(
        65,
        &[t_ptr_ssbo_v4u, p_dp, meshlets_var, cu[0], idx_u, cu[2]],
    );
    s.emit(
        65,
        &[t_ptr_ssbo_v4u, p_meta, meshlets_var, cu[0], idx_u, cu[3]],
    );
    s.emit(61, &[t_v4f, sph, p_sph]);
    s.emit(61, &[t_v4f, cone, p_cone]);
    s.emit(61, &[t_v4u, dp, p_dp]);
    s.emit(61, &[t_v4u, meta, p_meta]);

    let idx_cnt = s.id();
    let first_idx = s.id();
    let v_off = s.id();
    let obj_id = s.id();
    let lod_level = s.id();
    let tri_cnt = s.id();
    s.emit(81, &[t_u32, idx_cnt, dp, 0]);
    s.emit(81, &[t_u32, first_idx, dp, 1]);
    s.emit(81, &[t_u32, v_off, dp, 2]);
    s.emit(81, &[t_u32, obj_id, dp, 3]);
    s.emit(81, &[t_u32, lod_level, meta, 0]);
    s.emit(81, &[t_u32, tri_cnt, meta, 1]);

    // Load cam_pos and lod_params
    let p_cam = s.id();
    let p_lodp = s.id();
    let cam4 = s.id();
    let lodp = s.id();
    s.emit(65, &[t_ptr_ubo_v4f, p_cam, ubo_var, cu[10]]);
    s.emit(65, &[t_ptr_ubo_v4f, p_lodp, ubo_var, cu[11]]);
    s.emit(61, &[t_v4f, cam4, p_cam]);
    s.emit(61, &[t_v4f, lodp, p_lodp]);

    let p_obj = s.id();
    let obj_ps = s.id();
    s.emit(
        65,
        &[t_ptr_ssbo_v4f, p_obj, objects_var, cu[0], obj_id, cu[0]],
    );
    s.emit(61, &[t_v4f, obj_ps, p_obj]);

    let cam3 = s.id();
    let obj3 = s.id();
    let diff_obj = s.id();
    let dist_obj = s.id();
    s.emit(79, &[t_v3f, cam3, cam4, cam4, 0, 1, 2]);
    s.emit(79, &[t_v3f, obj3, obj_ps, obj_ps, 0, 1, 2]);
    s.emit(131, &[t_v3f, diff_obj, obj3, cam3]);
    s.emit(12, &[t_f32, dist_obj, glsl, GLSL_LENGTH, diff_obj]);

    let lod0_max = s.id();
    let lod1_max = s.id();
    s.emit(81, &[t_f32, lod0_max, lodp, 0]);
    s.emit(81, &[t_f32, lod1_max, lodp, 1]);

    let is_lod0 = s.id();
    let is_lod1 = s.id();
    let lod_12 = s.id();
    let target_lod = s.id();
    s.emit(184, &[t_bool, is_lod0, dist_obj, lod0_max]); // FOrdLessThan
    s.emit(184, &[t_bool, is_lod1, dist_obj, lod1_max]);
    s.emit(169, &[t_u32, lod_12, is_lod1, cu[1], cu[2]]);
    s.emit(169, &[t_u32, target_lod, is_lod0, cu[0], lod_12]);

    let lod_match = s.id();
    s.emit(170, &[t_bool, lod_match, lod_level, target_lod]);
    s.emit(247, &[lod_merge_lbl, 0]);
    s.emit(250, &[lod_match, lod_ok_lbl, lod_rej_lbl]);

    s.emit(248, &[lod_rej_lbl]);
    emit_atomic_add_stat(&mut s, 1, cu[1]); // stats[1] = lod_rejected_clusters
    s.emit(249, &[lod_merge_lbl]);

    s.emit(248, &[lod_ok_lbl]);
    emit_atomic_add_stat(&mut s, 2, cu[1]); // stats[2] = active_lod_clusters
    emit_atomic_add_stat(&mut s, 6, tri_cnt); // stats[6] = active_lod_tris
    let stat_lod_idx = s.id();
    let p_lod_stat = s.id();
    let old_lod_stat = s.id();
    s.emit(128, &[t_u32, stat_lod_idx, cu[10], lod_level]);
    s.emit(
        65,
        &[t_ptr_ssbo_u32, p_lod_stat, stats_var, cu[0], stat_lod_idx],
    );
    s.emit(234, &[t_u32, old_lod_stat, p_lod_stat, cu[1], cu[0], cu[1]]);

    // Write unculled same-LOD reference command into RefIndirectCmds[ref_slot]
    let p_ref_cnt = s.id();
    let ref_slot = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_ref_cnt, count_var, cu[0], cu[1]]);
    s.emit(234, &[t_u32, ref_slot, p_ref_cnt, cu[1], cu[0], cu[1]]);
    emit_write_indirect(
        &mut s,
        ref_ind_var,
        ref_slot,
        idx_cnt,
        first_idx,
        v_off,
        idx_u,
    );

    // 6-Plane Frustum Culling on world sphere (center, radius)
    let sph_c = s.id();
    let sph_r = s.id();
    s.emit(79, &[t_v3f, sph_c, sph, sph, 0, 1, 2]);
    s.emit(81, &[t_f32, sph_r, sph, 3]);
    let neg_r = s.id();
    s.emit(127, &[t_f32, neg_r, sph_r]); // FNegate

    let mut frustum_vis = None;
    for pi in 0..6usize {
        let p_pl = s.id();
        let pl = s.id();
        let pl_n = s.id();
        let pl_w = s.id();
        let d_pn = s.id();
        let signed_dist = s.id();
        let ok = s.id();
        s.emit(65, &[t_ptr_ubo_v4f, p_pl, ubo_var, cu[4 + pi]]);
        s.emit(61, &[t_v4f, pl, p_pl]);
        s.emit(79, &[t_v3f, pl_n, pl, pl, 0, 1, 2]);
        s.emit(81, &[t_f32, pl_w, pl, 3]);
        s.emit(148, &[t_f32, d_pn, pl_n, sph_c]);
        s.emit(129, &[t_f32, signed_dist, d_pn, pl_w]);
        s.emit(190, &[t_bool, ok, signed_dist, neg_r]); // OpFOrdGreaterThanEqual
        frustum_vis = Some(match frustum_vis {
            None => ok,
            Some(prev) => {
                let both = s.id();
                s.emit(167, &[t_bool, both, prev, ok]);
                both
            }
        });
    }
    let frustum_vis = frustum_vis.expect("6 frustum planes");

    s.emit(247, &[frustum_merge_lbl, 0]);
    s.emit(250, &[frustum_vis, frustum_ok_lbl, frustum_rej_lbl]);

    s.emit(248, &[frustum_rej_lbl]);
    emit_atomic_add_stat(&mut s, 3, cu[1]); // stats[3] = frustum_culled_clusters
    emit_atomic_add_stat(&mut s, 7, tri_cnt); // stats[7] = frustum_culled_tris
    s.emit(249, &[frustum_merge_lbl]);

    s.emit(248, &[frustum_ok_lbl]);
    // Normal-Cone Backface Culling:
    // backface_culled = (d > R) && (dot(sph_c - cam3, cone_axis) > cone_cutoff * d + R)
    let v_cam_to_sph = s.id();
    let d_sph = s.id();
    let cone_axis = s.id();
    let cone_cut = s.id();
    let d_gt_r = s.id();
    let dot_vc = s.id();
    let cut_d = s.id();
    let rhs = s.id();
    let dot_gt_rhs = s.id();
    let is_backface = s.id();
    let is_front_or_mixed = s.id();

    s.emit(131, &[t_v3f, v_cam_to_sph, sph_c, cam3]);
    s.emit(12, &[t_f32, d_sph, glsl, GLSL_LENGTH, v_cam_to_sph]);
    s.emit(79, &[t_v3f, cone_axis, cone, cone, 0, 1, 2]);
    s.emit(81, &[t_f32, cone_cut, cone, 3]);
    s.emit(186, &[t_bool, d_gt_r, d_sph, sph_r]); // OpFOrdGreaterThan
    s.emit(148, &[t_f32, dot_vc, v_cam_to_sph, cone_axis]);
    s.emit(133, &[t_f32, cut_d, cone_cut, d_sph]);
    s.emit(129, &[t_f32, rhs, cut_d, sph_r]);
    s.emit(186, &[t_bool, dot_gt_rhs, dot_vc, rhs]); // OpFOrdGreaterThan
    s.emit(167, &[t_bool, is_backface, d_gt_r, dot_gt_rhs]);
    s.emit(168, &[t_bool, is_front_or_mixed, is_backface]);

    s.emit(247, &[cone_merge_lbl, 0]);
    s.emit(250, &[is_front_or_mixed, survive_lbl, cone_rej_lbl]);

    s.emit(248, &[cone_rej_lbl]);
    emit_atomic_add_stat(&mut s, 4, cu[1]); // stats[4] = backface_culled_clusters
    emit_atomic_add_stat(&mut s, 8, tri_cnt); // stats[8] = backface_culled_tris
    s.emit(249, &[cone_merge_lbl]);

    s.emit(248, &[survive_lbl]);
    emit_atomic_add_stat(&mut s, 5, cu[1]); // stats[5] = surviving_clusters
    emit_atomic_add_stat(&mut s, 9, tri_cnt); // stats[9] = surviving_tris
    let p_draw_cnt = s.id();
    let draw_slot = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_draw_cnt, count_var, cu[0], cu[0]]);
    s.emit(234, &[t_u32, draw_slot, p_draw_cnt, cu[1], cu[0], cu[1]]);
    emit_write_indirect(&mut s, ind_var, draw_slot, idx_cnt, first_idx, v_off, idx_u);
    s.emit(249, &[cone_merge_lbl]);

    s.emit(248, &[cone_merge_lbl]);
    s.emit(249, &[frustum_merge_lbl]);

    s.emit(248, &[frustum_merge_lbl]);
    s.emit(249, &[lod_merge_lbl]);

    s.emit(248, &[lod_merge_lbl]);
    s.emit(249, &[after_bounds_lbl]);

    s.emit(248, &[after_bounds_lbl]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 2 Meshlet Vertex SPIR-V 1.5 shader reading `Meshlets[gl_InstanceIndex]` and
/// `Objects[object_id]`, transforming vertex positions and passing smooth world normal + depth + albedo.
#[must_use]
pub fn build_m7_meshlet_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let ubo_var = s.id();
    let meshlets_var = s.id();
    let objects_var = s.id();
    let in_pos = s.id();
    let in_norm = s.id();
    let in_inst = s.id();
    let gl_pos = s.id();
    let out_norm_dist = s.id();
    let out_albedo = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_v4u = s.id();
    let t_ubo = s.id();
    let t_meshlet = s.id();
    let t_rt_meshlet = s.id();
    let t_ssbo_meshlet = s.id();
    let t_object = s.id();
    let t_rt_object = s.id();
    let t_ssbo_object = s.id();

    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_ssbo_meshlet = s.id();
    let t_ptr_ssbo_object = s.id();
    let t_ptr_ssbo_v4f = s.id();
    let t_ptr_ssbo_v4u = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_in_i32 = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        0,
        main_id,
        "main",
        &[in_pos, in_norm, in_inst, gl_pos, out_norm_dist, out_albedo],
    );

    s.emit(71, &[t_ubo, 2]);
    for idx in 0..13u32 {
        s.emit(72, &[t_ubo, idx, 35, idx * 16]);
    }
    for m in 0..4u32 {
        s.emit(72, &[t_meshlet, m, 35, m * 16]);
    }
    s.emit(71, &[t_rt_meshlet, 6, 64]);
    s.emit(71, &[t_ssbo_meshlet, 2]);
    s.emit(72, &[t_ssbo_meshlet, 0, 35, 0]);
    s.emit(72, &[t_object, 0, 35, 0]);
    s.emit(72, &[t_object, 1, 35, 16]);
    s.emit(71, &[t_rt_object, 6, 32]);
    s.emit(71, &[t_ssbo_object, 2]);
    s.emit(72, &[t_ssbo_object, 0, 35, 0]);

    for (var, b) in [(ubo_var, 0u32), (meshlets_var, 1), (objects_var, 2)] {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, b]);
    }
    s.emit(71, &[meshlets_var, 24]);
    s.emit(71, &[objects_var, 24]);

    s.emit(71, &[gl_pos, 11, 0]); // BuiltIn Position
    s.emit(71, &[in_inst, 11, 43]); // BuiltIn InstanceIndex
    s.emit(71, &[in_pos, 30, 0]);
    s.emit(71, &[in_norm, 30, 1]);
    s.emit(71, &[out_norm_dist, 30, 0]);
    s.emit(71, &[out_albedo, 30, 1]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(
        30,
        &[
            t_ubo, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f,
            t_v4f, t_v4u,
        ],
    );
    s.emit(30, &[t_meshlet, t_v4f, t_v4f, t_v4u, t_v4u]);
    s.emit(29, &[t_rt_meshlet, t_meshlet]);
    s.emit(30, &[t_ssbo_meshlet, t_rt_meshlet]);
    s.emit(30, &[t_object, t_v4f, t_v4f]);
    s.emit(29, &[t_rt_object, t_object]);
    s.emit(30, &[t_ssbo_object, t_rt_object]);

    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_ssbo_meshlet, 12, t_ssbo_meshlet]);
    s.emit(32, &[t_ptr_ssbo_object, 12, t_ssbo_object]);
    s.emit(32, &[t_ptr_ssbo_v4f, 12, t_v4f]);
    s.emit(32, &[t_ptr_ssbo_v4u, 12, t_v4u]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4f]);
    s.emit(32, &[t_ptr_in_i32, 1, t_i32]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4f]);

    let c0 = s.id();
    let c1 = s.id();
    let c2 = s.id();
    let c3 = s.id();
    let c10 = s.id();
    let f1 = s.id();
    s.emit(43, &[t_u32, c0, 0]);
    s.emit(43, &[t_u32, c1, 1]);
    s.emit(43, &[t_u32, c2, 2]);
    s.emit(43, &[t_u32, c3, 3]);
    s.emit(43, &[t_u32, c10, 10]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);

    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_ssbo_meshlet, meshlets_var, 12]);
    s.emit(59, &[t_ptr_ssbo_object, objects_var, 12]);
    s.emit(59, &[t_ptr_in_v4, in_pos, 1]);
    s.emit(59, &[t_ptr_in_v4, in_norm, 1]);
    s.emit(59, &[t_ptr_in_i32, in_inst, 1]);
    s.emit(59, &[t_ptr_out_v4, gl_pos, 3]);
    s.emit(59, &[t_ptr_out_v4, out_norm_dist, 3]);
    s.emit(59, &[t_ptr_out_v4, out_albedo, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let meshlet_idx = s.id();
    let vp_in = s.id();
    let vn_in = s.id();
    s.emit(61, &[t_i32, meshlet_idx, in_inst]);
    s.emit(61, &[t_v4f, vp_in, in_pos]);
    s.emit(61, &[t_v4f, vn_in, in_norm]);

    let p_dp = s.id();
    let dp = s.id();
    let obj_id = s.id();
    s.emit(
        65,
        &[t_ptr_ssbo_v4u, p_dp, meshlets_var, c0, meshlet_idx, c2],
    );
    s.emit(61, &[t_v4u, dp, p_dp]);
    s.emit(81, &[t_u32, obj_id, dp, 3]);

    let p_ps = s.id();
    let p_col = s.id();
    let obj_ps = s.id();
    let obj_col = s.id();
    s.emit(65, &[t_ptr_ssbo_v4f, p_ps, objects_var, c0, obj_id, c0]);
    s.emit(65, &[t_ptr_ssbo_v4f, p_col, objects_var, c0, obj_id, c1]);
    s.emit(61, &[t_v4f, obj_ps, p_ps]);
    s.emit(61, &[t_v4f, obj_col, p_col]);

    let pos3 = s.id();
    let obj_pos3 = s.id();
    let obj_scale = s.id();
    let scaled = s.id();
    let world3 = s.id();
    let wx = s.id();
    let wy = s.id();
    let wz = s.id();
    let world4 = s.id();
    s.emit(79, &[t_v3f, pos3, vp_in, vp_in, 0, 1, 2]);
    s.emit(79, &[t_v3f, obj_pos3, obj_ps, obj_ps, 0, 1, 2]);
    s.emit(81, &[t_f32, obj_scale, obj_ps, 3]);
    s.emit(142, &[t_v3f, scaled, pos3, obj_scale]);
    s.emit(129, &[t_v3f, world3, scaled, obj_pos3]);
    s.emit(81, &[t_f32, wx, world3, 0]);
    s.emit(81, &[t_f32, wy, world3, 1]);
    s.emit(81, &[t_f32, wz, world3, 2]);
    s.emit(80, &[t_v4f, world4, wx, wy, wz, f1]);

    // clip = vp * world4
    let mut cols = [0u32; 4];
    for (i, cid) in [c0, c1, c2, c3].iter().enumerate() {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4f, p, ubo_var, *cid]);
        s.emit(61, &[t_v4f, v, p]);
        cols[i] = v;
    }
    let t0 = s.id();
    let t1 = s.id();
    let t2 = s.id();
    let t3 = s.id();
    s.emit(142, &[t_v4f, t0, cols[0], wx]);
    s.emit(142, &[t_v4f, t1, cols[1], wy]);
    s.emit(142, &[t_v4f, t2, cols[2], wz]);
    s.emit(142, &[t_v4f, t3, cols[3], f1]);
    let s01 = s.id();
    let s23 = s.id();
    let clip = s.id();
    s.emit(129, &[t_v4f, s01, t0, t1]);
    s.emit(129, &[t_v4f, s23, t2, t3]);
    s.emit(129, &[t_v4f, clip, s01, s23]);

    // View distance for subtle depth coloring
    let p_cam = s.id();
    let cam4 = s.id();
    let cam3 = s.id();
    let to_cam = s.id();
    let view_dist = s.id();
    s.emit(65, &[t_ptr_ubo_v4f, p_cam, ubo_var, c10]);
    s.emit(61, &[t_v4f, cam4, p_cam]);
    s.emit(79, &[t_v3f, cam3, cam4, cam4, 0, 1, 2]);
    s.emit(131, &[t_v3f, to_cam, cam3, world3]);
    s.emit(12, &[t_f32, view_dist, glsl, GLSL_LENGTH, to_cam]);

    let nx = s.id();
    let ny = s.id();
    let nz = s.id();
    let norm_out = s.id();
    s.emit(81, &[t_f32, nx, vn_in, 0]);
    s.emit(81, &[t_f32, ny, vn_in, 1]);
    s.emit(81, &[t_f32, nz, vn_in, 2]);
    s.emit(80, &[t_v4f, norm_out, nx, ny, nz, view_dist]);

    s.emit(62, &[gl_pos, clip]);
    s.emit(62, &[out_norm_dist, norm_out]);
    s.emit(62, &[out_albedo, obj_col]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 2 Meshlet Fragment SPIR-V 1.5 shader with smooth key/fill/specular lighting
/// plus subtle distance depth coloring.
#[must_use]
pub fn build_m7_meshlet_frag_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let in_norm_dist = s.id();
    let in_albedo = s.id();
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
    s.entry_point(4, main_id, "main", &[in_norm_dist, in_albedo, out_col]);
    s.emit(16, &[main_id, 7]); // OriginUpperLeft

    s.emit(71, &[in_norm_dist, 30, 0]);
    s.emit(71, &[in_albedo, 30, 1]);
    s.emit(71, &[out_col, 30, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3, t_f32, 3]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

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

    let f0 = mk_f(&mut s, 0.0);
    let f1 = mk_f(&mut s, 1.0);
    let f_half = mk_f(&mut s, 0.5);
    let f_amb = mk_f(&mut s, 0.16);
    let f_sky = mk_f(&mut s, 0.24);
    let f_spec_pow = mk_f(&mut s, 28.0);
    let f_fog_start = mk_f(&mut s, 9.0);
    let f_fog_inv = mk_f(&mut s, 1.0 / 34.0);
    let f_fog_cap = mk_f(&mut s, 0.42);
    let v_sun = mk_v3(&mut s, normalize3([0.52, 0.78, 0.35]));
    let v_view = mk_v3(&mut s, normalize3([0.0, 0.22, 0.97]));
    let v_sun_col = mk_v3(&mut s, [1.05, 0.98, 0.88]);
    let v_sky_col = mk_v3(&mut s, [0.46, 0.62, 0.88]);
    let v_far_tint = mk_v3(&mut s, [0.16, 0.22, 0.34]);
    let v_zero = mk_v3(&mut s, [0.0, 0.0, 0.0]);
    let v_one = mk_v3(&mut s, [1.0, 1.0, 1.0]);

    s.emit(59, &[t_ptr_in_v4, in_norm_dist, 1]);
    s.emit(59, &[t_ptr_in_v4, in_albedo, 1]);
    s.emit(59, &[t_ptr_out_v4, out_col, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let nd = s.id();
    let alb = s.id();
    s.emit(61, &[t_v4, nd, in_norm_dist]);
    s.emit(61, &[t_v4, alb, in_albedo]);

    let raw_n = s.id();
    let n = s.id();
    let dist = s.id();
    let base_rgb = s.id();
    let shininess = s.id();
    s.emit(79, &[t_v3, raw_n, nd, nd, 0, 1, 2]);
    s.emit(12, &[t_v3, n, glsl, GLSL_NORMALIZE, raw_n]);
    s.emit(81, &[t_f32, dist, nd, 3]);
    s.emit(79, &[t_v3, base_rgb, alb, alb, 0, 1, 2]);
    s.emit(81, &[t_f32, shininess, alb, 3]);

    // Diffuse sun + hemisphere sky fill
    let d_sun_raw = s.id();
    let d_sun = s.id();
    let ny = s.id();
    let hemi = s.id();
    let hemi_c = s.id();
    let sky_term = s.id();
    let sun_lit = s.id();
    let amb_term = s.id();
    let fill_term = s.id();
    let light_sum = s.id();
    s.emit(148, &[t_f32, d_sun_raw, n, v_sun]);
    s.emit(12, &[t_f32, d_sun, glsl, GLSL_FMAX, d_sun_raw, f0]);
    s.emit(81, &[t_f32, ny, n, 1]);
    let ny_p1 = s.id();
    s.emit(129, &[t_f32, ny_p1, ny, f1]);
    s.emit(133, &[t_f32, hemi, ny_p1, f_half]);
    s.emit(12, &[t_f32, hemi_c, glsl, GLSL_FCLAMP, hemi, f0, f1]);
    let hemi_k = s.id();
    s.emit(133, &[t_f32, hemi_k, hemi_c, f_sky]);
    s.emit(142, &[t_v3, sky_term, v_sky_col, hemi_k]);
    s.emit(142, &[t_v3, sun_lit, v_sun_col, d_sun]);
    s.emit(142, &[t_v3, amb_term, base_rgb, f_amb]);
    s.emit(133, &[t_v3, fill_term, base_rgb, sky_term]);
    let sun_diff = s.id();
    s.emit(133, &[t_v3, sun_diff, base_rgb, sun_lit]);
    let d01 = s.id();
    s.emit(129, &[t_v3, d01, amb_term, fill_term]);
    s.emit(129, &[t_v3, light_sum, d01, sun_diff]);

    // Specular highlight
    let neg_sun = s.id();
    let refl = s.id();
    let r_dot_v_raw = s.id();
    let r_dot_v = s.id();
    let spec_pow = s.id();
    let spec_k = s.id();
    let spec_col = s.id();
    let lit_col = s.id();
    s.emit(127, &[t_v3, neg_sun, v_sun]);
    s.emit(12, &[t_v3, refl, glsl, GLSL_REFLECT, neg_sun, n]);
    s.emit(148, &[t_f32, r_dot_v_raw, refl, v_view]);
    s.emit(12, &[t_f32, r_dot_v, glsl, GLSL_FMAX, r_dot_v_raw, f0]);
    s.emit(12, &[t_f32, spec_pow, glsl, GLSL_POW, r_dot_v, f_spec_pow]);
    s.emit(133, &[t_f32, spec_k, spec_pow, shininess]);
    s.emit(142, &[t_v3, spec_col, v_sun_col, spec_k]);
    s.emit(129, &[t_v3, lit_col, light_sum, spec_col]);

    // Subtle distance depth coloring
    let d_sub = s.id();
    let fog_raw = s.id();
    let fog_t = s.id();
    let fog_vec = s.id();
    let final_rgb = s.id();
    let clamped_rgb = s.id();
    s.emit(131, &[t_f32, d_sub, dist, f_fog_start]);
    s.emit(133, &[t_f32, fog_raw, d_sub, f_fog_inv]);
    s.emit(
        12,
        &[t_f32, fog_t, glsl, GLSL_FCLAMP, fog_raw, f0, f_fog_cap],
    );
    s.emit(80, &[t_v3, fog_vec, fog_t, fog_t, fog_t]);
    s.emit(
        12,
        &[
            t_v3, final_rgb, glsl, GLSL_MIX, lit_col, v_far_tint, fog_vec,
        ],
    );
    s.emit(
        12,
        &[
            t_v3,
            clamped_rgb,
            glsl,
            GLSL_FCLAMP,
            final_rgb,
            v_zero,
            v_one,
        ],
    );

    let rx = s.id();
    let ry = s.id();
    let rz = s.id();
    let rgba = s.id();
    s.emit(81, &[t_f32, rx, clamped_rgb, 0]);
    s.emit(81, &[t_f32, ry, clamped_rgb, 1]);
    s.emit(81, &[t_f32, rz, clamped_rgb, 2]);
    s.emit(80, &[t_v4, rgba, rx, ry, rz, f1]);
    s.emit(62, &[out_col, rgba]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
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
            "rhi::meshlet_lod",
            format!("vkCreateShaderModule failed: {res}"),
        ));
    }
    Ok(module)
}

unsafe fn load_cmd_draw_indexed_indirect_count(
    vk_dev: &VulkanDevice,
) -> Option<FnCmdDrawIndexedIndirectCount> {
    crate::vulkan::device_proc::<FnCmdDrawIndexedIndirectCount>(
        vk_dev.instance_fns().get_device_proc_addr,
        vk_dev.vk_device(),
        b"vkCmdDrawIndexedIndirectCount\0",
    )
    .ok()
}

/// Executes the Stage 8 (`M7`) Vulkan 1.4 Meshlet Cluster Culling + Distance Auto-LOD +
/// Indirect Draw Compaction pipeline (`1280x720`) and verifies parity against an unculled
/// same-LOD reference draw.
pub fn execute_m7_meshlet_lod(
    vk_dev: &mut VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M7MeshletLodRunResult, AlError> {
    if !vk_dev.dynamic_rendering_enabled() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::meshlet_lod",
            "Vulkan 1.3+ dynamic rendering required for M7 Meshlet LOD",
        ));
    }

    let wall_start = Instant::now();
    let width = M7_MESHLET_WIDTH;
    let height = M7_MESHLET_HEIGHT;
    let scene = build_m7_meshlet_scene();
    let total_meshlets = scene.meshlets.len();

    let ubo_data = MeshletUniforms {
        vp_cols: [
            [
                scene.uniforms_vp[0],
                scene.uniforms_vp[1],
                scene.uniforms_vp[2],
                scene.uniforms_vp[3],
            ],
            [
                scene.uniforms_vp[4],
                scene.uniforms_vp[5],
                scene.uniforms_vp[6],
                scene.uniforms_vp[7],
            ],
            [
                scene.uniforms_vp[8],
                scene.uniforms_vp[9],
                scene.uniforms_vp[10],
                scene.uniforms_vp[11],
            ],
            [
                scene.uniforms_vp[12],
                scene.uniforms_vp[13],
                scene.uniforms_vp[14],
                scene.uniforms_vp[15],
            ],
        ],
        frustum_planes: scene.frustum_planes,
        cam_pos: [scene.cam_pos[0], scene.cam_pos[1], scene.cam_pos[2], 1.0],
        lod_params: [M7_LOD0_MAX_DIST, M7_LOD1_MAX_DIST, 0.0, 0.0],
        counts: [total_meshlets as u32, 0, 0, 0],
    };

    // Build RenderGraph for barrier coalescing telemetry.
    let mut graph = RenderGraph::new();
    let ind_res = graph.add_buffer(
        "meshlet_indirect_cmds",
        (total_meshlets * size_of::<DrawIndexedIndirectArgs>()) as u64,
    );
    let count_res = graph.add_buffer("meshlet_draw_counts", 16);
    let color_res = graph.add_color_image("meshlet_culled_rgba8", width, height);
    let depth_res = graph.add_depth_image("meshlet_depth_d32", width, height);

    let p1 = graph.add_pass(
        "pass1_compute_meshlet_lod_frustum_cone_cull",
        PassKind::Compute,
        Vec::new(),
        vec![
            PassResourceAccess {
                resource: ind_res,
                access: GraphAccessState::ComputeWrite,
            },
            PassResourceAccess {
                resource: count_res,
                access: GraphAccessState::ComputeWrite,
            },
        ],
        Vec::new(),
    );
    let _p2 = graph.add_pass(
        "pass2_meshlet_draw_indexed_indirect_count",
        PassKind::Graphics,
        vec![
            PassResourceAccess {
                resource: ind_res,
                access: GraphAccessState::IndirectRead,
            },
            PassResourceAccess {
                resource: count_res,
                access: GraphAccessState::IndirectRead,
            },
        ],
        vec![
            PassResourceAccess {
                resource: color_res,
                access: GraphAccessState::ColorAttachmentWrite,
            },
            PassResourceAccess {
                resource: depth_res,
                access: GraphAccessState::DepthAttachmentWrite,
            },
        ],
        vec![p1],
    );
    let compiled_graph = graph.compile()?;

    let gfns = unsafe { GraphVkFns::load(vk_dev) }?;
    let draw_indirect_count_fn = if vk_dev.adapter_info().draw_indirect_count {
        unsafe { load_cmd_draw_indexed_indirect_count(vk_dev) }
    } else {
        None
    };
    let used_draw_indirect_count = draw_indirect_count_fn.is_some();

    let comp_spv = build_m7_meshlet_cull_comp_spv();
    let vert_spv = build_m7_meshlet_vert_spv();
    let frag_spv = build_m7_meshlet_frag_spv();

    let vb_bytes = (scene.vertices.len() * size_of::<VertexMeshlet3d>()) as u64;
    let ib_bytes = (scene.indices.len() * size_of::<u16>()) as u64;
    let ubo_bytes = size_of::<MeshletUniforms>() as u64;
    let meshlet_ssbo_bytes = (total_meshlets * size_of::<MeshletDescGpu>()) as u64;
    let obj_ssbo_bytes = (scene.objects.len() * size_of::<ObjectDescGpu>()) as u64;
    let ind_bytes = (total_meshlets * size_of::<DrawIndexedIndirectArgs>()) as u64;
    let count_bytes = 16u64;
    let stats_bytes = 64u64;
    let fb_bytes = u64::from(width) * u64::from(height) * 4;
    let depth_rb_bytes = u64::from(width) * u64::from(height) * 4;

    let host_vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let host_rb = host_vis | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    let dev_loc = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    let (vb_gpu, vb_mem) = vk_dev.create_buffer_with_memory(
        vb_bytes,
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (ib_gpu, ib_mem) = vk_dev.create_buffer_with_memory(
        ib_bytes,
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (ubo_gpu, ubo_mem) = vk_dev.create_buffer_with_memory(
        ubo_bytes,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        host_vis,
        host_vis,
    )?;
    let (meshlets_gpu, meshlets_mem) = vk_dev.create_buffer_with_memory(
        meshlet_ssbo_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (objects_gpu, objects_mem) = vk_dev.create_buffer_with_memory(
        obj_ssbo_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (ind_gpu, ind_mem) = vk_dev.create_buffer_with_memory(
        ind_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (ref_ind_gpu, ref_ind_mem) = vk_dev.create_buffer_with_memory(
        ind_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (count_gpu, count_mem) = vk_dev.create_buffer_with_memory(
        count_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (stats_gpu, stats_mem) = vk_dev.create_buffer_with_memory(
        stats_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        dev_loc,
        dev_loc,
    )?;

    let (vb_stage, vb_stage_mem) = vk_dev.create_buffer_with_memory(
        vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (ib_stage, ib_stage_mem) = vk_dev.create_buffer_with_memory(
        ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (meshlets_stage, meshlets_stage_mem) = vk_dev.create_buffer_with_memory(
        meshlet_ssbo_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (objects_stage, objects_stage_mem) = vk_dev.create_buffer_with_memory(
        obj_ssbo_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let zero_ind = vec![
        DrawIndexedIndirectArgs {
            index_count: 0,
            instance_count: 0,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        };
        total_meshlets
    ];
    let (ind_stage, ind_stage_mem) = vk_dev.create_buffer_with_memory(
        ind_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (count_stage, count_stage_mem) = vk_dev.create_buffer_with_memory(
        count_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (stats_stage, stats_stage_mem) = vk_dev.create_buffer_with_memory(
        stats_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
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
    let (depth_rb, depth_rb_mem) = vk_dev.create_buffer_with_memory(
        depth_rb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        host_rb,
        host_vis,
    )?;
    let (count_rb, count_rb_mem) = vk_dev.create_buffer_with_memory(
        count_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        host_vis,
        host_vis,
    )?;
    let (stats_rb, stats_rb_mem) = vk_dev.create_buffer_with_memory(
        stats_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        host_vis,
        host_vis,
    )?;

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
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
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

    let res = (|| -> Result<M7MeshletLodRunResult, AlError> {
        unsafe {
            upload_host_slice(vk_dev, ubo_mem, &[ubo_data])?;
            upload_host_slice(vk_dev, vb_stage_mem, &scene.vertices)?;
            upload_host_slice(vk_dev, ib_stage_mem, &scene.indices)?;
            upload_host_slice(vk_dev, meshlets_stage_mem, &scene.meshlets)?;
            upload_host_slice(vk_dev, objects_stage_mem, &scene.objects)?;
            upload_host_slice(vk_dev, ind_stage_mem, &zero_ind)?;
            upload_host_slice(vk_dev, count_stage_mem, &[0u32; 4])?;
            upload_host_slice(vk_dev, stats_stage_mem, &[0u32; 16])?;
        }

        let dfns = vk_dev.device_fns();
        let dev: VkDevice = vk_dev.vk_device();

        let color_view = unsafe {
            create_view_2d(
                vk_dev,
                color_img,
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
            )
        }?;
        let depth_view = unsafe {
            create_view_2d(
                vk_dev,
                depth_img,
                VK_FORMAT_D32_SFLOAT,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                1,
            )
        }?;
        let ref_color_view = unsafe {
            create_view_2d(
                vk_dev,
                ref_color_img,
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
            )
        }?;
        let ref_depth_view = unsafe {
            create_view_2d(
                vk_dev,
                ref_depth_img,
                VK_FORMAT_D32_SFLOAT,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                1,
            )
        }?;

        let comp_mod = unsafe { create_shader_mod(vk_dev, &comp_spv) }?;
        let vert_mod = unsafe { create_shader_mod(vk_dev, &vert_spv) }?;
        let frag_mod = unsafe { create_shader_mod(vk_dev, &frag_spv) }?;

        // Descriptor layouts:
        // Compute layout: 0 UBO, 1..6 SSBOs
        let comp_bindings: Vec<VkDescriptorSetLayoutBinding> = (0..7u32)
            .map(|b| VkDescriptorSetLayoutBinding {
                binding: b,
                descriptor_type: if b == 0 {
                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                } else {
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                },
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            })
            .collect();
        let comp_dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: comp_bindings.len() as u32,
            p_bindings: comp_bindings.as_ptr(),
        };
        let mut comp_dsl = VK_NULL_HANDLE;
        if unsafe {
            (gfns.create_descriptor_set_layout)(dev, &comp_dsl_info, ptr::null(), &mut comp_dsl)
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::meshlet_lod",
                "create comp descriptor set layout failed",
            ));
        }

        // Graphics layout: 0 UBO, 1 Meshlets SSBO, 2 Objects SSBO
        let gfx_bindings = [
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
            VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_VERTEX_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ];
        let gfx_dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: gfx_bindings.len() as u32,
            p_bindings: gfx_bindings.as_ptr(),
        };
        let mut gfx_dsl = VK_NULL_HANDLE;
        if unsafe {
            (gfns.create_descriptor_set_layout)(dev, &gfx_dsl_info, ptr::null(), &mut gfx_dsl)
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::meshlet_lod",
                "create gfx descriptor set layout failed",
            ));
        }

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 2,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 8,
            },
        ];
        let pool_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 2,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool = VK_NULL_HANDLE;
        if unsafe { (gfns.create_descriptor_pool)(dev, &pool_info, ptr::null(), &mut desc_pool) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::meshlet_lod",
                "create descriptor pool failed",
            ));
        }

        let alloc_set = |dsl: VkDescriptorSetLayout| -> Result<u64, AlError> {
            let info = VkDescriptorSetAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: ptr::null(),
                descriptor_pool: desc_pool,
                descriptor_set_count: 1,
                p_set_layouts: &dsl,
            };
            let mut set = VK_NULL_HANDLE;
            if unsafe { (gfns.allocate_descriptor_sets)(dev, &info, &mut set) } != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::meshlet_lod",
                    "allocate descriptor set failed",
                ));
            }
            Ok(set)
        };
        let comp_set = alloc_set(comp_dsl)?;
        let gfx_set = alloc_set(gfx_dsl)?;

        let comp_buf_infos = [
            VkDescriptorBufferInfo {
                buffer: ubo_gpu,
                offset: 0,
                range: ubo_bytes,
            },
            VkDescriptorBufferInfo {
                buffer: meshlets_gpu,
                offset: 0,
                range: meshlet_ssbo_bytes,
            },
            VkDescriptorBufferInfo {
                buffer: objects_gpu,
                offset: 0,
                range: obj_ssbo_bytes,
            },
            VkDescriptorBufferInfo {
                buffer: ind_gpu,
                offset: 0,
                range: ind_bytes,
            },
            VkDescriptorBufferInfo {
                buffer: ref_ind_gpu,
                offset: 0,
                range: ind_bytes,
            },
            VkDescriptorBufferInfo {
                buffer: count_gpu,
                offset: 0,
                range: count_bytes,
            },
            VkDescriptorBufferInfo {
                buffer: stats_gpu,
                offset: 0,
                range: stats_bytes,
            },
        ];
        let mut writes: Vec<VkWriteDescriptorSet> = comp_buf_infos
            .iter()
            .enumerate()
            .map(|(b, info)| VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: comp_set,
                dst_binding: b as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: if b == 0 {
                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                } else {
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                },
                p_image_info: ptr::null(),
                p_buffer_info: info,
                p_texel_buffer_view: ptr::null(),
            })
            .collect();
        for (b, info) in comp_buf_infos.iter().enumerate().take(3) {
            writes.push(VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: gfx_set,
                dst_binding: b as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: if b == 0 {
                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                } else {
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                },
                p_image_info: ptr::null(),
                p_buffer_info: info,
                p_texel_buffer_view: ptr::null(),
            });
        }
        unsafe {
            (gfns.update_descriptor_sets)(dev, writes.len() as u32, writes.as_ptr(), 0, ptr::null())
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
            if unsafe { (dfns.create_pipeline_layout)(dev, &info, ptr::null(), &mut pl) }
                != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::meshlet_lod",
                    "vkCreatePipelineLayout failed",
                ));
            }
            Ok(pl)
        };
        let comp_pl = create_pl(comp_dsl)?;
        let gfx_pl = create_pl(gfx_dsl)?;

        let entry_c = b"main\0";
        let comp_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: comp_mod,
                p_name: entry_c.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            layout: comp_pl,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut comp_pipe = VK_NULL_HANDLE;
        if unsafe {
            (gfns.create_compute_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &comp_ci,
                ptr::null(),
                &mut comp_pipe,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::meshlet_lod",
                "vkCreateComputePipelines failed",
            ));
        }

        // Graphics Pipeline
        let stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: vert_mod,
                p_name: entry_c.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: frag_mod,
                p_name: entry_c.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
        ];
        let vbind = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<VertexMeshlet3d>() as u32,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let vattrs = [
            VkVertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: crate::vulkan::VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 0,
            },
            VkVertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: crate::vulkan::VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 16,
            },
        ];
        let v_input = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &vbind,
            vertex_attribute_description_count: vattrs.len() as u32,
            p_vertex_attribute_descriptions: vattrs.as_ptr(),
        };
        let input_asm = VkPipelineInputAssemblyStateCreateInfo {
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
        let msaa = VkPipelineMultisampleStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            rasterization_samples: VK_SAMPLE_COUNT_1_BIT,
            sample_shading_enable: VK_FALSE,
            min_sample_shading: 0.0,
            p_sample_mask: ptr::null(),
            alpha_to_coverage_enable: VK_FALSE,
            alpha_to_one_enable: VK_FALSE,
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
        let depth_st = VkPipelineDepthStencilStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_test_enable: VK_TRUE,
            depth_write_enable: VK_TRUE,
            depth_compare_op: VK_COMPARE_OP_LESS,
            depth_bounds_test_enable: VK_FALSE,
            stencil_test_enable: VK_FALSE,
            front: empty_stencil,
            back: empty_stencil,
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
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
        let blend_st = VkPipelineColorBlendStateCreateInfo {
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
        let dyn_st = VkPipelineDynamicStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            dynamic_state_count: dyn_states.len() as u32,
            p_dynamic_states: dyn_states.as_ptr(),
        };
        let color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        let ren_info = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachment_formats: &color_fmt,
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let gfx_ci = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const ren_info).cast(),
            flags: 0,
            stage_count: stages.len() as u32,
            p_stages: stages.as_ptr(),
            p_vertex_input_state: &v_input,
            p_input_assembly_state: &input_asm,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast,
            p_multisample_state: &msaa,
            p_depth_stencil_state: (&raw const depth_st).cast(),
            p_color_blend_state: &blend_st,
            p_dynamic_state: &dyn_st,
            layout: gfx_pl,
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut gfx_pipe: VkPipeline = VK_NULL_HANDLE;
        if unsafe {
            (dfns.create_graphics_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &gfx_ci,
                ptr::null(),
                &mut gfx_pipe,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::meshlet_lod",
                "vkCreateGraphicsPipelines failed",
            ));
        }

        let buf_barrier = |cmd: VkCommandBuffer,
                           buffer: VkBuffer,
                           size: u64,
                           src_stage: u64,
                           src_access: u64,
                           dst_stage: u64,
                           dst_access: u64| unsafe {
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

        let img_barrier = |cmd: VkCommandBuffer,
                           image: VkImage,
                           aspect: u32,
                           old_layout: u32,
                           new_layout: u32,
                           src_stage: u64,
                           src_access: u64,
                           dst_stage: u64,
                           dst_access: u64| unsafe {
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
            (gfns.cmd_pipeline_barrier2)(cmd, &dep);
        };

        let copy_buf = |cmd: VkCommandBuffer, src: VkBuffer, dst: VkBuffer, size: u64| unsafe {
            (dfns.cmd_copy_buffer)(cmd, src, dst, 1, &[0, 0, size]);
        };

        let set_vp_sc = |cmd: VkCommandBuffer| unsafe {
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

        // --- Submit 1: Upload + Compute Culling + Culled Indirect Draw + Unculled Same-LOD Reference Draw ---
        let cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            copy_buf(cmd, vb_stage, vb_gpu, vb_bytes);
            copy_buf(cmd, ib_stage, ib_gpu, ib_bytes);
            copy_buf(cmd, meshlets_stage, meshlets_gpu, meshlet_ssbo_bytes);
            copy_buf(cmd, objects_stage, objects_gpu, obj_ssbo_bytes);
            copy_buf(cmd, ind_stage, ind_gpu, ind_bytes);
            copy_buf(cmd, ind_stage, ref_ind_gpu, ind_bytes);
            copy_buf(cmd, count_stage, count_gpu, count_bytes);
            copy_buf(cmd, stats_stage, stats_gpu, stats_bytes);

            for (buf, sz, dst_st, dst_ac) in [
                (
                    vb_gpu,
                    vb_bytes,
                    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | 0x0000_0004,
                    0x0000_0004,
                ),
                (ib_gpu, ib_bytes, 0x0000_0004, 0x0000_0002),
                (
                    meshlets_gpu,
                    meshlet_ssbo_bytes,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                ),
                (
                    objects_gpu,
                    obj_ssbo_bytes,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                ),
                (
                    ind_gpu,
                    ind_bytes,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                ),
                (
                    ref_ind_gpu,
                    ind_bytes,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                ),
                (
                    count_gpu,
                    count_bytes,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                ),
                (
                    stats_gpu,
                    stats_bytes,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                ),
            ] {
                buf_barrier(
                    cmd,
                    buf,
                    sz,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    dst_st,
                    dst_ac,
                );
            }

            // Pass 1: Compute Meshlet Distance LOD + Frustum + Normal-Cone Backface Culling & Compaction
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                comp_pl,
                0,
                1,
                &comp_set,
                0,
                ptr::null(),
            );
            let groups = (total_meshlets as u32).div_ceil(64);
            (gfns.cmd_dispatch)(cmd, groups, 1, 1);

            buf_barrier(
                cmd,
                ind_gpu,
                ind_bytes,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            );
            buf_barrier(
                cmd,
                ref_ind_gpu,
                ind_bytes,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            );
            buf_barrier(
                cmd,
                count_gpu,
                count_bytes,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
            );
            buf_barrier(
                cmd,
                stats_gpu,
                stats_bytes,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            );

            // Prepare Culled + Reference image barriers
            for (cimg, dimg) in [(color_img, depth_img), (ref_color_img, ref_depth_img)] {
                img_barrier(
                    cmd,
                    cimg,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                );
                img_barrier(
                    cmd,
                    dimg,
                    VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                        | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                );
            }

            let draw_pass = |c_view: VkImageView,
                             d_view: VkImageView,
                             indirect_buf: VkBuffer,
                             count_offset: u64| {
                let c_att = VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: c_view,
                    image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    resolve_mode: 0,
                    resolve_image_view: VK_NULL_HANDLE,
                    resolve_image_layout: 0,
                    load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: VkClearValue {
                        color: VkClearColorValue {
                            float32: MESHLET_SKY_CLEAR,
                        },
                    },
                };
                let d_att = VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: d_view,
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
                    p_color_attachments: &c_att,
                    p_depth_attachment: (&raw const d_att).cast(),
                    p_stencil_attachment: ptr::null(),
                };
                let zero_off: u64 = 0;
                (dfns.cmd_begin_rendering)(cmd, &ren);
                set_vp_sc(cmd);
                (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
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
                (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &vb_gpu, &zero_off);
                (dfns.cmd_bind_index_buffer)(cmd, ib_gpu, 0, VK_INDEX_TYPE_UINT16);
                if let Some(draw_cnt_fn) = draw_indirect_count_fn {
                    draw_cnt_fn(
                        cmd,
                        indirect_buf,
                        0,
                        count_gpu,
                        count_offset,
                        total_meshlets as u32,
                        20,
                    );
                } else {
                    (gfns.cmd_draw_indexed_indirect)(
                        cmd,
                        indirect_buf,
                        0,
                        total_meshlets as u32,
                        20,
                    );
                }
                (dfns.cmd_end_rendering)(cmd);
            };

            // Pass 2a: Compacted Surviving Meshlets (Culled + Auto-LOD)
            draw_pass(color_view, depth_view, ind_gpu, 0);
            // Pass 2b: Unculled Same-LOD Reference (All active-LOD meshlets)
            draw_pass(ref_color_view, ref_depth_view, ref_ind_gpu, 4);

            // Readback barriers + copies
            img_barrier(
                cmd,
                color_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            );
            img_barrier(
                cmd,
                ref_color_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            );
            img_barrier(
                cmd,
                depth_img,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            );

            let copy_img = |img: VkImage, aspect: u32, dst_buf: VkBuffer| {
                let r = VkBufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: VkImageSubresourceLayers {
                        aspect_mask: aspect,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: [0, 0, 0],
                    image_extent: [width, height, 1],
                };
                (dfns.cmd_copy_image_to_buffer)(
                    cmd,
                    img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    dst_buf,
                    1,
                    &r,
                );
            };
            copy_img(color_img, VK_IMAGE_ASPECT_COLOR_BIT, fb_rb);
            copy_img(ref_color_img, VK_IMAGE_ASPECT_COLOR_BIT, ref_fb_rb);
            copy_img(depth_img, VK_IMAGE_ASPECT_DEPTH_BIT, depth_rb);
            copy_buf(cmd, count_gpu, count_rb, count_bytes);
            copy_buf(cmd, stats_gpu, stats_rb, stats_bytes);
        }

        let gpu_start = Instant::now();
        vk_dev.submit_and_wait(cmd)?;
        let gpu_us = gpu_start.elapsed().as_micros() as u64;

        let fb_rgba = unsafe {
            let mut out = Vec::with_capacity((width * height * 4) as usize);
            let chunk_bytes = (width * M4_3D_READBACK_CHUNK_ROWS * 4) as usize;
            let total_bytes = (width * height * 4) as usize;
            let full = readback_host_vec::<u8>(vk_dev, fb_rb_mem, total_bytes)?;
            for c in full.chunks(chunk_bytes) {
                out.extend_from_slice(c);
            }
            out
        };
        let ref_rgba = unsafe {
            readback_host_vec::<u8>(vk_dev, ref_fb_rb_mem, (width * height * 4) as usize)?
        };
        let depth_vals =
            unsafe { readback_host_vec::<f32>(vk_dev, depth_rb_mem, (width * height) as usize)? };
        let counts = unsafe { readback_host_vec::<u32>(vk_dev, count_rb_mem, 4)? };
        let stats = unsafe { readback_host_vec::<u32>(vk_dev, stats_rb_mem, 16)? };

        let nan_inf_pixels = depth_vals.iter().filter(|d| !d.is_finite()).count();
        let depth_occlusion_inversions =
            check_depth_occlusion_inversions(&fb_rgba, &ref_rgba, width, height);
        let ssim_vs_unculled = compute_ssim_rgba8(&fb_rgba, &ref_rgba, width, height);
        let (diff_pixels_vs_unculled, max_channel_diff_vs_unculled) =
            diff_rgba8(&fb_rgba, &ref_rgba);

        let active_lod_tris = stats[6];
        let surviving_drawn_tris = stats[9];
        let triangle_savings_vs_lod0_pct = if scene.all_lod0_baseline_tris > 0 {
            ((scene
                .all_lod0_baseline_tris
                .saturating_sub(surviving_drawn_tris)) as f64
                / f64::from(scene.all_lod0_baseline_tris))
                * 100.0
        } else {
            0.0
        };
        let triangle_savings_vs_active_lod_pct = if active_lod_tris > 0 {
            ((active_lod_tris.saturating_sub(surviving_drawn_tris)) as f64
                / f64::from(active_lod_tris))
                * 100.0
        } else {
            0.0
        };

        let fb_fnv1a_64 = fnv1a_64(&fb_rgba);
        let fb_sha256 = sha256_hex(&fb_rgba);
        let ref_sha256 = sha256_hex(&ref_rgba);

        // Cleanup Vulkan objects
        unsafe {
            (dfns.destroy_pipeline)(dev, gfx_pipe, ptr::null());
            (dfns.destroy_pipeline)(dev, comp_pipe, ptr::null());
            (dfns.destroy_pipeline_layout)(dev, gfx_pl, ptr::null());
            (dfns.destroy_pipeline_layout)(dev, comp_pl, ptr::null());
            (gfns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
            (gfns.destroy_descriptor_set_layout)(dev, gfx_dsl, ptr::null());
            (gfns.destroy_descriptor_set_layout)(dev, comp_dsl, ptr::null());
            (dfns.destroy_shader_module)(dev, frag_mod, ptr::null());
            (dfns.destroy_shader_module)(dev, vert_mod, ptr::null());
            (dfns.destroy_shader_module)(dev, comp_mod, ptr::null());
            (dfns.destroy_image_view)(dev, ref_depth_view, ptr::null());
            (dfns.destroy_image_view)(dev, ref_color_view, ptr::null());
            (dfns.destroy_image_view)(dev, depth_view, ptr::null());
            (dfns.destroy_image_view)(dev, color_view, ptr::null());
        }

        let _ = allocator;
        let total_wall_time_us = wall_start.elapsed().as_micros() as u64;

        if let Some(rec) = recorder {
            let mut fields = BTreeMap::new();
            fields.insert("width".to_owned(), TelemetryValue::U64(u64::from(width)));
            fields.insert("height".to_owned(), TelemetryValue::U64(u64::from(height)));
            fields.insert(
                "objects".to_owned(),
                TelemetryValue::U64(scene.objects.len() as u64),
            );
            fields.insert(
                "surviving_meshlets".to_owned(),
                TelemetryValue::U64(u64::from(stats[5])),
            );
            fields.insert(
                "surviving_tris".to_owned(),
                TelemetryValue::U64(u64::from(surviving_drawn_tris)),
            );
            fields.insert(
                "ssim_vs_unculled".to_owned(),
                TelemetryValue::F64(ssim_vs_unculled),
            );
            fields.insert("gpu_us".to_owned(), TelemetryValue::U64(gpu_us));
            rec.emit_event(
                SubsystemDomain::Rhi,
                "rhi.m7_meshlet_lod",
                Some(total_wall_time_us),
                format!(
                    "M7 Meshlet LOD {width}x{height} ({} objs, {} meshlets): active={}, frustum_culled={}, backface_culled={}, surviving={}, tris {} -> {} (-{:.2}% vs LOD0, -{:.2}% vs activeLOD), SSIM={:.6}, gpu={}us",
                    scene.objects.len(),
                    total_meshlets,
                    stats[2],
                    stats[3],
                    stats[4],
                    stats[5],
                    scene.all_lod0_baseline_tris,
                    surviving_drawn_tris,
                    triangle_savings_vs_lod0_pct,
                    triangle_savings_vs_active_lod_pct,
                    ssim_vs_unculled,
                    gpu_us,
                ),
                fields,
            );
        }

        Ok(M7MeshletLodRunResult {
            width,
            height,
            object_count: scene.objects.len() as u32,
            total_meshlets_authored: total_meshlets as u32,
            active_lod_meshlets: stats[2],
            lod_rejected_meshlets: stats[1],
            lod0_clusters_active: stats[10],
            lod1_clusters_active: stats[11],
            lod2_clusters_active: stats[12],
            frustum_culled_clusters: stats[3],
            backface_culled_clusters: stats[4],
            surviving_meshlets_drawn: stats[5],
            indirect_draw_count: counts[0],
            ref_indirect_draw_count: counts[1],
            all_lod0_baseline_tris: scene.all_lod0_baseline_tris,
            active_lod_tris,
            frustum_culled_tris: stats[7],
            backface_culled_tris: stats[8],
            surviving_drawn_tris,
            triangle_savings_vs_lod0_pct,
            triangle_savings_vs_active_lod_pct,
            used_draw_indirect_count,
            ssim_vs_unculled,
            diff_pixels_vs_unculled,
            max_channel_diff_vs_unculled,
            nan_inf_pixels,
            depth_occlusion_inversions,
            pass_count: compiled_graph.passes.len(),
            raw_barriers: compiled_graph.raw_barrier_count,
            emitted_barriers: compiled_graph.emitted_barrier_count,
            gpu_us,
            total_wall_time_us,
            fb_fnv1a_64,
            fb_sha256,
            ref_sha256,
            framebuffer_rgba8: fb_rgba,
        })
    })();

    let dfns_cleanup = vk_dev.device_fns();
    let dev_cleanup = vk_dev.vk_device();
    unsafe {
        for (img, mem) in [
            (ref_depth_img, ref_depth_mem),
            (ref_color_img, ref_color_mem),
            (depth_img, depth_mem),
            (color_img, color_mem),
        ] {
            (dfns_cleanup.destroy_image)(dev_cleanup, img, ptr::null());
            (dfns_cleanup.free_memory)(dev_cleanup, mem, ptr::null());
        }
        for (buf, mem) in [
            (stats_rb, stats_rb_mem),
            (count_rb, count_rb_mem),
            (depth_rb, depth_rb_mem),
            (ref_fb_rb, ref_fb_rb_mem),
            (fb_rb, fb_rb_mem),
            (stats_stage, stats_stage_mem),
            (count_stage, count_stage_mem),
            (ind_stage, ind_stage_mem),
            (objects_stage, objects_stage_mem),
            (meshlets_stage, meshlets_stage_mem),
            (ib_stage, ib_stage_mem),
            (vb_stage, vb_stage_mem),
            (stats_gpu, stats_mem),
            (count_gpu, count_mem),
            (ref_ind_gpu, ref_ind_mem),
            (ind_gpu, ind_mem),
            (objects_gpu, objects_mem),
            (meshlets_gpu, meshlets_mem),
            (ubo_gpu, ubo_mem),
            (ib_gpu, ib_mem),
            (vb_gpu, vb_mem),
        ] {
            (dfns_cleanup.destroy_buffer)(dev_cleanup, buf, ptr::null());
            (dfns_cleanup.free_memory)(dev_cleanup, mem, ptr::null());
        }
    }

    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meshlet_scene_has_32_plus_objects_256_plus_clusters_and_tight_normal_cones() {
        let scene = build_m7_meshlet_scene();
        assert!(scene.objects.len() >= 32, "expected >= 32 objects");
        assert!(
            scene.meshlets.len() >= 256,
            "expected >= 256 authored meshlets"
        );

        // Verify active LOD meshlets >= 256 and all 3 LOD levels are represented
        let mut active_lod_count = 0usize;
        let mut lod_counts = [0usize; 3];
        let mut frustum_culled = 0usize;
        let mut backface_culled = 0usize;
        let mut surviving = 0usize;
        let mut active_tris = 0u32;
        let mut surviving_tris = 0u32;

        for m in &scene.meshlets {
            let obj = &scene.objects[m.draw_params[3] as usize];
            let d_obj = len3(sub3(
                [obj.pos_scale[0], obj.pos_scale[1], obj.pos_scale[2]],
                scene.cam_pos,
            ));
            let target_lod = if d_obj < M7_LOD0_MAX_DIST {
                0
            } else if d_obj < M7_LOD1_MAX_DIST {
                1
            } else {
                2
            };
            if m.meta[0] != target_lod {
                continue;
            }
            active_lod_count += 1;
            lod_counts[target_lod as usize] += 1;
            active_tris += m.meta[1];

            let c = [
                m.sphere_center_r[0],
                m.sphere_center_r[1],
                m.sphere_center_r[2],
            ];
            let r = m.sphere_center_r[3];
            let outside_frustum = scene
                .frustum_planes
                .iter()
                .any(|p| dot3([p[0], p[1], p[2]], c) + p[3] < -r);
            if outside_frustum {
                frustum_culled += 1;
                continue;
            }
            let v = sub3(c, scene.cam_pos);
            let d = len3(v);
            let axis = [
                m.cone_axis_cutoff[0],
                m.cone_axis_cutoff[1],
                m.cone_axis_cutoff[2],
            ];
            let cutoff = m.cone_axis_cutoff[3];
            if d > r && dot3(v, axis) > cutoff * d + r {
                backface_culled += 1;
                continue;
            }
            surviving += 1;
            surviving_tris += m.meta[1];
        }

        assert!(
            active_lod_count >= 256,
            "active_lod_count={active_lod_count}"
        );
        assert!(lod_counts[0] > 0 && lod_counts[1] > 0 && lod_counts[2] > 0);
        assert!(frustum_culled > 0 && backface_culled > 0 && surviving > 0);
        let savings_lod0 = (scene.all_lod0_baseline_tris - surviving_tris) as f64
            / f64::from(scene.all_lod0_baseline_tris)
            * 100.0;
        let savings_active = (active_tris - surviving_tris) as f64 / f64::from(active_tris) * 100.0;
        assert!(
            savings_lod0 >= 40.0,
            "LOD0 savings {savings_lod0:.2}% must be >= 40%"
        );
        assert!(
            savings_active >= 40.0,
            "Active-LOD savings {savings_active:.2}% must be >= 40%"
        );
    }

    #[test]
    fn meshlet_spirv_modules_have_valid_headers() {
        for words in [
            build_m7_meshlet_cull_comp_spv(),
            build_m7_meshlet_vert_spv(),
            build_m7_meshlet_frag_spv(),
        ] {
            assert_eq!(words[0], 0x0723_0203);
            assert_eq!(words[1], 0x0001_0500);
            assert!(words.len() > 20);
        }
    }

    #[test]
    fn live_m7_meshlet_lod_passes_on_vulkan_hardware() {
        let _guard = crate::gpu_test_lock();
        let mut vk_dev = match VulkanDevice::new_best_hardware(None) {
            Ok(d) => d,
            Err(_) => return,
        };
        if !vk_dev.dynamic_rendering_enabled() {
            return;
        }
        let mut alloc = GpuResourceAllocator::new(Default::default());
        let res = execute_m7_meshlet_lod(&mut vk_dev, &mut alloc, None).expect("m7 meshlet lod");
        assert_eq!(res.width, 1280);
        assert_eq!(res.height, 720);
        assert!(res.object_count >= 32);
        assert!(res.active_lod_meshlets >= 256);
        assert!(res.frustum_culled_clusters > 0);
        assert!(res.backface_culled_clusters > 0);
        assert_eq!(res.surviving_meshlets_drawn, res.indirect_draw_count);
        assert!(res.triangle_savings_vs_lod0_pct >= 40.0);
        assert!(res.triangle_savings_vs_active_lod_pct >= 40.0);
        assert!(res.ssim_vs_unculled >= 0.999);
        assert_eq!(res.diff_pixels_vs_unculled, 0);
        assert_eq!(res.nan_inf_pixels, 0);
        assert_eq!(res.depth_occlusion_inversions, 0);
    }
}
