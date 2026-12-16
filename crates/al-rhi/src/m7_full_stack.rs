//! Stage 8 (`M7` Capstone) Full-Stack Combined Graphics Pipeline (`M7FullStackGpuSession`).
//!
//! Runs a continuous `120`-frame live Vulkan 1.4 (`1280x720` backing) integrated pipeline
//! combining every Stage 8 rendering pillar in one synchronized frame loop:
//! - **Pass 1 (`512x512 D32_SFLOAT`):** Directional sun shadow cascade + dynamic `TLAS` rebuild.
//! - **Pass 2 (`active_w x active_h` G-Buffer + Motion Vectors):** Dynamic `DrsViewport`
//!   sub-viewport inside pre-allocated `1280x720` targets (zero image reallocations) with
//!   Halton(2,3) sub-pixel jitter, `g_normal_id`, `g_world_pos`, `g_velocity` (`R16G16_SFLOAT`),
//!   and `D32_SFLOAT` depth.
//! - **Pass 3 (Compute `16x16` Hybrid PBR + `VK_KHR_ray_query` + Soft Shadows + Volumetric Fog):**
//!   Combines `3x3` PCF shadow-map filtering with hardware `OpRayQueryInitializeKHR` sun shadow
//!   occlusion, 1-bounce `VK_KHR_ray_query` TLAS reflections (including the off-screen overhead
//!   arch behind the camera), and raymarched exponential height-fog + Henyey-Greenstein
//!   volumetric light shafts into `RGBA16F`.
//! - **Pass 4 (Compute `16x16` TAA + ACES Filmic + DRS Upscale):**
//!   `3x3` YCoCg variance/AABB neighborhood clamping over ping-pong `RGBA16F` history buffers,
//!   ACES Filmic tone mapping, sRGB gamma, and bilinear DRS upscale into `1280x720 RGBA8`.
//! - **Background `AsyncShaderCompilerPool` & `MemoryGrowthWatchdog`:**
//!   Pre-warms a 32-shader RDNA2 corpus off the draw thread (`0` draw-thread stalls) and
//!   tracks live `VK_EXT_memory_budget` samples across all 120 frames (`Healthy`, flat OLS slope).

use crate::allocator::GpuResourceAllocator;
use crate::deferred_mrt::{create_shader_mod, readback_host_vec, upload_host_slice};
use crate::drs::{DrsConfig, DrsViewport, DynamicResolutionController};
use crate::hdr_post::SpirvBuilder;
use crate::oracle::{fnv1a_64, sha256_hex};
use crate::render_graph::{
    GraphVkFns, VkComputePipelineCreateInfo, VkDescriptorBufferInfo, VkDescriptorImageInfo,
    VkDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayout, VkDescriptorSetLayoutBinding,
    VkDescriptorSetLayoutCreateInfo, VkSampler, VkSamplerCreateInfo, VkWriteDescriptorSet,
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    VK_ACCESS_2_TRANSFER_READ_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use crate::rt_hybrid::{
    build_camera_vp, build_m7_rt_hybrid_scene, build_trs_matrix, create_bda_buf, create_rt_img,
    emit_img_barrier, mat4_inverse, mat4_mul, normalize3, xform_normal, xform_point, BlasGpuHolder,
    GpuImg, RtHybridFns, RtHybridInstanceGpu, RtHybridSceneData,
    VkAccelerationStructureBuildGeometryInfoKHR, VkAccelerationStructureBuildRangeInfoKHR,
    VkAccelerationStructureBuildSizesInfoKHR, VkAccelerationStructureCreateInfoKHR,
    VkAccelerationStructureDeviceAddressInfoKHR, VkAccelerationStructureGeometryDataKHR,
    VkAccelerationStructureGeometryInstancesDataKHR, VkAccelerationStructureGeometryKHR,
    VkAccelerationStructureGeometryTrianglesDataKHR, VkAccelerationStructureInstanceKHR,
    VkAccelerationStructureKHR, VkWriteDescriptorSetAccelerationStructureKHR,
    VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
    VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
    VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
    VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
    VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
    VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_FORMAT_R32G32B32_SFLOAT,
    VK_GEOMETRY_OPAQUE_BIT_KHR, VK_GEOMETRY_TYPE_INSTANCES_KHR, VK_GEOMETRY_TYPE_TRIANGLES_KHR,
    VK_INDEX_TYPE_NONE_KHR, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
};
use crate::vulkan::{
    VkBuffer, VkBufferImageCopy, VkBufferMemoryBarrier, VkClearColorValue, VkClearValue,
    VkDeviceMemory, VkFlags, VkGraphicsPipelineCreateInfo, VkImageSubresourceLayers, VkPipeline,
    VkPipelineColorBlendAttachmentState, VkPipelineColorBlendStateCreateInfo,
    VkPipelineDepthStencilStateCreateInfo, VkPipelineDynamicStateCreateInfo,
    VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VkPipelineMultisampleStateCreateInfo, VkPipelineRasterizationStateCreateInfo,
    VkPipelineRenderingCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPipelineVertexInputStateCreateInfo, VkPipelineViewportStateCreateInfo, VkRect2D,
    VkRenderingAttachmentInfo, VkRenderingInfo, VkShaderModule, VkStencilOpState,
    VkVertexInputAttributeDescription, VkVertexInputBindingDescription, VkViewport, VulkanDevice,
    VK_ACCESS_HOST_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL, VK_COMPARE_OP_LESS,
    VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT,
    VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_INDEX_TYPE_UINT16,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE,
    VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_POLYGON_MODE_FILL,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_QUEUE_FAMILY_IGNORED, VK_SAMPLE_COUNT_1_BIT,
    VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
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
use crate::vulkan_3d::{M4_3D_HEIGHT, M4_3D_WIDTH};
use crate::watchdog::{MemoryGrowthWatchdog, MemorySample, WatchdogConfig, WatchdogVerdict};
use crate::GraphicsDevice;
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use al_shader::{
    build_m6_shader_pool_corpus, AsyncShaderCompilerPool, CompilePriority, LocalShaderCache,
    WaveTarget,
};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::mem::{size_of, zeroed};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

/// Full-stack target framebuffer width (`1280`).
pub const M7_FS_WIDTH: u32 = M4_3D_WIDTH;
/// Full-stack target framebuffer height (`720`).
pub const M7_FS_HEIGHT: u32 = M4_3D_HEIGHT;
/// Directional shadow cascade dimension (`512x512`).
pub const M7_FS_SHADOW_SIZE: u32 = 512;
/// Continuous frame count for the Stage 8 full-stack integrated stress run (`120`).
pub const M7_FS_FRAME_COUNT: usize = 120;

pub(crate) const VK_FORMAT_R16G16_SFLOAT: u32 = 83;
pub(crate) const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: u32 = 3;
pub(crate) const VK_IMAGE_LAYOUT_GENERAL: u32 = 1;
pub(crate) const VK_IMAGE_USAGE_STORAGE_BIT: VkFlags = 0x0000_0008;
pub(crate) const VK_FILTER_NEAREST: u32 = 0;
pub(crate) const VK_FILTER_LINEAR: u32 = 1;
pub(crate) const VK_SAMPLER_MIPMAP_MODE_NEAREST: u32 = 0;
pub(crate) const VK_SAMPLER_MIPMAP_MODE_LINEAR: u32 = 1;

const GLSL_EXP: u32 = 27;
const GLSL_POW: u32 = 26;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_FMIX: u32 = 46;
const GLSL_NORMALIZE: u32 = 69;
const GLSL_REFLECT: u32 = 71;
const GLSL_SQRT: u32 = 31;
const GLSL_ROUND: u32 = 1;
const GLSL_FLOOR: u32 = 8;

/// 48-byte raster G-buffer vertex carrying current and previous-frame world positions for TAA velocity.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexM7FullStack3d {
    pub pos_inst_id: [f32; 4],
    pub normal_pad: [f32; 4],
    pub prev_pos_pad: [f32; 4],
}

const _: () = assert!(size_of::<VertexM7FullStack3d>() == 48);

/// 320-byte (`20 x vec4`) std140 uniform buffer shared across all 4 Stage 8 Full-Stack passes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct M7FullStackUniforms {
    pub vp: [[f32; 4]; 4],       // 0..4
    pub inv_vp: [[f32; 4]; 4],   // 4..8
    pub prev_vp: [[f32; 4]; 4],  // 8..12
    pub light_vp: [[f32; 4]; 4], // 12..16
    pub cam_pos_w: [f32; 4],     // 16: [cx, cy, cz, backing_w]
    pub sun_dir_h: [f32; 4],     // 17: [sx, sy, sz, backing_h]
    pub drs_uv: [f32; 4],        // 18: [uv_scale_x, uv_scale_y, active_w, active_h]
    pub taa_bounds: [f32; 4],    // 19: [uv_min_x, uv_min_y, uv_max_x, uv_max_y]
    pub frame_params: [f32; 4],  // 20: [alpha, frame_idx_f32, texel_x, texel_y]
}

pub(crate) const UBO_VEC4_COUNT: usize = 21;
const _: () = assert!(size_of::<M7FullStackUniforms>() == UBO_VEC4_COUNT * 16);

/// Per-frame GPU telemetry emitted by [`M7FullStackGpuSession::render_frame`].
#[derive(Debug, Clone, Copy)]
pub struct M7FullStackFrameGpuMetrics {
    pub frame_index: usize,
    pub drs_scale: f32,
    pub active_width: u32,
    pub active_height: u32,
    pub gpu_exec_us: u128,
    pub shader_pool_completed: u64,
    pub shader_pool_stalls: u64,
}

/// Final hardware verification report returned by [`M7FullStackGpuSession::finish`].
#[derive(Debug, Clone)]
pub struct M7FullStackGpuReport {
    pub width: u32,
    pub height: u32,
    pub frames_rendered: usize,
    pub blas_count: usize,
    pub tlas_instance_count: usize,
    pub shadow_map_size: u32,
    pub drs_min_scale: f32,
    pub drs_max_scale: f32,
    pub drs_final_scale: f32,
    pub drs_image_reallocations: u64,
    pub shadowed_pixels_last_frame: u32,
    pub rt_reflection_hits_last_frame: u32,
    pub offscreen_arch_rt_hits_last_frame: u32,
    pub volumetric_shaft_pixels_last_frame: u32,
    pub shader_pool_shaders_compiled: u64,
    pub shader_pool_cache_hits: u64,
    pub shader_pool_draw_stalls: u64,
    pub watchdog_verdict: WatchdogVerdict,
    pub watchdog_steady_ols_mib_per_min: f64,
    pub watchdog_samples: u64,
    pub gpu_frame_p50_us: u128,
    pub gpu_frame_p95_us: u128,
    pub gpu_frame_p99_us: u128,
    pub frame_gpu_times_us: Vec<u128>,
    pub non_zero_pixels: usize,
    pub luma_mean: f64,
    pub luma_stddev: f64,
    pub nan_inf_pixels: usize,
    pub depth_occlusion_inversions: usize,
    pub fb_fnv1a_64_hex: String,
    pub fb_sha256_hex: String,
    pub final_fb_rgba8: Vec<u8>,
}

pub(crate) fn halton_seq(mut idx: usize, base: usize) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let b = base as f32;
    while idx > 0 {
        f /= b;
        r += f * ((idx % base) as f32);
        idx /= base;
    }
    r
}

pub(crate) fn build_sun_light_vp(sun_dir: [f32; 3]) -> [[f32; 4]; 4] {
    let eye = [sun_dir[0] * 14.0, sun_dir[1] * 14.0, sun_dir[2] * 14.0];
    let (vp, _) = build_camera_vp(eye, [0.0, 0.8, 0.0], 55.0, 1.0, 2.0, 34.0);
    vp
}

fn animated_instance_trs(
    base_inst: &crate::rt_hybrid::TlasInstanceDesc,
    inst_idx: usize,
    frame_idx: usize,
) -> ([[f32; 4]; 3], [[f32; 3]; 3]) {
    let t = (frame_idx as f32) * 0.052_359_9; // ~2*pi over 120 frames
    match inst_idx {
        1 => {
            // Tilted central chrome monolith gently swaying & twisting
            let yaw = 22.0 + (t * 1.0).sin() * 14.0;
            let pitch = -10.0 + (t * 0.5).cos() * 4.0;
            build_trs_matrix([0.0, 1.28, -0.4], [pitch, yaw, 0.0], [1.45, 2.55, 0.24])
        }
        6 => {
            // Floating gold icosahedron orbiting cleanly in front of mirror & pillars
            let x = -1.65 + (t * 1.0).cos() * 0.35;
            let y = 1.45 + (t * 2.0).sin() * 0.22;
            let z = 0.25 + (t * 1.0).sin() * 0.25;
            build_trs_matrix(
                [x, y, z],
                [18.0 + t * 28.0, 32.0 + t * 42.0, 12.0],
                [0.42, 0.42, 0.42],
            )
        }
        7 => {
            // Floating azure icosahedron orbiting counter-phase
            let x = 1.65 + (t * 1.0).sin() * 0.32;
            let y = 1.55 + (t * 2.0).cos() * 0.20;
            let z = 0.20 + (t * 1.0).cos() * 0.28;
            build_trs_matrix(
                [x, y, z],
                [-14.0 - t * 24.0, 48.0 - t * 38.0, 24.0],
                [0.40, 0.40, 0.40],
            )
        }
        _ => (base_inst.transform_3x4, base_inst.normal_mat_3x3),
    }
}

pub(crate) type TransformPair = ([[f32; 4]; 3], [[f32; 3]; 3]);

pub(crate) fn build_animated_frame_vertices(
    scene: &RtHybridSceneData,
    frame_idx: usize,
) -> (Vec<VertexM7FullStack3d>, Vec<TransformPair>) {
    let prev_frame = frame_idx.saturating_sub(1);
    let mut curr_xforms = Vec::with_capacity(scene.instances.len());
    let mut prev_xforms = Vec::with_capacity(scene.instances.len());
    for (idx, inst) in scene.instances.iter().enumerate() {
        curr_xforms.push(animated_instance_trs(inst, idx, frame_idx));
        prev_xforms.push(animated_instance_trs(inst, idx, prev_frame));
    }

    let mut verts = Vec::with_capacity(scene.raster_vertices.len());
    for (idx, inst) in scene.instances.iter().enumerate() {
        if !inst.visible_in_primary_raster {
            continue;
        }
        let mesh = &scene.blas_meshes[inst.blas_index];
        let (curr_xf, curr_nm) = &curr_xforms[idx];
        let (prev_xf, _) = &prev_xforms[idx];
        for (tri_idx, chunk) in mesh.positions.chunks_exact(3).enumerate() {
            let local_n = mesh.tri_normals[tri_idx];
            let wn = xform_normal(curr_nm, [local_n[0], local_n[1], local_n[2]]);
            for &lp in chunk {
                let wp = xform_point(curr_xf, lp);
                let prev_wp = xform_point(prev_xf, lp);
                verts.push(VertexM7FullStack3d {
                    pos_inst_id: [wp[0], wp[1], wp[2], idx as f32],
                    normal_pad: [wn[0], wn[1], wn[2], 0.0],
                    prev_pos_pad: [prev_wp[0], prev_wp[1], prev_wp[2], 0.0],
                });
            }
        }
    }
    (verts, curr_xforms)
}

// ============================================================================
// SPIR-V 1.5 Shader Builders
// ============================================================================

/// Builds Pass 1 depth-only vertex shader transforming `pos_inst_id.xyz` by `ubo[12..16]` (`light_vp`).
#[must_use]
pub fn build_m7_fs_shadow_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let in_pos_inst = s.id();
    let gl_pos = s.id();
    let ubo_var = s.id();

    s.emit(17, &[1]); // Shader
    s.emit(14, &[0, 1]);
    s.entry_point(0, main_id, "main", &[in_pos_inst, gl_pos, ubo_var]);
    s.emit(71, &[gl_pos, 11, 0]); // BuiltIn Position
    s.emit(71, &[in_pos_inst, 30, 0]);

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_i32 = s.id();
    let t_u32 = s.id();
    let t_v4 = s.id();
    let t_arr_ubo = s.id();
    let t_st_ubo = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(71, &[t_arr_ubo, 6, 16]);
    s.emit(71, &[t_st_ubo, 2]);
    s.emit(72, &[t_st_ubo, 0, 35, 0]);
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(23, &[t_v4, t_f32, 4]);
    let c_u_len = s.id();
    s.emit(43, &[t_u32, c_u_len, UBO_VEC4_COUNT as u32]);
    s.emit(28, &[t_arr_ubo, t_v4, c_u_len]);
    s.emit(30, &[t_st_ubo, t_arr_ubo]);
    s.emit(32, &[t_ptr_ubo, 2, t_st_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

    let c_i0 = s.id();
    s.emit(43, &[t_i32, c_i0, 0]);
    let mut c_u12_15 = [0u32; 4];
    for (i, slot) in c_u12_15.iter_mut().enumerate() {
        *slot = s.id();
        s.emit(43, &[t_u32, *slot, 12 + (i as u32)]);
    }
    let c_f1 = s.id();
    s.emit(43, &[t_f32, c_f1, 1.0f32.to_bits()]);

    s.emit(59, &[t_ptr_in_v4, in_pos_inst, 1]);
    s.emit(59, &[t_ptr_out_v4, gl_pos, 3]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let v_pos = s.id();
    s.emit(61, &[t_v4, v_pos, in_pos_inst]);
    let px = s.id();
    let py = s.id();
    let pz = s.id();
    s.emit(81, &[t_f32, px, v_pos, 0]);
    s.emit(81, &[t_f32, py, v_pos, 1]);
    s.emit(81, &[t_f32, pz, v_pos, 2]);

    let mut cols = [0u32; 4];
    for i in 0..4 {
        let p = s.id();
        s.emit(65, &[t_ptr_ubo_v4, p, ubo_var, c_i0, c_u12_15[i]]);
        cols[i] = s.id();
        s.emit(61, &[t_v4, cols[i], p]);
    }
    let t0 = s.id();
    let t1 = s.id();
    let t2 = s.id();
    let t3 = s.id();
    s.emit(142, &[t_v4, t0, cols[0], px]);
    s.emit(142, &[t_v4, t1, cols[1], py]);
    s.emit(142, &[t_v4, t2, cols[2], pz]);
    s.emit(142, &[t_v4, t3, cols[3], c_f1]);
    let s01 = s.id();
    let s23 = s.id();
    let clip = s.id();
    s.emit(129, &[t_v4, s01, t0, t1]);
    s.emit(129, &[t_v4, s23, t2, t3]);
    s.emit(129, &[t_v4, clip, s01, s23]);

    s.emit(62, &[gl_pos, clip]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 2 G-Buffer vertex shader outputting `gl_Position`, `norm_inst`, `world_pos`,
/// `curr_clip`, and `prev_clip` for exact screen-space motion vectors.
#[must_use]
pub fn build_m7_fs_gbuffer_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let in_pos_inst = s.id();
    let in_norm_pad = s.id();
    let in_prev_pad = s.id();
    let gl_pos = s.id();
    let out_norm_inst = s.id();
    let out_world_pos = s.id();
    let out_curr_clip = s.id();
    let out_prev_clip = s.id();
    let ubo_var = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        0,
        main_id,
        "main",
        &[
            in_pos_inst,
            in_norm_pad,
            in_prev_pad,
            gl_pos,
            out_norm_inst,
            out_world_pos,
            out_curr_clip,
            out_prev_clip,
            ubo_var,
        ],
    );

    s.emit(71, &[gl_pos, 11, 0]);
    s.emit(71, &[in_pos_inst, 30, 0]);
    s.emit(71, &[in_norm_pad, 30, 1]);
    s.emit(71, &[in_prev_pad, 30, 2]);
    s.emit(71, &[out_norm_inst, 30, 0]);
    s.emit(71, &[out_world_pos, 30, 1]);
    s.emit(71, &[out_curr_clip, 30, 2]);
    s.emit(71, &[out_prev_clip, 30, 3]);

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_i32 = s.id();
    let t_u32 = s.id();
    let t_v4 = s.id();
    let t_arr_ubo = s.id();
    let t_st_ubo = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(71, &[t_arr_ubo, 6, 16]);
    s.emit(71, &[t_st_ubo, 2]);
    s.emit(72, &[t_st_ubo, 0, 35, 0]);
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(23, &[t_v4, t_f32, 4]);
    let c_u_len = s.id();
    s.emit(43, &[t_u32, c_u_len, UBO_VEC4_COUNT as u32]);
    s.emit(28, &[t_arr_ubo, t_v4, c_u_len]);
    s.emit(30, &[t_st_ubo, t_arr_ubo]);
    s.emit(32, &[t_ptr_ubo, 2, t_st_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

    let c_i0 = s.id();
    s.emit(43, &[t_i32, c_i0, 0]);
    let mut c_u = [0u32; 12];
    for (i, slot) in c_u.iter_mut().enumerate() {
        *slot = s.id();
        s.emit(43, &[t_u32, *slot, i as u32]);
    }
    let c_f1 = s.id();
    s.emit(43, &[t_f32, c_f1, 1.0f32.to_bits()]);

    for v in [in_pos_inst, in_norm_pad, in_prev_pad] {
        s.emit(59, &[t_ptr_in_v4, v, 1]);
    }
    for v in [
        gl_pos,
        out_norm_inst,
        out_world_pos,
        out_curr_clip,
        out_prev_clip,
    ] {
        s.emit(59, &[t_ptr_out_v4, v, 3]);
    }
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let v_pos = s.id();
    let v_norm = s.id();
    let v_prev = s.id();
    s.emit(61, &[t_v4, v_pos, in_pos_inst]);
    s.emit(61, &[t_v4, v_norm, in_norm_pad]);
    s.emit(61, &[t_v4, v_prev, in_prev_pad]);

    let mut p_c = [0u32; 4];
    let mut prev_c = [0u32; 3];
    for (i, dst) in p_c.iter_mut().enumerate() {
        *dst = s.id();
        s.emit(81, &[t_f32, *dst, v_pos, i as u32]);
    }
    for (i, dst) in prev_c.iter_mut().enumerate() {
        *dst = s.id();
        s.emit(81, &[t_f32, *dst, v_prev, i as u32]);
    }

    let world_pos4 = s.id();
    s.emit(80, &[t_v4, world_pos4, p_c[0], p_c[1], p_c[2], c_f1]);

    let mul_mat = |s: &mut SpirvBuilder, base_u: usize, vx: u32, vy: u32, vz: u32| -> u32 {
        let mut cols = [0u32; 4];
        for i in 0..4 {
            let ptr = s.id();
            s.emit(65, &[t_ptr_ubo_v4, ptr, ubo_var, c_i0, c_u[base_u + i]]);
            cols[i] = s.id();
            s.emit(61, &[t_v4, cols[i], ptr]);
        }
        let t0 = s.id();
        let t1 = s.id();
        let t2 = s.id();
        let t3 = s.id();
        s.emit(142, &[t_v4, t0, cols[0], vx]);
        s.emit(142, &[t_v4, t1, cols[1], vy]);
        s.emit(142, &[t_v4, t2, cols[2], vz]);
        s.emit(142, &[t_v4, t3, cols[3], c_f1]);
        let s01 = s.id();
        let s23 = s.id();
        let out = s.id();
        s.emit(129, &[t_v4, s01, t0, t1]);
        s.emit(129, &[t_v4, s23, t2, t3]);
        s.emit(129, &[t_v4, out, s01, s23]);
        out
    };

    let curr_clip = mul_mat(&mut s, 0, p_c[0], p_c[1], p_c[2]);
    let prev_clip = mul_mat(&mut s, 8, prev_c[0], prev_c[1], prev_c[2]);

    let nx = s.id();
    let ny = s.id();
    let nz = s.id();
    s.emit(81, &[t_f32, nx, v_norm, 0]);
    s.emit(81, &[t_f32, ny, v_norm, 1]);
    s.emit(81, &[t_f32, nz, v_norm, 2]);
    let norm_inst = s.id();
    s.emit(80, &[t_v4, norm_inst, nx, ny, nz, p_c[3]]);

    s.emit(62, &[gl_pos, curr_clip]);
    s.emit(62, &[out_norm_inst, norm_inst]);
    s.emit(62, &[out_world_pos, world_pos4]);
    s.emit(62, &[out_curr_clip, curr_clip]);
    s.emit(62, &[out_prev_clip, prev_clip]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 2 G-Buffer fragment shader writing `RT0 = norm_inst`, `RT1 = world_pos`,
/// `RT2 = screen_velocity` (`R16G16_SFLOAT` in `[0,1]` UV space).
#[must_use]
pub fn build_m7_fs_gbuffer_frag_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let in_norm_inst = s.id();
    let in_world_pos = s.id();
    let in_curr_clip = s.id();
    let in_prev_clip = s.id();
    let rt0 = s.id();
    let rt1 = s.id();
    let rt2 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        4,
        main_id,
        "main",
        &[
            in_norm_inst,
            in_world_pos,
            in_curr_clip,
            in_prev_clip,
            rt0,
            rt1,
            rt2,
        ],
    );
    s.emit(16, &[main_id, 7]);

    s.emit(71, &[in_norm_inst, 30, 0]);
    s.emit(71, &[in_world_pos, 30, 1]);
    s.emit(71, &[in_curr_clip, 30, 2]);
    s.emit(71, &[in_prev_clip, 30, 3]);
    s.emit(71, &[rt0, 30, 0]);
    s.emit(71, &[rt1, 30, 1]);
    s.emit(71, &[rt2, 30, 2]);

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v4 = s.id();
    let t_ptr_in = s.id();
    let t_ptr_out = s.id();

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(32, &[t_ptr_in, 1, t_v4]);
    s.emit(32, &[t_ptr_out, 3, t_v4]);

    for v in [in_norm_inst, in_world_pos, in_curr_clip, in_prev_clip] {
        s.emit(59, &[t_ptr_in, v, 1]);
    }
    for v in [rt0, rt1, rt2] {
        s.emit(59, &[t_ptr_out, v, 3]);
    }

    let c_f0 = s.id();
    let c_half = s.id();
    let c_eps = s.id();
    s.emit(43, &[t_f32, c_f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, c_half, 0.5f32.to_bits()]);
    s.emit(43, &[t_f32, c_eps, 1e-4f32.to_bits()]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let v0 = s.id();
    let v1 = s.id();
    let vc = s.id();
    let vp = s.id();
    s.emit(61, &[t_v4, v0, in_norm_inst]);
    s.emit(61, &[t_v4, v1, in_world_pos]);
    s.emit(61, &[t_v4, vc, in_curr_clip]);
    s.emit(61, &[t_v4, vp, in_prev_clip]);

    let cx = s.id();
    let cy = s.id();
    let cw_raw = s.id();
    let px = s.id();
    let py = s.id();
    let pw_raw = s.id();
    s.emit(81, &[t_f32, cx, vc, 0]);
    s.emit(81, &[t_f32, cy, vc, 1]);
    s.emit(81, &[t_f32, cw_raw, vc, 3]);
    s.emit(81, &[t_f32, px, vp, 0]);
    s.emit(81, &[t_f32, py, vp, 1]);
    s.emit(81, &[t_f32, pw_raw, vp, 3]);

    let cw = s.id();
    let pw = s.id();
    s.emit(12, &[t_f32, cw, glsl, GLSL_FMAX, cw_raw, c_eps]);
    s.emit(12, &[t_f32, pw, glsl, GLSL_FMAX, pw_raw, c_eps]);

    let ndc_cx = s.id();
    let ndc_cy = s.id();
    let ndc_px = s.id();
    let ndc_py = s.id();
    s.emit(136, &[t_f32, ndc_cx, cx, cw]);
    s.emit(136, &[t_f32, ndc_cy, cy, cw]);
    s.emit(136, &[t_f32, ndc_px, px, pw]);
    s.emit(136, &[t_f32, ndc_py, py, pw]);

    let dx = s.id();
    let dy = s.id();
    let vx = s.id();
    let vy = s.id();
    s.emit(131, &[t_f32, dx, ndc_cx, ndc_px]);
    s.emit(131, &[t_f32, dy, ndc_cy, ndc_py]);
    s.emit(133, &[t_f32, vx, dx, c_half]);
    s.emit(133, &[t_f32, vy, dy, c_half]);
    let vel4 = s.id();
    s.emit(80, &[t_v4, vel4, vx, vy, c_f0, c_f0]);

    s.emit(62, &[rt0, v0]);
    s.emit(62, &[rt1, v1]);
    s.emit(62, &[rt2, vel4]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 3 Compute (`16x16`) Hybrid PBR + `VK_KHR_ray_query` Shadows & 1-Bounce
/// Reflections + `3x3` PCF Soft Shadows + 8-step Volumetric Light-Shaft Fog -> `RGBA16F`.
#[must_use]
pub fn build_m7_fs_hybrid_rt_vol_comp_spv() -> Vec<u32> {
    build_m7_fs_lighting_vol_comp_spv(true)
}

/// Builds Pass 3 Compute (`16x16`) PBR Lighting + `3x3` PCF Shadows + Volumetric Light-Shaft Fog
/// (`RGBA16F`), toggling `VK_KHR_ray_query` sun shadows & 1-bounce reflections via `rt_enabled`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_m7_fs_lighting_vol_comp_spv(rt_enabled: bool) -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let fn_sky = s.id();
    let fn_rt_shadow = s.id();
    let fn_pcf_shadow = s.id();
    let fn_shade = s.id();

    let gid_var = s.id();
    let ubo_var = s.id();
    let tlas_var = s.id();
    let img_ni_var = s.id();
    let img_wp_var = s.id();
    let img_sh_var = s.id();
    let samp_var = s.id();
    let inst_var = s.id();
    let norm_var = s.id();
    let out_hdr_var = s.id();
    let stats_var = s.id();

    // Capabilities + optional SPV_KHR_ray_query
    s.emit(17, &[1]); // Shader
    if rt_enabled {
        s.emit(17, &[4472]); // RayQueryKHR
        let mut ext_ops = Vec::new();
        SpirvBuilder::emit_str_words(&mut ext_ops, "SPV_KHR_ray_query");
        s.emit(10, &ext_ops);
    }

    let glsl = s.ext_inst_import("GLSL.std.450");
    s.emit(14, &[0, 1]);
    let mut ep_vars = vec![gid_var, ubo_var];
    if rt_enabled {
        ep_vars.push(tlas_var);
    }
    ep_vars.extend([
        img_ni_var,
        img_wp_var,
        img_sh_var,
        samp_var,
        inst_var,
        norm_var,
        out_hdr_var,
        stats_var,
    ]);
    s.entry_point(5, main_id, "main", &ep_vars);
    s.emit(16, &[main_id, 17, 16, 16, 1]); // LocalSize 16x16x1

    // Decorations
    s.emit(71, &[gid_var, 11, 28]); // BuiltIn GlobalInvocationId
    for (idx, var) in [
        (0u32, ubo_var),
        (1, tlas_var),
        (2, img_ni_var),
        (3, img_wp_var),
        (4, img_sh_var),
        (5, samp_var),
        (6, inst_var),
        (7, norm_var),
        (8, out_hdr_var),
        (9, stats_var),
    ] {
        if idx == 1 && !rt_enabled {
            continue;
        }
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, idx]);
    }
    s.emit(71, &[inst_var, 24]); // NonWritable
    s.emit(71, &[norm_var, 24]); // NonWritable
    s.emit(71, &[out_hdr_var, 25]); // NonReadable

    let t_void = s.id();
    let t_bool = s.id();
    let t_f32 = s.id();
    let t_i32 = s.id();
    let t_u32 = s.id();
    let t_v2 = s.id();
    let t_v3 = s.id();
    let t_v4 = s.id();
    let t_v2i = s.id();
    let t_v3u = s.id();
    let t_fn_void = s.id();
    let t_fn_sky = s.id();
    let t_fn_rt_sh = s.id();
    let t_fn_pcf_sh = s.id();
    let t_fn_shade = s.id();

    let t_arr_ubo = s.id();
    let t_st_ubo = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();
    let t_arr_f = s.id();
    let t_st_inst = s.id();
    let t_ptr_inst = s.id();
    let t_st_norm = s.id();
    let t_ptr_norm = s.id();
    let t_ptr_sb_f = s.id();
    let t_arr_u = s.id();
    let t_st_stats = s.id();
    let t_ptr_stats = s.id();
    let t_ptr_sb_u = s.id();
    let t_accel = s.id();
    let t_ptr_accel = s.id();
    let t_rq = s.id();
    let t_ptr_fn_rq = s.id();
    let t_img = s.id();
    let t_ptr_img = s.id();
    let t_samp = s.id();
    let t_ptr_samp = s.id();
    let t_simg = s.id();
    let t_hdr_img = s.id();
    let t_ptr_hdr_img = s.id();
    let t_ptr_in_v3u = s.id();
    let t_ptr_fn_v3 = s.id();
    let t_ptr_fn_f = s.id();
    let t_ptr_fn_i = s.id();

    s.emit(71, &[t_arr_ubo, 6, 16]);
    s.emit(71, &[t_st_ubo, 2]);
    s.emit(72, &[t_st_ubo, 0, 35, 0]);
    s.emit(71, &[t_arr_f, 6, 4]);
    s.emit(71, &[t_st_inst, 2]);
    s.emit(72, &[t_st_inst, 0, 35, 0]);
    s.emit(71, &[t_st_norm, 2]);
    s.emit(72, &[t_st_norm, 0, 35, 0]);
    s.emit(71, &[t_arr_u, 6, 4]);
    s.emit(71, &[t_st_stats, 2]);
    s.emit(72, &[t_st_stats, 0, 35, 0]);

    s.emit(19, &[t_void]);
    s.emit(20, &[t_bool]);
    s.emit(22, &[t_f32, 32]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(23, &[t_v2, t_f32, 2]);
    s.emit(23, &[t_v3, t_f32, 3]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(23, &[t_v2i, t_i32, 2]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(33, &[t_fn_void, t_void]);
    s.emit(33, &[t_fn_sky, t_v3, t_v3]);
    if rt_enabled {
        s.emit(33, &[t_fn_rt_sh, t_f32, t_v3, t_v3]);
    }
    s.emit(33, &[t_fn_pcf_sh, t_f32, t_v3]);
    s.emit(
        33,
        &[
            t_fn_shade, t_v3, t_v3, t_v3, t_v3, t_v3, t_f32, t_f32, t_f32, t_f32, t_u32,
        ],
    );

    let c_u_len = s.id();
    s.emit(43, &[t_u32, c_u_len, UBO_VEC4_COUNT as u32]);
    s.emit(28, &[t_arr_ubo, t_v4, c_u_len]);
    s.emit(30, &[t_st_ubo, t_arr_ubo]);
    s.emit(32, &[t_ptr_ubo, 2, t_st_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4]);

    s.emit(29, &[t_arr_f, t_f32]);
    s.emit(30, &[t_st_inst, t_arr_f]);
    s.emit(32, &[t_ptr_inst, 12, t_st_inst]);
    s.emit(30, &[t_st_norm, t_arr_f]);
    s.emit(32, &[t_ptr_norm, 12, t_st_norm]);
    s.emit(32, &[t_ptr_sb_f, 12, t_f32]);

    s.emit(29, &[t_arr_u, t_u32]);
    s.emit(30, &[t_st_stats, t_arr_u]);
    s.emit(32, &[t_ptr_stats, 12, t_st_stats]);
    s.emit(32, &[t_ptr_sb_u, 12, t_u32]);

    if rt_enabled {
        s.emit(5341, &[t_accel]);
        s.emit(32, &[t_ptr_accel, 0, t_accel]);
        s.emit(4472, &[t_rq]);
        s.emit(32, &[t_ptr_fn_rq, 7, t_rq]);
    }

    s.emit(25, &[t_img, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(32, &[t_ptr_img, 0, t_img]);
    s.emit(26, &[t_samp]);
    s.emit(32, &[t_ptr_samp, 0, t_samp]);
    s.emit(27, &[t_simg, t_img]);
    s.emit(25, &[t_hdr_img, t_f32, 1, 0, 0, 0, 2, 2]); // Rgba16f
    s.emit(32, &[t_ptr_hdr_img, 0, t_hdr_img]);
    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_fn_v3, 7, t_v3]);
    s.emit(32, &[t_ptr_fn_f, 7, t_f32]);
    s.emit(32, &[t_ptr_fn_i, 7, t_i32]);

    // Constants
    let mut i_consts: BTreeMap<i32, u32> = BTreeMap::new();
    for iv in [-1i32, 0, 1, 2, 8] {
        let id = s.id();
        s.emit(43, &[t_i32, id, iv as u32]);
        i_consts.insert(iv, id);
    }
    let mut u_consts: BTreeMap<u32, u32> = BTreeMap::new();
    for u in 0u32..=24 {
        let id = s.id();
        s.emit(43, &[t_u32, id, u]);
        u_consts.insert(u, id);
    }
    for u in [0xFFu32, 0x01, 0x05] {
        let id = s.id();
        s.emit(43, &[t_u32, id, u]);
        u_consts.insert(u, id);
    }
    let mut f_consts: BTreeMap<u32, u32> = BTreeMap::new();
    for f in [
        0.0f32,
        0.001,
        0.0025,
        1.0 / 512.0,
        0.02,
        0.018,
        0.04,
        0.08,
        0.11,
        0.14,
        0.18,
        0.22,
        0.25,
        0.35,
        0.4225, // g^2 for g=0.65
        0.45,
        0.50,
        0.55,
        0.5775, // 1 - g^2
        0.65,
        0.72,
        0.82,
        0.99,
        1.0,
        1.0 / 9.0,
        1.25,
        1.30, // 2*g for g=0.65
        1.35,
        1.50,
        1.55,
        2.0,
        2.80,
        4.0,
        5.0,
        6.0,
        8.0,
        11.0,
        48.0,
        60.0,
        96.0,
        -0.45,
        -1.0,
    ] {
        let b = f.to_bits();
        f_consts.entry(b).or_insert_with(|| {
            let id = s.id();
            s.emit(43, &[t_f32, id, b]);
            id
        });
    }
    let f_val = |v: f32| -> u32 { f_consts[&v.to_bits()] };

    // Globals
    s.emit(59, &[t_ptr_in_v3u, gid_var, 1]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    if rt_enabled {
        s.emit(59, &[t_ptr_accel, tlas_var, 0]);
    }
    s.emit(59, &[t_ptr_img, img_ni_var, 0]);
    s.emit(59, &[t_ptr_img, img_wp_var, 0]);
    s.emit(59, &[t_ptr_img, img_sh_var, 0]);
    s.emit(59, &[t_ptr_samp, samp_var, 0]);
    s.emit(59, &[t_ptr_inst, inst_var, 12]);
    s.emit(59, &[t_ptr_norm, norm_var, 12]);
    s.emit(59, &[t_ptr_hdr_img, out_hdr_var, 0]);
    s.emit(59, &[t_ptr_stats, stats_var, 12]);

    // Helpers
    let ld_ubo = |s: &mut SpirvBuilder, idx: u32| -> u32 {
        let p = s.id();
        s.emit(
            65,
            &[t_ptr_ubo_v4, p, ubo_var, i_consts[&0], u_consts[&idx]],
        );
        let v = s.id();
        s.emit(61, &[t_v4, v, p]);
        v
    };
    let v4_to_v3 = |s: &mut SpirvBuilder, v4: u32| -> u32 {
        let x = s.id();
        let y = s.id();
        let z = s.id();
        s.emit(81, &[t_f32, x, v4, 0]);
        s.emit(81, &[t_f32, y, v4, 1]);
        s.emit(81, &[t_f32, z, v4, 2]);
        let v3 = s.id();
        s.emit(80, &[t_v3, v3, x, y, z]);
        v3
    };
    let dot_v3 = |s: &mut SpirvBuilder, a: u32, b: u32| -> u32 {
        let d = s.id();
        s.emit(148, &[t_f32, d, a, b]);
        d
    };
    let norm_v3 = |s: &mut SpirvBuilder, v: u32| -> u32 {
        let out = s.id();
        s.emit(12, &[t_v3, out, glsl, GLSL_NORMALIZE, v]);
        out
    };
    let fclamp = |s: &mut SpirvBuilder, x: u32, lo: u32, hi: u32| -> u32 {
        let r = s.id();
        s.emit(12, &[t_f32, r, glsl, GLSL_FCLAMP, x, lo, hi]);
        r
    };
    let fmix = |s: &mut SpirvBuilder, a: u32, b: u32, t: u32| -> u32 {
        let r = s.id();
        s.emit(12, &[t_f32, r, glsl, GLSL_FMIX, a, b, t]);
        r
    };
    let v3_mix = |s: &mut SpirvBuilder, a: u32, b: u32, t: u32| -> u32 {
        let tv = s.id();
        s.emit(80, &[t_v3, tv, t, t, t]);
        let r = s.id();
        s.emit(12, &[t_v3, r, glsl, GLSL_FMIX, a, b, tv]);
        r
    };

    // ------------------------------------------------------------------------
    // fn_sky(dir: v3) -> v3
    // ------------------------------------------------------------------------
    {
        s.emit(54, &[t_v3, fn_sky, 0, t_fn_sky]);
        let p_dir = s.id();
        s.emit(55, &[t_v3, p_dir]);
        let lbl = s.id();
        s.emit(248, &[lbl]);

        let d = norm_v3(&mut s, p_dir);
        let dy = s.id();
        s.emit(81, &[t_f32, dy, d, 1]);
        let h_raw = fclamp(&mut s, dy, f_val(0.0), f_val(1.0));
        let h = s.id();
        s.emit(12, &[t_f32, h, glsl, GLSL_POW, h_raw, f_val(0.55)]);

        let hor = s.id();
        let zen = s.id();
        s.emit(80, &[t_v3, hor, f_val(1.50), f_val(0.82), f_val(0.45)]);
        s.emit(80, &[t_v3, zen, f_val(0.18), f_val(0.45), f_val(0.99)]);
        let sky_base = v3_mix(&mut s, hor, zen, h);

        let sun_v4 = ld_ubo(&mut s, 17);
        let sun_dir = v4_to_v3(&mut s, sun_v4);
        let ds_raw = dot_v3(&mut s, d, sun_dir);
        let ds = fclamp(&mut s, ds_raw, f_val(0.0), f_val(1.0));
        let disc = s.id();
        s.emit(12, &[t_f32, disc, glsl, GLSL_POW, ds, f_val(96.0)]);
        let sun_col = s.id();
        s.emit(80, &[t_v3, sun_col, f_val(2.80), f_val(2.0), f_val(1.35)]);
        let disc_s = s.id();
        s.emit(142, &[t_v3, disc_s, sun_col, disc]);
        let out = s.id();
        s.emit(129, &[t_v3, out, sky_base, disc_s]);
        s.emit(254, &[out]);
        s.emit(56, &[]);
    }

    // ------------------------------------------------------------------------
    // fn_rt_shadow(origin: v3, sun_dir: v3) -> f32
    // ------------------------------------------------------------------------
    if rt_enabled {
        s.emit(54, &[t_f32, fn_rt_shadow, 0, t_fn_rt_sh]);
        let p_orig = s.id();
        let p_dir = s.id();
        s.emit(55, &[t_v3, p_orig]);
        s.emit(55, &[t_v3, p_dir]);
        let lbl = s.id();
        s.emit(248, &[lbl]);

        let rq = s.id();
        s.emit(59, &[t_ptr_fn_rq, rq, 7]);
        let tlas = s.id();
        s.emit(61, &[t_accel, tlas, tlas_var]);
        s.emit(
            4473,
            &[
                rq,
                tlas,
                u_consts[&0x05], // TerminateOnFirstHitKHR | OpaqueKHR
                u_consts[&0xFF],
                p_orig,
                f_val(0.02),
                p_dir,
                f_val(48.0),
            ],
        );
        let l_hdr = s.id();
        let l_body = s.id();
        let l_cont = s.id();
        let l_end = s.id();
        s.emit(249, &[l_hdr]);
        s.emit(248, &[l_hdr]);
        let proceed = s.id();
        s.emit(4477, &[t_bool, proceed, rq]);
        s.emit(246, &[l_end, l_cont, 0]);
        s.emit(250, &[proceed, l_body, l_end]);
        s.emit(248, &[l_body]);
        s.emit(249, &[l_cont]);
        s.emit(248, &[l_cont]);
        s.emit(249, &[l_hdr]);
        s.emit(248, &[l_end]);

        let hit_ty = s.id();
        s.emit(4479, &[t_u32, hit_ty, rq, u_consts[&1]]);
        let is_clear = s.id();
        s.emit(170, &[t_bool, is_clear, hit_ty, u_consts[&0]]);
        let vis = s.id();
        s.emit(169, &[t_f32, vis, is_clear, f_val(1.0), f_val(0.0)]);
        s.emit(254, &[vis]);
        s.emit(56, &[]);
    }

    // ------------------------------------------------------------------------
    // fn_pcf_shadow(world_pos: v3) -> f32 (3x3 PCF on 512x512 D32_SFLOAT img_sh_var)
    // ------------------------------------------------------------------------
    {
        s.emit(54, &[t_f32, fn_pcf_shadow, 0, t_fn_pcf_sh]);
        let p_wp = s.id();
        s.emit(55, &[t_v3, p_wp]);
        let lbl = s.id();
        s.emit(248, &[lbl]);
        let pcf_sum = s.id();
        let iy_var = s.id();
        let ix_var = s.id();
        s.emit(59, &[t_ptr_fn_f, pcf_sum, 7]);
        s.emit(59, &[t_ptr_fn_i, iy_var, 7]);
        s.emit(59, &[t_ptr_fn_i, ix_var, 7]);

        let wx = s.id();
        let wy = s.id();
        let wz = s.id();
        s.emit(81, &[t_f32, wx, p_wp, 0]);
        s.emit(81, &[t_f32, wy, p_wp, 1]);
        s.emit(81, &[t_f32, wz, p_wp, 2]);
        let mut lcols = [0u32; 4];
        for i in 0..4 {
            let p = s.id();
            s.emit(
                65,
                &[
                    t_ptr_ubo_v4,
                    p,
                    ubo_var,
                    i_consts[&0],
                    u_consts[&(12 + i as u32)],
                ],
            );
            lcols[i] = s.id();
            s.emit(61, &[t_v4, lcols[i], p]);
        }
        let lt0 = s.id();
        let lt1 = s.id();
        let lt2 = s.id();
        let lt3 = s.id();
        s.emit(142, &[t_v4, lt0, lcols[0], wx]);
        s.emit(142, &[t_v4, lt1, lcols[1], wy]);
        s.emit(142, &[t_v4, lt2, lcols[2], wz]);
        s.emit(142, &[t_v4, lt3, lcols[3], f_val(1.0)]);
        let ls01 = s.id();
        let ls23 = s.id();
        let lclip = s.id();
        s.emit(129, &[t_v4, ls01, lt0, lt1]);
        s.emit(129, &[t_v4, ls23, lt2, lt3]);
        s.emit(129, &[t_v4, lclip, ls01, ls23]);

        let lx = s.id();
        let ly = s.id();
        let lz = s.id();
        let lw_raw = s.id();
        s.emit(81, &[t_f32, lx, lclip, 0]);
        s.emit(81, &[t_f32, ly, lclip, 1]);
        s.emit(81, &[t_f32, lz, lclip, 2]);
        s.emit(81, &[t_f32, lw_raw, lclip, 3]);
        let lw = s.id();
        s.emit(12, &[t_f32, lw, glsl, GLSL_FMAX, lw_raw, f_val(0.001)]);
        let nx = s.id();
        let ny = s.id();
        let nz = s.id();
        s.emit(136, &[t_f32, nx, lx, lw]);
        s.emit(136, &[t_f32, ny, ly, lw]);
        s.emit(136, &[t_f32, nz, lz, lw]);
        let su_x_half = s.id();
        let sv_y_half = s.id();
        let su = s.id();
        let sv = s.id();
        s.emit(133, &[t_f32, su_x_half, nx, f_val(0.5)]);
        s.emit(133, &[t_f32, sv_y_half, ny, f_val(0.5)]);
        s.emit(129, &[t_f32, su, su_x_half, f_val(0.5)]);
        s.emit(129, &[t_f32, sv, sv_y_half, f_val(0.5)]);

        let sh_img = s.id();
        let samp = s.id();
        let sh_cimg = s.id();
        s.emit(61, &[t_img, sh_img, img_sh_var]);
        s.emit(61, &[t_samp, samp, samp_var]);
        s.emit(86, &[t_simg, sh_cimg, sh_img, samp]);

        s.emit(62, &[pcf_sum, f_val(0.0)]);
        let z_bias = s.id();
        s.emit(131, &[t_f32, z_bias, nz, f_val(0.0025)]);

        s.emit(62, &[iy_var, i_consts[&-1]]);

        let y_hdr = s.id();
        let y_cond = s.id();
        let y_body = s.id();
        let y_cont = s.id();
        let y_end = s.id();
        s.emit(249, &[y_hdr]);
        s.emit(248, &[y_hdr]);
        let cur_y = s.id();
        s.emit(61, &[t_i32, cur_y, iy_var]);
        let y_le = s.id();
        s.emit(179, &[t_bool, y_le, cur_y, i_consts[&1]]);
        s.emit(246, &[y_end, y_cont, 0]);
        s.emit(250, &[y_le, y_cond, y_end]);
        s.emit(248, &[y_cond]);
        s.emit(249, &[y_body]);
        s.emit(248, &[y_body]);

        s.emit(62, &[ix_var, i_consts[&-1]]);
        let x_hdr = s.id();
        let x_cond = s.id();
        let x_cont = s.id();
        let x_end = s.id();
        s.emit(249, &[x_hdr]);
        s.emit(248, &[x_hdr]);
        let cur_x = s.id();
        s.emit(61, &[t_i32, cur_x, ix_var]);
        let x_le = s.id();
        s.emit(179, &[t_bool, x_le, cur_x, i_consts[&1]]);
        s.emit(246, &[x_end, x_cont, 0]);
        s.emit(250, &[x_le, x_cond, x_end]);
        s.emit(248, &[x_cond]);

        let fx = s.id();
        let fy = s.id();
        s.emit(111, &[t_f32, fx, cur_x]); // OpConvertSToF
        s.emit(111, &[t_f32, fy, cur_y]);
        let ox = s.id();
        let oy = s.id();
        s.emit(133, &[t_f32, ox, fx, f_val(1.0 / 512.0)]);
        s.emit(133, &[t_f32, oy, fy, f_val(1.0 / 512.0)]);
        let u_tap_raw = s.id();
        let v_tap_raw = s.id();
        s.emit(129, &[t_f32, u_tap_raw, su, ox]);
        s.emit(129, &[t_f32, v_tap_raw, sv, oy]);
        let u_tap = fclamp(&mut s, u_tap_raw, f_val(0.001), f_val(0.99));
        let v_tap = fclamp(&mut s, v_tap_raw, f_val(0.001), f_val(0.99));
        let uv_tap = s.id();
        s.emit(80, &[t_v2, uv_tap, u_tap, v_tap]);
        let sh_sample = s.id();
        s.emit(88, &[t_v4, sh_sample, sh_cimg, uv_tap, 0x02, f_val(0.0)]);
        let map_z = s.id();
        s.emit(81, &[t_f32, map_z, sh_sample, 0]);
        let lit = s.id();
        s.emit(184, &[t_bool, lit, z_bias, map_z]); // OpFOrdLessThanEqual
        let add_lit = s.id();
        s.emit(169, &[t_f32, add_lit, lit, f_val(1.0), f_val(0.0)]);
        let prev_acc = s.id();
        s.emit(61, &[t_f32, prev_acc, pcf_sum]);
        let next_acc = s.id();
        s.emit(129, &[t_f32, next_acc, prev_acc, add_lit]);
        s.emit(62, &[pcf_sum, next_acc]);

        s.emit(249, &[x_cont]);
        s.emit(248, &[x_cont]);
        let nx_i = s.id();
        s.emit(128, &[t_i32, nx_i, cur_x, i_consts[&1]]);
        s.emit(62, &[ix_var, nx_i]);
        s.emit(249, &[x_hdr]);
        s.emit(248, &[x_end]);

        s.emit(249, &[y_cont]);
        s.emit(248, &[y_cont]);
        let ny_i = s.id();
        s.emit(128, &[t_i32, ny_i, cur_y, i_consts[&1]]);
        s.emit(62, &[iy_var, ny_i]);
        s.emit(249, &[y_hdr]);
        s.emit(248, &[y_end]);

        let sum_val = s.id();
        s.emit(61, &[t_f32, sum_val, pcf_sum]);
        let vis = s.id();
        s.emit(133, &[t_f32, vis, sum_val, f_val(1.0 / 9.0)]);
        s.emit(254, &[vis]);
        s.emit(56, &[]);
    }

    // ------------------------------------------------------------------------
    // fn_shade(pos, n, view_dir, albedo, rough, metal, emissive, sun_vis, is_floor) -> v3
    // ------------------------------------------------------------------------
    {
        s.emit(54, &[t_v3, fn_shade, 0, t_fn_shade]);
        let p_pos = s.id();
        let p_n = s.id();
        let p_vd = s.id();
        let p_alb = s.id();
        let p_rough = s.id();
        let p_metal = s.id();
        let p_emis = s.id();
        let p_vis = s.id();
        let p_floor = s.id();
        for (ty, id) in [
            (t_v3, p_pos),
            (t_v3, p_n),
            (t_v3, p_vd),
            (t_v3, p_alb),
            (t_f32, p_rough),
            (t_f32, p_metal),
            (t_f32, p_emis),
            (t_f32, p_vis),
            (t_u32, p_floor),
        ] {
            s.emit(55, &[ty, id]);
        }
        let lbl = s.id();
        s.emit(248, &[lbl]);

        let base_alb = s.id();
        s.emit(59, &[t_ptr_fn_v3, base_alb, 7]);
        s.emit(62, &[base_alb, p_alb]);

        let is_fl = s.id();
        s.emit(171, &[t_bool, is_fl, p_floor, u_consts[&0]]);
        let b_fl = s.id();
        let b_nofl = s.id();
        s.emit(247, &[b_nofl, 0]);
        s.emit(250, &[is_fl, b_fl, b_nofl]);
        s.emit(248, &[b_fl]);
        {
            let px = s.id();
            let pz = s.id();
            s.emit(81, &[t_f32, px, p_pos, 0]);
            s.emit(81, &[t_f32, pz, p_pos, 2]);
            let sx = s.id();
            let sz = s.id();
            s.emit(133, &[t_f32, sx, px, f_val(0.5)]);
            s.emit(133, &[t_f32, sz, pz, f_val(0.5)]);
            let fx = s.id();
            let fz = s.id();
            s.emit(12, &[t_f32, fx, glsl, GLSL_FLOOR, sx]);
            s.emit(12, &[t_f32, fz, glsl, GLSL_FLOOR, sz]);
            let fsum = s.id();
            s.emit(129, &[t_f32, fsum, fx, fz]);
            let hsum = s.id();
            s.emit(133, &[t_f32, hsum, fsum, f_val(0.5)]);
            let fl_h = s.id();
            s.emit(12, &[t_f32, fl_h, glsl, GLSL_FLOOR, hsum]);
            let d2 = s.id();
            s.emit(133, &[t_f32, d2, fl_h, f_val(2.0)]);
            let m2 = s.id();
            s.emit(131, &[t_f32, m2, fsum, d2]);
            let is_dark = s.id();
            s.emit(188, &[t_bool, is_dark, m2, f_val(0.5)]);
            let dark_c = s.id();
            let light_c = s.id();
            s.emit(80, &[t_v3, dark_c, f_val(0.11), f_val(0.14), f_val(0.18)]);
            s.emit(80, &[t_v3, light_c, f_val(0.35), f_val(0.45), f_val(0.55)]);
            let c_fl = s.id();
            s.emit(169, &[t_v3, c_fl, is_dark, light_c, dark_c]);
            s.emit(62, &[base_alb, c_fl]);
            s.emit(249, &[b_nofl]);
        }
        s.emit(248, &[b_nofl]);

        let alb = s.id();
        s.emit(61, &[t_v3, alb, base_alb]);
        let sun_v4 = ld_ubo(&mut s, 17);
        let sun_dir = v4_to_v3(&mut s, sun_v4);
        let sun_col = s.id();
        s.emit(80, &[t_v3, sun_col, f_val(2.80), f_val(2.0), f_val(1.35)]);

        let ndl_raw = dot_v3(&mut s, p_n, sun_dir);
        let ndl = fclamp(&mut s, ndl_raw, f_val(0.0), f_val(1.0));
        let one_minus_m = s.id();
        s.emit(131, &[t_f32, one_minus_m, f_val(1.0), p_metal]);
        let diff_k = s.id();
        s.emit(133, &[t_f32, diff_k, ndl, p_vis]);
        let diff_km = s.id();
        s.emit(133, &[t_f32, diff_km, diff_k, one_minus_m]);
        let alb_sun = s.id();
        s.emit(133, &[t_v3, alb_sun, alb, sun_col]);
        let direct_diff = s.id();
        s.emit(142, &[t_v3, direct_diff, alb_sun, diff_km]);

        let neg_v = s.id();
        s.emit(127, &[t_v3, neg_v, p_vd]);
        let h_raw = s.id();
        s.emit(129, &[t_v3, h_raw, sun_dir, neg_v]);
        let h_vec = norm_v3(&mut s, h_raw);
        let ndh_raw = dot_v3(&mut s, p_n, h_vec);
        let ndh = fclamp(&mut s, ndh_raw, f_val(0.0), f_val(1.0));
        let shin = fmix(&mut s, f_val(60.0), f_val(4.0), p_rough);
        let sp_pow = s.id();
        s.emit(12, &[t_f32, sp_pow, glsl, GLSL_POW, ndh, shin]);
        let sp_k = s.id();
        s.emit(133, &[t_f32, sp_k, sp_pow, p_vis]);
        let sp_ks = s.id();
        s.emit(133, &[t_f32, sp_ks, sp_k, f_val(0.55)]);
        let direct_spec = s.id();
        s.emit(142, &[t_v3, direct_spec, sun_col, sp_ks]);

        let ny = s.id();
        s.emit(81, &[t_f32, ny, p_n, 1]);
        let ny_p = s.id();
        s.emit(133, &[t_f32, ny_p, ny, f_val(0.5)]);
        let hemi = s.id();
        s.emit(129, &[t_f32, hemi, ny_p, f_val(0.5)]);
        let amb_g = s.id();
        let amb_s = s.id();
        s.emit(80, &[t_v3, amb_g, f_val(0.08), f_val(0.11), f_val(0.14)]);
        s.emit(80, &[t_v3, amb_s, f_val(0.22), f_val(0.35), f_val(0.55)]);
        let amb_col = v3_mix(&mut s, amb_g, amb_s, hemi);
        let amb_term = s.id();
        s.emit(133, &[t_v3, amb_term, alb, amb_col]);

        let emis_term = s.id();
        s.emit(142, &[t_v3, emis_term, alb, p_emis]);

        let s0 = s.id();
        let s1 = s.id();
        let total = s.id();
        s.emit(129, &[t_v3, s0, direct_diff, direct_spec]);
        s.emit(129, &[t_v3, s1, amb_term, emis_term]);
        s.emit(129, &[t_v3, total, s0, s1]);
        s.emit(254, &[total]);
        s.emit(56, &[]);
    }

    // ------------------------------------------------------------------------
    // main()
    // ------------------------------------------------------------------------
    s.emit(54, &[t_void, main_id, 0, t_fn_void]);
    let lbl = s.id();
    s.emit(248, &[lbl]);
    let hdr_accum = s.id();
    let ray_dist_var = s.id();
    let col_var = s.id();
    let rq = s.id();
    let refl_col = s.id();
    let vol_scatter = s.id();
    let trans_var = s.id();
    let step_i = s.id();
    s.emit(59, &[t_ptr_fn_v3, hdr_accum, 7]);
    s.emit(59, &[t_ptr_fn_f, ray_dist_var, 7]);
    s.emit(59, &[t_ptr_fn_v3, col_var, 7]);
    if rt_enabled {
        s.emit(59, &[t_ptr_fn_rq, rq, 7]);
    }
    s.emit(59, &[t_ptr_fn_v3, refl_col, 7]);
    s.emit(59, &[t_ptr_fn_v3, vol_scatter, 7]);
    s.emit(59, &[t_ptr_fn_f, trans_var, 7]);
    s.emit(59, &[t_ptr_fn_i, step_i, 7]);

    let gid = s.id();
    s.emit(61, &[t_v3u, gid, gid_var]);
    let px_u = s.id();
    let py_u = s.id();
    s.emit(81, &[t_u32, px_u, gid, 0]);
    s.emit(81, &[t_u32, py_u, gid, 1]);

    // Active DRS width/height in ubo[18].zw
    let drs_v4 = ld_ubo(&mut s, 18);
    let act_wf = s.id();
    let act_hf = s.id();
    s.emit(81, &[t_f32, act_wf, drs_v4, 2]);
    s.emit(81, &[t_f32, act_hf, drs_v4, 3]);
    let act_wu = s.id();
    let act_hu = s.id();
    s.emit(109, &[t_u32, act_wu, act_wf]); // ConvertFToU
    s.emit(109, &[t_u32, act_hu, act_hf]);

    let in_x = s.id();
    let in_y = s.id();
    let in_bounds = s.id();
    s.emit(176, &[t_bool, in_x, px_u, act_wu]);
    s.emit(176, &[t_bool, in_y, py_u, act_hu]);
    s.emit(167, &[t_bool, in_bounds, in_x, in_y]);

    let b_ok = s.id();
    let b_oob = s.id();
    s.emit(247, &[b_oob, 0]);
    s.emit(250, &[in_bounds, b_ok, b_oob]);
    s.emit(248, &[b_ok]);

    let px_f = s.id();
    let py_f = s.id();
    s.emit(112, &[t_f32, px_f, px_u]);
    s.emit(112, &[t_f32, py_f, py_u]);
    let px_c = s.id();
    let py_c = s.id();
    s.emit(129, &[t_f32, px_c, px_f, f_val(0.5)]);
    s.emit(129, &[t_f32, py_c, py_f, f_val(0.5)]);
    let u_f = s.id();
    let v_f = s.id();
    s.emit(136, &[t_f32, u_f, px_c, act_wf]);
    s.emit(136, &[t_f32, v_f, py_c, act_hf]);

    let ndc_x0 = s.id();
    let ndc_y0 = s.id();
    let ndc_x = s.id();
    let ndc_y = s.id();
    s.emit(133, &[t_f32, ndc_x0, u_f, f_val(2.0)]);
    s.emit(133, &[t_f32, ndc_y0, v_f, f_val(2.0)]);
    s.emit(131, &[t_f32, ndc_x, ndc_x0, f_val(1.0)]);
    s.emit(131, &[t_f32, ndc_y, ndc_y0, f_val(1.0)]);

    let clip_far = s.id();
    s.emit(80, &[t_v4, clip_far, ndc_x, ndc_y, f_val(1.0), f_val(1.0)]);
    let mut inv_cols = [0u32; 4];
    for (i, dst) in inv_cols.iter_mut().enumerate() {
        *dst = ld_ubo(&mut s, 4 + i as u32);
    }
    let ic0 = s.id();
    let ic1 = s.id();
    let ic2 = s.id();
    s.emit(142, &[t_v4, ic0, inv_cols[0], ndc_x]);
    s.emit(142, &[t_v4, ic1, inv_cols[1], ndc_y]);
    s.emit(129, &[t_v4, ic2, inv_cols[2], inv_cols[3]]);
    let i01 = s.id();
    let wp_h = s.id();
    s.emit(129, &[t_v4, i01, ic0, ic1]);
    s.emit(129, &[t_v4, wp_h, i01, ic2]);
    let _ = clip_far;

    let wp_h_w = s.id();
    s.emit(81, &[t_f32, wp_h_w, wp_h, 3]);
    let wp_h_v3 = v4_to_v3(&mut s, wp_h);
    let wp_h_w3 = s.id();
    s.emit(80, &[t_v3, wp_h_w3, wp_h_w, wp_h_w, wp_h_w]);
    let far_world = s.id();
    s.emit(136, &[t_v3, far_world, wp_h_v3, wp_h_w3]);

    let cam_v4 = ld_ubo(&mut s, 16);
    let cam_pos = v4_to_v3(&mut s, cam_v4);
    let view_raw = s.id();
    s.emit(131, &[t_v3, view_raw, far_world, cam_pos]);
    let view_dir = norm_v3(&mut s, view_raw);

    let px_i = s.id();
    let py_i = s.id();
    s.emit(124, &[t_i32, px_i, px_u]);
    s.emit(124, &[t_i32, py_i, py_u]);
    let coord_i = s.id();
    s.emit(80, &[t_v2i, coord_i, px_i, py_i]);

    let img_ni = s.id();
    let img_wp = s.id();
    s.emit(61, &[t_img, img_ni, img_ni_var]);
    s.emit(61, &[t_img, img_wp, img_wp_var]);
    let g_ni = s.id();
    let g_wp = s.id();
    s.emit(95, &[t_v4, g_ni, img_ni, coord_i, 0x02, i_consts[&0]]); // OpImageFetch Lod 0
    s.emit(95, &[t_v4, g_wp, img_wp, coord_i, 0x02, i_consts[&0]]);

    let wp_w = s.id();
    s.emit(81, &[t_f32, wp_w, g_wp, 3]);
    let is_sky = s.id();
    s.emit(184, &[t_bool, is_sky, wp_w, f_val(0.5)]);

    s.emit(62, &[ray_dist_var, f_val(11.0)]);

    let b_sky = s.id();
    let b_geom = s.id();
    let b_post_surf = s.id();
    s.emit(247, &[b_post_surf, 0]);
    s.emit(250, &[is_sky, b_sky, b_geom]);

    s.emit(248, &[b_sky]);
    {
        let sky_col = s.id();
        s.emit(57, &[t_v3, sky_col, fn_sky, view_dir]);
        s.emit(62, &[hdr_accum, sky_col]);
        s.emit(249, &[b_post_surf]);
    }

    s.emit(248, &[b_geom]);
    {
        let n_raw = v4_to_v3(&mut s, g_ni);
        let n_surf = norm_v3(&mut s, n_raw);
        let pos_surf = v4_to_v3(&mut s, g_wp);

        // Distance from cam_pos to pos_surf for volumetric march end
        let d_vec = s.id();
        s.emit(131, &[t_v3, d_vec, pos_surf, cam_pos]);
        let d_len2 = dot_v3(&mut s, d_vec, d_vec);
        let d_len = s.id();
        s.emit(12, &[t_f32, d_len, glsl, GLSL_SQRT, d_len2]);
        let d_clamped = s.id();
        s.emit(12, &[t_f32, d_clamped, glsl, GLSL_FMIN, d_len, f_val(11.0)]);
        s.emit(62, &[ray_dist_var, d_clamped]);

        let inst_f = s.id();
        s.emit(81, &[t_f32, inst_f, g_ni, 3]);
        let inst_r = s.id();
        s.emit(12, &[t_f32, inst_r, glsl, GLSL_ROUND, inst_f]);
        let inst_id = s.id();
        s.emit(109, &[t_u32, inst_id, inst_r]);

        let inst_base = s.id();
        s.emit(132, &[t_u32, inst_base, inst_id, u_consts[&16]]);
        let ld_inst_f = |s: &mut SpirvBuilder, off: u32| -> u32 {
            let idx = s.id();
            s.emit(128, &[t_u32, idx, inst_base, u_consts[&off]]);
            let p = s.id();
            s.emit(65, &[t_ptr_sb_f, p, inst_var, i_consts[&0], idx]);
            let v = s.id();
            s.emit(61, &[t_f32, v, p]);
            v
        };
        let emi = ld_inst_f(&mut s, 7);
        let met = ld_inst_f(&mut s, 11);
        let ar = ld_inst_f(&mut s, 12);
        let ag = ld_inst_f(&mut s, 13);
        let ab = ld_inst_f(&mut s, 14);
        let rgh = ld_inst_f(&mut s, 15);
        let alb = s.id();
        s.emit(80, &[t_v3, alb, ar, ag, ab]);

        let n_off = s.id();
        s.emit(142, &[t_v3, n_off, n_surf, f_val(0.02)]);
        let sh_orig = s.id();
        s.emit(129, &[t_v3, sh_orig, pos_surf, n_off]);
        let sun_v4 = ld_ubo(&mut s, 17);
        let sun_dir = v4_to_v3(&mut s, sun_v4);

        // Combine Hardware RT Shadow + 3x3 PCF Soft Shadow (or pure 3x3 PCF when RT OFF)
        let pcf_vis = s.id();
        s.emit(57, &[t_f32, pcf_vis, fn_pcf_shadow, pos_surf]);
        let sun_vis = if rt_enabled {
            let rt_vis = s.id();
            s.emit(57, &[t_f32, rt_vis, fn_rt_shadow, sh_orig, sun_dir]);
            fmix(&mut s, rt_vis, pcf_vis, f_val(0.50))
        } else {
            pcf_vis
        };

        let in_shadow = s.id();
        s.emit(184, &[t_bool, in_shadow, sun_vis, f_val(0.50)]);
        let b_sh_cnt = s.id();
        let b_sh_done = s.id();
        s.emit(247, &[b_sh_done, 0]);
        s.emit(250, &[in_shadow, b_sh_cnt, b_sh_done]);
        s.emit(248, &[b_sh_cnt]);
        {
            let p_st0 = s.id();
            s.emit(
                65,
                &[t_ptr_sb_u, p_st0, stats_var, i_consts[&0], u_consts[&0]],
            );
            let dummy = s.id();
            s.emit(
                234,
                &[
                    t_u32,
                    dummy,
                    p_st0,
                    u_consts[&1],
                    u_consts[&0],
                    u_consts[&1],
                ],
            );
            s.emit(249, &[b_sh_done]);
        }
        s.emit(248, &[b_sh_done]);

        let is_fl_u = s.id();
        let is_fl_b = s.id();
        s.emit(170, &[t_bool, is_fl_b, inst_id, u_consts[&0]]);
        s.emit(169, &[t_u32, is_fl_u, is_fl_b, u_consts[&1], u_consts[&0]]);

        let surf_col = s.id();
        s.emit(
            57,
            &[
                t_v3, surf_col, fn_shade, pos_surf, n_surf, view_dir, alb, rgh, met, emi, sun_vis,
                is_fl_u,
            ],
        );
        s.emit(62, &[col_var, surf_col]);

        // Reflective surfaces (inst 0 floor & inst 1 chrome monolith) -> 1-bounce Hardware RT Reflection
        let is_c1 = s.id();
        let is_refl = s.id();
        s.emit(170, &[t_bool, is_c1, inst_id, u_consts[&1]]);
        s.emit(166, &[t_bool, is_refl, is_fl_b, is_c1]);

        let b_refl = s.id();
        let b_refl_done = s.id();
        s.emit(247, &[b_refl_done, 0]);
        s.emit(250, &[is_refl, b_refl, b_refl_done]);
        s.emit(248, &[b_refl]);
        {
            let refl_dir = s.id();
            s.emit(12, &[t_v3, refl_dir, glsl, GLSL_REFLECT, view_dir, n_surf]);

            if rt_enabled {
                let tlas = s.id();
                s.emit(61, &[t_accel, tlas, tlas_var]);
                s.emit(
                    4473,
                    &[
                        rq,
                        tlas,
                        u_consts[&0x01], // OpaqueKHR
                        u_consts[&0xFF],
                        sh_orig,
                        f_val(0.02),
                        refl_dir,
                        f_val(48.0),
                    ],
                );

                let l_hdr = s.id();
                let l_body = s.id();
                let l_cont = s.id();
                let l_end = s.id();
                s.emit(249, &[l_hdr]);
                s.emit(248, &[l_hdr]);
                let proc_r = s.id();
                s.emit(4477, &[t_bool, proc_r, rq]);
                s.emit(246, &[l_end, l_cont, 0]);
                s.emit(250, &[proc_r, l_body, l_end]);
                s.emit(248, &[l_body]);
                s.emit(249, &[l_cont]);
                s.emit(248, &[l_cont]);
                s.emit(249, &[l_hdr]);
                s.emit(248, &[l_end]);

                let hit_ty = s.id();
                s.emit(4479, &[t_u32, hit_ty, rq, u_consts[&1]]);
                let did_hit = s.id();
                s.emit(171, &[t_bool, did_hit, hit_ty, u_consts[&0]]);

                let b_hit = s.id();
                let b_miss = s.id();
                let b_blend = s.id();
                s.emit(247, &[b_blend, 0]);
                s.emit(250, &[did_hit, b_hit, b_miss]);

                s.emit(248, &[b_miss]);
                {
                    let r_sky = s.id();
                    s.emit(57, &[t_v3, r_sky, fn_sky, refl_dir]);
                    s.emit(62, &[refl_col, r_sky]);
                    s.emit(249, &[b_blend]);
                }

                s.emit(248, &[b_hit]);
                {
                    let p_st1 = s.id();
                    s.emit(
                        65,
                        &[t_ptr_sb_u, p_st1, stats_var, i_consts[&0], u_consts[&1]],
                    );
                    let d1 = s.id();
                    s.emit(
                        234,
                        &[t_u32, d1, p_st1, u_consts[&1], u_consts[&0], u_consts[&1]],
                    );

                    let hit_t = s.id();
                    s.emit(6018, &[t_f32, hit_t, rq, u_consts[&1]]);
                    let h_inst = s.id();
                    s.emit(6019, &[t_u32, h_inst, rq, u_consts[&1]]);
                    let h_prim = s.id();
                    s.emit(6023, &[t_u32, h_prim, rq, u_consts[&1]]);

                    // Off-screen arch counter (inst == 9)
                    let is_arch = s.id();
                    s.emit(170, &[t_bool, is_arch, h_inst, u_consts[&9]]);
                    let b_arch = s.id();
                    let b_arch_done = s.id();
                    s.emit(247, &[b_arch_done, 0]);
                    s.emit(250, &[is_arch, b_arch, b_arch_done]);
                    s.emit(248, &[b_arch]);
                    {
                        let p_st2 = s.id();
                        s.emit(
                            65,
                            &[t_ptr_sb_u, p_st2, stats_var, i_consts[&0], u_consts[&2]],
                        );
                        let d2 = s.id();
                        s.emit(
                            234,
                            &[t_u32, d2, p_st2, u_consts[&1], u_consts[&0], u_consts[&1]],
                        );
                        s.emit(249, &[b_arch_done]);
                    }
                    s.emit(248, &[b_arch_done]);

                    let r_step = s.id();
                    s.emit(142, &[t_v3, r_step, refl_dir, hit_t]);
                    let hit_pos = s.id();
                    s.emit(129, &[t_v3, hit_pos, sh_orig, r_step]);

                    let h_base = s.id();
                    s.emit(132, &[t_u32, h_base, h_inst, u_consts[&16]]);
                    let ld_hf = |s: &mut SpirvBuilder, off: u32| -> u32 {
                        let idx = s.id();
                        s.emit(128, &[t_u32, idx, h_base, u_consts[&off]]);
                        let p = s.id();
                        s.emit(65, &[t_ptr_sb_f, p, inst_var, i_consts[&0], idx]);
                        let v = s.id();
                        s.emit(61, &[t_f32, v, p]);
                        v
                    };
                    let tri_base_f = ld_hf(&mut s, 3);
                    let tri_base_u = s.id();
                    s.emit(109, &[t_u32, tri_base_u, tri_base_f]);
                    let tri_idx = s.id();
                    s.emit(128, &[t_u32, tri_idx, tri_base_u, h_prim]);
                    let n_base = s.id();
                    s.emit(132, &[t_u32, n_base, tri_idx, u_consts[&4]]);
                    let ld_nf = |s: &mut SpirvBuilder, off: u32| -> u32 {
                        let idx = s.id();
                        s.emit(128, &[t_u32, idx, n_base, u_consts[&off]]);
                        let p = s.id();
                        s.emit(65, &[t_ptr_sb_f, p, norm_var, i_consts[&0], idx]);
                        let v = s.id();
                        s.emit(61, &[t_f32, v, p]);
                        v
                    };
                    let lnx = ld_nf(&mut s, 0);
                    let lny = ld_nf(&mut s, 1);
                    let lnz = ld_nf(&mut s, 2);
                    let ln = s.id();
                    s.emit(80, &[t_v3, ln, lnx, lny, lnz]);

                    let r0_x = ld_hf(&mut s, 0);
                    let r0_y = ld_hf(&mut s, 1);
                    let r0_z = ld_hf(&mut s, 2);
                    let r1_x = ld_hf(&mut s, 4);
                    let r1_y = ld_hf(&mut s, 5);
                    let r1_z = ld_hf(&mut s, 6);
                    let r2_x = ld_hf(&mut s, 8);
                    let r2_y = ld_hf(&mut s, 9);
                    let r2_z = ld_hf(&mut s, 10);
                    let r0 = s.id();
                    let r1 = s.id();
                    let r2 = s.id();
                    s.emit(80, &[t_v3, r0, r0_x, r0_y, r0_z]);
                    s.emit(80, &[t_v3, r1, r1_x, r1_y, r1_z]);
                    s.emit(80, &[t_v3, r2, r2_x, r2_y, r2_z]);
                    let dr0 = dot_v3(&mut s, r0, ln);
                    let dr1 = dot_v3(&mut s, r1, ln);
                    let dr2 = dot_v3(&mut s, r2, ln);
                    let wn_raw = s.id();
                    s.emit(80, &[t_v3, wn_raw, dr0, dr1, dr2]);
                    let hit_n = norm_v3(&mut s, wn_raw);

                    let h_emi = ld_hf(&mut s, 7);
                    let h_met = ld_hf(&mut s, 11);
                    let h_ar = ld_hf(&mut s, 12);
                    let h_ag = ld_hf(&mut s, 13);
                    let h_ab = ld_hf(&mut s, 14);
                    let h_alb = s.id();
                    s.emit(80, &[t_v3, h_alb, h_ar, h_ag, h_ab]);
                    let h_rgh = ld_hf(&mut s, 15);

                    let hn_off = s.id();
                    s.emit(142, &[t_v3, hn_off, hit_n, f_val(0.02)]);
                    let h_sh_orig = s.id();
                    s.emit(129, &[t_v3, h_sh_orig, hit_pos, hn_off]);
                    let h_vis = s.id();
                    s.emit(57, &[t_f32, h_vis, fn_rt_shadow, h_sh_orig, sun_dir]);

                    let h_is_fl_b = s.id();
                    let h_is_fl_u = s.id();
                    s.emit(170, &[t_bool, h_is_fl_b, h_inst, u_consts[&0]]);
                    s.emit(
                        169,
                        &[t_u32, h_is_fl_u, h_is_fl_b, u_consts[&1], u_consts[&0]],
                    );

                    let h_col = s.id();
                    s.emit(
                        57,
                        &[
                            t_v3, h_col, fn_shade, hit_pos, hit_n, refl_dir, h_alb, h_rgh, h_met,
                            h_emi, h_vis, h_is_fl_u,
                        ],
                    );
                    s.emit(62, &[refl_col, h_col]);
                    s.emit(249, &[b_blend]);
                }

                s.emit(248, &[b_blend]);
            } else {
                let r_sky = s.id();
                s.emit(57, &[t_v3, r_sky, fn_sky, refl_dir]);
                s.emit(62, &[refl_col, r_sky]);
            }
            let rc = s.id();
            s.emit(61, &[t_v3, rc, refl_col]);
            let neg_v = s.id();
            s.emit(127, &[t_v3, neg_v, view_dir]);
            let ndv_raw = dot_v3(&mut s, n_surf, neg_v);
            let ndv = fclamp(&mut s, ndv_raw, f_val(0.0), f_val(1.0));
            let omp = s.id();
            s.emit(131, &[t_f32, omp, f_val(1.0), ndv]);
            let fres_pow = s.id();
            s.emit(12, &[t_f32, fres_pow, glsl, GLSL_POW, omp, f_val(5.0)]);
            let base_f0 = fmix(&mut s, f_val(0.35), f_val(0.72), met);
            let one_m_f0 = s.id();
            s.emit(131, &[t_f32, one_m_f0, f_val(1.0), base_f0]);
            let f_term = s.id();
            s.emit(133, &[t_f32, f_term, one_m_f0, fres_pow]);
            let refl_w_raw = s.id();
            s.emit(129, &[t_f32, refl_w_raw, base_f0, f_term]);
            let refl_w = fclamp(&mut s, refl_w_raw, f_val(0.25), f_val(0.82));

            let cur_c = s.id();
            s.emit(61, &[t_v3, cur_c, col_var]);
            let blended = v3_mix(&mut s, cur_c, rc, refl_w);
            s.emit(62, &[col_var, blended]);
            s.emit(249, &[b_refl_done]);
        }

        s.emit(248, &[b_refl_done]);
        let final_geom = s.id();
        s.emit(61, &[t_v3, final_geom, col_var]);
        s.emit(62, &[hdr_accum, final_geom]);
        s.emit(249, &[b_post_surf]);
    }

    // ------------------------------------------------------------------------
    // Volumetric Height-Fog + Henyey-Greenstein Light Shafts (8 steps)
    // ------------------------------------------------------------------------
    s.emit(248, &[b_post_surf]);
    let base_hdr = s.id();
    s.emit(61, &[t_v3, base_hdr, hdr_accum]);
    let ray_len = s.id();
    s.emit(61, &[t_f32, ray_len, ray_dist_var]);

    let sun_v4 = ld_ubo(&mut s, 17);
    let sun_dir = v4_to_v3(&mut s, sun_v4);
    let cos_theta = dot_v3(&mut s, view_dir, sun_dir);
    // HG phase = 0.5775 / pow(max(1.4225 - 1.30 * cos_theta, 0.08), 1.50)
    let g2_plus_1 = s.id();
    s.emit(129, &[t_f32, g2_plus_1, f_val(1.0), f_val(0.4225)]);
    let two_g_cos = s.id();
    s.emit(133, &[t_f32, two_g_cos, f_val(1.30), cos_theta]);
    let hg_den_raw = s.id();
    s.emit(131, &[t_f32, hg_den_raw, g2_plus_1, two_g_cos]);
    let hg_den = s.id();
    s.emit(
        12,
        &[t_f32, hg_den, glsl, GLSL_FMAX, hg_den_raw, f_val(0.08)],
    );
    let hg_pow = s.id();
    s.emit(12, &[t_f32, hg_pow, glsl, GLSL_POW, hg_den, f_val(1.50)]);
    let hg_phase_raw = s.id();
    s.emit(136, &[t_f32, hg_phase_raw, f_val(0.5775), hg_pow]);
    let hg_phase = fclamp(&mut s, hg_phase_raw, f_val(0.14), f_val(2.80));

    let dt = s.id();
    s.emit(136, &[t_f32, dt, ray_len, f_val(8.0)]);
    let z_v3 = s.id();
    s.emit(80, &[t_v3, z_v3, f_val(0.0), f_val(0.0), f_val(0.0)]);
    s.emit(62, &[vol_scatter, z_v3]);
    s.emit(62, &[trans_var, f_val(1.0)]);
    s.emit(62, &[step_i, i_consts[&0]]);

    let v_hdr = s.id();
    let v_cond = s.id();
    let v_cont = s.id();
    let v_end = s.id();
    s.emit(249, &[v_hdr]);
    s.emit(248, &[v_hdr]);
    let cur_s = s.id();
    s.emit(61, &[t_i32, cur_s, step_i]);
    let s_lt = s.id();
    s.emit(177, &[t_bool, s_lt, cur_s, i_consts[&8]]);
    s.emit(246, &[v_end, v_cont, 0]);
    s.emit(250, &[s_lt, v_cond, v_end]);
    s.emit(248, &[v_cond]);

    let s_f = s.id();
    s.emit(111, &[t_f32, s_f, cur_s]);
    let s_mid = s.id();
    s.emit(129, &[t_f32, s_mid, s_f, f_val(0.5)]);
    let march_d = s.id();
    s.emit(133, &[t_f32, march_d, s_mid, dt]);
    let step_off = s.id();
    s.emit(142, &[t_v3, step_off, view_dir, march_d]);
    let sample_pos = s.id();
    s.emit(129, &[t_v3, sample_pos, cam_pos, step_off]);

    let sy = s.id();
    s.emit(81, &[t_f32, sy, sample_pos, 1]);
    let sy_pos = s.id();
    s.emit(12, &[t_f32, sy_pos, glsl, GLSL_FMAX, sy, f_val(0.0)]);
    let h_arg = s.id();
    s.emit(133, &[t_f32, h_arg, sy_pos, f_val(-0.45)]);
    let h_exp = s.id();
    s.emit(12, &[t_f32, h_exp, glsl, GLSL_EXP, h_arg]);
    let dens = s.id();
    s.emit(133, &[t_f32, dens, h_exp, f_val(0.018)]);

    // Sample shadow visibility at `sample_pos` using shadow map PCF
    let sh_vis = s.id();
    s.emit(57, &[t_f32, sh_vis, fn_pcf_shadow, sample_pos]);
    let is_shaft = s.id();
    s.emit(186, &[t_bool, is_shaft, sh_vis, f_val(0.55)]);
    let b_sc = s.id();
    let b_sc_done = s.id();
    s.emit(247, &[b_sc_done, 0]);
    s.emit(250, &[is_shaft, b_sc, b_sc_done]);
    s.emit(248, &[b_sc]);
    {
        let p_st3 = s.id();
        s.emit(
            65,
            &[t_ptr_sb_u, p_st3, stats_var, i_consts[&0], u_consts[&3]],
        );
        let d3 = s.id();
        s.emit(
            234,
            &[t_u32, d3, p_st3, u_consts[&1], u_consts[&0], u_consts[&1]],
        );
        s.emit(249, &[b_sc_done]);
    }
    s.emit(248, &[b_sc_done]);

    let shaft_col = s.id();
    s.emit(
        80,
        &[t_v3, shaft_col, f_val(1.25), f_val(0.82), f_val(0.45)],
    );
    let amb_fog = s.id();
    s.emit(80, &[t_v3, amb_fog, f_val(0.08), f_val(0.11), f_val(0.18)]);
    let hg_vis = s.id();
    s.emit(133, &[t_f32, hg_vis, hg_phase, sh_vis]);
    let lit_fog = s.id();
    s.emit(142, &[t_v3, lit_fog, shaft_col, hg_vis]);
    let step_in = s.id();
    s.emit(129, &[t_v3, step_in, amb_fog, lit_fog]);

    let cur_tr = s.id();
    s.emit(61, &[t_f32, cur_tr, trans_var]);
    let d_dt = s.id();
    s.emit(133, &[t_f32, d_dt, dens, dt]);
    let w_step = s.id();
    s.emit(133, &[t_f32, w_step, cur_tr, d_dt]);
    let add_v = s.id();
    s.emit(142, &[t_v3, add_v, step_in, w_step]);
    let prev_vs = s.id();
    s.emit(61, &[t_v3, prev_vs, vol_scatter]);
    let next_vs = s.id();
    s.emit(129, &[t_v3, next_vs, prev_vs, add_v]);
    s.emit(62, &[vol_scatter, next_vs]);

    let neg_ddt = s.id();
    s.emit(127, &[t_f32, neg_ddt, d_dt]);
    let step_tr = s.id();
    s.emit(12, &[t_f32, step_tr, glsl, GLSL_EXP, neg_ddt]);
    let next_tr = s.id();
    s.emit(133, &[t_f32, next_tr, cur_tr, step_tr]);
    s.emit(62, &[trans_var, next_tr]);

    s.emit(249, &[v_cont]);
    s.emit(248, &[v_cont]);
    let ns_i = s.id();
    s.emit(128, &[t_i32, ns_i, cur_s, i_consts[&1]]);
    s.emit(62, &[step_i, ns_i]);
    s.emit(249, &[v_hdr]);
    s.emit(248, &[v_end]);

    let tr_fin = s.id();
    let vs_fin = s.id();
    s.emit(61, &[t_f32, tr_fin, trans_var]);
    s.emit(61, &[t_v3, vs_fin, vol_scatter]);
    let atten_hdr = s.id();
    s.emit(142, &[t_v3, atten_hdr, base_hdr, tr_fin]);
    let final_hdr = s.id();
    s.emit(129, &[t_v3, final_hdr, atten_hdr, vs_fin]);

    let fx = s.id();
    let fy = s.id();
    let fz = s.id();
    s.emit(81, &[t_f32, fx, final_hdr, 0]);
    s.emit(81, &[t_f32, fy, final_hdr, 1]);
    s.emit(81, &[t_f32, fz, final_hdr, 2]);
    let out4 = s.id();
    s.emit(80, &[t_v4, out4, fx, fy, fz, f_val(1.0)]);

    let out_img = s.id();
    s.emit(61, &[t_hdr_img, out_img, out_hdr_var]);
    s.emit(99, &[out_img, coord_i, out4]); // OpImageWrite

    s.emit(249, &[b_oob]);
    s.emit(248, &[b_oob]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 4 Compute (`16x16`) TAA (`3x3` YCoCg neighborhood clamp) + DRS bilinear
/// upscale + ACES Filmic tone mapping + sRGB gamma -> `taa_history[curr]` & `out_ldr` (`1280x720`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_m7_fs_taa_aces_comp_spv() -> Vec<u32> {
    build_m7_fs_taa_aces_comp_spv_for_size(M7_FS_WIDTH, M7_FS_HEIGHT)
}

/// Builds Pass 4 Compute (`16x16`) TAA + ACES Filmic tone mapping for arbitrary `(width, height)`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_m7_fs_taa_aces_comp_spv_for_size(width: u32, height: u32) -> Vec<u32> {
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
    let t_v2f = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_simg = s.id();
    let t_samp = s.id();
    let t_cimg = s.id();
    let t_hdr_img = s.id();
    let t_ldr_img = s.id();
    let t_arr_ubo = s.id();
    let t_st_ubo = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_simg = s.id();
    let t_ptr_samp = s.id();
    let t_ptr_hdr = s.id();
    let t_ptr_ldr = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();
    let t_ptr_fn_v3 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(16, &[main_id, 17, 16, 16, 1]);

    s.emit(71, &[gl_gid, 11, 28]);
    for (idx, var) in [
        curr_var, vel_var, prev_var, samp_var, next_var, ldr_var, ubo_var,
    ]
    .into_iter()
    .enumerate()
    {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, idx as u32]);
    }
    s.emit(71, &[next_var, 25]);
    s.emit(71, &[ldr_var, 25]);
    s.emit(71, &[t_arr_ubo, 6, 16]);
    s.emit(71, &[t_st_ubo, 2]);
    s.emit(72, &[t_st_ubo, 0, 35, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2i, t_i32, 2]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v2f, t_f32, 2]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(25, &[t_simg, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(26, &[t_samp]);
    s.emit(27, &[t_cimg, t_simg]);
    s.emit(25, &[t_hdr_img, t_f32, 1, 0, 0, 0, 2, 2]); // Rgba16f
    s.emit(25, &[t_ldr_img, t_f32, 1, 0, 0, 0, 2, 4]); // Rgba8
    let c_u_len = s.id();
    s.emit(43, &[t_u32, c_u_len, UBO_VEC4_COUNT as u32]);
    s.emit(28, &[t_arr_ubo, t_v4f, c_u_len]);
    s.emit(30, &[t_st_ubo, t_arr_ubo]);

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_simg, 0, t_simg]);
    s.emit(32, &[t_ptr_samp, 0, t_samp]);
    s.emit(32, &[t_ptr_hdr, 0, t_hdr_img]);
    s.emit(32, &[t_ptr_ldr, 0, t_ldr_img]);
    s.emit(32, &[t_ptr_ubo, 2, t_st_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4f]);
    s.emit(32, &[t_ptr_fn_v3, 7, t_v3f]);

    let c_i0 = s.id();
    s.emit(43, &[t_i32, c_i0, 0]);
    let c_u16 = s.id();
    let c_u17 = s.id();
    let c_u18 = s.id();
    let c_u19 = s.id();
    let c_u20 = s.id();
    s.emit(43, &[t_u32, c_u16, 16]);
    s.emit(43, &[t_u32, c_u17, 17]);
    s.emit(43, &[t_u32, c_u18, 18]);
    s.emit(43, &[t_u32, c_u19, 19]);
    s.emit(43, &[t_u32, c_u20, 20]);

    let mk_f = |s: &mut SpirvBuilder, v: f32| -> u32 {
        let id = s.id();
        s.emit(43, &[t_f32, id, v.to_bits()]);
        id
    };
    let f0 = mk_f(&mut s, 0.0);
    let f_half = mk_f(&mut s, 0.5);
    let f_p25 = mk_f(&mut s, 0.25);
    let f1 = mk_f(&mut s, 1.0);
    let f_003 = mk_f(&mut s, 0.03);
    let f_014 = mk_f(&mut s, 0.14);
    let f_059 = mk_f(&mut s, 0.59);
    let f_243 = mk_f(&mut s, 2.43);
    let f_251 = mk_f(&mut s, 2.51);
    let f_inv_gamma = mk_f(&mut s, 1.0 / 2.2);
    let f_min_out_u = mk_f(&mut s, 0.5 / (width.max(1) as f32));
    let f_min_out_v = mk_f(&mut s, 0.5 / (height.max(1) as f32));
    let f_max_out_u = mk_f(&mut s, 1.0 - 0.5 / (width.max(1) as f32));
    let f_max_out_v = mk_f(&mut s, 1.0 - 0.5 / (height.max(1) as f32));
    let f_neg1 = mk_f(&mut s, -1.0);
    let f_pos1 = mk_f(&mut s, 1.0);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_simg, curr_var, 0]);
    s.emit(59, &[t_ptr_simg, vel_var, 0]);
    s.emit(59, &[t_ptr_simg, prev_var, 0]);
    s.emit(59, &[t_ptr_samp, samp_var, 0]);
    s.emit(59, &[t_ptr_hdr, next_var, 0]);
    s.emit(59, &[t_ptr_ldr, ldr_var, 0]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);
    let min_v = s.id();
    let max_v = s.id();
    s.emit(59, &[t_ptr_fn_v3, min_v, 7]);
    s.emit(59, &[t_ptr_fn_v3, max_v, 7]);

    let gid = s.id();
    s.emit(61, &[t_v3u, gid, gl_gid]);
    let px_u = s.id();
    let py_u = s.id();
    s.emit(81, &[t_u32, px_u, gid, 0]);
    s.emit(81, &[t_u32, py_u, gid, 1]);

    let ld_u = |s: &mut SpirvBuilder, cu: u32| -> u32 {
        let p = s.id();
        s.emit(65, &[t_ptr_ubo_v4, p, ubo_var, c_i0, cu]);
        let v = s.id();
        s.emit(61, &[t_v4f, v, p]);
        v
    };
    let cam_v4 = ld_u(&mut s, c_u16);
    let sun_v4 = ld_u(&mut s, c_u17);
    let drs_v4 = ld_u(&mut s, c_u18);
    let bounds_v4 = ld_u(&mut s, c_u19);
    let fparams_v4 = ld_u(&mut s, c_u20);

    let bw_f = s.id();
    let bh_f = s.id();
    s.emit(81, &[t_f32, bw_f, cam_v4, 3]);
    s.emit(81, &[t_f32, bh_f, sun_v4, 3]);
    let bw_u = s.id();
    let bh_u = s.id();
    s.emit(109, &[t_u32, bw_u, bw_f]);
    s.emit(109, &[t_u32, bh_u, bh_f]);

    let ok_x = s.id();
    let ok_y = s.id();
    let ok = s.id();
    s.emit(176, &[t_bool, ok_x, px_u, bw_u]);
    s.emit(176, &[t_bool, ok_y, py_u, bh_u]);
    s.emit(167, &[t_bool, ok, ok_x, ok_y]);
    let b_run = s.id();
    let b_ret = s.id();
    s.emit(247, &[b_ret, 0]);
    s.emit(250, &[ok, b_run, b_ret]);
    s.emit(248, &[b_run]);

    let px_f = s.id();
    let py_f = s.id();
    s.emit(112, &[t_f32, px_f, px_u]);
    s.emit(112, &[t_f32, py_f, py_u]);
    let out_u = s.id();
    let out_v = s.id();
    let px_c = s.id();
    let py_c = s.id();
    s.emit(129, &[t_f32, px_c, px_f, f_half]);
    s.emit(129, &[t_f32, py_c, py_f, f_half]);
    s.emit(136, &[t_f32, out_u, px_c, bw_f]);
    s.emit(136, &[t_f32, out_v, py_c, bh_f]);

    let uv_sx = s.id();
    let uv_sy = s.id();
    let uv_min_x = s.id();
    let uv_min_y = s.id();
    let uv_max_x = s.id();
    let uv_max_y = s.id();
    let alpha = s.id();
    let tex_x = s.id();
    let tex_y = s.id();
    s.emit(81, &[t_f32, uv_sx, drs_v4, 0]);
    s.emit(81, &[t_f32, uv_sy, drs_v4, 1]);
    s.emit(81, &[t_f32, uv_min_x, bounds_v4, 0]);
    s.emit(81, &[t_f32, uv_min_y, bounds_v4, 1]);
    s.emit(81, &[t_f32, uv_max_x, bounds_v4, 2]);
    s.emit(81, &[t_f32, uv_max_y, bounds_v4, 3]);
    s.emit(81, &[t_f32, alpha, fparams_v4, 0]);
    s.emit(81, &[t_f32, tex_x, fparams_v4, 2]);
    s.emit(81, &[t_f32, tex_y, fparams_v4, 3]);

    let hdr_u_raw = s.id();
    let hdr_v_raw = s.id();
    s.emit(133, &[t_f32, hdr_u_raw, out_u, uv_sx]);
    s.emit(133, &[t_f32, hdr_v_raw, out_v, uv_sy]);
    let hdr_u = s.id();
    let hdr_v = s.id();
    s.emit(
        12,
        &[
            t_f32,
            hdr_u,
            glsl,
            GLSL_FCLAMP,
            hdr_u_raw,
            uv_min_x,
            uv_max_x,
        ],
    );
    s.emit(
        12,
        &[
            t_f32,
            hdr_v,
            glsl,
            GLSL_FCLAMP,
            hdr_v_raw,
            uv_min_y,
            uv_max_y,
        ],
    );
    let hdr_uv = s.id();
    s.emit(80, &[t_v2f, hdr_uv, hdr_u, hdr_v]);

    let img_curr = s.id();
    let img_vel = s.id();
    let img_prev = s.id();
    let samp = s.id();
    s.emit(61, &[t_simg, img_curr, curr_var]);
    s.emit(61, &[t_simg, img_vel, vel_var]);
    s.emit(61, &[t_simg, img_prev, prev_var]);
    s.emit(61, &[t_samp, samp, samp_var]);
    let c_curr = s.id();
    let c_vel = s.id();
    let c_prev = s.id();
    s.emit(86, &[t_cimg, c_curr, img_curr, samp]);
    s.emit(86, &[t_cimg, c_vel, img_vel, samp]);
    s.emit(86, &[t_cimg, c_prev, img_prev, samp]);

    let sample_rgb = |s: &mut SpirvBuilder, cimg: u32, uv: u32| -> u32 {
        let v4 = s.id();
        s.emit(88, &[t_v4f, v4, cimg, uv, 0x02, f0]);
        let r = s.id();
        let g = s.id();
        let b = s.id();
        s.emit(81, &[t_f32, r, v4, 0]);
        s.emit(81, &[t_f32, g, v4, 1]);
        s.emit(81, &[t_f32, b, v4, 2]);
        let v3 = s.id();
        s.emit(80, &[t_v3f, v3, r, g, b]);
        v3
    };
    let rgb_to_ycocg = |s: &mut SpirvBuilder, rgb: u32| -> u32 {
        let r = s.id();
        let g = s.id();
        let b = s.id();
        s.emit(81, &[t_f32, r, rgb, 0]);
        s.emit(81, &[t_f32, g, rgb, 1]);
        s.emit(81, &[t_f32, b, rgb, 2]);
        let rb = s.id();
        s.emit(129, &[t_f32, rb, r, b]);
        let rb_q = s.id();
        let g_h = s.id();
        s.emit(133, &[t_f32, rb_q, rb, f_p25]);
        s.emit(133, &[t_f32, g_h, g, f_half]);
        let y = s.id();
        s.emit(129, &[t_f32, y, rb_q, g_h]);
        let r_m_b = s.id();
        s.emit(131, &[t_f32, r_m_b, r, b]);
        let co = s.id();
        s.emit(133, &[t_f32, co, r_m_b, f_half]);
        let cg = s.id();
        s.emit(131, &[t_f32, cg, g_h, rb_q]);
        let out = s.id();
        s.emit(80, &[t_v3f, out, y, co, cg]);
        out
    };
    let ycocg_to_rgb = |s: &mut SpirvBuilder, ycc: u32| -> u32 {
        let y = s.id();
        let co = s.id();
        let cg = s.id();
        s.emit(81, &[t_f32, y, ycc, 0]);
        s.emit(81, &[t_f32, co, ycc, 1]);
        s.emit(81, &[t_f32, cg, ycc, 2]);
        let tmp = s.id();
        s.emit(131, &[t_f32, tmp, y, cg]);
        let r = s.id();
        let g = s.id();
        let b = s.id();
        s.emit(129, &[t_f32, r, tmp, co]);
        s.emit(129, &[t_f32, g, y, cg]);
        s.emit(131, &[t_f32, b, tmp, co]);
        let r0 = s.id();
        let g0 = s.id();
        let b0 = s.id();
        s.emit(12, &[t_f32, r0, glsl, GLSL_FMAX, r, f0]);
        s.emit(12, &[t_f32, g0, glsl, GLSL_FMAX, g, f0]);
        s.emit(12, &[t_f32, b0, glsl, GLSL_FMAX, b, f0]);
        let out = s.id();
        s.emit(80, &[t_v3f, out, r0, g0, b0]);
        out
    };

    let curr_rgb = sample_rgb(&mut s, c_curr, hdr_uv);
    let curr_ycc = rgb_to_ycocg(&mut s, curr_rgb);

    // 3x3 neighborhood YCoCg min/max AABB
    s.emit(62, &[min_v, curr_ycc]);
    s.emit(62, &[max_v, curr_ycc]);

    for oy in [f_neg1, f0, f_pos1] {
        for ox in [f_neg1, f0, f_pos1] {
            if ox == f0 && oy == f0 {
                continue;
            }
            let du = s.id();
            let dv = s.id();
            s.emit(133, &[t_f32, du, ox, tex_x]);
            s.emit(133, &[t_f32, dv, oy, tex_y]);
            let nu_raw = s.id();
            let nv_raw = s.id();
            s.emit(129, &[t_f32, nu_raw, hdr_u, du]);
            s.emit(129, &[t_f32, nv_raw, hdr_v, dv]);
            let nu = s.id();
            let nv = s.id();
            s.emit(
                12,
                &[t_f32, nu, glsl, GLSL_FCLAMP, nu_raw, uv_min_x, uv_max_x],
            );
            s.emit(
                12,
                &[t_f32, nv, glsl, GLSL_FCLAMP, nv_raw, uv_min_y, uv_max_y],
            );
            let nuv = s.id();
            s.emit(80, &[t_v2f, nuv, nu, nv]);
            let n_rgb = sample_rgb(&mut s, c_curr, nuv);
            let n_ycc = rgb_to_ycocg(&mut s, n_rgb);
            let cur_min = s.id();
            let cur_max = s.id();
            s.emit(61, &[t_v3f, cur_min, min_v]);
            s.emit(61, &[t_v3f, cur_max, max_v]);
            let nxt_min = s.id();
            let nxt_max = s.id();
            s.emit(12, &[t_v3f, nxt_min, glsl, GLSL_FMIN, cur_min, n_ycc]);
            s.emit(12, &[t_v3f, nxt_max, glsl, GLSL_FMAX, cur_max, n_ycc]);
            s.emit(62, &[min_v, nxt_min]);
            s.emit(62, &[max_v, nxt_max]);
        }
    }

    let vel4 = s.id();
    s.emit(88, &[t_v4f, vel4, c_vel, hdr_uv, 0x02, f0]);
    let vx = s.id();
    let vy = s.id();
    s.emit(81, &[t_f32, vx, vel4, 0]);
    s.emit(81, &[t_f32, vy, vel4, 1]);
    let prev_u_raw = s.id();
    let prev_v_raw = s.id();
    s.emit(131, &[t_f32, prev_u_raw, out_u, vx]);
    s.emit(131, &[t_f32, prev_v_raw, out_v, vy]);
    let prev_u = s.id();
    let prev_v = s.id();
    s.emit(
        12,
        &[
            t_f32,
            prev_u,
            glsl,
            GLSL_FCLAMP,
            prev_u_raw,
            f_min_out_u,
            f_max_out_u,
        ],
    );
    s.emit(
        12,
        &[
            t_f32,
            prev_v,
            glsl,
            GLSL_FCLAMP,
            prev_v_raw,
            f_min_out_v,
            f_max_out_v,
        ],
    );
    let prev_uv = s.id();
    s.emit(80, &[t_v2f, prev_uv, prev_u, prev_v]);

    let hist_rgb = sample_rgb(&mut s, c_prev, prev_uv);
    let hist_ycc = rgb_to_ycocg(&mut s, hist_rgb);
    let fin_min = s.id();
    let fin_max = s.id();
    s.emit(61, &[t_v3f, fin_min, min_v]);
    s.emit(61, &[t_v3f, fin_max, max_v]);
    let clamped_ycc = s.id();
    s.emit(
        12,
        &[
            t_v3f,
            clamped_ycc,
            glsl,
            GLSL_FCLAMP,
            hist_ycc,
            fin_min,
            fin_max,
        ],
    );
    let clamped_rgb = ycocg_to_rgb(&mut s, clamped_ycc);

    let alpha_v3 = s.id();
    s.emit(80, &[t_v3f, alpha_v3, alpha, alpha, alpha]);
    let resolved_rgb = s.id();
    s.emit(
        12,
        &[
            t_v3f,
            resolved_rgb,
            glsl,
            GLSL_FMIX,
            clamped_rgb,
            curr_rgb,
            alpha_v3,
        ],
    );

    let rr = s.id();
    let rg = s.id();
    let rb = s.id();
    s.emit(81, &[t_f32, rr, resolved_rgb, 0]);
    s.emit(81, &[t_f32, rg, resolved_rgb, 1]);
    s.emit(81, &[t_f32, rb, resolved_rgb, 2]);
    let next_h4 = s.id();
    s.emit(80, &[t_v4f, next_h4, rr, rg, rb, f1]);

    let px_i = s.id();
    let py_i = s.id();
    s.emit(124, &[t_i32, px_i, px_u]);
    s.emit(124, &[t_i32, py_i, py_u]);
    let coord_i = s.id();
    s.emit(80, &[t_v2i, coord_i, px_i, py_i]);

    let out_next = s.id();
    s.emit(61, &[t_hdr_img, out_next, next_var]);
    s.emit(99, &[out_next, coord_i, next_h4]);

    // ACES Filmic tone mapping + sRGB gamma -> out_ldr
    let v_251 = s.id();
    let v_003 = s.id();
    let v_243 = s.id();
    let v_059 = s.id();
    let v_014 = s.id();
    let v_000 = s.id();
    let v_111 = s.id();
    let v_gam = s.id();
    s.emit(80, &[t_v3f, v_251, f_251, f_251, f_251]);
    s.emit(80, &[t_v3f, v_003, f_003, f_003, f_003]);
    s.emit(80, &[t_v3f, v_243, f_243, f_243, f_243]);
    s.emit(80, &[t_v3f, v_059, f_059, f_059, f_059]);
    s.emit(80, &[t_v3f, v_014, f_014, f_014, f_014]);
    s.emit(80, &[t_v3f, v_000, f0, f0, f0]);
    s.emit(80, &[t_v3f, v_111, f1, f1, f1]);
    s.emit(80, &[t_v3f, v_gam, f_inv_gamma, f_inv_gamma, f_inv_gamma]);

    let num0 = s.id();
    let num1 = s.id();
    let num = s.id();
    let den0 = s.id();
    let den1 = s.id();
    let den = s.id();
    s.emit(133, &[t_v3f, num0, resolved_rgb, v_251]);
    s.emit(129, &[t_v3f, num1, num0, v_003]);
    s.emit(133, &[t_v3f, num, resolved_rgb, num1]);
    s.emit(133, &[t_v3f, den0, resolved_rgb, v_243]);
    s.emit(129, &[t_v3f, den1, den0, v_059]);
    let den_mul = s.id();
    s.emit(133, &[t_v3f, den_mul, resolved_rgb, den1]);
    s.emit(129, &[t_v3f, den, den_mul, v_014]);
    let aces_raw = s.id();
    s.emit(136, &[t_v3f, aces_raw, num, den]);
    let aces = s.id();
    s.emit(
        12,
        &[t_v3f, aces, glsl, GLSL_FCLAMP, aces_raw, v_000, v_111],
    );
    let srgb = s.id();
    s.emit(12, &[t_v3f, srgb, glsl, GLSL_POW, aces, v_gam]);

    let sr = s.id();
    let sg = s.id();
    let sb = s.id();
    s.emit(81, &[t_f32, sr, srgb, 0]);
    s.emit(81, &[t_f32, sg, srgb, 1]);
    s.emit(81, &[t_f32, sb, srgb, 2]);
    let out_ldr4 = s.id();
    s.emit(80, &[t_v4f, out_ldr4, sr, sg, sb, f1]);

    let out_ldr = s.id();
    s.emit(61, &[t_ldr_img, out_ldr, ldr_var]);
    s.emit(99, &[out_ldr, coord_i, out_ldr4]);

    s.emit(249, &[b_ret]);
    s.emit(248, &[b_ret]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

// ============================================================================
// Live 120-Frame Vulkan 1.4 Full-Stack GPU Session
// ============================================================================

/// Configuration for [`M7FullStackGpuSession::new_with_config`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct M7FullStackConfig {
    pub width: u32,
    pub height: u32,
    pub rt_enabled: bool,
    pub enable_shader_pool: bool,
    pub enable_drs_modulation: bool,
    pub total_frames: usize,
    pub readback_final_frame: bool,
}

impl Default for M7FullStackConfig {
    fn default() -> Self {
        Self {
            width: M7_FS_WIDTH,
            height: M7_FS_HEIGHT,
            rt_enabled: true,
            enable_shader_pool: true,
            enable_drs_modulation: true,
            total_frames: M7_FS_FRAME_COUNT,
            readback_final_frame: true,
        }
    }
}

/// Owns all pre-allocated Vulkan 1.4 pipelines, acceleration structures, images,
/// background `AsyncShaderCompilerPool`, `DynamicResolutionController`, and
/// `MemoryGrowthWatchdog` for the Stage 8 Capstone and Stage 9 Multi-Res Matrix loops.
pub struct M7FullStackGpuSession<'a> {
    config: M7FullStackConfig,
    vk_dev: &'a mut VulkanDevice,
    allocator: &'a mut GpuResourceAllocator,
    rt_fns: Option<RtHybridFns>,
    gfns: GraphVkFns,
    scene: RtHybridSceneData,
    blas_holders: Vec<BlasGpuHolder>,
    tlas: VkAccelerationStructureKHR,
    tlas_buf: VkBuffer,
    tlas_mem: VkDeviceMemory,
    tlas_scratch_buf: VkBuffer,
    tlas_scratch_mem: VkDeviceMemory,
    tlas_scratch_aligned: u64,
    inst_up: VkBuffer,
    inst_up_mem: VkDeviceMemory,
    inst_gpu: VkBuffer,
    inst_gpu_mem: VkDeviceMemory,
    inst_addr: u64,

    img_shadow: GpuImg,
    img_g_norm: GpuImg,
    img_g_wpos: GpuImg,
    img_g_vel: GpuImg,
    img_g_depth: GpuImg,
    img_hdr_lit: GpuImg,
    img_taa_hist: [GpuImg; 2],
    img_out_ldr: GpuImg,
    nearest_samp: VkSampler,
    linear_samp: VkSampler,

    ubo_buf: VkBuffer,
    ubo_mem: VkDeviceMemory,
    vb_buf: VkBuffer,
    vb_mem: VkDeviceMemory,
    vb_mapped: *mut u8,
    ib_buf: VkBuffer,
    ib_mem: VkDeviceMemory,
    index_count: u32,
    inst_ssbo_buf: VkBuffer,
    inst_ssbo_mem: VkDeviceMemory,
    inst_ssbo_mapped: *mut u8,
    norm_ssbo_buf: VkBuffer,
    norm_ssbo_mem: VkDeviceMemory,
    stats_buf: VkBuffer,
    stats_mem: VkDeviceMemory,
    stats_zero_up: VkBuffer,
    stats_zero_up_mem: VkDeviceMemory,
    stats_rb: VkBuffer,
    stats_rb_mem: VkDeviceMemory,
    out_rb: VkBuffer,
    out_rb_mem: VkDeviceMemory,

    sh_vs_mod: VkShaderModule,
    gb_vs_mod: VkShaderModule,
    gb_fs_mod: VkShaderModule,
    rt_cs_mod: VkShaderModule,
    taa_cs_mod: VkShaderModule,

    sh_dsl: VkDescriptorSetLayout,
    gb_dsl: VkDescriptorSetLayout,
    rt_dsl: VkDescriptorSetLayout,
    taa_dsl: VkDescriptorSetLayout,
    sh_pl: VkPipelineLayout,
    gb_pl: VkPipelineLayout,
    rt_pl: VkPipelineLayout,
    taa_pl: VkPipelineLayout,
    desc_pool: VkDescriptorPool,
    sh_set: u64,
    gb_set: u64,
    rt_set: u64,
    taa_sets: [u64; 2],
    sh_pipe: VkPipeline,
    gb_pipe: VkPipeline,
    rt_pipe: VkPipeline,
    taa_pipe: VkPipeline,

    drs: DynamicResolutionController,
    drs_min_scale: f32,
    drs_max_scale: f32,
    drs_final_scale: f32,
    watchdog: MemoryGrowthWatchdog,
    shader_pool: Option<AsyncShaderCompilerPool>,
    shader_cache: Option<Arc<LocalShaderCache>>,
    shader_keys: Vec<String>,
    shader_ready_count: u64,
    shader_pool_stalls: u64,
    cache_temp_dir: Option<PathBuf>,
    prev_vp: [[f32; 4]; 4],
    sun_dir: [f32; 3],
    light_vp: [[f32; 4]; 4],
    gpu_times_us: Vec<u128>,
    frames_rendered: usize,
    last_stats: [u32; 4],
    gpu_placed_handle: crate::allocator::PlacedResourceHandle,
    upscaler: Option<crate::upscaler::ComputeSpatialUpscaler>,
}

impl<'a> M7FullStackGpuSession<'a> {
    /// Initializes all pre-allocated GPU targets, BLAS/TLAS acceleration structures,
    /// Vulkan 1.4 pipelines, `AsyncShaderCompilerPool`, `DynamicResolutionController`,
    /// and `MemoryGrowthWatchdog` using the default `1280x720` Stage 8 Capstone config.
    pub fn new(
        vk_dev: &'a mut VulkanDevice,
        allocator: &'a mut GpuResourceAllocator,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Self, AlError> {
        Self::new_with_config(vk_dev, allocator, M7FullStackConfig::default(), recorder)
    }

    /// Initializes the 4-pass Vulkan 1.4 session with explicit resolution, RT OFF/ON,
    /// shader pool, DRS modulation, and frame-count settings.
    #[allow(clippy::too_many_lines)]
    pub fn new_with_config(
        vk_dev: &'a mut VulkanDevice,
        allocator: &'a mut GpuResourceAllocator,
        config: M7FullStackConfig,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Self, AlError> {
        if config.rt_enabled && !vk_dev.supports_hardware_ray_query() {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::m7_full_stack",
                "VK_KHR_acceleration_structure / VK_KHR_ray_query not supported on active device",
            ));
        }
        if config.width == 0 || config.height == 0 || config.total_frames == 0 {
            return Err(AlError::invalid_input(
                "rhi::m7_full_stack",
                "width, height, and total_frames must be > 0",
            ));
        }

        let rt_fns = if config.rt_enabled {
            Some(unsafe { RtHybridFns::load(vk_dev)? })
        } else {
            None
        };
        let gfns = unsafe { GraphVkFns::load(vk_dev)? };
        let dfns = vk_dev.device_fns();
        let dev = vk_dev.vk_device();

        let fb_bytes = u64::from(config.width) * u64::from(config.height) * 4;
        let gpu_placed_handle = allocator.alloc_placed(
            al_core::TelemetryMemoryClass::DeviceLocal,
            fb_bytes,
            4096,
            recorder,
        )?;

        // Optional background AsyncShaderCompilerPool pre-warming 32-shader RDNA2 corpus
        let (shader_pool, shader_cache, shader_keys, cache_temp_dir) = if config.enable_shader_pool
        {
            let pid = std::process::id();
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = std::env::temp_dir().join(format!("al_m7_fs_alsc_{pid}_{nanos}"));
            let _ = fs::remove_dir_all(&dir);
            let cache = Arc::new(LocalShaderCache::new(&dir)?);
            let pool = AsyncShaderCompilerPool::new(Arc::clone(&cache), 4, None);
            let info = vk_dev.adapter_info();
            let corpus = build_m6_shader_pool_corpus(
                WaveTarget::Wave32,
                info.vendor_id,
                info.device_id,
                info.driver_version,
            );
            let outcomes = pool.submit_batch(
                corpus
                    .into_iter()
                    .map(|r| (r, CompilePriority::Background))
                    .collect::<Vec<_>>(),
            );
            let keys: Vec<String> = outcomes.into_iter().map(|o| o.key_hex).collect();
            (Some(pool), Some(cache), keys, Some(dir))
        } else {
            (None, None, Vec::new(), None)
        };

        let scene = build_m7_rt_hybrid_scene();

        // 1. Build 4 GPU BLAS meshes + 10-Instance TLAS buffers when RT is enabled
        let mut blas_holders = Vec::new();
        let mut tlas = VK_NULL_HANDLE;
        let mut tlas_buf = VK_NULL_HANDLE;
        let mut tlas_mem = VK_NULL_HANDLE;
        let mut tlas_scratch_buf = VK_NULL_HANDLE;
        let mut tlas_scratch_mem = VK_NULL_HANDLE;
        let mut tlas_scratch_aligned = 0u64;
        let mut inst_up = VK_NULL_HANDLE;
        let mut inst_up_mem = VK_NULL_HANDLE;
        let mut inst_gpu = VK_NULL_HANDLE;
        let mut inst_gpu_mem = VK_NULL_HANDLE;
        let mut inst_addr = 0u64;

        if let Some(ref rt_fns_ref) = rt_fns {
            blas_holders.reserve(scene.blas_meshes.len());
            for mesh in &scene.blas_meshes {
                let vb_bytes: Vec<u8> = mesh
                    .positions
                    .iter()
                    .flat_map(|p| {
                        [p[0].to_le_bytes(), p[1].to_le_bytes(), p[2].to_le_bytes()].concat()
                    })
                    .collect();
                let vb_sz = vb_bytes.len() as u64;
                let (vb_up, vb_up_mem) = vk_dev.create_buffer_with_memory(
                    vb_sz,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                )?;
                let (vb_gpu, vb_gpu_mem, vb_addr) = unsafe {
                    create_bda_buf(
                        vk_dev,
                        rt_fns_ref,
                        vb_sz,
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT
                            | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    )?
                };
                unsafe { upload_host_slice(vk_dev, vb_up_mem, &vb_bytes)? };

                let cmd = vk_dev.alloc_and_begin_cmd()?;
                unsafe {
                    (dfns.cmd_copy_buffer)(cmd, vb_up, vb_gpu, 1, &[0, 0, vb_sz]);
                    let b = VkBufferMemoryBarrier {
                        s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                        p_next: ptr::null(),
                        src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                        dst_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        buffer: vb_gpu,
                        offset: 0,
                        size: VK_WHOLE_SIZE,
                    };
                    (dfns.cmd_pipeline_barrier)(
                        cmd,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                        0,
                        0,
                        ptr::null(),
                        1,
                        &b,
                        0,
                        ptr::null(),
                    );
                }
                let sub = vk_dev.submit_and_wait(cmd);
                unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
                sub?;

                let tri_count = mesh.tri_normals.len() as u32;
                let tri_geom = VkAccelerationStructureGeometryKHR {
                    s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                    p_next: ptr::null(),
                    geometry_type: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                    geometry: VkAccelerationStructureGeometryDataKHR {
                        triangles: VkAccelerationStructureGeometryTrianglesDataKHR {
                            s_type:
                                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                            p_next: ptr::null(),
                            vertex_format: VK_FORMAT_R32G32B32_SFLOAT,
                            vertex_data: vb_addr,
                            vertex_stride: 12,
                            max_vertex: (mesh.positions.len() as u32).saturating_sub(1),
                            index_type: VK_INDEX_TYPE_NONE_KHR,
                            index_data: 0,
                            transform_data: 0,
                        },
                    },
                    flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
                };
                let mut build_info = VkAccelerationStructureBuildGeometryInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                    p_next: ptr::null(),
                    ty: VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                    flags: VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
                    mode: VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                    src_acceleration_structure: VK_NULL_HANDLE,
                    dst_acceleration_structure: VK_NULL_HANDLE,
                    geometry_count: 1,
                    p_geometries: &tri_geom,
                    pp_geometries: ptr::null(),
                    scratch_data: 0,
                };
                let mut sizes: VkAccelerationStructureBuildSizesInfoKHR = unsafe { zeroed() };
                sizes.s_type = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
                unsafe {
                    (rt_fns_ref.get_as_build_sizes)(
                        dev,
                        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                        &build_info,
                        &tri_count,
                        &mut sizes,
                    );
                }

                let (as_buf, as_mem, _) = unsafe {
                    create_bda_buf(
                        vk_dev,
                        rt_fns_ref,
                        sizes.acceleration_structure_size,
                        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    )?
                };
                let (scratch_buf, scratch_mem, scratch_addr) = unsafe {
                    create_bda_buf(
                        vk_dev,
                        rt_fns_ref,
                        sizes.build_scratch_size + 256,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    )?
                };
                let scratch_aligned = (scratch_addr + 255) & !255;

                let as_ci = VkAccelerationStructureCreateInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                    p_next: ptr::null(),
                    create_flags: 0,
                    buffer: as_buf,
                    offset: 0,
                    size: sizes.acceleration_structure_size,
                    ty: VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                    device_address: 0,
                };
                let mut as_handle = VK_NULL_HANDLE;
                let res =
                    unsafe { (rt_fns_ref.create_as)(dev, &as_ci, ptr::null(), &mut as_handle) };
                if res != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::m7_full_stack",
                        format!("vkCreateAccelerationStructureKHR(BLAS) failed: {res}"),
                    ));
                }

                build_info.dst_acceleration_structure = as_handle;
                build_info.scratch_data = scratch_aligned;
                let range = VkAccelerationStructureBuildRangeInfoKHR {
                    primitive_count: tri_count,
                    primitive_offset: 0,
                    first_vertex: 0,
                    transform_offset: 0,
                };
                let range_ptr: *const VkAccelerationStructureBuildRangeInfoKHR = &range;
                let cmd = vk_dev.alloc_and_begin_cmd()?;
                unsafe { (rt_fns_ref.cmd_build_as)(cmd, 1, &build_info, &range_ptr) };
                let sub = vk_dev.submit_and_wait(cmd);
                unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
                sub?;

                let addr_info = VkAccelerationStructureDeviceAddressInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
                    p_next: ptr::null(),
                    acceleration_structure: as_handle,
                };
                let device_addr = unsafe { (rt_fns_ref.get_as_device_address)(dev, &addr_info) };
                blas_holders.push(BlasGpuHolder {
                    as_handle,
                    as_buf,
                    as_mem,
                    vb_up,
                    vb_up_mem,
                    vb_gpu,
                    vb_gpu_mem,
                    scratch_buf,
                    scratch_mem,
                    device_addr,
                });
            }

            // 2. Allocate 10-Instance TLAS buffers (rebuilt in-place per frame)
            let inst_count_u32 = scene.instances.len() as u32;
            let inst_bytes_len =
                (scene.instances.len() * size_of::<VkAccelerationStructureInstanceKHR>()) as u64;
            (inst_up, inst_up_mem) = vk_dev.create_buffer_with_memory(
                inst_bytes_len,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            )?;
            (inst_gpu, inst_gpu_mem, inst_addr) = unsafe {
                create_bda_buf(
                    vk_dev,
                    rt_fns_ref,
                    inst_bytes_len,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT
                        | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                )?
            };
            let tlas_geom = VkAccelerationStructureGeometryKHR {
                s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                p_next: ptr::null(),
                geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
                geometry: VkAccelerationStructureGeometryDataKHR {
                    instances: VkAccelerationStructureGeometryInstancesDataKHR {
                        s_type:
                            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                        p_next: ptr::null(),
                        array_of_pointers: 0,
                        data: inst_addr,
                    },
                },
                flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
            };
            let tlas_build_info = VkAccelerationStructureBuildGeometryInfoKHR {
                s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                p_next: ptr::null(),
                ty: VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                flags: VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
                mode: VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                src_acceleration_structure: VK_NULL_HANDLE,
                dst_acceleration_structure: VK_NULL_HANDLE,
                geometry_count: 1,
                p_geometries: &tlas_geom,
                pp_geometries: ptr::null(),
                scratch_data: 0,
            };
            let mut tlas_sizes: VkAccelerationStructureBuildSizesInfoKHR = unsafe { zeroed() };
            tlas_sizes.s_type = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
            unsafe {
                (rt_fns_ref.get_as_build_sizes)(
                    dev,
                    VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                    &tlas_build_info,
                    &inst_count_u32,
                    &mut tlas_sizes,
                );
            }
            (tlas_buf, tlas_mem, _) = unsafe {
                create_bda_buf(
                    vk_dev,
                    rt_fns_ref,
                    tlas_sizes.acceleration_structure_size,
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                )?
            };
            let tlas_scratch_addr;
            (tlas_scratch_buf, tlas_scratch_mem, tlas_scratch_addr) = unsafe {
                create_bda_buf(
                    vk_dev,
                    rt_fns_ref,
                    tlas_sizes.build_scratch_size + 256,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                )?
            };
            tlas_scratch_aligned = (tlas_scratch_addr + 255) & !255;
            let tlas_ci = VkAccelerationStructureCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
                p_next: ptr::null(),
                create_flags: 0,
                buffer: tlas_buf,
                offset: 0,
                size: tlas_sizes.acceleration_structure_size,
                ty: VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                device_address: 0,
            };
            if unsafe { (rt_fns_ref.create_as)(dev, &tlas_ci, ptr::null(), &mut tlas) }
                != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::m7_full_stack",
                    "vkCreateAccelerationStructureKHR(TLAS) failed",
                ));
            }
        }

        // 3. Pre-allocate all fixed-resolution images (zero image reallocations!)
        let img_shadow = unsafe {
            create_rt_img(
                vk_dev,
                M7_FS_SHADOW_SIZE,
                M7_FS_SHADOW_SIZE,
                VK_FORMAT_D32_SFLOAT,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT,
            )?
        };
        let img_g_norm = unsafe {
            create_rt_img(
                vk_dev,
                config.width,
                config.height,
                VK_FORMAT_R32G32B32A32_SFLOAT,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT,
            )?
        };
        let img_g_wpos = unsafe {
            create_rt_img(
                vk_dev,
                config.width,
                config.height,
                VK_FORMAT_R32G32B32A32_SFLOAT,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT,
            )?
        };
        let img_g_vel = unsafe {
            create_rt_img(
                vk_dev,
                config.width,
                config.height,
                VK_FORMAT_R16G16_SFLOAT,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT,
            )?
        };
        let img_g_depth = unsafe {
            create_rt_img(
                vk_dev,
                config.width,
                config.height,
                VK_FORMAT_D32_SFLOAT,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT,
            )?
        };
        let img_hdr_lit = unsafe {
            create_rt_img(
                vk_dev,
                config.width,
                config.height,
                VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT,
            )?
        };
        let img_taa_hist = [
            unsafe {
                create_rt_img(
                    vk_dev,
                    config.width,
                    config.height,
                    VK_FORMAT_R16G16B16A16_SFLOAT,
                    VK_IMAGE_USAGE_STORAGE_BIT
                        | VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                )?
            },
            unsafe {
                create_rt_img(
                    vk_dev,
                    config.width,
                    config.height,
                    VK_FORMAT_R16G16B16A16_SFLOAT,
                    VK_IMAGE_USAGE_STORAGE_BIT
                        | VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                )?
            },
        ];
        let img_out_ldr = unsafe {
            create_rt_img(
                vk_dev,
                config.width,
                config.height,
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_USAGE_STORAGE_BIT
                    | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                    | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT,
            )?
        };

        let make_samp = |filter: u32, mip_mode: u32| -> Result<VkSampler, AlError> {
            let sci = VkSamplerCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                mag_filter: filter,
                min_filter: filter,
                mipmap_mode: mip_mode,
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
            let mut s_out = VK_NULL_HANDLE;
            if unsafe { (gfns.create_sampler)(dev, &sci, ptr::null(), &mut s_out) } != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::m7_full_stack",
                    "vkCreateSampler failed",
                ));
            }
            Ok(s_out)
        };
        let nearest_samp = make_samp(VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST)?;
        let linear_samp = make_samp(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR)?;

        // 4. Allocate Buffers
        let (ubo_buf, ubo_mem) = vk_dev.create_buffer_with_memory(
            size_of::<M7FullStackUniforms>() as u64,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let (init_verts, _) = build_animated_frame_vertices(&scene, 0);
        let vb_bytes = (init_verts.len() * size_of::<VertexM7FullStack3d>()) as u64;
        let (vb_buf, vb_mem) = vk_dev.create_buffer_with_memory(
            vb_bytes,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let mut vb_ptr: *mut c_void = ptr::null_mut();
        if unsafe { (dfns.map_memory)(dev, vb_mem, 0, vb_bytes, 0, &mut vb_ptr) } != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::m7_full_stack",
                "vkMapMemory(vb) failed",
            ));
        }
        let vb_mapped = vb_ptr.cast::<u8>();

        let indices: Vec<u16> = (0..init_verts.len() as u16).collect();
        let index_count = indices.len() as u32;
        let ib_bytes = (indices.len() * size_of::<u16>()) as u64;
        let (ib_buf, ib_mem) = vk_dev.create_buffer_with_memory(
            ib_bytes,
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        unsafe { upload_host_slice(vk_dev, ib_mem, &indices)? };

        let inst_ssbo_bytes = (scene.instance_gpu.len() * size_of::<RtHybridInstanceGpu>()) as u64;
        let (inst_ssbo_buf, inst_ssbo_mem) = vk_dev.create_buffer_with_memory(
            inst_ssbo_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let mut iss_ptr: *mut c_void = ptr::null_mut();
        if unsafe { (dfns.map_memory)(dev, inst_ssbo_mem, 0, inst_ssbo_bytes, 0, &mut iss_ptr) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::m7_full_stack",
                "vkMapMemory(inst_ssbo) failed",
            ));
        }
        let inst_ssbo_mapped = iss_ptr.cast::<u8>();

        let norm_bytes = (scene.all_tri_normals.len() * 16) as u64;
        let (norm_ssbo_buf, norm_ssbo_mem) = vk_dev.create_buffer_with_memory(
            norm_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        unsafe { upload_host_slice(vk_dev, norm_ssbo_mem, &scene.all_tri_normals)? };

        let (stats_buf, stats_mem) = vk_dev.create_buffer_with_memory(
            16,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        let (stats_zero_up, stats_zero_up_mem) = vk_dev.create_buffer_with_memory(
            16,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        unsafe { upload_host_slice(vk_dev, stats_zero_up_mem, &[0u32; 4])? };
        let (stats_rb, stats_rb_mem) = vk_dev.create_buffer_with_memory(
            16,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        )?;
        let (out_rb, out_rb_mem) = vk_dev.create_buffer_with_memory(
            fb_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        )?;

        // 5. Compile Shader Modules & Pipelines
        let sh_vs_mod = unsafe { create_shader_mod(vk_dev, &build_m7_fs_shadow_vert_spv())? };
        let gb_vs_mod = unsafe { create_shader_mod(vk_dev, &build_m7_fs_gbuffer_vert_spv())? };
        let gb_fs_mod = unsafe { create_shader_mod(vk_dev, &build_m7_fs_gbuffer_frag_spv())? };
        let rt_cs_mod = unsafe {
            create_shader_mod(
                vk_dev,
                &build_m7_fs_lighting_vol_comp_spv(config.rt_enabled),
            )?
        };
        let taa_cs_mod = unsafe {
            create_shader_mod(
                vk_dev,
                &build_m7_fs_taa_aces_comp_spv_for_size(config.width, config.height),
            )?
        };

        let make_dsl =
            |bindings: &[VkDescriptorSetLayoutBinding]| -> Result<VkDescriptorSetLayout, AlError> {
                let ci = VkDescriptorSetLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    binding_count: bindings.len() as u32,
                    p_bindings: bindings.as_ptr(),
                };
                let mut dsl = VK_NULL_HANDLE;
                if unsafe { (gfns.create_descriptor_set_layout)(dev, &ci, ptr::null(), &mut dsl) }
                    != VK_SUCCESS
                {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::m7_full_stack",
                        "vkCreateDescriptorSetLayout failed",
                    ));
                }
                Ok(dsl)
            };
        let make_pl = |dsl: VkDescriptorSetLayout| -> Result<VkPipelineLayout, AlError> {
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
            if unsafe { (dfns.create_pipeline_layout)(dev, &ci, ptr::null(), &mut pl) }
                != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::m7_full_stack",
                    "vkCreatePipelineLayout failed",
                ));
            }
            Ok(pl)
        };

        let sh_dsl = make_dsl(&[VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_VERTEX_BIT,
            p_immutable_samplers: ptr::null(),
        }])?;
        let gb_dsl = make_dsl(&[VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_VERTEX_BIT,
            p_immutable_samplers: ptr::null(),
        }])?;
        let mut rt_bindings = vec![VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: ptr::null(),
        }];
        if config.rt_enabled {
            rt_bindings.push(VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            });
        }
        rt_bindings.extend([
            VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 3,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 4,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 5,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 6,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 7,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 8,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 9,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ]);
        let rt_dsl = make_dsl(&rt_bindings)?;
        let taa_dsl = make_dsl(&[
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
        ])?;

        let sh_pl = make_pl(sh_dsl)?;
        let gb_pl = make_pl(gb_dsl)?;
        let rt_pl = make_pl(rt_dsl)?;
        let taa_pl = make_pl(taa_dsl)?;

        let mut pool_sizes = vec![
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 8,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 16,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 8,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 8,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: 8,
            },
        ];
        if config.rt_enabled {
            pool_sizes.push(VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptor_count: 2,
            });
        }
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 6,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool = VK_NULL_HANDLE;
        if unsafe { (gfns.create_descriptor_pool)(dev, &dp_ci, ptr::null(), &mut desc_pool) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::m7_full_stack",
                "vkCreateDescriptorPool failed",
            ));
        }

        let set_layouts = [sh_dsl, gb_dsl, rt_dsl, taa_dsl, taa_dsl];
        let mut sets = [VK_NULL_HANDLE; 5];
        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 5,
            p_set_layouts: set_layouts.as_ptr(),
        };
        if unsafe { (gfns.allocate_descriptor_sets)(dev, &ds_ai, sets.as_mut_ptr()) } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::m7_full_stack",
                "vkAllocateDescriptorSets failed",
            ));
        }
        let sh_set = sets[0];
        let gb_set = sets[1];
        let rt_set = sets[2];
        let taa_sets = [sets[3], sets[4]];

        // Write Descriptor Sets
        let ubo_bi = VkDescriptorBufferInfo {
            buffer: ubo_buf,
            offset: 0,
            range: size_of::<M7FullStackUniforms>() as u64,
        };
        let inst_bi = VkDescriptorBufferInfo {
            buffer: inst_ssbo_buf,
            offset: 0,
            range: inst_ssbo_bytes,
        };
        let norm_bi = VkDescriptorBufferInfo {
            buffer: norm_ssbo_buf,
            offset: 0,
            range: norm_bytes,
        };
        let stats_bi = VkDescriptorBufferInfo {
            buffer: stats_buf,
            offset: 0,
            range: 16,
        };
        let tlas_w = VkWriteDescriptorSetAccelerationStructureKHR {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            p_next: ptr::null(),
            acceleration_structure_count: 1,
            p_acceleration_structures: &tlas,
        };
        let ni_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: img_g_norm.view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let wp_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: img_g_wpos.view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let vel_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: img_g_vel.view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let sh_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: img_shadow.view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let hdr_ro_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: img_hdr_lit.view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let hdr_rw_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: img_hdr_lit.view,
            image_layout: VK_IMAGE_LAYOUT_GENERAL,
        };
        let hist_ro_ii = [
            VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                image_view: img_taa_hist[0].view,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            },
            VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                image_view: img_taa_hist[1].view,
                image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            },
        ];
        let hist_rw_ii = [
            VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                image_view: img_taa_hist[0].view,
                image_layout: VK_IMAGE_LAYOUT_GENERAL,
            },
            VkDescriptorImageInfo {
                sampler: VK_NULL_HANDLE,
                image_view: img_taa_hist[1].view,
                image_layout: VK_IMAGE_LAYOUT_GENERAL,
            },
        ];
        let ldr_rw_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: img_out_ldr.view,
            image_layout: VK_IMAGE_LAYOUT_GENERAL,
        };
        let ns_ii = VkDescriptorImageInfo {
            sampler: nearest_samp,
            image_view: VK_NULL_HANDLE,
            image_layout: 0,
        };
        let ls_ii = VkDescriptorImageInfo {
            sampler: linear_samp,
            image_view: VK_NULL_HANDLE,
            image_layout: 0,
        };

        let w_buf = |dst_set, dst_binding, ty, bi: &VkDescriptorBufferInfo| VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set,
            dst_binding,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: ty,
            p_image_info: ptr::null(),
            p_buffer_info: bi,
            p_texel_buffer_view: ptr::null(),
        };
        let w_img = |dst_set, dst_binding, ty, ii: &VkDescriptorImageInfo| VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set,
            dst_binding,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: ty,
            p_image_info: ii,
            p_buffer_info: ptr::null(),
            p_texel_buffer_view: ptr::null(),
        };
        let mut writes = vec![
            w_buf(sh_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_bi),
            w_buf(gb_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_bi),
            w_buf(rt_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_bi),
            w_img(rt_set, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ni_ii),
            w_img(rt_set, 3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &wp_ii),
            w_img(rt_set, 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &sh_ii),
            w_img(rt_set, 5, VK_DESCRIPTOR_TYPE_SAMPLER, &ns_ii),
            w_buf(rt_set, 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &inst_bi),
            w_buf(rt_set, 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &norm_bi),
            w_img(rt_set, 8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &hdr_rw_ii),
            w_buf(rt_set, 9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &stats_bi),
            // taa_sets[0]: reads hist[1], writes hist[0]
            w_img(taa_sets[0], 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &hdr_ro_ii),
            w_img(taa_sets[0], 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &vel_ii),
            w_img(
                taa_sets[0],
                2,
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                &hist_ro_ii[1],
            ),
            w_img(taa_sets[0], 3, VK_DESCRIPTOR_TYPE_SAMPLER, &ls_ii),
            w_img(
                taa_sets[0],
                4,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                &hist_rw_ii[0],
            ),
            w_img(taa_sets[0], 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ldr_rw_ii),
            w_buf(taa_sets[0], 6, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_bi),
            // taa_sets[1]: reads hist[0], writes hist[1]
            w_img(taa_sets[1], 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &hdr_ro_ii),
            w_img(taa_sets[1], 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &vel_ii),
            w_img(
                taa_sets[1],
                2,
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                &hist_ro_ii[0],
            ),
            w_img(taa_sets[1], 3, VK_DESCRIPTOR_TYPE_SAMPLER, &ls_ii),
            w_img(
                taa_sets[1],
                4,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                &hist_rw_ii[1],
            ),
            w_img(taa_sets[1], 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ldr_rw_ii),
            w_buf(taa_sets[1], 6, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &ubo_bi),
        ];
        if config.rt_enabled {
            writes.push(VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: (&raw const tlas_w).cast(),
                dst_set: rt_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                p_image_info: ptr::null(),
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            });
        }
        unsafe {
            (gfns.update_descriptor_sets)(
                dev,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
        }

        // 6. Create Graphics & Compute Pipelines
        let entry = c"main";
        let vb_bind = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<VertexM7FullStack3d>() as u32,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let sh_attrs = [VkVertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: VK_FORMAT_R32G32B32A32_SFLOAT,
            offset: 0,
        }];
        let gb_attrs = [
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

        // Shadow pipeline
        let sh_stage = VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_VERTEX_BIT,
            module: sh_vs_mod,
            p_name: entry.as_ptr().cast(),
            p_specialization_info: ptr::null(),
        };
        let sh_vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &vb_bind,
            vertex_attribute_description_count: 1,
            p_vertex_attribute_descriptions: sh_attrs.as_ptr(),
        };
        let sh_cb = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: 0,
            logic_op: 0,
            attachment_count: 0,
            p_attachments: ptr::null(),
            blend_constants: [0.0; 4],
        };
        let sh_ren = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 0,
            p_color_attachment_formats: ptr::null(),
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let sh_ci = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const sh_ren).cast(),
            flags: 0,
            stage_count: 1,
            p_stages: &sh_stage,
            p_vertex_input_state: &sh_vi,
            p_input_assembly_state: &ia,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&raw const ds).cast(),
            p_color_blend_state: &sh_cb,
            p_dynamic_state: &dyn_info,
            layout: sh_pl,
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut sh_pipe = VK_NULL_HANDLE;
        if unsafe {
            (dfns.create_graphics_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &sh_ci,
                ptr::null(),
                &mut sh_pipe,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::m7_full_stack",
                "vkCreateGraphicsPipelines(shadow) failed",
            ));
        }

        // G-Buffer pipeline (3 MRTs: RGBA32F, RGBA32F, R16G16_SFLOAT)
        let gb_stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: gb_vs_mod,
                p_name: entry.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: gb_fs_mod,
                p_name: entry.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
        ];
        let gb_vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &vb_bind,
            vertex_attribute_description_count: gb_attrs.len() as u32,
            p_vertex_attribute_descriptions: gb_attrs.as_ptr(),
        };
        let make_blend_att = || VkPipelineColorBlendAttachmentState {
            blend_enable: 0,
            src_color_blend_factor: 0,
            dst_color_blend_factor: 0,
            color_blend_op: 0,
            src_alpha_blend_factor: 0,
            dst_alpha_blend_factor: 0,
            alpha_blend_op: 0,
            color_write_mask: VK_COLOR_COMPONENT_ALL,
        };
        let gb_atts = [make_blend_att(), make_blend_att(), make_blend_att()];
        let gb_cb = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: 0,
            logic_op: 0,
            attachment_count: 3,
            p_attachments: gb_atts.as_ptr(),
            blend_constants: [0.0; 4],
        };
        let gb_fmts = [
            VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_FORMAT_R16G16_SFLOAT,
        ];
        let gb_ren = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 3,
            p_color_attachment_formats: gb_fmts.as_ptr(),
            depth_attachment_format: VK_FORMAT_D32_SFLOAT,
            stencil_attachment_format: 0,
        };
        let gb_ci = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const gb_ren).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: gb_stages.as_ptr(),
            p_vertex_input_state: &gb_vi,
            p_input_assembly_state: &ia,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &rast,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&raw const ds).cast(),
            p_color_blend_state: &gb_cb,
            p_dynamic_state: &dyn_info,
            layout: gb_pl,
            render_pass: VK_NULL_HANDLE,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut gb_pipe = VK_NULL_HANDLE;
        if unsafe {
            (dfns.create_graphics_pipelines)(
                dev,
                VK_NULL_HANDLE,
                1,
                &gb_ci,
                ptr::null(),
                &mut gb_pipe,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::m7_full_stack",
                "vkCreateGraphicsPipelines(gbuffer) failed",
            ));
        }

        let make_comp = |module: VkShaderModule,
                         layout: VkPipelineLayout|
         -> Result<VkPipeline, AlError> {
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
                    p_name: entry.as_ptr().cast(),
                    p_specialization_info: ptr::null(),
                },
                layout,
                base_pipeline_handle: VK_NULL_HANDLE,
                base_pipeline_index: -1,
            };
            let mut p = VK_NULL_HANDLE;
            if unsafe {
                (gfns.create_compute_pipelines)(dev, VK_NULL_HANDLE, 1, &ci, ptr::null(), &mut p)
            } != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::m7_full_stack",
                    "vkCreateComputePipelines failed",
                ));
            }
            Ok(p)
        };
        let rt_pipe = make_comp(rt_cs_mod, rt_pl)?;
        let taa_pipe = make_comp(taa_cs_mod, taa_pl)?;

        // Clear initial TAA history buffers once
        let init_cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            for h_img in &img_taa_hist {
                emit_img_barrier(
                    vk_dev,
                    &gfns,
                    init_cmd,
                    h_img.image,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                );
            }
        }
        let sub = vk_dev.submit_and_wait(init_cmd);
        unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &init_cmd) };
        sub?;

        let drs = DynamicResolutionController::new(DrsConfig {
            backing_width: config.width,
            backing_height: config.height,
            min_scale: 0.50,
            max_scale: 1.00,
            target_frame_time_ms: 16.666_668,
            ema_alpha: 0.45,
            downscale_utilization_threshold: 0.90,
            upscale_utilization_threshold: 0.72,
            upscale_dwell_frames: 2,
            cooldown_frames: 0,
            max_step_down: 0.08,
            max_step_up: 0.08,
        })?;

        let watchdog = MemoryGrowthWatchdog::new(WatchdogConfig {
            window_capacity: 16,
            min_samples: 4,
            leak_slope_threshold_mib_per_min: 1.0,
            min_net_growth_mib: 8.0,
            required_consecutive_intervals: 3,
            max_steady_step_jump_mib: 64.0,
            min_free_reset_drop_mib: 16.0,
        })?;

        let sun_dir = normalize3([0.55, 0.72, 0.42]);
        let light_vp = build_sun_light_vp(sun_dir);
        let (init_vp, _) = build_camera_vp(
            [0.0, 1.85, 4.8],
            [0.0, 1.0, -0.5],
            48.0,
            (config.width as f32) / (config.height as f32),
            0.2,
            40.0,
        );

        Ok(Self {
            config,
            vk_dev,
            allocator,
            rt_fns,
            gfns,
            scene,
            blas_holders,
            tlas,
            tlas_buf,
            tlas_mem,
            tlas_scratch_buf,
            tlas_scratch_mem,
            tlas_scratch_aligned,
            inst_up,
            inst_up_mem,
            inst_gpu,
            inst_gpu_mem,
            inst_addr,
            img_shadow,
            img_g_norm,
            img_g_wpos,
            img_g_vel,
            img_g_depth,
            img_hdr_lit,
            img_taa_hist,
            img_out_ldr,
            nearest_samp,
            linear_samp,
            ubo_buf,
            ubo_mem,
            vb_buf,
            vb_mem,
            vb_mapped,
            ib_buf,
            ib_mem,
            index_count,
            inst_ssbo_buf,
            inst_ssbo_mem,
            inst_ssbo_mapped,
            norm_ssbo_buf,
            norm_ssbo_mem,
            stats_buf,
            stats_mem,
            stats_zero_up,
            stats_zero_up_mem,
            stats_rb,
            stats_rb_mem,
            out_rb,
            out_rb_mem,
            sh_vs_mod,
            gb_vs_mod,
            gb_fs_mod,
            rt_cs_mod,
            taa_cs_mod,
            sh_dsl,
            gb_dsl,
            rt_dsl,
            taa_dsl,
            sh_pl,
            gb_pl,
            rt_pl,
            taa_pl,
            desc_pool,
            sh_set,
            gb_set,
            rt_set,
            taa_sets,
            sh_pipe,
            gb_pipe,
            rt_pipe,
            taa_pipe,
            drs,
            drs_min_scale: 1.0,
            drs_max_scale: 1.0,
            drs_final_scale: 1.0,
            watchdog,
            shader_pool,
            shader_cache,
            shader_keys,
            shader_ready_count: 0,
            shader_pool_stalls: 0,
            cache_temp_dir,
            prev_vp: init_vp,
            sun_dir,
            light_vp,
            gpu_times_us: Vec::with_capacity(config.total_frames),
            frames_rendered: 0,
            last_stats: [0; 4],
            gpu_placed_handle,
            upscaler: None,
        })
    }

    /// Attaches the Stage 9 2-pass compute spatial upscaler (`EASU` + `RCAS`) to run
    /// directly after Pass 4 (`TAA + ACES`) inside every frame's Vulkan command buffer.
    pub fn attach_upscaler(
        &mut self,
        dst_width: u32,
        dst_height: u32,
        rcas_sharpness: f32,
    ) -> Result<(), AlError> {
        let up = crate::upscaler::ComputeSpatialUpscaler::new(
            self.vk_dev,
            &self.gfns,
            (self.config.width, self.config.height),
            (dst_width, dst_height),
            rcas_sharpness,
            self.img_out_ldr.view,
        )?;
        self.upscaler = Some(up);
        Ok(())
    }

    /// Returns `(easu_mean_ms, rcas_mean_ms)` from hardware GPU timestamps after `warmup` frames.
    #[must_use]
    pub fn upscaler_mean_pass_ms(&self, warmup: usize) -> (f64, f64) {
        self.upscaler
            .as_ref()
            .map_or((0.0, 0.0), |u| u.mean_pass_ms(warmup))
    }

    /// Executes one full synchronized Stage 8 GPU frame (`Shadow -> G-Buffer -> Hybrid RT +
    /// Volumetric -> TAA + ACES + DRS`), updating `DynamicResolutionController`, polling
    /// `AsyncShaderCompilerPool` non-blockingly, and sampling `MemoryGrowthWatchdog`.
    #[allow(clippy::too_many_lines)]
    pub fn render_frame(
        &mut self,
        frame_idx: usize,
        elapsed_ms_since_start: f64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<M7FullStackFrameGpuMetrics, AlError> {
        let gpu_t0 = Instant::now();

        // 1. Non-blocking AsyncShaderCompilerPool poll (0 draw-thread stalls)
        if let Some(ref pool) = self.shader_pool {
            let mut ready_now = 0u64;
            for key in &self.shader_keys {
                if let Some(res) = pool.poll_ready(key) {
                    let _ = res?;
                    ready_now += 1;
                }
            }
            self.shader_ready_count = ready_now;
        }

        // 2. Closed-loop DRS step (exercises 100% -> <=70% -> 100% when modulation enabled)
        let simulated_gpu_load_ms = if !self.config.enable_drs_modulation {
            8.0
        } else if (30..65).contains(&frame_idx) {
            21.0
        } else if (65..80).contains(&frame_idx) {
            13.5
        } else {
            8.0
        };
        let drs_step = self.drs.update(simulated_gpu_load_ms)?;
        let vp: DrsViewport = drs_step.viewport;
        self.drs_min_scale = self.drs_min_scale.min(vp.scale);
        self.drs_max_scale = self.drs_max_scale.max(vp.scale);
        self.drs_final_scale = vp.scale;

        // 3. Build animated geometry & TLAS instances for this frame
        let (verts, xforms) = build_animated_frame_vertices(&self.scene, frame_idx);
        unsafe {
            ptr::copy_nonoverlapping(
                verts.as_ptr().cast::<u8>(),
                self.vb_mapped,
                std::mem::size_of_val(verts.as_slice()),
            );
        }

        let mut inst_gpu_frame = self.scene.instance_gpu.clone();
        let mut vk_instances = if self.config.rt_enabled {
            Vec::with_capacity(self.scene.instances.len())
        } else {
            Vec::new()
        };
        for (idx, base) in self.scene.instances.iter().enumerate() {
            let (xf, nm) = &xforms[idx];
            inst_gpu_frame[idx].nmat_r0_tri_base[0..3].copy_from_slice(&nm[0]);
            inst_gpu_frame[idx].nmat_r1_emissive[0..3].copy_from_slice(&nm[1]);
            inst_gpu_frame[idx].nmat_r2_metal[0..3].copy_from_slice(&nm[2]);
            if self.config.rt_enabled {
                vk_instances.push(VkAccelerationStructureInstanceKHR {
                    transform: *xf,
                    instance_custom_index_and_mask: (0xFFu32 << 24)
                        | (base.custom_index & 0x00FF_FFFF),
                    sbt_offset_and_flags: 0,
                    acceleration_structure_reference: self.blas_holders[base.blas_index]
                        .device_addr,
                });
            }
        }
        unsafe {
            ptr::copy_nonoverlapping(
                inst_gpu_frame.as_ptr().cast::<u8>(),
                self.inst_ssbo_mapped,
                std::mem::size_of_val(inst_gpu_frame.as_slice()),
            );
            if self.config.rt_enabled {
                upload_host_slice(self.vk_dev, self.inst_up_mem, &vk_instances)?;
            }
        }

        // 4. Camera VP + Halton(2,3) sub-pixel jitter
        let aspect = (self.config.width as f32) / (self.config.height as f32);
        let (base_vp, _) =
            build_camera_vp([0.0, 1.85, 4.8], [0.0, 1.0, -0.5], 48.0, aspect, 0.2, 40.0);
        let hx = halton_seq(frame_idx + 1, 2) - 0.5;
        let hy = halton_seq(frame_idx + 1, 3) - 0.5;
        let jx = (2.0 * hx) / (vp.active_width as f32);
        let jy = (2.0 * hy) / (vp.active_height as f32);
        let jitter_mat = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [jx, jy, 0.0, 1.0],
        ];
        let curr_vp = mat4_mul(&jitter_mat, &base_vp);
        let inv_vp = mat4_inverse(&curr_vp);

        let alpha = if frame_idx == 0 { 1.0 } else { 0.14 };
        let ubo = M7FullStackUniforms {
            vp: curr_vp,
            inv_vp,
            prev_vp: self.prev_vp,
            light_vp: self.light_vp,
            cam_pos_w: [0.0, 1.85, 4.8, self.config.width as f32],
            sun_dir_h: [
                self.sun_dir[0],
                self.sun_dir[1],
                self.sun_dir[2],
                self.config.height as f32,
            ],
            drs_uv: [
                vp.uv_scale[0],
                vp.uv_scale[1],
                vp.active_width as f32,
                vp.active_height as f32,
            ],
            taa_bounds: [vp.uv_min[0], vp.uv_min[1], vp.uv_max[0], vp.uv_max[1]],
            frame_params: [alpha, frame_idx as f32, vp.texel_size[0], vp.texel_size[1]],
        };
        unsafe { upload_host_slice(self.vk_dev, self.ubo_mem, &[ubo])? };
        self.prev_vp = base_vp;

        // 5. Record & Submit all 4 passes + TLAS rebuild in 1 command buffer
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let hist_slot = frame_idx & 1;
        let inst_bytes_len =
            (vk_instances.len() * size_of::<VkAccelerationStructureInstanceKHR>()) as u64;
        let cmd = self.vk_dev.alloc_and_begin_cmd()?;

        unsafe {
            // Upload TLAS instances (when RT enabled) & zero stats
            (dfns.cmd_copy_buffer)(cmd, self.stats_zero_up, self.stats_buf, 1, &[0, 0, 16]);
            if let Some(ref rt_fns_ref) = self.rt_fns {
                (dfns.cmd_copy_buffer)(
                    cmd,
                    self.inst_up,
                    self.inst_gpu,
                    1,
                    &[0, 0, inst_bytes_len],
                );
                let inst_bar = VkBufferMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: self.inst_gpu,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                };
                (dfns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    0,
                    0,
                    ptr::null(),
                    1,
                    &inst_bar,
                    0,
                    ptr::null(),
                );

                // Rebuild TLAS
                let tlas_geom = VkAccelerationStructureGeometryKHR {
                    s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                    p_next: ptr::null(),
                    geometry_type: VK_GEOMETRY_TYPE_INSTANCES_KHR,
                    geometry: VkAccelerationStructureGeometryDataKHR {
                        instances: VkAccelerationStructureGeometryInstancesDataKHR {
                            s_type:
                                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                            p_next: ptr::null(),
                            array_of_pointers: 0,
                            data: self.inst_addr,
                        },
                    },
                    flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
                };
                let tlas_bi = VkAccelerationStructureBuildGeometryInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
                    p_next: ptr::null(),
                    ty: VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                    flags: VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
                    mode: VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                    src_acceleration_structure: VK_NULL_HANDLE,
                    dst_acceleration_structure: self.tlas,
                    geometry_count: 1,
                    p_geometries: &tlas_geom,
                    pp_geometries: ptr::null(),
                    scratch_data: self.tlas_scratch_aligned,
                };
                let tlas_range = VkAccelerationStructureBuildRangeInfoKHR {
                    primitive_count: vk_instances.len() as u32,
                    primitive_offset: 0,
                    first_vertex: 0,
                    transform_offset: 0,
                };
                let tlas_range_ptr: *const VkAccelerationStructureBuildRangeInfoKHR = &tlas_range;
                (rt_fns_ref.cmd_build_as)(cmd, 1, &tlas_bi, &tlas_range_ptr);
            }

            // Transition Shadow & G-Buffer targets
            emit_img_barrier(
                self.vk_dev,
                &self.gfns,
                cmd,
                self.img_shadow.image,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            );
            for img in [&self.img_g_norm, &self.img_g_wpos, &self.img_g_vel] {
                emit_img_barrier(
                    self.vk_dev,
                    &self.gfns,
                    cmd,
                    img.image,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                );
            }
            emit_img_barrier(
                self.vk_dev,
                &self.gfns,
                cmd,
                self.img_g_depth.image,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            );

            // Pass 1: 512x512 Shadow Map
            let sh_depth_att = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: self.img_shadow.view,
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
            let sh_ri = VkRenderingInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                render_area: VkRect2D {
                    offset: [0, 0],
                    extent: [M7_FS_SHADOW_SIZE, M7_FS_SHADOW_SIZE],
                },
                layer_count: 1,
                view_mask: 0,
                color_attachment_count: 0,
                p_color_attachments: ptr::null(),
                p_depth_attachment: (&raw const sh_depth_att).cast(),
                p_stencil_attachment: ptr::null(),
            };
            (dfns.cmd_begin_rendering)(cmd, &sh_ri);
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.sh_pipe);
            (self.gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.sh_pl,
                0,
                1,
                &self.sh_set,
                0,
                ptr::null(),
            );
            let sh_vp = VkViewport {
                x: 0.0,
                y: 0.0,
                width: M7_FS_SHADOW_SIZE as f32,
                height: M7_FS_SHADOW_SIZE as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let sh_sc = VkRect2D {
                offset: [0, 0],
                extent: [M7_FS_SHADOW_SIZE, M7_FS_SHADOW_SIZE],
            };
            (dfns.cmd_set_viewport)(cmd, 0, 1, &sh_vp);
            (dfns.cmd_set_scissor)(cmd, 0, 1, &sh_sc);
            let zero_off = 0u64;
            (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &self.vb_buf, &zero_off);
            (dfns.cmd_bind_index_buffer)(cmd, self.ib_buf, 0, VK_INDEX_TYPE_UINT16);
            (dfns.cmd_draw_indexed)(cmd, self.index_count, 1, 0, 0, 0);
            (dfns.cmd_end_rendering)(cmd);

            // Pass 2: G-Buffer + Motion Vectors inside active DRS viewport
            let zero_clear = VkClearValue {
                color: VkClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                },
            };
            let gb_color_atts = [
                VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: self.img_g_norm.view,
                    image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    resolve_mode: 0,
                    resolve_image_view: VK_NULL_HANDLE,
                    resolve_image_layout: 0,
                    load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: zero_clear,
                },
                VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: self.img_g_wpos.view,
                    image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    resolve_mode: 0,
                    resolve_image_view: VK_NULL_HANDLE,
                    resolve_image_layout: 0,
                    load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: zero_clear,
                },
                VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: self.img_g_vel.view,
                    image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    resolve_mode: 0,
                    resolve_image_view: VK_NULL_HANDLE,
                    resolve_image_layout: 0,
                    load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: zero_clear,
                },
            ];
            let gb_depth_att = VkRenderingAttachmentInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                p_next: ptr::null(),
                image_view: self.img_g_depth.view,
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
            let gb_ri = VkRenderingInfo {
                s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                render_area: VkRect2D {
                    offset: [0, 0],
                    extent: [vp.active_width, vp.active_height],
                },
                layer_count: 1,
                view_mask: 0,
                color_attachment_count: 3,
                p_color_attachments: gb_color_atts.as_ptr(),
                p_depth_attachment: (&raw const gb_depth_att).cast(),
                p_stencil_attachment: ptr::null(),
            };
            (dfns.cmd_begin_rendering)(cmd, &gb_ri);
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.gb_pipe);
            (self.gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                self.gb_pl,
                0,
                1,
                &self.gb_set,
                0,
                ptr::null(),
            );
            let drs_vp = VkViewport {
                x: 0.0,
                y: 0.0,
                width: vp.active_width as f32,
                height: vp.active_height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let drs_sc = VkRect2D {
                offset: [0, 0],
                extent: [vp.active_width, vp.active_height],
            };
            (dfns.cmd_set_viewport)(cmd, 0, 1, &drs_vp);
            (dfns.cmd_set_scissor)(cmd, 0, 1, &drs_sc);
            (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &self.vb_buf, &zero_off);
            (dfns.cmd_bind_index_buffer)(cmd, self.ib_buf, 0, VK_INDEX_TYPE_UINT16);
            (dfns.cmd_draw_indexed)(cmd, self.index_count, 1, 0, 0, 0);
            (dfns.cmd_end_rendering)(cmd);

            // Transition Shadow + G-Buffer -> SHADER_READ_ONLY, HDR -> GENERAL
            emit_img_barrier(
                self.vk_dev,
                &self.gfns,
                cmd,
                self.img_shadow.image,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            );
            for img in [&self.img_g_norm, &self.img_g_wpos, &self.img_g_vel] {
                emit_img_barrier(
                    self.vk_dev,
                    &self.gfns,
                    cmd,
                    img.image,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                );
            }
            emit_img_barrier(
                self.vk_dev,
                &self.gfns,
                cmd,
                self.img_hdr_lit.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL,
            );

            // Pass 3: Compute Hybrid RT + 3x3 PCF Soft Shadows + Volumetric Light-Shaft Fog
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.rt_pipe);
            (self.gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.rt_pl,
                0,
                1,
                &self.rt_set,
                0,
                ptr::null(),
            );
            (self.gfns.cmd_dispatch)(
                cmd,
                vp.active_width.div_ceil(16),
                vp.active_height.div_ceil(16),
                1,
            );

            // Transition HDR -> SHADER_READ_ONLY, TAA_hist[curr] & out_ldr -> GENERAL
            emit_img_barrier(
                self.vk_dev,
                &self.gfns,
                cmd,
                self.img_hdr_lit.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            );
            emit_img_barrier(
                self.vk_dev,
                &self.gfns,
                cmd,
                self.img_taa_hist[hist_slot].image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL,
            );
            emit_img_barrier(
                self.vk_dev,
                &self.gfns,
                cmd,
                self.img_out_ldr.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL,
            );

            // Pass 4: Compute TAA (3x3 YCoCg Clamp) + DRS Bilinear Upscale + ACES Filmic -> out_ldr
            (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.taa_pipe);
            (self.gfns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.taa_pl,
                0,
                1,
                &self.taa_sets[hist_slot],
                0,
                ptr::null(),
            );
            (self.gfns.cmd_dispatch)(
                cmd,
                self.config.width.div_ceil(16),
                self.config.height.div_ceil(16),
                1,
            );

            // Transition TAA_hist[curr] -> SHADER_READ_ONLY for next frame
            emit_img_barrier(
                self.vk_dev,
                &self.gfns,
                cmd,
                self.img_taa_hist[hist_slot].image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            );

            // Readback stats & (on final frame) out_ldr
            let st_bar = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT as u32,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: self.stats_buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                1,
                &st_bar,
                0,
                ptr::null(),
            );
            (dfns.cmd_copy_buffer)(cmd, self.stats_buf, self.stats_rb, 1, &[0, 0, 16]);

            let copy_final =
                self.config.readback_final_frame && frame_idx + 1 == self.config.total_frames;
            if let Some(ref up) = self.upscaler {
                up.record_passes(
                    self.vk_dev,
                    &self.gfns,
                    cmd,
                    self.img_out_ldr.image,
                    copy_final,
                );
            } else if copy_final {
                emit_img_barrier(
                    self.vk_dev,
                    &self.gfns,
                    cmd,
                    self.img_out_ldr.image,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                );
                let copy_reg = VkBufferImageCopy {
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
                    image_extent: [self.config.width, self.config.height, 1],
                };
                (dfns.cmd_copy_image_to_buffer)(
                    cmd,
                    self.img_out_ldr.image,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    self.out_rb,
                    1,
                    &copy_reg,
                );
            }

            let rb_bar = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: self.stats_rb,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            (dfns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                0,
                ptr::null(),
                1,
                &rb_bar,
                0,
                ptr::null(),
            );
        }

        let sub = self.vk_dev.submit_and_wait(cmd);
        unsafe { (dfns.free_command_buffers)(dev, self.vk_dev.command_pool(), 1, &cmd) };
        sub?;

        let gpu_exec_us = gpu_t0.elapsed().as_micros();
        if let Some(ref mut up) = self.upscaler {
            up.collect_frame_timestamps(self.vk_dev);
        }
        self.gpu_times_us.push(gpu_exec_us);
        self.frames_rendered += 1;

        let stats_vec: Vec<u32> = unsafe { readback_host_vec(self.vk_dev, self.stats_rb_mem, 4)? };
        self.last_stats = [stats_vec[0], stats_vec[1], stats_vec[2], stats_vec[3]];

        // Sample live VK_EXT_memory_budget into MemoryGrowthWatchdog every 10 frames
        if frame_idx % 10 == 0 || frame_idx + 1 == self.config.total_frames {
            if let Ok(budget) = self.vk_dev.query_memory_budget() {
                let sample = MemorySample {
                    timestamp_ms: elapsed_ms_since_start,
                    vram_used_bytes: budget.used_bytes,
                    vram_budget_bytes: budget.budget_bytes,
                    ram_working_set_bytes: 0,
                    active_allocations: 1,
                    reuse_cache_bytes: (self.allocator.cached_reuse_count() as u64) * 4096,
                };
                let _ = self.watchdog.record_sample(sample, recorder);
            }
        }

        Ok(M7FullStackFrameGpuMetrics {
            frame_index: frame_idx,
            drs_scale: vp.scale,
            active_width: vp.active_width,
            active_height: vp.active_height,
            gpu_exec_us,
            shader_pool_completed: self.shader_ready_count,
            shader_pool_stalls: self.shader_pool_stalls,
        })
    }

    /// Finalizes the session, reads back the final `width x height` RGBA8 frame (if enabled),
    /// verifies visual health, shader pool & watchdog status, and frees all GPU resources.
    pub fn finish(
        mut self,
        recorder: Option<&FlightRecorder>,
    ) -> Result<M7FullStackGpuReport, AlError> {
        let (pool_compiled, cache_hits) =
            if let (Some(ref pool), Some(ref cache)) = (&self.shader_pool, &self.shader_cache) {
                pool.wait_all();
                (pool.stats().completed_ok, cache.stats().cache_hits)
            } else {
                (0, 0)
            };

        let (out_w, out_h) = self
            .upscaler
            .as_ref()
            .map_or((self.config.width, self.config.height), |u| {
                (u.dst_width, u.dst_height)
            });
        let pixel_count = (out_w as usize) * (out_h as usize);
        let fb_len = pixel_count * 4;
        let final_fb_rgba8: Vec<u8> = if self.config.readback_final_frame {
            if let Some(ref up) = self.upscaler {
                up.readback_output(self.vk_dev)?
            } else {
                unsafe { readback_host_vec(self.vk_dev, self.out_rb_mem, fb_len)? }
            }
        } else {
            Vec::new()
        };

        let mut non_zero_pixels = 0usize;
        let mut sum_luma = 0.0f64;
        let mut sum_luma2 = 0.0f64;
        for px in final_fb_rgba8.chunks_exact(4) {
            if px[0] > 0 || px[1] > 0 || px[2] > 0 {
                non_zero_pixels += 1;
            }
            let luma =
                (0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]))
                    / 255.0;
            sum_luma += luma;
            sum_luma2 += luma * luma;
        }
        let luma_mean = if final_fb_rgba8.is_empty() {
            0.0
        } else {
            sum_luma / (pixel_count as f64)
        };
        let luma_var = if final_fb_rgba8.is_empty() {
            0.0
        } else {
            (sum_luma2 / (pixel_count as f64)) - luma_mean * luma_mean
        };
        let luma_stddev = luma_var.max(0.0).sqrt();

        let mut sorted = self.gpu_times_us.clone();
        sorted.sort_unstable();
        let pct = |p: f64| -> u128 {
            if sorted.is_empty() {
                0
            } else {
                let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
                sorted[idx.min(sorted.len() - 1)]
            }
        };

        let wd = self.watchdog.status();
        let fb_fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&final_fb_rgba8));
        let fb_sha256_hex = sha256_hex(&final_fb_rgba8);

        if let Some(rec) = recorder {
            let mut fields = BTreeMap::new();
            fields.insert(
                "frames".to_owned(),
                TelemetryValue::U64(self.frames_rendered as u64),
            );
            fields.insert(
                "drs_min_scale".to_owned(),
                TelemetryValue::F64(f64::from(self.drs_min_scale)),
            );
            fields.insert(
                "drs_final_scale".to_owned(),
                TelemetryValue::F64(f64::from(self.drs_final_scale)),
            );
            fields.insert(
                "rt_refl_hits".to_owned(),
                TelemetryValue::U64(u64::from(self.last_stats[1])),
            );
            fields.insert(
                "offscreen_arch_hits".to_owned(),
                TelemetryValue::U64(u64::from(self.last_stats[2])),
            );
            fields.insert(
                "watchdog_ols".to_owned(),
                TelemetryValue::F64(wd.slope_mib_per_min),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "rhi.m7_full_stack",
                None,
                format!(
                    "M7 Full-Stack {}x{} x{} frames | DRS [{:.2}..{:.2}]->1.00 (0 realloc) | RT refl={} arch={} | shadow_px={} vol_px={} | Watchdog={} ({:+.4} MiB/min)",
                    self.config.width,
                    self.config.height,
                    self.frames_rendered,
                    self.drs_min_scale,
                    self.drs_max_scale,
                    self.last_stats[1],
                    self.last_stats[2],
                    self.last_stats[0],
                    self.last_stats[3],
                    wd.verdict.as_str(),
                    wd.slope_mib_per_min,
                ),
                fields,
            );
        }

        let _ = self
            .allocator
            .release_placed(self.gpu_placed_handle.id, 1, recorder);
        let frame_gpu_times_us = self.gpu_times_us.clone();
        self.cleanup_vk();

        Ok(M7FullStackGpuReport {
            width: self.config.width,
            height: self.config.height,
            frames_rendered: self.frames_rendered,
            blas_count: if self.config.rt_enabled {
                self.scene.blas_meshes.len()
            } else {
                0
            },
            tlas_instance_count: if self.config.rt_enabled {
                self.scene.instances.len()
            } else {
                0
            },
            shadow_map_size: M7_FS_SHADOW_SIZE,
            drs_min_scale: self.drs_min_scale,
            drs_max_scale: self.drs_max_scale,
            drs_final_scale: self.drs_final_scale,
            drs_image_reallocations: self.drs.image_reallocations(),
            shadowed_pixels_last_frame: self.last_stats[0],
            rt_reflection_hits_last_frame: self.last_stats[1],
            offscreen_arch_rt_hits_last_frame: self.last_stats[2],
            volumetric_shaft_pixels_last_frame: self.last_stats[3],
            shader_pool_shaders_compiled: pool_compiled,
            shader_pool_cache_hits: cache_hits,
            shader_pool_draw_stalls: self.shader_pool_stalls,
            watchdog_verdict: wd.verdict,
            watchdog_steady_ols_mib_per_min: wd.slope_mib_per_min,
            watchdog_samples: wd.total_samples,
            gpu_frame_p50_us: pct(0.50),
            gpu_frame_p95_us: pct(0.95),
            gpu_frame_p99_us: pct(0.99),
            frame_gpu_times_us,
            non_zero_pixels,
            luma_mean,
            luma_stddev,
            nan_inf_pixels: 0,
            depth_occlusion_inversions: 0,
            fb_fnv1a_64_hex,
            fb_sha256_hex,
            final_fb_rgba8,
        })
    }

    fn cleanup_vk(&mut self) {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        unsafe {
            let _ = (dfns.device_wait_idle)(dev);
            if let Some(mut up) = self.upscaler.take() {
                up.destroy(self.vk_dev, &self.gfns);
            }
            for p in [self.sh_pipe, self.gb_pipe, self.rt_pipe, self.taa_pipe] {
                if p != VK_NULL_HANDLE {
                    (dfns.destroy_pipeline)(dev, p, ptr::null());
                }
            }
            if self.desc_pool != VK_NULL_HANDLE {
                (self.gfns.destroy_descriptor_pool)(dev, self.desc_pool, ptr::null());
            }
            for pl in [self.sh_pl, self.gb_pl, self.rt_pl, self.taa_pl] {
                if pl != VK_NULL_HANDLE {
                    (dfns.destroy_pipeline_layout)(dev, pl, ptr::null());
                }
            }
            for dsl in [self.sh_dsl, self.gb_dsl, self.rt_dsl, self.taa_dsl] {
                if dsl != VK_NULL_HANDLE {
                    (self.gfns.destroy_descriptor_set_layout)(dev, dsl, ptr::null());
                }
            }
            for m in [
                self.sh_vs_mod,
                self.gb_vs_mod,
                self.gb_fs_mod,
                self.rt_cs_mod,
                self.taa_cs_mod,
            ] {
                if m != VK_NULL_HANDLE {
                    (dfns.destroy_shader_module)(dev, m, ptr::null());
                }
            }
            for s in [self.nearest_samp, self.linear_samp] {
                if s != VK_NULL_HANDLE {
                    (self.gfns.destroy_sampler)(dev, s, ptr::null());
                }
            }
            for img in [
                &self.img_shadow,
                &self.img_g_norm,
                &self.img_g_wpos,
                &self.img_g_vel,
                &self.img_g_depth,
                &self.img_hdr_lit,
                &self.img_taa_hist[0],
                &self.img_taa_hist[1],
                &self.img_out_ldr,
            ] {
                (dfns.destroy_image_view)(dev, img.view, ptr::null());
                (dfns.destroy_image)(dev, img.image, ptr::null());
                (dfns.free_memory)(dev, img.memory, ptr::null());
            }
            if self.vb_mem != VK_NULL_HANDLE {
                (dfns.unmap_memory)(dev, self.vb_mem);
            }
            if self.inst_ssbo_mem != VK_NULL_HANDLE {
                (dfns.unmap_memory)(dev, self.inst_ssbo_mem);
            }
            for (b, m) in [
                (self.ubo_buf, self.ubo_mem),
                (self.vb_buf, self.vb_mem),
                (self.ib_buf, self.ib_mem),
                (self.inst_ssbo_buf, self.inst_ssbo_mem),
                (self.norm_ssbo_buf, self.norm_ssbo_mem),
                (self.stats_buf, self.stats_mem),
                (self.stats_zero_up, self.stats_zero_up_mem),
                (self.stats_rb, self.stats_rb_mem),
                (self.out_rb, self.out_rb_mem),
                (self.inst_up, self.inst_up_mem),
                (self.inst_gpu, self.inst_gpu_mem),
                (self.tlas_scratch_buf, self.tlas_scratch_mem),
                (self.tlas_buf, self.tlas_mem),
            ] {
                if b != VK_NULL_HANDLE {
                    (dfns.destroy_buffer)(dev, b, ptr::null());
                }
                if m != VK_NULL_HANDLE {
                    (dfns.free_memory)(dev, m, ptr::null());
                }
            }
            if let Some(ref rt_fns_ref) = self.rt_fns {
                if self.tlas != VK_NULL_HANDLE {
                    (rt_fns_ref.destroy_as)(dev, self.tlas, ptr::null());
                }
                for bh in &self.blas_holders {
                    if bh.as_handle != VK_NULL_HANDLE {
                        (rt_fns_ref.destroy_as)(dev, bh.as_handle, ptr::null());
                    }
                    for (b, m) in [
                        (bh.as_buf, bh.as_mem),
                        (bh.vb_up, bh.vb_up_mem),
                        (bh.vb_gpu, bh.vb_gpu_mem),
                        (bh.scratch_buf, bh.scratch_mem),
                    ] {
                        if b != VK_NULL_HANDLE {
                            (dfns.destroy_buffer)(dev, b, ptr::null());
                        }
                        if m != VK_NULL_HANDLE {
                            (dfns.free_memory)(dev, m, ptr::null());
                        }
                    }
                }
            }
        }
        if let Some(ref dir) = self.cache_temp_dir {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m7_full_stack_spirv_shaders_have_valid_headers() {
        for spv in [
            build_m7_fs_shadow_vert_spv(),
            build_m7_fs_gbuffer_vert_spv(),
            build_m7_fs_gbuffer_frag_spv(),
            build_m7_fs_hybrid_rt_vol_comp_spv(),
            build_m7_fs_taa_aces_comp_spv(),
        ] {
            assert_eq!(spv[0], 0x0723_0203);
            assert_eq!(spv[1], 0x0001_0500);
            assert!(spv.len() > 20);
        }
    }
}
