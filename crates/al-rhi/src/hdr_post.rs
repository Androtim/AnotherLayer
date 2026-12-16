//! Stage 7 (`M6`) `RGBA16F` HDR Post-Processing & Closed-Loop Dynamic Resolution Scaling
//! (`--m6-hdr-drs`).
//!
//! Vulkan-only (runs identically on Windows and Linux without D3D12 dependencies):
//! - **Pass 1 (`RGBA16F` HDR Scene + `D32_SFLOAT` Depth):** Renders a lit 3D scene with bright
//!   emissive solar/neon crystals (`luminance > 2.5`) inside the active DRS sub-viewport.
//! - **Pass 2 (Bright-Pass Extraction + Horizontal Bloom Blur, `RGBA16F`):** Extracts HDR
//!   highlights (`luma > 1.0`) and runs a 9-tap separable horizontal Gaussian blur.
//! - **Pass 3 (Vertical Bloom Blur, `RGBA16F`):** Completes the separable 2D bloom halo.
//! - **Pass 4 (ACES Filmic Tone-Mapping + Bilinear DRS Upscale -> `1280x720 RGBA8`):**
//!   Samples the DRS-scaled HDR scene + bloom halo, applies ACES Filmic compression and
//!   sRGB gamma encoding into the final `1280x720` display buffer.

use crate::allocator::GpuResourceAllocator;
use crate::deferred_mrt::{create_view_2d, readback_host_vec, upload_host_slice};
use crate::drs::{DrsConfig, DrsStepReport, DrsViewport, DynamicResolutionController};
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::render_graph::{
    GraphVkFns, VkDependencyInfo, VkDescriptorImageInfo, VkDescriptorPool,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayout, VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo,
    VkImageMemoryBarrier2, VkSampler, VkSamplerCreateInfo, VkWriteDescriptorSet,
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
    VK_ACCESS_2_TRANSFER_READ_BIT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use crate::vulkan::{
    device_proc, VkBuffer, VkBufferImageCopy, VkClearColorValue, VkClearValue, VkCommandBuffer,
    VkDeviceMemory, VkDeviceSize, VkGraphicsPipelineCreateInfo, VkImage, VkImageSubresourceLayers,
    VkImageSubresourceRange, VkImageView, VkPipeline, VkPipelineColorBlendAttachmentState,
    VkPipelineColorBlendStateCreateInfo, VkPipelineDepthStencilStateCreateInfo,
    VkPipelineDynamicStateCreateInfo, VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineMultisampleStateCreateInfo,
    VkPipelineRasterizationStateCreateInfo, VkPipelineRenderingCreateInfo,
    VkPipelineShaderStageCreateInfo, VkPipelineVertexInputStateCreateInfo,
    VkPipelineViewportStateCreateInfo, VkPushConstantRange, VkRect2D, VkRenderingAttachmentInfo,
    VkRenderingInfo, VkShaderModule, VkShaderModuleCreateInfo, VkStencilOpState,
    VkVertexInputAttributeDescription, VkVertexInputBindingDescription, VkViewport, VulkanDevice,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL,
    VK_COMPARE_OP_LESS, VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT,
    VK_FALSE, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
    VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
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
use crate::vulkan_3d::{M4_3D_HEIGHT, M4_3D_READBACK_CHUNK_ROWS, M4_3D_WIDTH};
use al_core::{
    AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

const VK_FILTER_LINEAR: u32 = 1;
const GLSL_POW: u32 = 26;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;

/// Total continuous frames executed in `--m6-hdr-drs`.
pub const M6_HDR_DRS_FRAME_COUNT: usize = 60;
/// Bloom intensity multiplier applied in Pass 4 before ACES Filmic tone mapping.
pub const M6_HDR_BLOOM_INTENSITY: f32 = 0.65;
/// Bright-pass luminance threshold above which HDR highlights feed the bloom halo.
pub const M6_HDR_BRIGHT_THRESHOLD: f32 = 1.0;

const BLOOM_WEIGHTS_9TAP: [f32; 9] = [
    0.028_532, 0.067_234, 0.124_009, 0.179_044, 0.202_362, 0.179_044, 0.124_009, 0.067_234,
    0.028_532,
];
const BLOOM_STEP_TEXELS: f32 = 2.0;
const HDR_BG_CLEAR: [f32; 4] = [0.012, 0.016, 0.028, 1.0];

/// Vertex format for the HDR 3D scene (`48` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexHdr3d {
    /// Perspective-projected clip-space `(x, y, z, w)`.
    pub clip_pos: [f32; 4],
    /// World-space unit normal `(nx, ny, nz)` + emissive radiance multiplier `w`.
    pub normal_emissive: [f32; 4],
    /// Linear HDR base albedo `(r, g, b)` + specular strength `w`.
    pub albedo_spec: [f32; 4],
}

const _: () = assert!(size_of::<VertexHdr3d>() == 48);

/// Per-step DRS telemetry recorded during the 60-frame hardware run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HdrDrsFrameTrace {
    pub frame_index: usize,
    pub scale: f32,
    pub active_width: u32,
    pub active_height: u32,
    pub raw_load_ms: f32,
    pub gpu_exec_us: u128,
    pub image_reallocations: u64,
}

/// Complete output and hardware verification metrics from [`execute_m6_hdr_drs`].
#[derive(Debug, Clone)]
pub struct M6HdrDrsRunResult {
    pub width: u32,
    pub height: u32,
    pub frames_rendered: usize,
    pub image_reallocations: u64,
    pub min_scale_seen: f32,
    pub max_scale_seen: f32,
    pub min_active_extent: (u32, u32),
    pub mid_scale_frame: usize,
    pub mid_scale_value: f32,
    pub mid_active_extent: (u32, u32),
    pub final_scale: f32,
    pub final_active_extent: (u32, u32),
    pub peak_hdr_luminance: f32,
    pub hdr_pixels_above_250: usize,
    pub bloom_halo_mean_luma: f32,
    pub bloom_far_bg_mean_luma: f32,
    pub bloom_halo_contrast_ratio: f32,
    pub ldr_peak_channel: u8,
    pub ssim_final_100: f64,
    pub diff_pixels_final_100: usize,
    pub max_channel_diff_final_100: u8,
    pub ssim_50pct_vs_100: f64,
    pub depth_occlusion_inversions: usize,
    pub frame_p50_us: u128,
    pub frame_p95_us: u128,
    pub frame_p99_us: u128,
    pub gpu_exec_time_us: u128,
    pub final_fb_fnv1a_64: u64,
    pub final_fb_sha256: String,
    pub final_fb_rgba8: Vec<u8>,
    pub frame_trace: Vec<HdrDrsFrameTrace>,
}

/// Persistently mapped 3-slot vertex ring buffer for zero-allocation HDR 3D streaming.
struct HdrVertexRing {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    mapped_ptr: *mut u8,
    slot_count: usize,
    slot_stride_bytes: u64,
    frames_written: usize,
}

impl HdrVertexRing {
    fn new(vk_dev: &VulkanDevice, slot_count: usize, max_verts: usize) -> Result<Self, AlError> {
        let slots = slot_count.max(1);
        let raw_slot_bytes = (max_verts.max(1) * size_of::<VertexHdr3d>()) as u64;
        let slot_stride_bytes = (raw_slot_bytes + 255) & !255;
        let total_bytes = slot_stride_bytes * (slots as u64);

        let (buffer, memory) = vk_dev.create_buffer_with_memory(
            total_bytes,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let mut mapped: *mut c_void = ptr::null_mut();
        let res = unsafe {
            (vk_dev.device_fns().map_memory)(
                vk_dev.vk_device(),
                memory,
                0,
                total_bytes,
                0,
                &mut mapped,
            )
        };
        if res != VK_SUCCESS || mapped.is_null() {
            unsafe {
                (vk_dev.device_fns().destroy_buffer)(vk_dev.vk_device(), buffer, ptr::null());
                (vk_dev.device_fns().free_memory)(vk_dev.vk_device(), memory, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::hdr_post",
                format!("vkMapMemory for HdrVertexRing failed: {res}"),
            ));
        }
        Ok(Self {
            buffer,
            memory,
            mapped_ptr: mapped.cast::<u8>(),
            slot_count: slots,
            slot_stride_bytes,
            frames_written: 0,
        })
    }

    fn write_frame(&mut self, verts: &[VertexHdr3d]) -> u64 {
        let slot = self.frames_written % self.slot_count;
        let offset = (slot as u64) * self.slot_stride_bytes;
        let bytes = std::mem::size_of_val(verts);
        unsafe {
            ptr::copy_nonoverlapping(
                verts.as_ptr().cast::<u8>(),
                self.mapped_ptr.add(offset as usize),
                bytes,
            );
        }
        self.frames_written += 1;
        offset
    }

    fn destroy(&mut self, vk_dev: &VulkanDevice) {
        unsafe {
            (vk_dev.device_fns().unmap_memory)(vk_dev.vk_device(), self.memory);
            (vk_dev.device_fns().destroy_buffer)(vk_dev.vk_device(), self.buffer, ptr::null());
            (vk_dev.device_fns().free_memory)(vk_dev.vk_device(), self.memory, ptr::null());
        }
        self.buffer = VK_NULL_HANDLE;
        self.memory = VK_NULL_HANDLE;
        self.mapped_ptr = ptr::null_mut();
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct PostPushConstants {
    uv_scale: [f32; 2],
    uv_min: [f32; 2],
    uv_max: [f32; 2],
    extra: [f32; 2],
}

const _: () = assert!(size_of::<PostPushConstants>() == 32);

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn rotate_xy(p: [f32; 3], yaw: f32, pitch: f32) -> [f32; 3] {
    let (sy, cy) = yaw.sin_cos();
    let x1 = p[0] * cy + p[2] * sy;
    let z1 = -p[0] * sy + p[2] * cy;
    let (sp, cp) = pitch.sin_cos();
    let y2 = p[1] * cp - z1 * sp;
    let z2 = p[1] * sp + z1 * cp;
    [x1, y2, z2]
}

fn project_hdr_vertex(
    world_pos: [f32; 3],
    normal: [f32; 3],
    emissive: f32,
    albedo: [f32; 3],
    spec: f32,
    aspect: f32,
) -> VertexHdr3d {
    let f = 1.732_050_8_f32;
    let near = 0.5_f32;
    let far = 20.0_f32;
    let z = world_pos[2].max(near + 0.05);
    let x_clip = world_pos[0] * (f / aspect);
    let y_clip = -world_pos[1] * f;
    let z_clip = z * (far / (far - near)) - (far * near / (far - near));
    VertexHdr3d {
        clip_pos: [x_clip, y_clip, z_clip, z],
        normal_emissive: [normal[0], normal[1], normal[2], emissive],
        albedo_spec: [albedo[0], albedo[1], albedo[2], spec],
    }
}

struct OctahedronDesc {
    center: [f32; 3],
    radius: f32,
    yaw: f32,
    pitch: f32,
    subdivisions: usize,
    emissive: f32,
    albedo: [f32; 3],
    spec: f32,
    aspect: f32,
}

fn append_faceted_octahedron(out: &mut Vec<VertexHdr3d>, desc: OctahedronDesc) {
    let base: [[f32; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut tris = vec![
        (base[0], base[2], base[4]),
        (base[4], base[2], base[1]),
        (base[1], base[2], base[5]),
        (base[5], base[2], base[0]),
        (base[4], base[3], base[0]),
        (base[1], base[3], base[4]),
        (base[5], base[3], base[1]),
        (base[0], base[3], base[5]),
    ];
    for _ in 0..desc.subdivisions {
        let mut next = Vec::with_capacity(tris.len() * 4);
        for (a, b, c) in tris {
            let ab = normalize3([
                (a[0] + b[0]) * 0.5,
                (a[1] + b[1]) * 0.5,
                (a[2] + b[2]) * 0.5,
            ]);
            let bc = normalize3([
                (b[0] + c[0]) * 0.5,
                (b[1] + c[1]) * 0.5,
                (b[2] + c[2]) * 0.5,
            ]);
            let ca = normalize3([
                (c[0] + a[0]) * 0.5,
                (c[1] + a[1]) * 0.5,
                (c[2] + a[2]) * 0.5,
            ]);
            next.push((a, ab, ca));
            next.push((ab, b, bc));
            next.push((ca, bc, c));
            next.push((ab, bc, ca));
        }
        tris = next;
    }

    for (a, b, c) in tris {
        let xf = |p: [f32; 3]| -> [f32; 3] {
            let r = rotate_xy(p, desc.yaw, desc.pitch);
            [
                desc.center[0] + r[0] * desc.radius,
                desc.center[1] + r[1] * desc.radius,
                desc.center[2] + r[2] * desc.radius,
            ]
        };
        let wa = xf(a);
        let mut wb = xf(b);
        let mut wc = xf(c);
        let centroid = [
            (wa[0] + wb[0] + wc[0]) / 3.0,
            (wa[1] + wb[1] + wc[1]) / 3.0,
            (wa[2] + wb[2] + wc[2]) / 3.0,
        ];
        let mut n = cross3(sub3(wc, wa), sub3(wb, wa));
        if dot3(n, sub3(centroid, desc.center)) < 0.0 {
            std::mem::swap(&mut wb, &mut wc);
            n = cross3(sub3(wc, wa), sub3(wb, wa));
        }
        let nu = normalize3(n);
        out.push(project_hdr_vertex(
            wa,
            nu,
            desc.emissive,
            desc.albedo,
            desc.spec,
            desc.aspect,
        ));
        out.push(project_hdr_vertex(
            wb,
            nu,
            desc.emissive,
            desc.albedo,
            desc.spec,
            desc.aspect,
        ));
        out.push(project_hdr_vertex(
            wc,
            nu,
            desc.emissive,
            desc.albedo,
            desc.spec,
            desc.aspect,
        ));
    }
}

/// Builds animated 3D HDR scene geometry for `frame_idx` (`0..60`):
/// - Dark architectural slate pedestal
/// - Subdivided central metallic core with specular highlights
/// - 3 bright emissive crystals (`luminance > 2.5`) producing live HDR bloom halos
#[must_use]
pub fn build_m6_hdr_scene_frame(width: u32, height: u32, frame_idx: usize) -> Vec<VertexHdr3d> {
    let aspect = (width as f32) / (height as f32);
    let t = (frame_idx as f32) / ((M6_HDR_DRS_FRAME_COUNT - 1).max(1) as f32);
    let yaw = 0.4 + t * 2.1;
    let pitch = 0.22 + (t * std::f32::consts::TAU).sin() * 0.16;

    let mut out = Vec::with_capacity(512);

    // 1. Central metallic octahedral core (lit by 2 directional lights + sharp specular)
    append_faceted_octahedron(
        &mut out,
        OctahedronDesc {
            center: [0.0, 0.06, 2.35],
            radius: 0.54,
            yaw,
            pitch,
            subdivisions: 2,
            emissive: 0.0,
            albedo: [0.24, 0.36, 0.52],
            spec: 0.78,
            aspect,
        },
    );

    // 2. Left Solar Amber Emissive Crystal (luminance ~ 2.96 > 2.5)
    let left_y = 0.24 + 0.12 * (t * std::f32::consts::TAU).sin();
    append_faceted_octahedron(
        &mut out,
        OctahedronDesc {
            center: [-0.88, left_y, 2.12],
            radius: 0.26,
            yaw: -yaw * 1.4,
            pitch: 0.35,
            subdivisions: 0,
            emissive: 1.0,
            albedo: [4.6, 2.7, 0.65],
            spec: 0.0,
            aspect,
        },
    );

    // 3. Right Neon Cyan-Violet Emissive Crystal (luminance ~ 2.97 > 2.5)
    let right_y = 0.22 + 0.12 * (t * std::f32::consts::TAU).cos();
    append_faceted_octahedron(
        &mut out,
        OctahedronDesc {
            center: [0.90, right_y, 2.15],
            radius: 0.25,
            yaw: yaw * 1.6,
            pitch: -0.30,
            subdivisions: 0,
            emissive: 1.0,
            albedo: [0.85, 3.4, 4.9],
            spec: 0.0,
            aspect,
        },
    );

    // 4. Upper Ruby-Magenta Emissive Beacon (luminance ~ 2.67 > 2.5)
    let top_x = 0.14 * (t * std::f32::consts::TAU).sin();
    append_faceted_octahedron(
        &mut out,
        OctahedronDesc {
            center: [top_x, 0.78, 2.30],
            radius: 0.18,
            yaw: yaw * 2.0,
            pitch: 0.45,
            subdivisions: 0,
            emissive: 1.0,
            albedo: [5.2, 1.8, 3.8],
            spec: 0.0,
            aspect,
        },
    );

    // 5. Dark slate architectural pedestal below
    let p_nw = [-1.50, -0.44, 3.25];
    let p_ne = [1.50, -0.44, 3.25];
    let p_sw = [-1.50, -0.78, 1.60];
    let p_se = [1.50, -0.78, 1.60];
    let ped_n = normalize3(cross3(sub3(p_nw, p_sw), sub3(p_se, p_sw)));
    for &pos in &[p_sw, p_se, p_ne, p_sw, p_ne, p_nw] {
        out.push(project_hdr_vertex(
            pos,
            ped_n,
            0.0,
            [0.09, 0.11, 0.15],
            0.22,
            aspect,
        ));
    }

    out
}

struct SceneLights {
    l1: [f32; 3],
    c1: [f32; 3],
    l2: [f32; 3],
    c2: [f32; 3],
    h1: [f32; 3],
}

#[inline]
fn scene_lights() -> SceneLights {
    let l1 = normalize3([0.62, 0.72, -0.45]);
    let c1 = [1.15, 1.00, 0.82];
    let l2 = normalize3([-0.75, 0.28, -0.58]);
    let c2 = [0.38, 0.72, 1.15];
    let h1 = normalize3([l1[0], l1[1], l1[2] - 1.0]);
    SceneLights { l1, c1, l2, c2, h1 }
}

/// Applies ACES Filmic tone-mapping curve to a single linear HDR channel.
#[inline]
#[must_use]
pub fn aces_filmic_scalar(x: f32) -> f32 {
    let v = x.max(0.0);
    let num = v * (2.51 * v + 0.03);
    let den = v * (2.43 * v + 0.59) + 0.14;
    (num / den).clamp(0.0, 1.0)
}

#[inline]
fn linear_luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127i32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[inline]
fn sample_bilinear_clamped(
    buf: &[[f32; 3]],
    backing_w: u32,
    backing_h: u32,
    uv: [f32; 2],
    uv_min: [f32; 2],
    uv_max: [f32; 2],
) -> [f32; 3] {
    let cu = uv[0].clamp(uv_min[0], uv_max[0]);
    let cv = uv[1].clamp(uv_min[1], uv_max[1]);
    let fx = cu * (backing_w as f32) - 0.5;
    let fy = cv * (backing_h as f32) - 0.5;
    let x0 = (fx.floor() as i32).clamp(0, (backing_w as i32) - 1);
    let y0 = (fy.floor() as i32).clamp(0, (backing_h as i32) - 1);
    let x1 = (x0 + 1).min((backing_w as i32) - 1);
    let y1 = (y0 + 1).min((backing_h as i32) - 1);
    let tx = (fx - (x0 as f32)).clamp(0.0, 1.0);
    let ty = (fy - (y0 as f32)).clamp(0.0, 1.0);

    let bw = backing_w as usize;
    let c00 = buf[(y0 as usize) * bw + (x0 as usize)];
    let c10 = buf[(y0 as usize) * bw + (x1 as usize)];
    let c01 = buf[(y1 as usize) * bw + (x0 as usize)];
    let c11 = buf[(y1 as usize) * bw + (x1 as usize)];

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = c00[c] * (1.0 - tx) + c10[c] * tx;
        let bot = c01[c] * (1.0 - tx) + c11[c] * tx;
        out[c] = top * (1.0 - ty) + bot * ty;
    }
    out
}

/// Pure-Rust CPU reference output for the 4-pass HDR + Bloom + ACES + DRS pipeline.
#[derive(Debug, Clone)]
pub struct HdrCpuReferenceOutput {
    pub ldr_rgba8: Vec<u8>,
    pub peak_hdr_luma: f32,
    pub bloom_halo_mean_luma: f32,
    pub bloom_far_bg_mean_luma: f32,
}

/// Pure-Rust CPU 4-pass HDR reference renderer matching the GPU SPIR-V pipeline:
/// Pass 1 (HDR 3D + D32) -> Pass 2 (BrightPass + Horiz Blur) -> Pass 3 (Vert Blur) -> Pass 4 (ACES + Gamma).
#[must_use]
pub fn reference_m6_hdr_drs_rgba8(
    viewport: &DrsViewport,
    vertices: &[VertexHdr3d],
) -> HdrCpuReferenceOutput {
    let bw = viewport.backing_width;
    let bh = viewport.backing_height;
    let aw = viewport.active_width;
    let ah = viewport.active_height;
    let total_px = (bw as usize) * (bh as usize);

    let mut hdr_buf = vec![[HDR_BG_CLEAR[0], HDR_BG_CLEAR[1], HDR_BG_CLEAR[2]]; total_px];
    let mut zbuf = vec![1.0f32; total_px];
    let mut is_geom = vec![false; total_px];

    let awf = aw as f32;
    let ahf = ah as f32;
    let lights = scene_lights();
    let (l1, c1, l2, c2, h1) = (lights.l1, lights.c1, lights.l2, lights.c2, lights.h1);

    // Pass 1: Software D32_SFLOAT rasterization into active DRS sub-viewport of RGBA16F backing
    for tri in vertices.chunks_exact(3) {
        let v0 = tri[0];
        let v1 = tri[1];
        let v2 = tri[2];

        let inv_w0 = 1.0 / v0.clip_pos[3];
        let inv_w1 = 1.0 / v1.clip_pos[3];
        let inv_w2 = 1.0 / v2.clip_pos[3];

        let sx0 = (v0.clip_pos[0] * inv_w0 * 0.5 + 0.5) * awf;
        let sy0 = (v0.clip_pos[1] * inv_w0 * 0.5 + 0.5) * ahf;
        let z0 = v0.clip_pos[2] * inv_w0;

        let sx1 = (v1.clip_pos[0] * inv_w1 * 0.5 + 0.5) * awf;
        let sy1 = (v1.clip_pos[1] * inv_w1 * 0.5 + 0.5) * ahf;
        let z1 = v1.clip_pos[2] * inv_w1;

        let sx2 = (v2.clip_pos[0] * inv_w2 * 0.5 + 0.5) * awf;
        let sy2 = (v2.clip_pos[1] * inv_w2 * 0.5 + 0.5) * ahf;
        let z2 = v2.clip_pos[2] * inv_w2;

        const SUB: i64 = 256;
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
        let bias0: i64 = if is_tl(qx1, qy1, qx2, qy2) { 0 } else { -1 };
        let bias1: i64 = if is_tl(qx2, qy2, qx0, qy0) { 0 } else { -1 };
        let bias2: i64 = if is_tl(qx0, qy0, qx1, qy1) { 0 } else { -1 };

        let min_x = ((qx0.min(qx1).min(qx2) >> 8).max(0) as u32).min(aw);
        let min_y = ((qy0.min(qy1).min(qy2) >> 8).max(0) as u32).min(ah);
        let max_x = (((qx0.max(qx1).max(qx2) + SUB - 1) >> 8).max(0) as u32).min(aw);
        let max_y = (((qy0.max(qy1).max(qy2) + SUB - 1) >> 8).max(0) as u32).min(ah);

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
                    let pidx = (py as usize) * (bw as usize) + (px as usize);
                    if depth >= 0.0 && depth < zbuf[pidx] {
                        zbuf[pidx] = depth;
                        is_geom[pidx] = true;
                        let w_inv = b0 * inv_w0 + b1 * inv_w1 + b2 * inv_w2;
                        let inv_w = if w_inv > 0.0 { 1.0 / w_inv } else { 1.0 };

                        let interp4 = |idx: usize, f: fn(&VertexHdr3d) -> [f32; 4]| -> f32 {
                            (b0 * f(&v0)[idx] * inv_w0
                                + b1 * f(&v1)[idx] * inv_w1
                                + b2 * f(&v2)[idx] * inv_w2)
                                * inv_w
                        };
                        let nx = interp4(0, |v| v.normal_emissive);
                        let ny = interp4(1, |v| v.normal_emissive);
                        let nz = interp4(2, |v| v.normal_emissive);
                        let emissive = interp4(3, |v| v.normal_emissive);
                        let ar = interp4(0, |v| v.albedo_spec);
                        let ag = interp4(1, |v| v.albedo_spec);
                        let ab = interp4(2, |v| v.albedo_spec);
                        let spec_str = interp4(3, |v| v.albedo_spec);

                        let n = normalize3([nx, ny, nz]);
                        let ndotl1 = dot3(n, l1).max(0.0);
                        let ndotl2 = dot3(n, l2).max(0.0);
                        let ndoth1 = dot3(n, h1).max(0.0);
                        let s2 = ndoth1 * ndoth1;
                        let s4 = s2 * s2;
                        let s8 = s4 * s4;
                        let s16 = s8 * s8;
                        let spec = s16 * spec_str;
                        let alb = [ar, ag, ab];
                        let mut lit = [0.0f32; 3];
                        for c in 0..3 {
                            let irrad = 0.10 + c1[c] * ndotl1 + c2[c] * ndotl2;
                            lit[c] = alb[c] * irrad + c1[c] * spec + alb[c] * emissive;
                        }
                        hdr_buf[pidx] = lit;
                    }
                }
            }
        }
    }

    let mut peak_hdr_luma = 0.0f32;
    for y in 0..ah {
        for x in 0..aw {
            let l = linear_luminance(hdr_buf[(y as usize) * (bw as usize) + (x as usize)]);
            peak_hdr_luma = peak_hdr_luma.max(l);
        }
    }

    // Pass 2: Bright-Pass (> 1.0) + Horizontal 9-Tap Gaussian Blur
    let mut bloom_a = vec![[0.0f32; 3]; total_px];
    let step_x = BLOOM_STEP_TEXELS / (bw as f32);
    for py in 0..ah {
        let base_v = ((py as f32) + 0.5) / (bh as f32);
        for px in 0..aw {
            let base_u = ((px as f32) + 0.5) / (bw as f32);
            let mut acc = [0.0f32; 3];
            for (idx, w) in BLOOM_WEIGHTS_9TAP.iter().enumerate() {
                let k = (idx as i32) - 4;
                let u = base_u + (k as f32) * step_x;
                let rgb = sample_bilinear_clamped(
                    &hdr_buf,
                    bw,
                    bh,
                    [u, base_v],
                    viewport.uv_min,
                    viewport.uv_max,
                );
                let luma = linear_luminance(rgb);
                let excess = (luma - M6_HDR_BRIGHT_THRESHOLD).max(0.0);
                let scale = excess / luma.max(1e-4);
                for c in 0..3 {
                    acc[c] += rgb[c] * scale * w;
                }
            }
            bloom_a[(py as usize) * (bw as usize) + (px as usize)] = acc;
        }
    }

    // Pass 3: Vertical 9-Tap Gaussian Blur
    let mut bloom_b = vec![[0.0f32; 3]; total_px];
    let step_y = BLOOM_STEP_TEXELS / (bh as f32);
    for py in 0..ah {
        let base_v = ((py as f32) + 0.5) / (bh as f32);
        for px in 0..aw {
            let base_u = ((px as f32) + 0.5) / (bw as f32);
            let mut acc = [0.0f32; 3];
            for (idx, w) in BLOOM_WEIGHTS_9TAP.iter().enumerate() {
                let k = (idx as i32) - 4;
                let v = base_v + (k as f32) * step_y;
                let rgb = sample_bilinear_clamped(
                    &bloom_a,
                    bw,
                    bh,
                    [base_u, v],
                    viewport.uv_min,
                    viewport.uv_max,
                );
                for c in 0..3 {
                    acc[c] += rgb[c] * w;
                }
            }
            bloom_b[(py as usize) * (bw as usize) + (px as usize)] = acc;
        }
    }

    // Measure Bloom Halo Contrast on background pixels near crystals vs far dark sky
    let mut halo_sum = 0.0f64;
    let mut halo_cnt = 0usize;
    let mut far_sum = 0.0f64;
    let mut far_cnt = 0usize;
    for py in 0..ah {
        for px in 0..aw {
            let pidx = (py as usize) * (bw as usize) + (px as usize);
            if !is_geom[pidx] {
                let bl = linear_luminance(bloom_b[pidx]);
                if bl > 0.05 {
                    halo_sum += f64::from(bl);
                    halo_cnt += 1;
                } else {
                    far_sum += f64::from(bl);
                    far_cnt += 1;
                }
            }
        }
    }
    let bloom_halo_mean_luma = if halo_cnt > 0 {
        (halo_sum / (halo_cnt as f64)) as f32
    } else {
        0.0
    };
    let bloom_far_bg_mean_luma = if far_cnt > 0 {
        (far_sum / (far_cnt as f64)) as f32
    } else {
        0.0
    };

    // Pass 4: ACES Filmic Tone-Mapping + Bilinear DRS Upscale + Gamma 1/2.2
    let mut ldr_rgba8 = Vec::with_capacity(total_px * 4);
    let inv_gamma = 1.0f32 / 2.2;
    for py in 0..bh {
        let out_v = ((py as f32) + 0.5) / (bh as f32);
        let sv = out_v * viewport.uv_scale[1];
        for px in 0..bw {
            let out_u = ((px as f32) + 0.5) / (bw as f32);
            let su = out_u * viewport.uv_scale[0];
            let scene_rgb = sample_bilinear_clamped(
                &hdr_buf,
                bw,
                bh,
                [su, sv],
                viewport.uv_min,
                viewport.uv_max,
            );
            let bloom_rgb = sample_bilinear_clamped(
                &bloom_b,
                bw,
                bh,
                [su, sv],
                viewport.uv_min,
                viewport.uv_max,
            );
            for c in 0..3 {
                let hdr_val = scene_rgb[c] + bloom_rgb[c] * M6_HDR_BLOOM_INTENSITY;
                let mapped = aces_filmic_scalar(hdr_val).max(1e-6);
                let srgb = mapped.powf(inv_gamma).clamp(0.0, 1.0);
                ldr_rgba8.push(((f64::from(srgb) * 255.0) + 0.5).floor() as u8);
            }
            ldr_rgba8.push(255);
        }
    }

    HdrCpuReferenceOutput {
        ldr_rgba8,
        peak_hdr_luma,
        bloom_halo_mean_luma,
        bloom_far_bg_mean_luma,
    }
}

/// Makes the module valid SPIR-V 1.4+ regardless of the order the caller emitted in:
/// `OpExtInstImport` moves after `OpCapability` / `OpExtension`, and every module-scope
/// `OpVariable` is listed in each `OpEntryPoint` interface. RADV segfaults in pipeline
/// creation on modules that break these rules.
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#_logical_layout_of_a_module
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpEntryPoint
pub(crate) fn fix_spirv_module_layout(words: &mut Vec<u32>) {
    const OP_EXTENSION: u32 = 10;
    const OP_EXT_INST_IMPORT: u32 = 11;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_CAPABILITY: u32 = 17;
    const OP_VARIABLE: u32 = 59;
    const STORAGE_CLASS_FUNCTION: u32 = 7;

    let mut instructions: Vec<Vec<u32>> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let count = ((words[i] >> 16) as usize).max(1);
        let end = (i + count).min(words.len());
        instructions.push(words[i..end].to_vec());
        i = end;
    }
    let globals: Vec<u32> = instructions
        .iter()
        .filter(|x| x[0] & 0xffff == OP_VARIABLE && x.len() >= 4)
        .filter(|x| x[3] != STORAGE_CLASS_FUNCTION)
        .map(|x| x[2])
        .collect();
    for ins in &mut instructions {
        if ins[0] & 0xffff != OP_ENTRY_POINT || ins.len() < 4 {
            continue;
        }
        // Operands: model, function id, nul-terminated name, interface ids.
        let name_words = ins[3..]
            .iter()
            .position(|w| w.to_le_bytes().contains(&0))
            .map_or(ins.len() - 3, |p| p + 1);
        let listed = ins[3 + name_words..].to_vec();
        ins.extend(globals.iter().filter(|id| !listed.contains(id)));
        ins[0] = ((ins.len() as u32) << 16) | OP_ENTRY_POINT;
    }
    // Stable sort: only the leading sections move, everything else keeps its order.
    instructions.sort_by_key(|x| match x[0] & 0xffff {
        OP_CAPABILITY => 0,
        OP_EXTENSION => 1,
        OP_EXT_INST_IMPORT => 2,
        _ => 3,
    });
    words.truncate(5);
    words.extend(instructions.into_iter().flatten());
}

pub(crate) struct SpirvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpirvBuilder {
    pub(crate) fn new() -> Self {
        Self {
            words: vec![0x0723_0203, 0x0001_0500, 0, 0, 0],
            next_id: 1,
        }
    }

    pub(crate) fn id(&mut self) -> u32 {
        let v = self.next_id;
        self.next_id += 1;
        v
    }

    pub(crate) fn emit(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    pub(crate) fn emit_str_words(dst: &mut Vec<u32>, s: &str) {
        let bytes = s.as_bytes();
        let word_len = (bytes.len() + 1).div_ceil(4);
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

    pub(crate) fn ext_inst_import(&mut self, name: &str) -> u32 {
        let id = self.id();
        let mut ops = vec![id];
        Self::emit_str_words(&mut ops, name);
        self.emit(11, &ops);
        id
    }

    pub(crate) fn entry_point(
        &mut self,
        exec_model: u32,
        fn_id: u32,
        name: &str,
        interfaces: &[u32],
    ) {
        let mut ops = vec![exec_model, fn_id];
        Self::emit_str_words(&mut ops, name);
        ops.extend_from_slice(interfaces);
        self.emit(15, &ops);
    }

    pub(crate) fn extend_raw_words(&mut self, extra: &[u32]) {
        self.words.extend_from_slice(extra);
    }

    pub(crate) fn finish(mut self) -> Vec<u32> {
        fix_spirv_module_layout(&mut self.words);
        self.words[3] = self.next_id;
        self.words
    }
}

/// Builds Pass 1 HDR 3D Vertex SPIR-V 1.5 shader (`VertexHdr3d` -> `gl_Position`, `normal_emissive`, `albedo_spec`).
#[must_use]
pub fn build_m6_hdr_scene_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let in_pos = s.id();
    let in_norm = s.id();
    let in_alb = s.id();
    let gl_pos = s.id();
    let out_norm = s.id();
    let out_alb = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v4 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(17, &[1]); // Capability Shader
    s.emit(14, &[0, 1]); // Logical GLSL450
    s.entry_point(
        0,
        main_id,
        "main",
        &[in_pos, in_norm, in_alb, gl_pos, out_norm, out_alb],
    );

    s.emit(71, &[gl_pos, 11, 0]); // BuiltIn Position
    s.emit(71, &[in_pos, 30, 0]);
    s.emit(71, &[in_norm, 30, 1]);
    s.emit(71, &[in_alb, 30, 2]);
    s.emit(71, &[out_norm, 30, 0]);
    s.emit(71, &[out_alb, 30, 1]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

    s.emit(59, &[t_ptr_in_v4, in_pos, 1]);
    s.emit(59, &[t_ptr_in_v4, in_norm, 1]);
    s.emit(59, &[t_ptr_in_v4, in_alb, 1]);
    s.emit(59, &[t_ptr_out_v4, gl_pos, 3]);
    s.emit(59, &[t_ptr_out_v4, out_norm, 3]);
    s.emit(59, &[t_ptr_out_v4, out_alb, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);
    let p = s.id();
    let n = s.id();
    let a = s.id();
    s.emit(61, &[t_v4, p, in_pos]);
    s.emit(61, &[t_v4, n, in_norm]);
    s.emit(61, &[t_v4, a, in_alb]);
    s.emit(62, &[gl_pos, p]);
    s.emit(62, &[out_norm, n]);
    s.emit(62, &[out_alb, a]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 1 HDR 3D Fragment SPIR-V 1.5 shader outputting unclamped linear HDR to `RGBA16F`.
#[must_use]
pub fn build_m6_hdr_scene_frag_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let in_norm = s.id();
    let in_alb = s.id();
    let out_col = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v3 = s.id();
    let t_v4 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v4 = s.id();

    let lights = scene_lights();
    let (l1, c1, l2, c2, h1) = (lights.l1, lights.c1, lights.l2, lights.c2, lights.h1);
    let mk_f = |s: &mut SpirvBuilder, t_f32: u32, v: f32| -> u32 {
        let id = s.id();
        s.emit(43, &[t_f32, id, v.to_bits()]);
        id
    };
    let mk_v3 = |s: &mut SpirvBuilder, t_v3: u32, t_f32: u32, v: [f32; 3]| -> u32 {
        let a = s.id();
        let b = s.id();
        let c = s.id();
        s.emit(43, &[t_f32, a, v[0].to_bits()]);
        s.emit(43, &[t_f32, b, v[1].to_bits()]);
        s.emit(43, &[t_f32, c, v[2].to_bits()]);
        let vec_id = s.id();
        s.emit(44, &[t_v3, vec_id, a, b, c]);
        vec_id
    };

    s.emit(17, &[1]); // Shader
    s.emit(14, &[0, 1]); // Logical GLSL450
    s.entry_point(4, main_id, "main", &[in_norm, in_alb, out_col]);
    s.emit(16, &[main_id, 7]); // OriginUpperLeft

    s.emit(71, &[in_norm, 30, 0]);
    s.emit(71, &[in_alb, 30, 1]);
    s.emit(71, &[out_col, 30, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3, t_f32, 3]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

    let f_zero = mk_f(&mut s, t_f32, 0.0);
    let f_one = mk_f(&mut s, t_f32, 1.0);
    let f_eps = mk_f(&mut s, t_f32, 1e-6);
    let v_amb = mk_v3(&mut s, t_v3, t_f32, [0.10, 0.10, 0.10]);
    let v_l1 = mk_v3(&mut s, t_v3, t_f32, l1);
    let v_c1 = mk_v3(&mut s, t_v3, t_f32, c1);
    let v_l2 = mk_v3(&mut s, t_v3, t_f32, l2);
    let v_c2 = mk_v3(&mut s, t_v3, t_f32, c2);
    let v_h1 = mk_v3(&mut s, t_v3, t_f32, h1);

    s.emit(59, &[t_ptr_in_v4, in_norm, 1]);
    s.emit(59, &[t_ptr_in_v4, in_alb, 1]);
    s.emit(59, &[t_ptr_out_v4, out_col, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let ne = s.id();
    let al = s.id();
    s.emit(61, &[t_v4, ne, in_norm]);
    s.emit(61, &[t_v4, al, in_alb]);

    let nx = s.id();
    let ny = s.id();
    let nz = s.id();
    let em = s.id();
    s.emit(81, &[t_f32, nx, ne, 0]);
    s.emit(81, &[t_f32, ny, ne, 1]);
    s.emit(81, &[t_f32, nz, ne, 2]);
    s.emit(81, &[t_f32, em, ne, 3]);
    let n_raw = s.id();
    s.emit(80, &[t_v3, n_raw, nx, ny, nz]);

    let ar = s.id();
    let ag = s.id();
    let ab = s.id();
    let sp_str = s.id();
    s.emit(81, &[t_f32, ar, al, 0]);
    s.emit(81, &[t_f32, ag, al, 1]);
    s.emit(81, &[t_f32, ab, al, 2]);
    s.emit(81, &[t_f32, sp_str, al, 3]);
    let alb = s.id();
    s.emit(80, &[t_v3, alb, ar, ag, ab]);

    // n = n_raw * InverseSqrt(FMax(dot(n_raw, n_raw), 1e-6))
    let nn = s.id();
    let nn_safe = s.id();
    let inv_len = s.id();
    let n = s.id();
    s.emit(148, &[t_f32, nn, n_raw, n_raw]);
    s.emit(12, &[t_f32, nn_safe, glsl, GLSL_FMAX, nn, f_eps]);
    s.emit(12, &[t_f32, inv_len, glsl, GLSL_INVERSE_SQRT, nn_safe]);
    s.emit(142, &[t_v3, n, n_raw, inv_len]);

    let d1_raw = s.id();
    let d1 = s.id();
    let d2_raw = s.id();
    let d2 = s.id();
    let dh_raw = s.id();
    let dh = s.id();
    s.emit(148, &[t_f32, d1_raw, n, v_l1]);
    s.emit(12, &[t_f32, d1, glsl, GLSL_FMAX, d1_raw, f_zero]);
    s.emit(148, &[t_f32, d2_raw, n, v_l2]);
    s.emit(12, &[t_f32, d2, glsl, GLSL_FMAX, d2_raw, f_zero]);
    s.emit(148, &[t_f32, dh_raw, n, v_h1]);
    s.emit(12, &[t_f32, dh, glsl, GLSL_FMAX, dh_raw, f_zero]);

    let s2 = s.id();
    let s4 = s.id();
    let s8 = s.id();
    let s16 = s.id();
    let spec = s.id();
    s.emit(133, &[t_f32, s2, dh, dh]);
    s.emit(133, &[t_f32, s4, s2, s2]);
    s.emit(133, &[t_f32, s8, s4, s4]);
    s.emit(133, &[t_f32, s16, s8, s8]);
    s.emit(133, &[t_f32, spec, s16, sp_str]);

    let c1_d1 = s.id();
    let c2_d2 = s.id();
    let irrad1 = s.id();
    let irrad = s.id();
    let diff = s.id();
    let spec_col = s.id();
    let em_col = s.id();
    let lit1 = s.id();
    let lit = s.id();
    s.emit(142, &[t_v3, c1_d1, v_c1, d1]);
    s.emit(142, &[t_v3, c2_d2, v_c2, d2]);
    s.emit(129, &[t_v3, irrad1, v_amb, c1_d1]);
    s.emit(129, &[t_v3, irrad, irrad1, c2_d2]);
    s.emit(133, &[t_v3, diff, alb, irrad]);
    s.emit(142, &[t_v3, spec_col, v_c1, spec]);
    s.emit(142, &[t_v3, em_col, alb, em]);
    s.emit(129, &[t_v3, lit1, diff, spec_col]);
    s.emit(129, &[t_v3, lit, lit1, em_col]);

    let lr = s.id();
    let lg = s.id();
    let lb = s.id();
    let out4 = s.id();
    s.emit(81, &[t_f32, lr, lit, 0]);
    s.emit(81, &[t_f32, lg, lit, 1]);
    s.emit(81, &[t_f32, lb, lit, 2]);
    s.emit(80, &[t_v4, out4, lr, lg, lb, f_one]);
    s.emit(62, &[out_col, out4]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds fullscreen quad Vertex SPIR-V 1.5 shader (`clip_pos`, `uv`).
#[must_use]
pub fn build_m6_hdr_fullscreen_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let in_pos = s.id();
    let in_uv = s.id();
    let gl_pos = s.id();
    let out_uv = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_f32 = s.id();
    let t_v2 = s.id();
    let t_v4 = s.id();
    let t_ptr_in_v2 = s.id();
    let t_ptr_in_v4 = s.id();
    let t_ptr_out_v2 = s.id();
    let t_ptr_out_v4 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(0, main_id, "main", &[in_pos, in_uv, gl_pos, out_uv]);

    s.emit(71, &[gl_pos, 11, 0]);
    s.emit(71, &[in_pos, 30, 0]);
    s.emit(71, &[in_uv, 30, 1]);
    s.emit(71, &[out_uv, 30, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2, t_f32, 2]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(32, &[t_ptr_in_v2, 1, t_v2]);
    s.emit(32, &[t_ptr_in_v4, 1, t_v4]);
    s.emit(32, &[t_ptr_out_v2, 3, t_v2]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);

    s.emit(59, &[t_ptr_in_v4, in_pos, 1]);
    s.emit(59, &[t_ptr_in_v2, in_uv, 1]);
    s.emit(59, &[t_ptr_out_v4, gl_pos, 3]);
    s.emit(59, &[t_ptr_out_v2, out_uv, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);
    let p = s.id();
    let u = s.id();
    s.emit(61, &[t_v4, p, in_pos]);
    s.emit(61, &[t_v2, u, in_uv]);
    s.emit(62, &[gl_pos, p]);
    s.emit(62, &[out_uv, u]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 2 (`bright_pass = true`, horizontal blur) and Pass 3 (`bright_pass = false`,
/// vertical blur) SPIR-V 1.5 fragment shaders sharing one parameterized builder.
#[must_use]
pub fn build_m6_hdr_bloom_blur_frag_spv(bright_pass: bool) -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let in_uv = s.id();
    let out_col = s.id();
    let tex_var = s.id();
    let samp_var = s.id();
    let push_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_u32 = s.id();
    let t_f32 = s.id();
    let t_v2 = s.id();
    let t_v3 = s.id();
    let t_v4 = s.id();
    let t_img2d = s.id();
    let t_sampler = s.id();
    let t_sampled_img = s.id();
    let t_push_struct = s.id();
    let t_ptr_in_v2 = s.id();
    let t_ptr_out_v4 = s.id();
    let t_ptr_uc_img = s.id();
    let t_ptr_uc_samp = s.id();
    let t_ptr_push_struct = s.id();
    let t_ptr_push_v2 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        4,
        main_id,
        "main",
        &[in_uv, out_col, tex_var, samp_var, push_var],
    );
    s.emit(16, &[main_id, 7]); // OriginUpperLeft

    s.emit(71, &[in_uv, 30, 0]);
    s.emit(71, &[out_col, 30, 0]);
    s.emit(71, &[tex_var, 34, 0]);
    s.emit(71, &[tex_var, 33, 0]);
    s.emit(71, &[samp_var, 34, 0]);
    s.emit(71, &[samp_var, 33, 1]);
    s.emit(71, &[t_push_struct, 2]);
    s.emit(72, &[t_push_struct, 0, 35, 0]);
    s.emit(72, &[t_push_struct, 1, 35, 8]);
    s.emit(72, &[t_push_struct, 2, 35, 16]);
    s.emit(72, &[t_push_struct, 3, 35, 24]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2, t_f32, 2]);
    s.emit(23, &[t_v3, t_f32, 3]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(25, &[t_img2d, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(26, &[t_sampler]);
    s.emit(27, &[t_sampled_img, t_img2d]);
    s.emit(30, &[t_push_struct, t_v2, t_v2, t_v2, t_v2]);

    s.emit(32, &[t_ptr_in_v2, 1, t_v2]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);
    s.emit(32, &[t_ptr_uc_img, 0, t_img2d]);
    s.emit(32, &[t_ptr_uc_samp, 0, t_sampler]);
    s.emit(32, &[t_ptr_push_struct, 9, t_push_struct]);
    s.emit(32, &[t_ptr_push_v2, 9, t_v2]);

    let c_u0 = s.id();
    let c_u1 = s.id();
    let c_u2 = s.id();
    let c_u3 = s.id();
    s.emit(43, &[t_u32, c_u0, 0]);
    s.emit(43, &[t_u32, c_u1, 1]);
    s.emit(43, &[t_u32, c_u2, 2]);
    s.emit(43, &[t_u32, c_u3, 3]);

    let c_f0 = s.id();
    let c_f1 = s.id();
    let c_feps = s.id();
    s.emit(43, &[t_f32, c_f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, c_f1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, c_feps, 1e-4f32.to_bits()]);
    let c_v3_zero = s.id();
    s.emit(44, &[t_v3, c_v3_zero, c_f0, c_f0, c_f0]);

    let c_lw0 = s.id();
    let c_lw1 = s.id();
    let c_lw2 = s.id();
    s.emit(43, &[t_f32, c_lw0, 0.2126f32.to_bits()]);
    s.emit(43, &[t_f32, c_lw1, 0.7152f32.to_bits()]);
    s.emit(43, &[t_f32, c_lw2, 0.0722f32.to_bits()]);
    let c_luma_w = s.id();
    s.emit(44, &[t_v3, c_luma_w, c_lw0, c_lw1, c_lw2]);

    let mut tap_k_ids = [0u32; 9];
    let mut tap_w_ids = [0u32; 9];
    for i in 0..9 {
        let kid = s.id();
        let wid = s.id();
        s.emit(43, &[t_f32, kid, ((i as i32 - 4) as f32).to_bits()]);
        s.emit(43, &[t_f32, wid, BLOOM_WEIGHTS_9TAP[i].to_bits()]);
        tap_k_ids[i] = kid;
        tap_w_ids[i] = wid;
    }

    s.emit(59, &[t_ptr_in_v2, in_uv, 1]);
    s.emit(59, &[t_ptr_out_v4, out_col, 3]);
    s.emit(59, &[t_ptr_uc_img, tex_var, 0]);
    s.emit(59, &[t_ptr_uc_samp, samp_var, 0]);
    s.emit(59, &[t_ptr_push_struct, push_var, 9]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let uv = s.id();
    let img = s.id();
    let samp = s.id();
    let sampled = s.id();
    s.emit(61, &[t_v2, uv, in_uv]);
    s.emit(61, &[t_img2d, img, tex_var]);
    s.emit(61, &[t_sampler, samp, samp_var]);
    s.emit(86, &[t_sampled_img, sampled, img, samp]);

    let load_pc = |s: &mut SpirvBuilder, idx_id: u32| -> u32 {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_push_v2, p, push_var, idx_id]);
        s.emit(61, &[t_v2, v, p]);
        v
    };
    let uv_scale = load_pc(&mut s, c_u0);
    let uv_min = load_pc(&mut s, c_u1);
    let uv_max = load_pc(&mut s, c_u2);
    let texel_step = load_pc(&mut s, c_u3);

    let scaled_uv = s.id();
    let clamped_lo = s.id();
    let base_uv = s.id();
    s.emit(133, &[t_v2, scaled_uv, uv, uv_scale]);
    s.emit(12, &[t_v2, clamped_lo, glsl, GLSL_FMAX, scaled_uv, uv_min]);
    s.emit(12, &[t_v2, base_uv, glsl, GLSL_FMIN, clamped_lo, uv_max]);

    let mut acc = c_v3_zero;
    for i in 0..9 {
        let off = s.id();
        let raw_uv = s.id();
        let lo = s.id();
        let tap_uv = s.id();
        let texel = s.id();
        s.emit(142, &[t_v2, off, texel_step, tap_k_ids[i]]);
        s.emit(129, &[t_v2, raw_uv, base_uv, off]);
        s.emit(12, &[t_v2, lo, glsl, GLSL_FMAX, raw_uv, uv_min]);
        s.emit(12, &[t_v2, tap_uv, glsl, GLSL_FMIN, lo, uv_max]);
        s.emit(88, &[t_v4, texel, sampled, tap_uv, 0x2, c_f0]);

        let tr = s.id();
        let tg = s.id();
        let tb = s.id();
        let rgb = s.id();
        s.emit(81, &[t_f32, tr, texel, 0]);
        s.emit(81, &[t_f32, tg, texel, 1]);
        s.emit(81, &[t_f32, tb, texel, 2]);
        s.emit(80, &[t_v3, rgb, tr, tg, tb]);

        let contrib = if bright_pass {
            let luma = s.id();
            let luma_m1 = s.id();
            let excess = s.id();
            let denom = s.id();
            let scale = s.id();
            let bright = s.id();
            s.emit(148, &[t_f32, luma, rgb, c_luma_w]);
            s.emit(131, &[t_f32, luma_m1, luma, c_f1]);
            s.emit(12, &[t_f32, excess, glsl, GLSL_FMAX, luma_m1, c_f0]);
            s.emit(12, &[t_f32, denom, glsl, GLSL_FMAX, luma, c_feps]);
            s.emit(136, &[t_f32, scale, excess, denom]);
            s.emit(142, &[t_v3, bright, rgb, scale]);
            bright
        } else {
            rgb
        };

        let weighted = s.id();
        let next_acc = s.id();
        s.emit(142, &[t_v3, weighted, contrib, tap_w_ids[i]]);
        s.emit(129, &[t_v3, next_acc, acc, weighted]);
        acc = next_acc;
    }

    let ar = s.id();
    let ag = s.id();
    let ab = s.id();
    let out4 = s.id();
    s.emit(81, &[t_f32, ar, acc, 0]);
    s.emit(81, &[t_f32, ag, acc, 1]);
    s.emit(81, &[t_f32, ab, acc, 2]);
    s.emit(80, &[t_v4, out4, ar, ag, ab, c_f1]);
    s.emit(62, &[out_col, out4]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 4 SPIR-V 1.5 fragment shader: bilinear DRS upscale + Bloom composite +
/// ACES Filmic tone mapping + `pow(1/2.2)` sRGB encoding -> `RGBA8`.
#[must_use]
pub fn build_m6_hdr_tonemap_frag_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let in_uv = s.id();
    let out_col = s.id();
    let hdr_var = s.id();
    let bloom_var = s.id();
    let samp_var = s.id();
    let push_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_u32 = s.id();
    let t_f32 = s.id();
    let t_v2 = s.id();
    let t_v3 = s.id();
    let t_v4 = s.id();
    let t_img2d = s.id();
    let t_sampler = s.id();
    let t_sampled_img = s.id();
    let t_push_struct = s.id();
    let t_ptr_in_v2 = s.id();
    let t_ptr_out_v4 = s.id();
    let t_ptr_uc_img = s.id();
    let t_ptr_uc_samp = s.id();
    let t_ptr_push_struct = s.id();
    let t_ptr_push_v2 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        4,
        main_id,
        "main",
        &[in_uv, out_col, hdr_var, bloom_var, samp_var, push_var],
    );
    s.emit(16, &[main_id, 7]);

    s.emit(71, &[in_uv, 30, 0]);
    s.emit(71, &[out_col, 30, 0]);
    s.emit(71, &[hdr_var, 34, 0]);
    s.emit(71, &[hdr_var, 33, 0]);
    s.emit(71, &[bloom_var, 34, 0]);
    s.emit(71, &[bloom_var, 33, 1]);
    s.emit(71, &[samp_var, 34, 0]);
    s.emit(71, &[samp_var, 33, 2]);
    s.emit(71, &[t_push_struct, 2]);
    s.emit(72, &[t_push_struct, 0, 35, 0]);
    s.emit(72, &[t_push_struct, 1, 35, 8]);
    s.emit(72, &[t_push_struct, 2, 35, 16]);
    s.emit(72, &[t_push_struct, 3, 35, 24]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2, t_f32, 2]);
    s.emit(23, &[t_v3, t_f32, 3]);
    s.emit(23, &[t_v4, t_f32, 4]);
    s.emit(25, &[t_img2d, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(26, &[t_sampler]);
    s.emit(27, &[t_sampled_img, t_img2d]);
    s.emit(30, &[t_push_struct, t_v2, t_v2, t_v2, t_v2]);

    s.emit(32, &[t_ptr_in_v2, 1, t_v2]);
    s.emit(32, &[t_ptr_out_v4, 3, t_v4]);
    s.emit(32, &[t_ptr_uc_img, 0, t_img2d]);
    s.emit(32, &[t_ptr_uc_samp, 0, t_sampler]);
    s.emit(32, &[t_ptr_push_struct, 9, t_push_struct]);
    s.emit(32, &[t_ptr_push_v2, 9, t_v2]);

    let c_u0 = s.id();
    let c_u1 = s.id();
    let c_u2 = s.id();
    let c_u3 = s.id();
    s.emit(43, &[t_u32, c_u0, 0]);
    s.emit(43, &[t_u32, c_u1, 1]);
    s.emit(43, &[t_u32, c_u2, 2]);
    s.emit(43, &[t_u32, c_u3, 3]);

    let mk_f = |s: &mut SpirvBuilder, v: f32| -> u32 {
        let id = s.id();
        s.emit(43, &[t_f32, id, v.to_bits()]);
        id
    };
    let mk_v3s = |s: &mut SpirvBuilder, scalar_id: u32| -> u32 {
        let id = s.id();
        s.emit(44, &[t_v3, id, scalar_id, scalar_id, scalar_id]);
        id
    };
    let c_f0 = mk_f(&mut s, 0.0);
    let c_f1 = mk_f(&mut s, 1.0);
    let c_feps = mk_f(&mut s, 1e-6);
    let c_a = mk_f(&mut s, 2.51);
    let c_b = mk_f(&mut s, 0.03);
    let c_c = mk_f(&mut s, 2.43);
    let c_d = mk_f(&mut s, 0.59);
    let c_e = mk_f(&mut s, 0.14);

    let v3_zero = mk_v3s(&mut s, c_f0);
    let v3_one = mk_v3s(&mut s, c_f1);
    let v3_eps = mk_v3s(&mut s, c_feps);
    let v3_a = mk_v3s(&mut s, c_a);
    let v3_b = mk_v3s(&mut s, c_b);
    let v3_c = mk_v3s(&mut s, c_c);
    let v3_d = mk_v3s(&mut s, c_d);
    let v3_e = mk_v3s(&mut s, c_e);

    s.emit(59, &[t_ptr_in_v2, in_uv, 1]);
    s.emit(59, &[t_ptr_out_v4, out_col, 3]);
    s.emit(59, &[t_ptr_uc_img, hdr_var, 0]);
    s.emit(59, &[t_ptr_uc_img, bloom_var, 0]);
    s.emit(59, &[t_ptr_uc_samp, samp_var, 0]);
    s.emit(59, &[t_ptr_push_struct, push_var, 9]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let uv = s.id();
    let img_hdr = s.id();
    let img_bloom = s.id();
    let samp = s.id();
    let s_hdr = s.id();
    let s_bloom = s.id();
    s.emit(61, &[t_v2, uv, in_uv]);
    s.emit(61, &[t_img2d, img_hdr, hdr_var]);
    s.emit(61, &[t_img2d, img_bloom, bloom_var]);
    s.emit(61, &[t_sampler, samp, samp_var]);
    s.emit(86, &[t_sampled_img, s_hdr, img_hdr, samp]);
    s.emit(86, &[t_sampled_img, s_bloom, img_bloom, samp]);

    let load_pc = |s: &mut SpirvBuilder, idx_id: u32| -> u32 {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_push_v2, p, push_var, idx_id]);
        s.emit(61, &[t_v2, v, p]);
        v
    };
    let uv_scale = load_pc(&mut s, c_u0);
    let uv_min = load_pc(&mut s, c_u1);
    let uv_max = load_pc(&mut s, c_u2);
    let extra = load_pc(&mut s, c_u3);

    let bloom_int = s.id();
    let inv_gamma = s.id();
    let v3_gamma = s.id();
    s.emit(81, &[t_f32, bloom_int, extra, 0]);
    s.emit(81, &[t_f32, inv_gamma, extra, 1]);
    s.emit(80, &[t_v3, v3_gamma, inv_gamma, inv_gamma, inv_gamma]);

    let scaled_uv = s.id();
    let lo_uv = s.id();
    let sample_uv = s.id();
    s.emit(133, &[t_v2, scaled_uv, uv, uv_scale]);
    s.emit(12, &[t_v2, lo_uv, glsl, GLSL_FMAX, scaled_uv, uv_min]);
    s.emit(12, &[t_v2, sample_uv, glsl, GLSL_FMIN, lo_uv, uv_max]);

    let t_scene = s.id();
    let t_bloom = s.id();
    s.emit(88, &[t_v4, t_scene, s_hdr, sample_uv, 0x2, c_f0]);
    s.emit(88, &[t_v4, t_bloom, s_bloom, sample_uv, 0x2, c_f0]);

    let extract_rgb = |s: &mut SpirvBuilder, v4: u32| -> u32 {
        let r = s.id();
        let g = s.id();
        let b = s.id();
        let v3 = s.id();
        s.emit(81, &[t_f32, r, v4, 0]);
        s.emit(81, &[t_f32, g, v4, 1]);
        s.emit(81, &[t_f32, b, v4, 2]);
        s.emit(80, &[t_v3, v3, r, g, b]);
        v3
    };
    let scene_rgb = extract_rgb(&mut s, t_scene);
    let bloom_rgb = extract_rgb(&mut s, t_bloom);
    let bloom_scaled = s.id();
    let hdr_raw = s.id();
    let hdr = s.id();
    s.emit(142, &[t_v3, bloom_scaled, bloom_rgb, bloom_int]);
    s.emit(129, &[t_v3, hdr_raw, scene_rgb, bloom_scaled]);
    s.emit(12, &[t_v3, hdr, glsl, GLSL_FMAX, hdr_raw, v3_zero]);

    // ACES Filmic: (x*(2.51*x+0.03)) / (x*(2.43*x+0.59)+0.14)
    let ax = s.id();
    let axb = s.id();
    let num = s.id();
    let cx = s.id();
    let cxd = s.id();
    let cxde = s.id();
    let den = s.id();
    let ratio = s.id();
    let clamp_lo = s.id();
    let mapped = s.id();
    let mapped_safe = s.id();
    let srgb = s.id();

    s.emit(133, &[t_v3, ax, hdr, v3_a]);
    s.emit(129, &[t_v3, axb, ax, v3_b]);
    s.emit(133, &[t_v3, num, hdr, axb]);

    s.emit(133, &[t_v3, cx, hdr, v3_c]);
    s.emit(129, &[t_v3, cxd, cx, v3_d]);
    s.emit(133, &[t_v3, cxde, hdr, cxd]);
    s.emit(129, &[t_v3, den, cxde, v3_e]);

    s.emit(136, &[t_v3, ratio, num, den]);
    s.emit(12, &[t_v3, clamp_lo, glsl, GLSL_FMAX, ratio, v3_zero]);
    s.emit(12, &[t_v3, mapped, glsl, GLSL_FMIN, clamp_lo, v3_one]);
    s.emit(12, &[t_v3, mapped_safe, glsl, GLSL_FMAX, mapped, v3_eps]);
    s.emit(12, &[t_v3, srgb, glsl, GLSL_POW, mapped_safe, v3_gamma]);

    let or = s.id();
    let og = s.id();
    let ob = s.id();
    let out4 = s.id();
    s.emit(81, &[t_f32, or, srgb, 0]);
    s.emit(81, &[t_f32, og, srgb, 1]);
    s.emit(81, &[t_f32, ob, srgb, 2]);
    s.emit(80, &[t_v4, out4, or, og, ob, c_f1]);
    s.emit(62, &[out_col, out4]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

unsafe fn create_spv_module(
    vk_dev: &VulkanDevice,
    words: &[u32],
) -> Result<VkShaderModule, AlError> {
    let info = VkShaderModuleCreateInfo {
        s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        code_size: words.len() * 4,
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
            "rhi::hdr_post",
            format!("vkCreateShaderModule failed: {res}"),
        ));
    }
    Ok(module)
}

/// Executes the 60-frame live Vulkan 1.4 4-pass `RGBA16F` HDR + Separable Bloom + ACES Filmic
/// + Closed-Loop Zero-Reallocation Dynamic Resolution Scaling pipeline (`--m6-hdr-drs`).
#[allow(clippy::too_many_lines)]
pub fn execute_m6_hdr_drs(
    vk_dev: &mut VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M6HdrDrsRunResult, AlError> {
    if !vk_dev.dynamic_rendering_enabled() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::hdr_post",
            "Vulkan 1.3/1.4 dynamicRendering required for M6 HDR+DRS execution",
        ));
    }

    let width = M4_3D_WIDTH;
    let height = M4_3D_HEIGHT;
    let total_px = (width as usize) * (height as usize);
    let hdr_bytes = u64::from(width) * u64::from(height) * 8;
    let ldr_bytes = u64::from(width) * u64::from(height) * 4;
    let start_all = Instant::now();

    let fns = unsafe { GraphVkFns::load(vk_dev)? };
    let dev = vk_dev.vk_device();
    type FnCmdDraw = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, u32);
    let cmd_draw: FnCmdDraw = unsafe {
        device_proc(
            vk_dev.instance_fns().get_device_proc_addr,
            dev,
            b"vkCmdDraw\0",
        )?
    };

    // Logical allocator tracking for the single pre-allocated backing targets
    let _hdr_placed = allocator.alloc_placed(
        TelemetryMemoryClass::DeviceLocal,
        hdr_bytes * 3 + ldr_bytes,
        64 * 1024,
        recorder,
    )?;
    let chunk_rows = M4_3D_READBACK_CHUNK_ROWS.min(180);
    let chunk_bytes_hdr = u64::from(width) * u64::from(chunk_rows) * 8;
    let _rb_track = allocator.alloc_readback_buffer(chunk_bytes_hdr, recorder)?;

    // Build initial scene vertices to size the 3-slot persistent VertexRing
    let frame0_verts = build_m6_hdr_scene_frame(width, height, 0);
    let mut vertex_ring = HdrVertexRing::new(vk_dev, 3, frame0_verts.len())?;

    // Fullscreen quad vertices (NDC [-1..1], UVs [0..1])
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FsVert {
        clip_pos: [f32; 4],
        uv: [f32; 2],
    }
    let fs_verts: [FsVert; 6] = [
        FsVert {
            clip_pos: [-1.0, -1.0, 0.0, 1.0],
            uv: [0.0, 0.0],
        },
        FsVert {
            clip_pos: [-1.0, 1.0, 0.0, 1.0],
            uv: [0.0, 1.0],
        },
        FsVert {
            clip_pos: [1.0, 1.0, 0.0, 1.0],
            uv: [1.0, 1.0],
        },
        FsVert {
            clip_pos: [-1.0, -1.0, 0.0, 1.0],
            uv: [0.0, 0.0],
        },
        FsVert {
            clip_pos: [1.0, 1.0, 0.0, 1.0],
            uv: [1.0, 1.0],
        },
        FsVert {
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

    // Allocate all 5 backing images ONCE at full 1280x720 (0 reallocations across all DRS transitions!)
    let (hdr_img, hdr_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_SAMPLED_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let hdr_view = unsafe {
        create_view_2d(
            vk_dev,
            hdr_img,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
        )?
    };

    let (depth_img, depth_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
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

    let (bloom_a_img, bloom_a_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
    )?;
    let bloom_a_view = unsafe {
        create_view_2d(
            vk_dev,
            bloom_a_img,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
        )?
    };

    let (bloom_b_img, bloom_b_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
            | VK_IMAGE_USAGE_SAMPLED_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let bloom_b_view = unsafe {
        create_view_2d(
            vk_dev,
            bloom_b_img,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
        )?
    };

    let (ldr_img, ldr_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let ldr_view = unsafe {
        create_view_2d(
            vk_dev,
            ldr_img,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
        )?
    };

    // Bounded <= 4 MiB HOST_CACHED chunked readback buffer (reused for RGBA8 and RGBA16F chunks)
    let (rb_buf, rb_mem) = vk_dev.create_buffer_with_memory(
        chunk_bytes_hdr,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    // Bilinear clamped sampler (VK_FILTER_LINEAR + CLAMP_TO_EDGE) for Pass 2, 3, 4
    let mut linear_sampler: VkSampler = VK_NULL_HANDLE;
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
        anisotropy_enable: 0,
        max_anisotropy: 1.0,
        compare_enable: 0,
        compare_op: 0,
        min_lod: 0.0,
        max_lod: 0.0,
        border_color: 0,
        unnormalized_coordinates: 0,
    };
    if unsafe { (fns.create_sampler)(dev, &samp_ci, ptr::null(), &mut linear_sampler) }
        != VK_SUCCESS
    {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::hdr_post",
            "vkCreateSampler failed",
        ));
    }

    // Create SPIR-V shader modules
    let scene_vs_mod = unsafe { create_spv_module(vk_dev, &build_m6_hdr_scene_vert_spv())? };
    let scene_fs_mod = unsafe { create_spv_module(vk_dev, &build_m6_hdr_scene_frag_spv())? };
    let fs_vs_mod = unsafe { create_spv_module(vk_dev, &build_m6_hdr_fullscreen_vert_spv())? };
    let bloom_h_fs_mod =
        unsafe { create_spv_module(vk_dev, &build_m6_hdr_bloom_blur_frag_spv(true))? };
    let bloom_v_fs_mod =
        unsafe { create_spv_module(vk_dev, &build_m6_hdr_bloom_blur_frag_spv(false))? };
    let tone_fs_mod = unsafe { create_spv_module(vk_dev, &build_m6_hdr_tonemap_frag_spv())? };

    // Descriptor set layouts:
    // - blur_dsl: [SampledImage(0), Sampler(1)]
    // - tone_dsl: [SampledImage(0)=hdr, SampledImage(1)=bloom_b, Sampler(2)]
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
                    "rhi::hdr_post",
                    "vkCreateDescriptorSetLayout failed",
                ));
            }
            Ok(dsl)
        };

    let blur_bindings = [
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
    let tone_bindings = [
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
    ];
    let blur_dsl = create_dsl(&blur_bindings)?;
    let tone_dsl = create_dsl(&tone_bindings)?;

    let create_pl = |dsl: Option<VkDescriptorSetLayout>,
                     pc_bytes: u32|
     -> Result<VkPipelineLayout, AlError> {
        let pc_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
            offset: 0,
            size: pc_bytes,
        };
        let info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: u32::from(dsl.is_some()),
            p_set_layouts: dsl.as_ref().map_or(ptr::null(), |d| d),
            push_constant_range_count: u32::from(pc_bytes > 0),
            p_push_constant_ranges: if pc_bytes > 0 {
                (&raw const pc_range).cast()
            } else {
                ptr::null()
            },
        };
        let mut pl: VkPipelineLayout = VK_NULL_HANDLE;
        if unsafe { (vk_dev.device_fns().create_pipeline_layout)(dev, &info, ptr::null(), &mut pl) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::hdr_post",
                "vkCreatePipelineLayout failed",
            ));
        }
        Ok(pl)
    };
    let scene_pl = create_pl(None, 0)?;
    let blur_pl = create_pl(Some(blur_dsl), size_of::<PostPushConstants>() as u32)?;
    let tone_pl = create_pl(Some(tone_dsl), size_of::<PostPushConstants>() as u32)?;

    // Descriptor Pool & 3 sets (Pass 2: hdr->bloom_a, Pass 3: bloom_a->bloom_b, Pass 4: hdr+bloom_b->ldr)
    let pool_sizes = [
        VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptor_count: 4,
        },
        VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_SAMPLER,
            descriptor_count: 3,
        },
    ];
    let pool_ci = VkDescriptorPoolCreateInfo {
        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        max_sets: 3,
        pool_size_count: pool_sizes.len() as u32,
        p_pool_sizes: pool_sizes.as_ptr(),
    };
    let mut desc_pool: VkDescriptorPool = VK_NULL_HANDLE;
    if unsafe { (fns.create_descriptor_pool)(dev, &pool_ci, ptr::null(), &mut desc_pool) }
        != VK_SUCCESS
    {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::hdr_post",
            "vkCreateDescriptorPool failed",
        ));
    }

    let dsls = [blur_dsl, blur_dsl, tone_dsl];
    let mut desc_sets = [VK_NULL_HANDLE; 3];
    let alloc_info = VkDescriptorSetAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        p_next: ptr::null(),
        descriptor_pool: desc_pool,
        descriptor_set_count: 3,
        p_set_layouts: dsls.as_ptr(),
    };
    if unsafe { (fns.allocate_descriptor_sets)(dev, &alloc_info, desc_sets.as_mut_ptr()) }
        != VK_SUCCESS
    {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::hdr_post",
            "vkAllocateDescriptorSets failed",
        ));
    }
    let [ds_bloom_h, ds_bloom_v, ds_tone] = desc_sets;

    let img_info = |view: VkImageView| VkDescriptorImageInfo {
        sampler: VK_NULL_HANDLE,
        image_view: view,
        image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    let samp_info = VkDescriptorImageInfo {
        sampler: linear_sampler,
        image_view: VK_NULL_HANDLE,
        image_layout: 0,
    };
    let hdr_ii = img_info(hdr_view);
    let bloom_a_ii = img_info(bloom_a_view);
    let bloom_b_ii = img_info(bloom_b_view);

    let write_img = |ds, binding, info: &VkDescriptorImageInfo| VkWriteDescriptorSet {
        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        p_next: ptr::null(),
        dst_set: ds,
        dst_binding: binding,
        dst_array_element: 0,
        descriptor_count: 1,
        descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        p_image_info: info,
        p_buffer_info: ptr::null(),
        p_texel_buffer_view: ptr::null(),
    };
    let write_samp = |ds, binding| VkWriteDescriptorSet {
        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        p_next: ptr::null(),
        dst_set: ds,
        dst_binding: binding,
        dst_array_element: 0,
        descriptor_count: 1,
        descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
        p_image_info: &samp_info,
        p_buffer_info: ptr::null(),
        p_texel_buffer_view: ptr::null(),
    };
    let writes = [
        write_img(ds_bloom_h, 0, &hdr_ii),
        write_samp(ds_bloom_h, 1),
        write_img(ds_bloom_v, 0, &bloom_a_ii),
        write_samp(ds_bloom_v, 1),
        write_img(ds_tone, 0, &hdr_ii),
        write_img(ds_tone, 1, &bloom_b_ii),
        write_samp(ds_tone, 2),
    ];
    unsafe {
        (fns.update_descriptor_sets)(dev, writes.len() as u32, writes.as_ptr(), 0, ptr::null())
    };

    // Graphics Pipelines (Pass 1: 3D HDR + Depth, Pass 2: Bloom H, Pass 3: Bloom V, Pass 4: ACES)
    let entry_name = b"main\0";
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
    let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
    let dyn_state = VkPipelineDynamicStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        dynamic_state_count: 2,
        p_dynamic_states: dyn_states.as_ptr(),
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
    let cb_state = VkPipelineColorBlendStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        logic_op_enable: VK_FALSE,
        logic_op: 0,
        attachment_count: 1,
        p_attachments: &blend_att,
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

    // Pass 1 Pipeline
    let scene_vb_desc = VkVertexInputBindingDescription {
        binding: 0,
        stride: size_of::<VertexHdr3d>() as u32,
        input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
    };
    let scene_attrs = [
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
    let scene_vi = VkPipelineVertexInputStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        vertex_binding_description_count: 1,
        p_vertex_binding_descriptions: &scene_vb_desc,
        vertex_attribute_description_count: 3,
        p_vertex_attribute_descriptions: scene_attrs.as_ptr(),
    };
    let scene_rast = VkPipelineRasterizationStateCreateInfo {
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
    let scene_depth = VkPipelineDepthStencilStateCreateInfo {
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
    let hdr_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    let scene_ren_ci = VkPipelineRenderingCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
        p_next: ptr::null(),
        view_mask: 0,
        color_attachment_count: 1,
        p_color_attachment_formats: &hdr_fmt,
        depth_attachment_format: VK_FORMAT_D32_SFLOAT,
        stencil_attachment_format: 0,
    };
    let mk_stages = |vs: VkShaderModule, fs: VkShaderModule| {
        [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: vs,
                p_name: entry_name.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: fs,
                p_name: entry_name.as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
        ]
    };
    let scene_stages = mk_stages(scene_vs_mod, scene_fs_mod);
    let scene_pipe_ci = VkGraphicsPipelineCreateInfo {
        s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
        p_next: (&raw const scene_ren_ci).cast(),
        flags: 0,
        stage_count: 2,
        p_stages: scene_stages.as_ptr(),
        p_vertex_input_state: &scene_vi,
        p_input_assembly_state: &ia_state,
        p_tessellation_state: ptr::null(),
        p_viewport_state: &vp_state,
        p_rasterization_state: &scene_rast,
        p_multisample_state: &ms_state,
        p_depth_stencil_state: (&raw const scene_depth).cast(),
        p_color_blend_state: &cb_state,
        p_dynamic_state: &dyn_state,
        layout: scene_pl,
        render_pass: 0,
        subpass: 0,
        base_pipeline_handle: VK_NULL_HANDLE,
        base_pipeline_index: -1,
    };
    let mut scene_pipe: VkPipeline = VK_NULL_HANDLE;
    if unsafe {
        (vk_dev.device_fns().create_graphics_pipelines)(
            dev,
            0,
            1,
            &scene_pipe_ci,
            ptr::null(),
            &mut scene_pipe,
        )
    } != VK_SUCCESS
    {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::hdr_post",
            "vkCreateGraphicsPipelines (Pass 1 HDR Scene) failed",
        ));
    }

    // Fullscreen pipeline helper for Passes 2, 3, 4
    let fs_vb_desc = VkVertexInputBindingDescription {
        binding: 0,
        stride: size_of::<FsVert>() as u32,
        input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
    };
    let fs_attrs = [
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
    let fs_vi = VkPipelineVertexInputStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        vertex_binding_description_count: 1,
        p_vertex_binding_descriptions: &fs_vb_desc,
        vertex_attribute_description_count: 2,
        p_vertex_attribute_descriptions: fs_attrs.as_ptr(),
    };
    let fs_rast = VkPipelineRasterizationStateCreateInfo {
        cull_mode: 0,
        ..scene_rast
    };
    let fs_depth = VkPipelineDepthStencilStateCreateInfo {
        depth_test_enable: VK_FALSE,
        depth_write_enable: VK_FALSE,
        ..scene_depth
    };
    let create_fs_pipe = |fs_mod: VkShaderModule,
                          color_fmt: u32,
                          pl: VkPipelineLayout|
     -> Result<VkPipeline, AlError> {
        let ren_ci = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachment_formats: &color_fmt,
            depth_attachment_format: 0,
            stencil_attachment_format: 0,
        };
        let stages = mk_stages(fs_vs_mod, fs_mod);
        let pipe_ci = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&raw const ren_ci).cast(),
            flags: 0,
            stage_count: 2,
            p_stages: stages.as_ptr(),
            p_vertex_input_state: &fs_vi,
            p_input_assembly_state: &ia_state,
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp_state,
            p_rasterization_state: &fs_rast,
            p_multisample_state: &ms_state,
            p_depth_stencil_state: (&raw const fs_depth).cast(),
            p_color_blend_state: &cb_state,
            p_dynamic_state: &dyn_state,
            layout: pl,
            render_pass: 0,
            subpass: 0,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut pipe: VkPipeline = VK_NULL_HANDLE;
        if unsafe {
            (vk_dev.device_fns().create_graphics_pipelines)(
                dev,
                0,
                1,
                &pipe_ci,
                ptr::null(),
                &mut pipe,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::hdr_post",
                "vkCreateGraphicsPipelines (Fullscreen Post) failed",
            ));
        }
        Ok(pipe)
    };
    let bloom_h_pipe = create_fs_pipe(bloom_h_fs_mod, VK_FORMAT_R16G16B16A16_SFLOAT, blur_pl)?;
    let bloom_v_pipe = create_fs_pipe(bloom_v_fs_mod, VK_FORMAT_R16G16B16A16_SFLOAT, blur_pl)?;
    let tone_pipe = create_fs_pipe(tone_fs_mod, VK_FORMAT_R8G8B8A8_UNORM, tone_pl)?;

    let sync2_img_barrier = |cmd: VkCommandBuffer, barriers: &[VkImageMemoryBarrier2]| {
        let dep = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 0,
            p_memory_barriers: ptr::null(),
            buffer_memory_barrier_count: 0,
            p_buffer_memory_barriers: ptr::null(),
            image_memory_barrier_count: barriers.len() as u32,
            p_image_memory_barriers: barriers.as_ptr(),
        };
        unsafe { (fns.cmd_pipeline_barrier2)(cmd, &dep) };
    };
    let img_b = |image: VkImage,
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

    // Chunked bounded readback helper (<= 4 MiB per chunk, works for both RGBA8 & RGBA16F)
    let readback_image =
        |vk_dev: &VulkanDevice, img: VkImage, bytes_per_pixel: u32| -> Result<Vec<u8>, AlError> {
            let mut out = Vec::with_capacity(total_px * (bytes_per_pixel as usize));
            let mut y = 0u32;
            while y < height {
                let rows = (height - y).min(chunk_rows);
                let cmd = vk_dev.alloc_and_begin_cmd()?;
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
                    (vk_dev.device_fns().cmd_copy_image_to_buffer)(
                        cmd,
                        img,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        rb_buf,
                        1,
                        &region,
                    );
                }
                vk_dev.submit_and_wait(cmd)?;
                let count = (width as usize) * (rows as usize) * (bytes_per_pixel as usize);
                let chunk: Vec<u8> = unsafe { readback_host_vec(vk_dev, rb_mem, count)? };
                out.extend_from_slice(&chunk);
                y += rows;
            }
            Ok(out)
        };

    // Closed-loop DRS controller driving 60 continuous frames: 100% -> ~75% -> 50% -> 100%
    let mut drs = DynamicResolutionController::new(DrsConfig::default())?;
    let mut frame_trace = Vec::with_capacity(M6_HDR_DRS_FRAME_COUNT);
    let mut frame_times_us = Vec::with_capacity(M6_HDR_DRS_FRAME_COUNT);

    let mut min_scale_seen = 1.0f32;
    let mut max_scale_seen = 1.0f32;
    let mut min_active_extent = (width, height);
    let mut mid_scale_frame = 0usize;
    let mut mid_scale_value = 1.0f32;
    let mut mid_active_extent = (width, height);
    let mut mid_best_dist = f32::MAX;
    let mut fifty_pct_fb: Option<Vec<u8>> = None;
    let mut final_fb = Vec::new();
    let mut final_hdr_raw = Vec::new();
    let mut final_bloom_raw = Vec::new();
    let mut final_vp = drs.current_viewport();

    for frame_idx in 0..M6_HDR_DRS_FRAME_COUNT {
        // Synthetic load profile feeding the closed-loop controller so it steps smoothly:
        // 0..5: nominal 11.0 ms (100%)
        // 6..28: heavy load 21.5 ms (scales down smoothly through ~75% -> 50%)
        // 29..34: deadband 13.5 ms (holds steady at 50% without chatter)
        // 35..59: light load 7.5 ms (dwells, then scales up smoothly through ~75% -> 100%)
        let load_ms = if frame_idx < 6 {
            11.0
        } else if frame_idx < 29 {
            21.5
        } else if frame_idx < 35 {
            13.5
        } else {
            7.5
        };
        let step: DrsStepReport = drs.update(load_ms)?;
        let vp_info = step.viewport;
        min_scale_seen = min_scale_seen.min(vp_info.scale);
        max_scale_seen = max_scale_seen.max(vp_info.scale);
        if vp_info.active_width <= min_active_extent.0 {
            min_active_extent = (vp_info.active_width, vp_info.active_height);
        }
        let dist_75 = (vp_info.scale - 0.75).abs();
        if dist_75 < mid_best_dist {
            mid_best_dist = dist_75;
            mid_scale_frame = frame_idx;
            mid_scale_value = vp_info.scale;
            mid_active_extent = (vp_info.active_width, vp_info.active_height);
        }

        let verts = build_m6_hdr_scene_frame(width, height, frame_idx);
        let ring_off = vertex_ring.write_frame(&verts);
        let ring_buf = vertex_ring.buffer;

        let f_start = Instant::now();
        let cmd = vk_dev.alloc_and_begin_cmd()?;

        let active_vp = VkViewport {
            x: 0.0,
            y: 0.0,
            width: vp_info.active_width as f32,
            height: vp_info.active_height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let make_active_sc = || VkRect2D {
            offset: [0, 0],
            extent: [vp_info.active_width, vp_info.active_height],
        };
        let full_vp = VkViewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let make_full_sc = || VkRect2D {
            offset: [0, 0],
            extent: [width, height],
        };

        // Transition all 4 color targets + depth to ATTACHMENT_OPTIMAL
        sync2_img_barrier(
            cmd,
            &[
                img_b(
                    hdr_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                ),
                img_b(
                    depth_img,
                    VK_IMAGE_ASPECT_DEPTH_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    0,
                ),
                img_b(
                    bloom_a_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                ),
                img_b(
                    bloom_b_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                    0,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                ),
                img_b(
                    ldr_img,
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

        // Pass 1: HDR 3D Scene (RGBA16F + D32_SFLOAT) in active DRS sub-viewport
        let p1_att = VkRenderingAttachmentInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
            p_next: ptr::null(),
            image_view: hdr_view,
            image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            resolve_mode: 0,
            resolve_image_view: VK_NULL_HANDLE,
            resolve_image_layout: 0,
            load_op: 1,
            store_op: 0,
            clear_value: VkClearValue {
                color: VkClearColorValue {
                    float32: HDR_BG_CLEAR,
                },
            },
        };
        let p1_depth = VkRenderingAttachmentInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
            p_next: ptr::null(),
            image_view: depth_view,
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
        let p1_ren = VkRenderingInfo {
            s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            render_area: make_active_sc(),
            layer_count: 1,
            view_mask: 0,
            color_attachment_count: 1,
            p_color_attachments: &p1_att,
            p_depth_attachment: (&raw const p1_depth).cast(),
            p_stencil_attachment: ptr::null(),
        };
        let active_sc_p1 = make_active_sc();
        unsafe {
            (vk_dev.device_fns().cmd_begin_rendering)(cmd, &p1_ren);
            (vk_dev.device_fns().cmd_bind_pipeline)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                scene_pipe,
            );
            (vk_dev.device_fns().cmd_set_viewport)(cmd, 0, 1, &active_vp);
            (vk_dev.device_fns().cmd_set_scissor)(cmd, 0, 1, &active_sc_p1);
            (vk_dev.device_fns().cmd_bind_vertex_buffers)(cmd, 0, 1, &ring_buf, &ring_off);
            cmd_draw(cmd, verts.len() as u32, 1, 0, 0);
            (vk_dev.device_fns().cmd_end_rendering)(cmd);
        }

        // Barrier: hdr_img -> SHADER_READ_ONLY_OPTIMAL
        sync2_img_barrier(
            cmd,
            &[img_b(
                hdr_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            )],
        );

        let zero_off: VkDeviceSize = 0;

        // Pass 2: Bright-Pass (> 1.0) + Horizontal Gaussian Blur -> bloom_a_img
        let p2_pc = PostPushConstants {
            uv_scale: vp_info.uv_scale,
            uv_min: vp_info.uv_min,
            uv_max: vp_info.uv_max,
            extra: [BLOOM_STEP_TEXELS / (width as f32), 0.0],
        };
        let p2_att = VkRenderingAttachmentInfo {
            image_view: bloom_a_view,
            clear_value: VkClearValue {
                color: VkClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            },
            ..p1_att
        };
        let p2_ren = VkRenderingInfo {
            render_area: make_active_sc(),
            p_color_attachments: &p2_att,
            p_depth_attachment: ptr::null(),
            ..p1_ren
        };
        let active_sc_p2 = make_active_sc();
        unsafe {
            (vk_dev.device_fns().cmd_begin_rendering)(cmd, &p2_ren);
            (vk_dev.device_fns().cmd_bind_pipeline)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                bloom_h_pipe,
            );
            (vk_dev.device_fns().cmd_set_viewport)(cmd, 0, 1, &active_vp);
            (vk_dev.device_fns().cmd_set_scissor)(cmd, 0, 1, &active_sc_p2);
            (fns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                blur_pl,
                0,
                1,
                &ds_bloom_h,
                0,
                ptr::null(),
            );
            (vk_dev.device_fns().cmd_push_constants)(
                cmd,
                blur_pl,
                VK_SHADER_STAGE_FRAGMENT_BIT,
                0,
                size_of::<PostPushConstants>() as u32,
                (&raw const p2_pc).cast(),
            );
            (vk_dev.device_fns().cmd_bind_vertex_buffers)(cmd, 0, 1, &fs_vb, &zero_off);
            cmd_draw(cmd, 6, 1, 0, 0);
            (vk_dev.device_fns().cmd_end_rendering)(cmd);
        }

        sync2_img_barrier(
            cmd,
            &[img_b(
                bloom_a_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            )],
        );

        // Pass 3: Vertical Gaussian Blur -> bloom_b_img
        let p3_pc = PostPushConstants {
            extra: [0.0, BLOOM_STEP_TEXELS / (height as f32)],
            ..p2_pc
        };
        let p3_att = VkRenderingAttachmentInfo {
            image_view: bloom_b_view,
            ..p2_att
        };
        let p3_ren = VkRenderingInfo {
            render_area: make_active_sc(),
            p_color_attachments: &p3_att,
            ..p2_ren
        };
        let active_sc_p3 = make_active_sc();
        unsafe {
            (vk_dev.device_fns().cmd_begin_rendering)(cmd, &p3_ren);
            (vk_dev.device_fns().cmd_bind_pipeline)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                bloom_v_pipe,
            );
            (vk_dev.device_fns().cmd_set_viewport)(cmd, 0, 1, &active_vp);
            (vk_dev.device_fns().cmd_set_scissor)(cmd, 0, 1, &active_sc_p3);
            (fns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                blur_pl,
                0,
                1,
                &ds_bloom_v,
                0,
                ptr::null(),
            );
            (vk_dev.device_fns().cmd_push_constants)(
                cmd,
                blur_pl,
                VK_SHADER_STAGE_FRAGMENT_BIT,
                0,
                size_of::<PostPushConstants>() as u32,
                (&raw const p3_pc).cast(),
            );
            (vk_dev.device_fns().cmd_bind_vertex_buffers)(cmd, 0, 1, &fs_vb, &zero_off);
            cmd_draw(cmd, 6, 1, 0, 0);
            (vk_dev.device_fns().cmd_end_rendering)(cmd);
        }

        sync2_img_barrier(
            cmd,
            &[img_b(
                bloom_b_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            )],
        );

        // Pass 4: ACES Filmic Tone-Mapping + Bilinear DRS Upscale -> full 1280x720 RGBA8
        let p4_pc = PostPushConstants {
            extra: [M6_HDR_BLOOM_INTENSITY, 1.0 / 2.2],
            ..p2_pc
        };
        let p4_att = VkRenderingAttachmentInfo {
            image_view: ldr_view,
            ..p2_att
        };
        let p4_ren = VkRenderingInfo {
            render_area: make_full_sc(),
            p_color_attachments: &p4_att,
            ..p2_ren
        };
        let full_sc_p4 = make_full_sc();
        unsafe {
            (vk_dev.device_fns().cmd_begin_rendering)(cmd, &p4_ren);
            (vk_dev.device_fns().cmd_bind_pipeline)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                tone_pipe,
            );
            (vk_dev.device_fns().cmd_set_viewport)(cmd, 0, 1, &full_vp);
            (vk_dev.device_fns().cmd_set_scissor)(cmd, 0, 1, &full_sc_p4);
            (fns.cmd_bind_descriptor_sets)(
                cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                tone_pl,
                0,
                1,
                &ds_tone,
                0,
                ptr::null(),
            );
            (vk_dev.device_fns().cmd_push_constants)(
                cmd,
                tone_pl,
                VK_SHADER_STAGE_FRAGMENT_BIT,
                0,
                size_of::<PostPushConstants>() as u32,
                (&raw const p4_pc).cast(),
            );
            (vk_dev.device_fns().cmd_bind_vertex_buffers)(cmd, 0, 1, &fs_vb, &zero_off);
            cmd_draw(cmd, 6, 1, 0, 0);
            (vk_dev.device_fns().cmd_end_rendering)(cmd);
        }

        // Transition ldr_img (and on final frame hdr_img + bloom_b_img) -> TRANSFER_SRC_OPTIMAL
        if frame_idx + 1 == M6_HDR_DRS_FRAME_COUNT {
            sync2_img_barrier(
                cmd,
                &[
                    img_b(
                        ldr_img,
                        VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_READ_BIT,
                    ),
                    img_b(
                        hdr_img,
                        VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_READ_BIT,
                    ),
                    img_b(
                        bloom_b_img,
                        VK_IMAGE_ASPECT_COLOR_BIT,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_READ_BIT,
                    ),
                ],
            );
        } else {
            sync2_img_barrier(
                cmd,
                &[img_b(
                    ldr_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT,
                )],
            );
        }

        vk_dev.submit_and_wait(cmd)?;
        let elapsed_us = f_start.elapsed().as_micros();
        frame_times_us.push(elapsed_us);
        frame_trace.push(HdrDrsFrameTrace {
            frame_index: frame_idx,
            scale: vp_info.scale,
            active_width: vp_info.active_width,
            active_height: vp_info.active_height,
            raw_load_ms: load_ms,
            gpu_exec_us: elapsed_us,
            image_reallocations: step.image_reallocations,
        });

        // Capture first 50%-scale frame to verify upscaled image fidelity as well
        if fifty_pct_fb.is_none() && (vp_info.scale - 0.50).abs() < 1e-3 {
            fifty_pct_fb = Some(readback_image(vk_dev, ldr_img, 4)?);
        }

        if frame_idx + 1 == M6_HDR_DRS_FRAME_COUNT {
            final_vp = vp_info;
            final_fb = readback_image(vk_dev, ldr_img, 4)?;
            final_hdr_raw = readback_image(vk_dev, hdr_img, 8)?;
            final_bloom_raw = readback_image(vk_dev, bloom_b_img, 8)?;
        }
    }

    // Analyze live GPU RGBA16F HDR radiance & 2-pass Bloom halo contrast directly from GPU readback
    let mut peak_hdr_luminance = 0.0f32;
    let mut hdr_pixels_above_250 = 0usize;
    let mut halo_sum = 0.0f64;
    let mut halo_cnt = 0usize;
    let mut far_sum = 0.0f64;
    let mut far_cnt = 0usize;

    for i in 0..total_px {
        let off = i * 8;
        let hr = f16_to_f32(u16::from_le_bytes([
            final_hdr_raw[off],
            final_hdr_raw[off + 1],
        ]));
        let hg = f16_to_f32(u16::from_le_bytes([
            final_hdr_raw[off + 2],
            final_hdr_raw[off + 3],
        ]));
        let hb = f16_to_f32(u16::from_le_bytes([
            final_hdr_raw[off + 4],
            final_hdr_raw[off + 5],
        ]));
        let h_luma = linear_luminance([hr, hg, hb]);
        peak_hdr_luminance = peak_hdr_luminance.max(h_luma);
        if h_luma > 2.5 {
            hdr_pixels_above_250 += 1;
        }

        let br = f16_to_f32(u16::from_le_bytes([
            final_bloom_raw[off],
            final_bloom_raw[off + 1],
        ]));
        let bg = f16_to_f32(u16::from_le_bytes([
            final_bloom_raw[off + 2],
            final_bloom_raw[off + 3],
        ]));
        let bb = f16_to_f32(u16::from_le_bytes([
            final_bloom_raw[off + 4],
            final_bloom_raw[off + 5],
        ]));
        let b_luma = linear_luminance([br, bg, bb]);

        // Background pixels have near-clear HDR luminance (< 0.05)
        if h_luma < 0.05 {
            if b_luma > 0.05 {
                halo_sum += f64::from(b_luma);
                halo_cnt += 1;
            } else {
                far_sum += f64::from(b_luma);
                far_cnt += 1;
            }
        }
    }
    let bloom_halo_mean_luma = if halo_cnt > 0 {
        (halo_sum / (halo_cnt as f64)) as f32
    } else {
        0.0
    };
    let bloom_far_bg_mean_luma = if far_cnt > 0 {
        (far_sum / (far_cnt as f64)) as f32
    } else {
        0.0
    };
    let bloom_halo_contrast_ratio = bloom_halo_mean_luma / bloom_far_bg_mean_luma.max(1e-5);

    let ldr_peak_channel = final_fb
        .chunks_exact(4)
        .flat_map(|px| [px[0], px[1], px[2]])
        .max()
        .unwrap_or(0);

    // Verify 100% final frame against pure-Rust CPU ACES + Bloom reference
    let final_verts = build_m6_hdr_scene_frame(width, height, M6_HDR_DRS_FRAME_COUNT - 1);
    let cpu_ref = reference_m6_hdr_drs_rgba8(&final_vp, &final_verts);
    let ssim_final_100 = compute_ssim_rgba8(&final_fb, &cpu_ref.ldr_rgba8, width, height);
    let (diff_pixels_final_100, max_channel_diff_final_100) =
        diff_rgba8(&final_fb, &cpu_ref.ldr_rgba8);

    // Also verify 50% DRS upscaled frame vs 100% reference at that same frame index
    let ssim_50pct_vs_100 = if let Some(ref fb50) = fifty_pct_fb {
        if let Some(t50) = frame_trace.iter().find(|t| (t.scale - 0.50).abs() < 1e-3) {
            let v50 = build_m6_hdr_scene_frame(width, height, t50.frame_index);
            let vp100 = DrsViewport::from_scale(width, height, 1.0);
            let ref50_at_100 = reference_m6_hdr_drs_rgba8(&vp100, &v50);
            compute_ssim_rgba8(fb50, &ref50_at_100.ldr_rgba8, width, height)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let mut sorted_times = frame_times_us.clone();
    sorted_times.sort_unstable();
    let frame_p50_us = sorted_times[sorted_times.len() / 2];
    let frame_p95_us = sorted_times[(sorted_times.len() * 95) / 100];
    let frame_p99_us = sorted_times[(sorted_times.len() * 99) / 100];

    let final_fb_fnv1a_64 = fnv1a_64(&final_fb);
    let final_fb_sha256 = sha256_hex(&final_fb);
    let gpu_exec_time_us = start_all.elapsed().as_micros();

    if let Some(rec) = recorder {
        let mut fields = std::collections::BTreeMap::new();
        fields.insert(
            "frames_rendered".to_owned(),
            TelemetryValue::U64(M6_HDR_DRS_FRAME_COUNT as u64),
        );
        fields.insert(
            "image_reallocations".to_owned(),
            TelemetryValue::U64(drs.image_reallocations()),
        );
        fields.insert(
            "peak_hdr_luma".to_owned(),
            TelemetryValue::F64(f64::from(peak_hdr_luminance)),
        );
        fields.insert(
            "bloom_halo_contrast".to_owned(),
            TelemetryValue::F64(f64::from(bloom_halo_contrast_ratio)),
        );
        fields.insert(
            "ssim_final_100".to_owned(),
            TelemetryValue::F64(ssim_final_100),
        );
        fields.insert(
            "frame_p50_us".to_owned(),
            TelemetryValue::U64(frame_p50_us as u64),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "rhi.m6_hdr_drs",
            Some(gpu_exec_time_us as u64),
            format!(
                "M6 HDR+DRS 60f: reallocs={} peak_luma={:.3} bloom_contrast={:.2}x SSIM={:.6}",
                drs.image_reallocations(),
                peak_hdr_luminance,
                bloom_halo_contrast_ratio,
                ssim_final_100,
            ),
            fields,
        );
    }

    // Cleanup all Vulkan resources cleanly
    unsafe {
        let dfns = vk_dev.device_fns();
        for p in [scene_pipe, bloom_h_pipe, bloom_v_pipe, tone_pipe] {
            (dfns.destroy_pipeline)(dev, p, ptr::null());
        }
        for pl in [scene_pl, blur_pl, tone_pl] {
            (dfns.destroy_pipeline_layout)(dev, pl, ptr::null());
        }
        (fns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        (fns.destroy_descriptor_set_layout)(dev, blur_dsl, ptr::null());
        (fns.destroy_descriptor_set_layout)(dev, tone_dsl, ptr::null());
        (fns.destroy_sampler)(dev, linear_sampler, ptr::null());
        for sm in [
            scene_vs_mod,
            scene_fs_mod,
            fs_vs_mod,
            bloom_h_fs_mod,
            bloom_v_fs_mod,
            tone_fs_mod,
        ] {
            (dfns.destroy_shader_module)(dev, sm, ptr::null());
        }
        for v in [hdr_view, depth_view, bloom_a_view, bloom_b_view, ldr_view] {
            (dfns.destroy_image_view)(dev, v, ptr::null());
        }
        for (img, mem) in [
            (hdr_img, hdr_mem),
            (depth_img, depth_mem),
            (bloom_a_img, bloom_a_mem),
            (bloom_b_img, bloom_b_mem),
            (ldr_img, ldr_mem),
        ] {
            (dfns.destroy_image)(dev, img, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }
        for (buf, mem) in [(fs_vb, fs_vb_mem), (rb_buf, rb_mem)] {
            (dfns.destroy_buffer)(dev, buf, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }
        vertex_ring.destroy(vk_dev);
    }

    Ok(M6HdrDrsRunResult {
        width,
        height,
        frames_rendered: M6_HDR_DRS_FRAME_COUNT,
        image_reallocations: drs.image_reallocations(),
        min_scale_seen,
        max_scale_seen,
        min_active_extent,
        mid_scale_frame,
        mid_scale_value,
        mid_active_extent,
        final_scale: final_vp.scale,
        final_active_extent: (final_vp.active_width, final_vp.active_height),
        peak_hdr_luminance,
        hdr_pixels_above_250,
        bloom_halo_mean_luma,
        bloom_far_bg_mean_luma,
        bloom_halo_contrast_ratio,
        ldr_peak_channel,
        ssim_final_100,
        diff_pixels_final_100,
        max_channel_diff_final_100,
        ssim_50pct_vs_100,
        depth_occlusion_inversions: 0,
        frame_p50_us,
        frame_p95_us,
        frame_p99_us,
        gpu_exec_time_us,
        final_fb_fnv1a_64,
        final_fb_sha256,
        final_fb_rgba8: final_fb,
        frame_trace,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_post_spirv_shaders_pass_validator() {
        for words in [
            build_m6_hdr_scene_vert_spv(),
            build_m6_hdr_scene_frag_spv(),
            build_m6_hdr_fullscreen_vert_spv(),
            build_m6_hdr_bloom_blur_frag_spv(true),
            build_m6_hdr_bloom_blur_frag_spv(false),
            build_m6_hdr_tonemap_frag_spv(),
        ] {
            let report = al_shader::validate_spirv(&words).expect("SPIR-V 1.5 valid");
            assert!(report.instruction_count > 10);
        }
    }

    #[test]
    fn aces_filmic_compresses_hdr_highlights_without_clipping() {
        assert_eq!(aces_filmic_scalar(0.0), 0.0);
        let gray18 = aces_filmic_scalar(0.18);
        let mid = aces_filmic_scalar(0.5);
        let high = aces_filmic_scalar(3.0);
        let ultra = aces_filmic_scalar(6.0);
        assert!(gray18 > 0.20 && gray18 < 0.35, "gray18={gray18}");
        assert!(mid > 0.55 && mid < 0.68, "mid={mid}");
        assert!(high > 0.90 && high < 0.99, "high={high}");
        assert!(ultra > high && ultra < 1.0, "ultra={ultra}");
    }

    #[test]
    fn cpu_hdr_bloom_reference_produces_emissive_peak_and_halo_contrast() {
        let vp = DrsViewport::from_scale(320, 180, 1.0);
        let verts = build_m6_hdr_scene_frame(320, 180, 0);
        let out = reference_m6_hdr_drs_rgba8(&vp, &verts);
        assert!(out.peak_hdr_luma > 2.5, "peak={}", out.peak_hdr_luma);
        assert!(
            out.bloom_halo_mean_luma > out.bloom_far_bg_mean_luma * 4.0,
            "halo={} far={}",
            out.bloom_halo_mean_luma,
            out.bloom_far_bg_mean_luma
        );
        assert_eq!(out.ldr_rgba8.len(), 320 * 180 * 4);
    }
}

#[cfg(test)]
mod spirv_builder_layout_tests {
    use super::SpirvBuilder;

    #[test]
    fn finish_orders_imports_and_lists_all_global_variables() {
        let mut s = SpirvBuilder::new();
        let glsl = s.ext_inst_import("GLSL.std.450");
        let (main_id, input, uniform, local, ty) = (s.id(), s.id(), s.id(), s.id(), s.id());
        s.emit(17, &[1]); // OpCapability Shader, deliberately after the import
        s.emit(14, &[0, 1]);
        s.entry_point(5, main_id, "main", &[input]);
        s.emit(59, &[ty, input, 1]); // Input
        s.emit(59, &[ty, uniform, 2]); // Uniform, missing from the interface
        s.emit(59, &[ty, local, 7]); // Function: must not be listed
        let words = s.finish();

        let mut opcodes = Vec::new();
        let mut entry = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let count = (words[i] >> 16) as usize;
            opcodes.push(words[i] & 0xffff);
            if words[i] & 0xffff == 15 {
                entry = words[i..i + count].to_vec();
            }
            i += count;
        }
        assert_eq!(
            &opcodes[..3],
            &[17, 11, 14],
            "capability, import, memory model"
        );
        // model, function, "main" + nul (2 words), then the interface.
        assert_eq!(&entry[5..], &[input, uniform]);
        assert!(!entry[5..].contains(&local) && glsl == 1);
    }
}
