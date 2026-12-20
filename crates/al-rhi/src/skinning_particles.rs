//! Stage 7 (`M6`) Compute Skeletal Skinning (16-Bone, 4-Weight Matrix Palette) +
//! GPU Particle Physics Simulation, Atomic Compaction & `vkCmdDrawIndirect` (`--m6-skinning-particles`).
//!
//! Vulkan-only (runs identically on Windows and Linux without D3D12 dependencies):
//! - **Pass 1 (Compute Skeletal Skinning):** Uploads a `16`-bone articulated 3D mesh (`2,688`
//!   vertices, `4` bone indices & weights per vertex) and transforms rest-pose positions and normals
//!   across `30` animated frames into a dynamic skinned vertex SSBO, verified bit-accurately against
//!   a CPU matrix-palette oracle (`max_pos_err < 1e-4`, `max_norm_err < 1e-4`, `0` OOB bone indices).
//! - **Pass 2 (Compute GPU Particle Physics + Atomic Compaction):** Simulates `4,096` 3D physics
//!   particles (gravity, floor bounce with restitution, lifetime decay, and deterministic respawn
//!   from the articulated figure's animated hands) in ping-pong SSBOs, atomically compacting live
//!   particles and writing `VkDrawIndirectCommand` (`vertexCount = 6`, `instanceCount = live_count`)
//!   directly on the GPU.
//! - **Pass 3 (`1280x720` Lit Render + Parity Verification):** Renders the lit stage floor, the
//!   live GPU-skinned articulated figure, and the GPU-compacted particles via `vkCmdDrawIndirect`
//!   into `1280x720 RGBA8` + `D32_SFLOAT`, comparing the live frame against a CPU-skinned &
//!   CPU-simulated reference render (`SSIM >= 0.9995`, `0` NaN/Inf, `0` depth inversions).

use crate::allocator::GpuResourceAllocator;
use crate::deferred_mrt::{create_view_2d, readback_host_vec, upload_host_slice};
use crate::hdr_post::SpirvBuilder;
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex};
use crate::render_graph::{
    GraphAccessState, GraphVkFns, PassKind, PassResourceAccess, RenderGraph,
    VkBufferMemoryBarrier2, VkComputePipelineCreateInfo, VkDependencyInfo, VkDescriptorBufferInfo,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayout, VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo,
    VkImageMemoryBarrier2, VkWriteDescriptorSet, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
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
    VkPipeline, VkPipelineColorBlendAttachmentState, VkPipelineColorBlendStateCreateInfo,
    VkPipelineDepthStencilStateCreateInfo, VkPipelineDynamicStateCreateInfo,
    VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VkPipelineMultisampleStateCreateInfo, VkPipelineRasterizationStateCreateInfo,
    VkPipelineRenderingCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPipelineVertexInputStateCreateInfo, VkPipelineViewportStateCreateInfo, VkRect2D,
    VkRenderingAttachmentInfo, VkRenderingInfo, VkShaderModule, VkShaderModuleCreateInfo,
    VkStencilOpState, VkVertexInputAttributeDescription, VkVertexInputBindingDescription,
    VkViewport, VulkanDevice, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL,
    VK_COMPARE_OP_LESS, VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT,
    VK_FALSE, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
    VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_INDEX_TYPE_UINT16, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_PIPELINE_BIND_POINT_GRAPHICS,
    VK_POLYGON_MODE_FILL, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_QUEUE_FAMILY_IGNORED,
    VK_SAMPLE_COUNT_1_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT,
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

const VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT: u64 = 0x0000_0004;
const VK_ACCESS_2_SHADER_STORAGE_READ_BIT: u64 = 0x0000_0002_0000_0000;
const VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT: u64 = 0x0000_0004;
const VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT: u64 = 0x0000_0008;
const VK_CULL_MODE_NONE: VkFlags = 0;

const GLSL_POW: u32 = 26;
const GLSL_SQRT: u32 = 31;
const GLSL_FLOOR: u32 = 8;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;

/// Framebuffer width (`1280`).
pub const M6_SKIN_WIDTH: u32 = M4_3D_WIDTH;
/// Framebuffer height (`720`).
pub const M6_SKIN_HEIGHT: u32 = M4_3D_HEIGHT;
/// Number of articulated skeleton joints.
pub const M6_SKIN_BONE_COUNT: usize = 16;
/// Number of animated frames simulated and verified.
pub const M6_SKIN_FRAME_COUNT: usize = 30;
/// Total GPU-simulated physics particles.
pub const M6_PARTICLE_COUNT: usize = 4096;

const SKIN_SKY_CLEAR: [f32; 4] = [0.09, 0.13, 0.21, 1.0];
const PARTICLE_DT: f32 = 1.0 / 60.0;
const PARTICLE_GRAVITY: f32 = 9.8;
const PARTICLE_FLOOR_Y: f32 = 0.04;
const PARTICLE_RESTITUTION: f32 = 0.68;
const PARTICLE_XZ_DRAG: f32 = 0.92;
const PARTICLE_RESPAWN_COOLDOWN: f32 = 0.18;

/// 80-byte rest-pose skeletal vertex (`pos`, `normal`, `color`, 4 `bone_indices`, 4 `bone_weights`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexRestSkinned {
    pub pos: [f32; 4],
    pub normal: [f32; 4],
    pub color: [f32; 4],
    pub bone_indices: [u32; 4],
    pub bone_weights: [f32; 4],
}

const _: () = assert!(size_of::<VertexRestSkinned>() == 80);

/// 48-byte dynamically skinned output vertex (`pos`, `normal`, `color`) consumed by Pass 3 graphics.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VertexSkinnedOut {
    pub pos: [f32; 4],
    pub normal: [f32; 4],
    pub color: [f32; 4],
}

const _: () = assert!(size_of::<VertexSkinnedOut>() == 48);

/// 48-byte GPU physics particle (`pos_age`, `vel_max_life`, `color_size`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ParticleGpu {
    pub pos_age: [f32; 4],
    pub vel_max_life: [f32; 4],
    pub color_size: [f32; 4],
}

const _: () = assert!(size_of::<ParticleGpu>() == 48);

/// GPU-written `VkDrawIndirectCommand` + cumulative particle simulation counters (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParticleIndirectAndStats {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
    pub bounce_count: u32,
    pub respawn_count: u32,
    pub nan_count: u32,
    pub frame_idx: u32,
}

const _: () = assert!(size_of::<ParticleIndirectAndStats>() == 32);

/// Pass 1 skinning uniform payload (`uvec4 counts` + `16` column-major `mat4` bone matrices = `1,040` B).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SkinPaletteUniforms {
    pub counts: [u32; 4],
    pub bones: [[[f32; 4]; 4]; M6_SKIN_BONE_COUNT],
}

const _: () = assert!(size_of::<SkinPaletteUniforms>() == 1040);

/// Pass 2 particle simulation uniform payload (`64` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ParticleSimUniforms {
    pub params0: [f32; 4],
    pub params1: [f32; 4],
    pub params2: [f32; 4],
    pub counts: [u32; 4],
}

const _: () = assert!(size_of::<ParticleSimUniforms>() == 64);

/// Pass 3 graphics scene uniforms (`144` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SkinSceneUniforms {
    pub vp: [[f32; 4]; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub light_dir: [f32; 4],
    pub cam_pos: [f32; 4],
}

const _: () = assert!(size_of::<SkinSceneUniforms>() == 128);

/// Complete articulated rig + initial particle dataset for `--m6-skinning-particles`.
#[derive(Debug, Clone)]
pub struct SkinningParticlesSceneData {
    pub bone_count: usize,
    pub rest_verts: Vec<VertexRestSkinned>,
    pub mesh_indices: Vec<u16>,
    pub floor_verts: Vec<VertexSkinnedOut>,
    pub floor_indices: Vec<u16>,
    pub initial_particles: Vec<ParticleGpu>,
    pub scene_uniforms: SkinSceneUniforms,
}

/// Complete live hardware metrics returned by [`execute_m6_skinning_particles`].
#[derive(Debug, Clone)]
pub struct M6SkinningParticlesRunResult {
    pub width: u32,
    pub height: u32,
    pub bone_count: usize,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub frames_simulated: usize,
    pub particle_count: usize,
    pub live_particles_drawn: u32,
    pub indirect_vertex_count: u32,
    pub indirect_instance_count: u32,
    pub particle_bounces: u32,
    pub particle_respawns: u32,
    pub oob_bone_indices: u32,
    pub skin_nan_inf_count: u32,
    pub max_pos_error: f32,
    pub max_normal_error: f32,
    pub particle_max_pos_error: f32,
    pub ssim_vs_cpu_ref: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub nan_inf_pixels: usize,
    pub depth_occlusion_inversions: usize,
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

// ============================================================================
// Linear Algebra & 16-Bone Articulated Skeleton
// ============================================================================

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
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
    let len = dot3(v, v).sqrt().max(1e-8);
    [v[0] / len, v[1] / len, v[2] / len]
}

#[inline]
fn mat4_identity() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

#[inline]
fn mat4_translate(t: [f32; 3]) -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [t[0], t[1], t[2], 1.0],
    ]
}

#[inline]
fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] =
                a[0][r] * b[c][0] + a[1][r] * b[c][1] + a[2][r] * b[c][2] + a[3][r] * b[c][3];
        }
    }
    out
}

fn mat4_rot_xyz(rx: f32, ry: f32, rz: f32) -> [[f32; 4]; 4] {
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    let mx = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, cx, sx, 0.0],
        [0.0, -sx, cx, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let my = [
        [cy, 0.0, -sy, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [sy, 0.0, cy, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mz = [
        [cz, sz, 0.0, 0.0],
        [-sz, cz, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    mat4_mul(mz, mat4_mul(my, mx))
}

#[derive(Clone, Copy)]
struct BoneRestDef {
    parent: Option<usize>,
    bind_pos: [f32; 3],
    end_pos: [f32; 3],
    radius: f32,
    color: [f32; 4],
}

const SKELETON_BONES: [BoneRestDef; M6_SKIN_BONE_COUNT] = [
    // 0: Pelvis
    BoneRestDef {
        parent: None,
        bind_pos: [0.0, 0.92, 0.0],
        end_pos: [0.0, 1.12, 0.0],
        radius: 0.21,
        color: [0.18, 0.28, 0.48, 1.0],
    },
    // 1: Lower Spine
    BoneRestDef {
        parent: Some(0),
        bind_pos: [0.0, 1.12, 0.0],
        end_pos: [0.0, 1.36, 0.0],
        radius: 0.19,
        color: [0.22, 0.34, 0.56, 1.0],
    },
    // 2: Chest
    BoneRestDef {
        parent: Some(1),
        bind_pos: [0.0, 1.36, 0.0],
        end_pos: [0.0, 1.66, 0.0],
        radius: 0.24,
        color: [0.24, 0.45, 0.78, 1.0],
    },
    // 3: Head
    BoneRestDef {
        parent: Some(2),
        bind_pos: [0.0, 1.68, 0.0],
        end_pos: [0.0, 1.96, 0.0],
        radius: 0.16,
        color: [0.92, 0.64, 0.22, 1.0],
    },
    // 4: Left Upper Arm
    BoneRestDef {
        parent: Some(2),
        bind_pos: [-0.28, 1.56, 0.0],
        end_pos: [-0.56, 1.38, 0.0],
        radius: 0.10,
        color: [0.28, 0.54, 0.86, 1.0],
    },
    // 5: Left Forearm
    BoneRestDef {
        parent: Some(4),
        bind_pos: [-0.56, 1.38, 0.0],
        end_pos: [-0.80, 1.16, 0.0],
        radius: 0.085,
        color: [0.85, 0.48, 0.16, 1.0],
    },
    // 6: Left Hand
    BoneRestDef {
        parent: Some(5),
        bind_pos: [-0.80, 1.16, 0.0],
        end_pos: [-0.94, 1.04, 0.0],
        radius: 0.08,
        color: [0.35, 0.90, 0.96, 1.0],
    },
    // 7: Right Upper Arm
    BoneRestDef {
        parent: Some(2),
        bind_pos: [0.28, 1.56, 0.0],
        end_pos: [0.56, 1.38, 0.0],
        radius: 0.10,
        color: [0.28, 0.54, 0.86, 1.0],
    },
    // 8: Right Forearm
    BoneRestDef {
        parent: Some(7),
        bind_pos: [0.56, 1.38, 0.0],
        end_pos: [0.80, 1.16, 0.0],
        radius: 0.085,
        color: [0.85, 0.48, 0.16, 1.0],
    },
    // 9: Right Hand
    BoneRestDef {
        parent: Some(8),
        bind_pos: [0.80, 1.16, 0.0],
        end_pos: [0.94, 1.04, 0.0],
        radius: 0.08,
        color: [0.98, 0.56, 0.22, 1.0],
    },
    // 10: Left Thigh
    BoneRestDef {
        parent: Some(0),
        bind_pos: [-0.15, 0.90, 0.0],
        end_pos: [-0.18, 0.52, 0.0],
        radius: 0.125,
        color: [0.20, 0.34, 0.58, 1.0],
    },
    // 11: Left Shin
    BoneRestDef {
        parent: Some(10),
        bind_pos: [-0.18, 0.52, 0.0],
        end_pos: [-0.19, 0.16, 0.0],
        radius: 0.095,
        color: [0.26, 0.46, 0.72, 1.0],
    },
    // 12: Left Foot
    BoneRestDef {
        parent: Some(11),
        bind_pos: [-0.19, 0.14, 0.0],
        end_pos: [-0.19, 0.08, -0.22],
        radius: 0.085,
        color: [0.86, 0.52, 0.18, 1.0],
    },
    // 13: Right Thigh
    BoneRestDef {
        parent: Some(0),
        bind_pos: [0.15, 0.90, 0.0],
        end_pos: [0.18, 0.52, 0.0],
        radius: 0.125,
        color: [0.20, 0.34, 0.58, 1.0],
    },
    // 14: Right Shin
    BoneRestDef {
        parent: Some(13),
        bind_pos: [0.18, 0.52, 0.0],
        end_pos: [0.19, 0.16, 0.0],
        radius: 0.095,
        color: [0.26, 0.46, 0.72, 1.0],
    },
    // 15: Right Foot
    BoneRestDef {
        parent: Some(14),
        bind_pos: [0.19, 0.14, 0.0],
        end_pos: [0.19, 0.08, -0.22],
        radius: 0.085,
        color: [0.86, 0.52, 0.18, 1.0],
    },
];

/// Computes the 16 column-major skinning matrices and world-space left/right hand emitters
/// for animation frame `frame_idx` (`0..30`).
pub fn compute_skeleton_frame_palette(
    frame_idx: usize,
) -> ([[[f32; 4]; 4]; M6_SKIN_BONE_COUNT], [f32; 3], [f32; 3]) {
    let phase =
        (frame_idx as f32 / (M6_SKIN_FRAME_COUNT as f32 - 1.0)) * std::f32::consts::TAU * 0.85;
    let bounce_y = 0.08 * (phase * 2.0).sin() + 0.06;

    let mut local_rot = [[0.0f32; 3]; M6_SKIN_BONE_COUNT];
    local_rot[0] = [
        0.06 * phase.sin(),
        0.32 * phase.sin(),
        0.04 * (phase * 2.0).cos(),
    ];
    local_rot[1] = [
        0.08 * (phase * 1.5).cos(),
        -0.14 * phase.sin(),
        0.06 * phase.sin(),
    ];
    local_rot[2] = [-0.08, 0.22 * phase.sin(), -0.05 * phase.sin()];
    local_rot[3] = [0.12 * phase.cos(), -0.28 * phase.sin(), 0.06 * phase.cos()];
    // Left arm raises & sweeps dynamically
    local_rot[4] = [
        -0.35 + 0.45 * phase.sin(),
        0.18 * phase.cos(),
        -0.45 - 0.28 * phase.cos(),
    ];
    local_rot[5] = [-0.55 - 0.35 * phase.cos(), 0.0, -0.20];
    local_rot[6] = [0.15 * phase.sin(), 0.25 * phase.cos(), -0.15];
    // Right arm counter-swings into an energetic forward pose
    local_rot[7] = [
        -0.40 - 0.45 * phase.sin(),
        -0.18 * phase.cos(),
        0.45 + 0.28 * phase.cos(),
    ];
    local_rot[8] = [-0.60 + 0.30 * phase.cos(), 0.0, 0.22];
    local_rot[9] = [-0.15 * phase.sin(), -0.25 * phase.cos(), 0.15];
    // Left leg stride
    local_rot[10] = [0.42 * phase.sin(), 0.05, 0.06];
    local_rot[11] = [-0.48 * (0.5 + 0.5 * phase.sin()), 0.0, 0.0];
    local_rot[12] = [0.18 * phase.cos(), 0.0, 0.0];
    // Right leg stride
    local_rot[13] = [-0.42 * phase.sin(), -0.05, -0.06];
    local_rot[14] = [-0.48 * (0.5 - 0.5 * phase.sin()), 0.0, 0.0];
    local_rot[15] = [-0.18 * phase.cos(), 0.0, 0.0];

    let mut world_mats = [mat4_identity(); M6_SKIN_BONE_COUNT];
    let mut skin_mats = [mat4_identity(); M6_SKIN_BONE_COUNT];

    for b in 0..M6_SKIN_BONE_COUNT {
        let def = SKELETON_BONES[b];
        let parent_pos = def
            .parent
            .map_or([0.0, 0.0, 0.0], |p| SKELETON_BONES[p].bind_pos);
        let rel = if b == 0 {
            [def.bind_pos[0], def.bind_pos[1] + bounce_y, def.bind_pos[2]]
        } else {
            sub3(def.bind_pos, parent_pos)
        };
        let r = local_rot[b];
        let local_m = mat4_mul(mat4_translate(rel), mat4_rot_xyz(r[0], r[1], r[2]));
        let world_m = match def.parent {
            None => local_m,
            Some(p) => mat4_mul(world_mats[p], local_m),
        };
        world_mats[b] = world_m;

        let inv_bind = mat4_translate([-def.bind_pos[0], -def.bind_pos[1], -def.bind_pos[2]]);
        skin_mats[b] = mat4_mul(world_m, inv_bind);
    }

    let xform_pt = |m: [[f32; 4]; 4], p: [f32; 3]| -> [f32; 3] {
        [
            m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
            m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
            m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
        ]
    };

    let emitter_left = xform_pt(skin_mats[6], SKELETON_BONES[6].end_pos);
    let emitter_right = xform_pt(skin_mats[9], SKELETON_BONES[9].end_pos);
    (skin_mats, emitter_left, emitter_right)
}

fn build_camera_scene_uniforms(aspect: f32) -> SkinSceneUniforms {
    let eye = [0.0f32, 1.65, -3.55];
    let target = [0.0f32, 1.02, 0.0];
    let world_up = [0.0f32, 1.0, 0.0];
    let f = normalize3(sub3(target, eye));
    let r = normalize3(cross3(world_up, f));
    let u = cross3(f, r);

    let fov_y = 48.0f32.to_radians();
    let fy = 1.0 / (fov_y * 0.5).tan();
    let fx = fy / aspect;
    let near = 0.2f32;
    let far = 40.0f32;
    let z_scale = far / (far - near);
    let z_bias = -(far * near) / (far - near);

    let tx = -dot3(r, eye);
    let ty = -dot3(u, eye);
    let tz = -dot3(f, eye);

    // Column-major Vulkan [0, 1] depth, -Y clip flip so +Y points upward in PNG/display.
    let vp = [
        [r[0] * fx, -u[0] * fy, f[0] * z_scale, f[0]],
        [r[1] * fx, -u[1] * fy, f[1] * z_scale, f[1]],
        [r[2] * fx, -u[2] * fy, f[2] * z_scale, f[2]],
        [tx * fx, -ty * fy, tz * z_scale + z_bias, tz],
    ];
    let light_dir = normalize3([0.55, 0.78, -0.42]);
    SkinSceneUniforms {
        vp,
        cam_right: [r[0], r[1], r[2], 0.0],
        cam_up: [u[0], u[1], u[2], 0.0],
        light_dir: [light_dir[0], light_dir[1], light_dir[2], 0.0],
        cam_pos: [eye[0], eye[1], eye[2], 1.0],
    }
}

/// Deterministic Murmur-avalanche PRNG helper matching GPU SPIR-V bit-for-bit.
#[inline]
fn deterministic_unit_f32(gid: u32, frame_idx: u32, salt: u32) -> f32 {
    let s = gid
        .wrapping_mul(747_796_405)
        .wrapping_add(frame_idx.wrapping_mul(2_891_336_453))
        .wrapping_add(salt.wrapping_mul(1_013_904_223))
        .wrapping_add(0x9E37_79B9);
    let m0 = (s ^ (s >> 16)).wrapping_mul(0x7FEB_352D);
    let mixed = m0 ^ (m0 >> 15);
    ((mixed >> 8) & 0xFFFF) as f32 / 65535.0
}

/// Builds the 16-bone articulated 3D mesh (`2,688` vertices, 4 bone weights per vertex),
/// stage floor mesh, and `4,096` initial 3D physics particles.
#[must_use]
pub fn build_m6_skinning_particles_scene() -> SkinningParticlesSceneData {
    const RADIAL_SEGS: usize = 12;
    const AXIAL_RINGS: usize = 14; // 12 * 14 = 168 verts/bone -> 16 * 168 = 2,688 verts (>= 2,000)

    let mut rest_verts = Vec::with_capacity(M6_SKIN_BONE_COUNT * RADIAL_SEGS * AXIAL_RINGS);
    let mut mesh_indices =
        Vec::with_capacity(M6_SKIN_BONE_COUNT * (AXIAL_RINGS - 1) * RADIAL_SEGS * 6);

    for (b_idx, def) in SKELETON_BONES.iter().enumerate() {
        let axis = sub3(def.end_pos, def.bind_pos);
        let dir = normalize3(axis);
        let ref_up = if dir[2].abs() < 0.85 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let tangent = normalize3(cross3(ref_up, dir));
        let bitangent = cross3(dir, tangent);

        let parent_b = def.parent.unwrap_or(b_idx) as u32;
        let grand_b = def
            .parent
            .and_then(|p| SKELETON_BONES[p].parent)
            .unwrap_or(parent_b as usize) as u32;
        let child_b = SKELETON_BONES
            .iter()
            .position(|other| other.parent == Some(b_idx))
            .unwrap_or(b_idx) as u32;

        let base_v = rest_verts.len() as u16;
        for ring in 0..AXIAL_RINGS {
            let t = ring as f32 / (AXIAL_RINGS - 1) as f32;
            // Taper caps smoothly at ends so limbs read as sculpted capsules.
            let end_taper = (1.0 - (2.0 * t - 1.0).powi(4)).max(0.25).sqrt();
            let rad = def.radius * end_taper;
            let center = add3(def.bind_pos, scale3(axis, t));

            // Compute 4-bone normalized weights blending smoothly across parent/child joints.
            let w_parent = if def.parent.is_some() && t < 0.30 {
                (0.30 - t) / 0.30 * 0.45
            } else {
                0.0
            };
            let w_grand = if def.parent.and_then(|p| SKELETON_BONES[p].parent).is_some() && t < 0.15
            {
                (0.15 - t) / 0.15 * 0.12
            } else {
                0.0
            };
            let w_child = if child_b as usize != b_idx && t > 0.72 {
                (t - 0.72) / 0.28 * 0.35
            } else {
                0.0
            };
            let w_self = (1.0 - w_parent - w_grand - w_child).max(0.05);
            let w_sum = w_self + w_parent + w_grand + w_child;
            let bone_indices = [b_idx as u32, parent_b, child_b, grand_b];
            let bone_weights = [
                w_self / w_sum,
                w_parent / w_sum,
                w_child / w_sum,
                w_grand / w_sum,
            ];

            for seg in 0..RADIAL_SEGS {
                let ang = (seg as f32 / RADIAL_SEGS as f32) * std::f32::consts::TAU;
                let (sa, ca) = ang.sin_cos();
                let radial = add3(scale3(tangent, ca), scale3(bitangent, sa));
                let pos = add3(center, scale3(radial, rad));
                let axial_tilt = if ring == 0 {
                    -0.35
                } else if ring + 1 == AXIAL_RINGS {
                    0.35
                } else {
                    0.0
                };
                let nrm = normalize3(add3(radial, scale3(dir, axial_tilt)));
                // Subtle dark titanium ring accent at joint boundaries
                let is_cuff = ring == 0 || ring + 1 == AXIAL_RINGS;
                let col = if is_cuff {
                    [
                        def.color[0] * 0.45,
                        def.color[1] * 0.45,
                        def.color[2] * 0.45,
                        1.0,
                    ]
                } else {
                    def.color
                };
                rest_verts.push(VertexRestSkinned {
                    pos: [pos[0], pos[1], pos[2], 1.0],
                    normal: [nrm[0], nrm[1], nrm[2], 0.0],
                    color: col,
                    bone_indices,
                    bone_weights,
                });
            }
        }

        for ring in 0..(AXIAL_RINGS - 1) {
            for seg in 0..RADIAL_SEGS {
                let next_seg = (seg + 1) % RADIAL_SEGS;
                let i0 = base_v + (ring * RADIAL_SEGS + seg) as u16;
                let i1 = base_v + (ring * RADIAL_SEGS + next_seg) as u16;
                let i2 = base_v + ((ring + 1) * RADIAL_SEGS + next_seg) as u16;
                let i3 = base_v + ((ring + 1) * RADIAL_SEGS + seg) as u16;
                mesh_indices.extend_from_slice(&[i0, i1, i2, i0, i2, i3]);
            }
        }
    }

    // Stage floor quad (color.a = 0.25 signals procedural checkerboard floor shading in fragment shader)
    let floor_verts = vec![
        VertexSkinnedOut {
            pos: [-5.5, 0.0, -5.5, 1.0],
            normal: [0.0, 1.0, 0.0, 0.0],
            color: [0.16, 0.19, 0.25, 0.25],
        },
        VertexSkinnedOut {
            pos: [5.5, 0.0, -5.5, 1.0],
            normal: [0.0, 1.0, 0.0, 0.0],
            color: [0.16, 0.19, 0.25, 0.25],
        },
        VertexSkinnedOut {
            pos: [5.5, 0.0, 5.5, 1.0],
            normal: [0.0, 1.0, 0.0, 0.0],
            color: [0.16, 0.19, 0.25, 0.25],
        },
        VertexSkinnedOut {
            pos: [-5.5, 0.0, 5.5, 1.0],
            normal: [0.0, 1.0, 0.0, 0.0],
            color: [0.16, 0.19, 0.25, 0.25],
        },
    ];
    let floor_indices = vec![0, 1, 2, 0, 2, 3];

    // 4,096 physics particles with staggered initial ages so atomic compaction actively filters ~25% dormant
    let mut initial_particles = Vec::with_capacity(M6_PARTICLE_COUNT);
    for idx in 0..M6_PARTICLE_COUNT {
        let gid = idx as u32;
        let u0 = deterministic_unit_f32(gid, 0, 1);
        let u1 = deterministic_unit_f32(gid, 0, 2);
        let u2 = deterministic_unit_f32(gid, 0, 3);
        let u3 = deterministic_unit_f32(gid, 0, 4);

        let is_left = (gid & 1) == 0;
        let base_x = if is_left { -0.82 } else { 0.82 };
        let px = base_x + (u0 - 0.5) * 1.65;
        let py = 0.22 + u1 * 1.45;
        let pz = (u2 - 0.5) * 1.40;
        let vx = (u0 - 0.5) * 2.2;
        let vy = 0.5 + u1 * 2.4;
        let vz = (u2 - 0.5) * 2.2;
        let max_life = 0.55 + u3 * 0.75;
        // ~78% start alive (age > 0), ~22% start dormant (age <= 0) and respawn across frames
        let age = if idx % 9 < 2 {
            -0.02 - u3 * 0.16
        } else {
            0.12 + u3 * (max_life - 0.12)
        };
        let color = if is_left {
            [0.25, 0.85, 1.00]
        } else {
            [1.00, 0.62, 0.18]
        };
        let size = 0.024 + (u3 * 0.016);
        initial_particles.push(ParticleGpu {
            pos_age: [px, py, pz, age],
            vel_max_life: [vx, vy, vz, max_life],
            color_size: [color[0], color[1], color[2], size],
        });
    }

    let scene_uniforms = build_camera_scene_uniforms(M6_SKIN_WIDTH as f32 / M6_SKIN_HEIGHT as f32);
    SkinningParticlesSceneData {
        bone_count: M6_SKIN_BONE_COUNT,
        rest_verts,
        mesh_indices,
        floor_verts,
        floor_indices,
        initial_particles,
        scene_uniforms,
    }
}

/// CPU matrix-palette skeletal skinning oracle (exact match to Pass 1 SPIR-V shader).
#[must_use]
pub fn cpu_skin_vertices(
    rest: &[VertexRestSkinned],
    bones: &[[[f32; 4]; 4]; M6_SKIN_BONE_COUNT],
) -> Vec<VertexSkinnedOut> {
    let mut out = Vec::with_capacity(rest.len());
    for v in rest {
        let mut acc_p = [0.0f32; 3];
        let mut acc_n = [0.0f32; 3];
        for k in 0..4 {
            let b = (v.bone_indices[k] as usize).min(M6_SKIN_BONE_COUNT - 1);
            let w = v.bone_weights[k];
            let m = bones[b];
            let tp = [
                m[0][0] * v.pos[0] + m[1][0] * v.pos[1] + m[2][0] * v.pos[2] + m[3][0],
                m[0][1] * v.pos[0] + m[1][1] * v.pos[1] + m[2][1] * v.pos[2] + m[3][1],
                m[0][2] * v.pos[0] + m[1][2] * v.pos[1] + m[2][2] * v.pos[2] + m[3][2],
            ];
            let tn = [
                m[0][0] * v.normal[0] + m[1][0] * v.normal[1] + m[2][0] * v.normal[2],
                m[0][1] * v.normal[0] + m[1][1] * v.normal[1] + m[2][1] * v.normal[2],
                m[0][2] * v.normal[0] + m[1][2] * v.normal[1] + m[2][2] * v.normal[2],
            ];
            acc_p[0] += tp[0] * w;
            acc_p[1] += tp[1] * w;
            acc_p[2] += tp[2] * w;
            acc_n[0] += tn[0] * w;
            acc_n[1] += tn[1] * w;
            acc_n[2] += tn[2] * w;
        }
        let n_len = dot3(acc_n, acc_n).max(1e-12).sqrt();
        out.push(VertexSkinnedOut {
            pos: [acc_p[0], acc_p[1], acc_p[2], 1.0],
            normal: [acc_n[0] / n_len, acc_n[1] / n_len, acc_n[2] / n_len, 0.0],
            color: v.color,
        });
    }
    out
}

/// CPU particle physics simulation oracle (exact match to Pass 2 SPIR-V shader).
pub fn cpu_step_particles(
    src: &[ParticleGpu],
    frame_idx: u32,
    emitter_left: [f32; 3],
    emitter_right: [f32; 3],
) -> (Vec<ParticleGpu>, Vec<ParticleGpu>, u32, u32) {
    let mut dst = Vec::with_capacity(src.len());
    let mut compacted = Vec::with_capacity(src.len());
    let mut bounces = 0u32;
    let mut respawns = 0u32;

    for (idx, p) in src.iter().enumerate() {
        let gid = idx as u32;
        let mut pos = [p.pos_age[0], p.pos_age[1], p.pos_age[2]];
        let mut age = p.pos_age[3];
        let mut vel = [p.vel_max_life[0], p.vel_max_life[1], p.vel_max_life[2]];
        let max_life = p.vel_max_life[3];

        if age > 0.0 {
            vel[1] -= PARTICLE_GRAVITY * PARTICLE_DT;
            pos[0] += vel[0] * PARTICLE_DT;
            pos[1] += vel[1] * PARTICLE_DT;
            pos[2] += vel[2] * PARTICLE_DT;
            age -= PARTICLE_DT;
            if pos[1] < PARTICLE_FLOOR_Y && vel[1] < 0.0 {
                pos[1] = PARTICLE_FLOOR_Y;
                vel[1] = -vel[1] * PARTICLE_RESTITUTION;
                vel[0] *= PARTICLE_XZ_DRAG;
                vel[2] *= PARTICLE_XZ_DRAG;
                bounces += 1;
            }
        } else {
            age -= PARTICLE_DT;
            if age <= -PARTICLE_RESPAWN_COOLDOWN {
                let h0 = deterministic_unit_f32(gid, frame_idx, 11) * 2.0 - 1.0;
                let h1 = deterministic_unit_f32(gid, frame_idx, 17);
                let h2 = deterministic_unit_f32(gid, frame_idx, 23) * 2.0 - 1.0;
                let emitter = if (gid & 1) == 0 {
                    emitter_left
                } else {
                    emitter_right
                };
                pos = [
                    emitter[0] + h0 * 0.07,
                    emitter[1] + h1 * 0.07,
                    emitter[2] + h2 * 0.07,
                ];
                vel = [h0 * 1.45, 1.6 + h1 * 2.2, h2 * 1.45];
                age = max_life;
                respawns += 1;
            }
        }

        let updated = ParticleGpu {
            pos_age: [pos[0], pos[1], pos[2], age],
            vel_max_life: [vel[0], vel[1], vel[2], max_life],
            color_size: p.color_size,
        };
        dst.push(updated);
        if age > 0.0 {
            compacted.push(updated);
        }
    }

    (dst, compacted, bounces, respawns)
}

// ============================================================================
// SPIR-V 1.5 Shaders (Compute Skinning, Reset, Particle Sim+Compact, Graphics)
// ============================================================================

/// Builds Pass 1 Compute SPIR-V 1.5 shader transforming `VertexRestSkinned[]` using 16-bone palette
/// into `VertexSkinnedOut[]`, tracking out-of-bounds bone indices and NaN/Inf outputs.
#[must_use]
pub fn build_m6_skinning_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_gid = s.id();

    let rest_var = s.id(); // binding 0: RestVertex[] (readonly)
    let out_var = s.id(); // binding 1: SkinnedVertex[]
    let ubo_var = s.id(); // binding 2: SkinPaletteUniforms
    let stats_var = s.id(); // binding 3: SkinStats ([u32; 4])

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_f32 = s.id();
    let t_v3u = s.id();
    let t_v4u = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_bvec3 = s.id();

    let t_rest = s.id();
    let t_rt_rest = s.id();
    let t_ssbo_rest = s.id();

    let t_out = s.id();
    let t_rt_out = s.id();
    let t_ssbo_out = s.id();

    let t_arr_v4_64 = s.id();
    let t_ubo = s.id();

    let t_rt_u32 = s.id();
    let t_ssbo_u32 = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_ssbo_rest = s.id();
    let t_ptr_ssbo_rest_v4f = s.id();
    let t_ptr_ssbo_rest_v4u = s.id();
    let t_ptr_ssbo_out = s.id();
    let t_ptr_ssbo_out_v4f = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4u = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_ssbo_u32_buf = s.id();
    let t_ptr_ssbo_u32 = s.id();
    let t_ptr_fn_v3f = s.id();
    let t_ptr_fn_u32 = s.id();

    s.emit(17, &[1]); // Shader
    s.emit(14, &[0, 1]); // Logical GLSL450
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(16, &[main_id, 17, 64, 1, 1]);

    s.emit(71, &[gl_gid, 11, 28]); // BuiltIn GlobalInvocationId
    for idx in 0..5u32 {
        s.emit(72, &[t_rest, idx, 35, idx * 16]);
    }
    s.emit(71, &[t_rt_rest, 6, 80]);
    s.emit(71, &[t_ssbo_rest, 2]);
    s.emit(72, &[t_ssbo_rest, 0, 35, 0]);

    for idx in 0..3u32 {
        s.emit(72, &[t_out, idx, 35, idx * 16]);
    }
    s.emit(71, &[t_rt_out, 6, 48]);
    s.emit(71, &[t_ssbo_out, 2]);
    s.emit(72, &[t_ssbo_out, 0, 35, 0]);

    s.emit(71, &[t_arr_v4_64, 6, 16]);
    s.emit(71, &[t_ubo, 2]);
    s.emit(72, &[t_ubo, 0, 35, 0]);
    s.emit(72, &[t_ubo, 1, 35, 16]);

    s.emit(71, &[t_rt_u32, 6, 4]);
    s.emit(71, &[t_ssbo_u32, 2]);
    s.emit(72, &[t_ssbo_u32, 0, 35, 0]);

    for (var, b) in [(rest_var, 0u32), (out_var, 1), (ubo_var, 2), (stats_var, 3)] {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, b]);
    }
    s.emit(71, &[rest_var, 24]); // NonWritable

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(23, &[t_bvec3, t_bool, 3]);

    let c64 = s.id();
    s.emit(43, &[t_u32, c64, 64]);
    s.emit(28, &[t_arr_v4_64, t_v4f, c64]);
    s.emit(30, &[t_ubo, t_v4u, t_arr_v4_64]);

    s.emit(30, &[t_rest, t_v4f, t_v4f, t_v4f, t_v4u, t_v4f]);
    s.emit(29, &[t_rt_rest, t_rest]);
    s.emit(30, &[t_ssbo_rest, t_rt_rest]);

    s.emit(30, &[t_out, t_v4f, t_v4f, t_v4f]);
    s.emit(29, &[t_rt_out, t_out]);
    s.emit(30, &[t_ssbo_out, t_rt_out]);

    s.emit(29, &[t_rt_u32, t_u32]);
    s.emit(30, &[t_ssbo_u32, t_rt_u32]);

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_ssbo_rest, 12, t_ssbo_rest]);
    s.emit(32, &[t_ptr_ssbo_rest_v4f, 12, t_v4f]);
    s.emit(32, &[t_ptr_ssbo_rest_v4u, 12, t_v4u]);
    s.emit(32, &[t_ptr_ssbo_out, 12, t_ssbo_out]);
    s.emit(32, &[t_ptr_ssbo_out_v4f, 12, t_v4f]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4u, 2, t_v4u]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_ssbo_u32_buf, 12, t_ssbo_u32]);
    s.emit(32, &[t_ptr_ssbo_u32, 12, t_u32]);
    s.emit(32, &[t_ptr_fn_v3f, 7, t_v3f]);
    s.emit(32, &[t_ptr_fn_u32, 7, t_u32]);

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

    let f0 = s.id();
    let f1 = s.id();
    let f_eps = s.id();
    s.emit(43, &[t_f32, f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_eps, 1e-12f32.to_bits()]);
    let v3_zero = s.id();
    s.emit(44, &[t_v3f, v3_zero, f0, f0, f0]);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_ssbo_rest, rest_var, 12]);
    s.emit(59, &[t_ptr_ssbo_out, out_var, 12]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_ssbo_u32_buf, stats_var, 12]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let work_lbl = s.id();
    let loop_hdr = s.id();
    let loop_body = s.id();
    let oob_lbl = s.id();
    let in_bounds_lbl = s.id();
    let loop_cont = s.id();
    let after_loop = s.id();
    let nan_lbl = s.id();
    let after_nan = s.id();
    let done_lbl = s.id();

    s.emit(248, &[entry_lbl]);
    let var_acc_p = s.id();
    let var_acc_n = s.id();
    let var_k = s.id();
    s.emit(59, &[t_ptr_fn_v3f, var_acc_p, 7]);
    s.emit(59, &[t_ptr_fn_v3f, var_acc_n, 7]);
    s.emit(59, &[t_ptr_fn_u32, var_k, 7]);

    let gid_v = s.id();
    let gid = s.id();
    s.emit(61, &[t_v3u, gid_v, gl_gid]);
    s.emit(81, &[t_u32, gid, gid_v, 0]);

    let p_counts = s.id();
    let counts = s.id();
    let vert_cnt = s.id();
    let bone_cnt = s.id();
    s.emit(65, &[t_ptr_ubo_v4u, p_counts, ubo_var, c0]);
    s.emit(61, &[t_v4u, counts, p_counts]);
    s.emit(81, &[t_u32, vert_cnt, counts, 0]);
    s.emit(81, &[t_u32, bone_cnt, counts, 1]);

    let in_range = s.id();
    s.emit(176, &[t_bool, in_range, gid, vert_cnt]);
    s.emit(247, &[done_lbl, 0]);
    s.emit(250, &[in_range, work_lbl, done_lbl]);

    s.emit(248, &[work_lbl]);
    let load_rest_v4f = |s: &mut SpirvBuilder, field_c: u32| -> u32 {
        let ptr = s.id();
        let val = s.id();
        s.emit(65, &[t_ptr_ssbo_rest_v4f, ptr, rest_var, c0, gid, field_c]);
        s.emit(61, &[t_v4f, val, ptr]);
        val
    };
    let v_pos4 = load_rest_v4f(&mut s, c0);
    let v_nrm4 = load_rest_v4f(&mut s, c1);
    let v_col4 = load_rest_v4f(&mut s, c2);
    let p_bi = s.id();
    let v_bi4 = s.id();
    s.emit(65, &[t_ptr_ssbo_rest_v4u, p_bi, rest_var, c0, gid, c3]);
    s.emit(61, &[t_v4u, v_bi4, p_bi]);
    let v_bw4 = load_rest_v4f(&mut s, c4);

    let px = s.id();
    let py = s.id();
    let pz = s.id();
    let nx = s.id();
    let ny = s.id();
    let nz = s.id();
    s.emit(81, &[t_f32, px, v_pos4, 0]);
    s.emit(81, &[t_f32, py, v_pos4, 1]);
    s.emit(81, &[t_f32, pz, v_pos4, 2]);
    s.emit(81, &[t_f32, nx, v_nrm4, 0]);
    s.emit(81, &[t_f32, ny, v_nrm4, 1]);
    s.emit(81, &[t_f32, nz, v_nrm4, 2]);

    s.emit(62, &[var_acc_p, v3_zero]);
    s.emit(62, &[var_acc_n, v3_zero]);
    s.emit(62, &[var_k, c0]);
    s.emit(249, &[loop_hdr]);

    s.emit(248, &[loop_hdr]);
    let k_cur = s.id();
    let k_cond = s.id();
    s.emit(61, &[t_u32, k_cur, var_k]);
    s.emit(176, &[t_bool, k_cond, k_cur, c4]);
    s.emit(246, &[after_loop, loop_cont, 0]);
    s.emit(250, &[k_cond, loop_body, after_loop]);

    s.emit(248, &[loop_body]);
    let b_raw = s.id();
    let w_val = s.id();
    s.emit(77, &[t_u32, b_raw, v_bi4, k_cur]); // OpVectorExtractDynamic
    s.emit(77, &[t_f32, w_val, v_bw4, k_cur]);
    let is_oob = s.id();
    s.emit(174, &[t_bool, is_oob, b_raw, bone_cnt]); // OpUGreaterThanEqual
    s.emit(247, &[in_bounds_lbl, 0]);
    s.emit(250, &[is_oob, oob_lbl, in_bounds_lbl]);

    s.emit(248, &[oob_lbl]);
    let p_oob = s.id();
    let old_oob = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_oob, stats_var, c0, c0]);
    s.emit(234, &[t_u32, old_oob, p_oob, c1, c0, c1]);
    s.emit(249, &[in_bounds_lbl]);

    s.emit(248, &[in_bounds_lbl]);
    let b_safe = s.id();
    s.emit(169, &[t_u32, b_safe, is_oob, c0, b_raw]); // OpSelect

    let base_col = s.id();
    s.emit(132, &[t_u32, base_col, b_safe, c4]); // b_safe * 4
    let mut cols = [0u32; 4];
    for (c, c_off) in [c0, c1, c2, c3].iter().enumerate() {
        let idx = s.id();
        let p_c = s.id();
        let v_c = s.id();
        s.emit(128, &[t_u32, idx, base_col, *c_off]);
        s.emit(65, &[t_ptr_ubo_v4f, p_c, ubo_var, c1, idx]);
        s.emit(61, &[t_v4f, v_c, p_c]);
        cols[c] = v_c;
    }

    let c0_3 = s.id();
    let c1_3 = s.id();
    let c2_3 = s.id();
    let c3_3 = s.id();
    s.emit(79, &[t_v3f, c0_3, cols[0], cols[0], 0, 1, 2]);
    s.emit(79, &[t_v3f, c1_3, cols[1], cols[1], 0, 1, 2]);
    s.emit(79, &[t_v3f, c2_3, cols[2], cols[2], 0, 1, 2]);
    s.emit(79, &[t_v3f, c3_3, cols[3], cols[3], 0, 1, 2]);

    let mut tp_sum = c3_3;
    for (col_v, comp) in [(c0_3, px), (c1_3, py), (c2_3, pz)] {
        let scaled = s.id();
        let added = s.id();
        s.emit(142, &[t_v3f, scaled, col_v, comp]); // OpVectorTimesScalar
        s.emit(129, &[t_v3f, added, tp_sum, scaled]);
        tp_sum = added;
    }

    let tn0 = s.id();
    let tn1 = s.id();
    let tn2 = s.id();
    let tn01 = s.id();
    let tn_sum = s.id();
    s.emit(142, &[t_v3f, tn0, c0_3, nx]);
    s.emit(142, &[t_v3f, tn1, c1_3, ny]);
    s.emit(142, &[t_v3f, tn2, c2_3, nz]);
    s.emit(129, &[t_v3f, tn01, tn0, tn1]);
    s.emit(129, &[t_v3f, tn_sum, tn01, tn2]);

    let wp = s.id();
    let wn = s.id();
    s.emit(142, &[t_v3f, wp, tp_sum, w_val]);
    s.emit(142, &[t_v3f, wn, tn_sum, w_val]);

    let cur_p = s.id();
    let cur_n = s.id();
    let nxt_p = s.id();
    let nxt_n = s.id();
    s.emit(61, &[t_v3f, cur_p, var_acc_p]);
    s.emit(61, &[t_v3f, cur_n, var_acc_n]);
    s.emit(129, &[t_v3f, nxt_p, cur_p, wp]);
    s.emit(129, &[t_v3f, nxt_n, cur_n, wn]);
    s.emit(62, &[var_acc_p, nxt_p]);
    s.emit(62, &[var_acc_n, nxt_n]);
    s.emit(249, &[loop_cont]);

    s.emit(248, &[loop_cont]);
    let k_next = s.id();
    s.emit(128, &[t_u32, k_next, k_cur, c1]);
    s.emit(62, &[var_k, k_next]);
    s.emit(249, &[loop_hdr]);

    s.emit(248, &[after_loop]);
    let final_p = s.id();
    let final_n = s.id();
    s.emit(61, &[t_v3f, final_p, var_acc_p]);
    s.emit(61, &[t_v3f, final_n, var_acc_n]);
    let ndot = s.id();
    let nmax = s.id();
    let nlen = s.id();
    let inv_nlen = s.id();
    let unit_n = s.id();
    s.emit(148, &[t_f32, ndot, final_n, final_n]); // OpDot
    s.emit(12, &[t_f32, nmax, glsl, GLSL_FMAX, ndot, f_eps]);
    s.emit(12, &[t_f32, nlen, glsl, GLSL_SQRT, nmax]);
    s.emit(136, &[t_f32, inv_nlen, f1, nlen]);
    s.emit(142, &[t_v3f, unit_n, final_n, inv_nlen]);

    // Check NaN/Inf on final_p and unit_n
    let p_nan = s.id();
    let p_inf = s.id();
    let n_nan = s.id();
    let n_inf = s.id();
    let any_p_nan = s.id();
    let any_p_inf = s.id();
    let any_n_nan = s.id();
    let any_n_inf = s.id();
    let bad1 = s.id();
    let bad2 = s.id();
    let any_bad = s.id();
    s.emit(156, &[t_bvec3, p_nan, final_p]); // OpIsNan
    s.emit(157, &[t_bvec3, p_inf, final_p]); // OpIsInf
    s.emit(156, &[t_bvec3, n_nan, unit_n]);
    s.emit(157, &[t_bvec3, n_inf, unit_n]);
    s.emit(154, &[t_bool, any_p_nan, p_nan]); // OpAny
    s.emit(154, &[t_bool, any_p_inf, p_inf]);
    s.emit(154, &[t_bool, any_n_nan, n_nan]);
    s.emit(154, &[t_bool, any_n_inf, n_inf]);
    s.emit(166, &[t_bool, bad1, any_p_nan, any_p_inf]);
    s.emit(166, &[t_bool, bad2, any_n_nan, any_n_inf]);
    s.emit(166, &[t_bool, any_bad, bad1, bad2]);
    s.emit(247, &[after_nan, 0]);
    s.emit(250, &[any_bad, nan_lbl, after_nan]);

    s.emit(248, &[nan_lbl]);
    let p_nan_cnt = s.id();
    let old_nan_cnt = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_nan_cnt, stats_var, c0, c1]);
    s.emit(234, &[t_u32, old_nan_cnt, p_nan_cnt, c1, c0, c1]);
    s.emit(249, &[after_nan]);

    s.emit(248, &[after_nan]);
    let fp0 = s.id();
    let fp1 = s.id();
    let fp2 = s.id();
    let fn0 = s.id();
    let fn1 = s.id();
    let fn2 = s.id();
    s.emit(81, &[t_f32, fp0, final_p, 0]);
    s.emit(81, &[t_f32, fp1, final_p, 1]);
    s.emit(81, &[t_f32, fp2, final_p, 2]);
    s.emit(81, &[t_f32, fn0, unit_n, 0]);
    s.emit(81, &[t_f32, fn1, unit_n, 1]);
    s.emit(81, &[t_f32, fn2, unit_n, 2]);
    let out_p4 = s.id();
    let out_n4 = s.id();
    s.emit(80, &[t_v4f, out_p4, fp0, fp1, fp2, f1]);
    s.emit(80, &[t_v4f, out_n4, fn0, fn1, fn2, f0]);

    let p_out_pos = s.id();
    let p_out_nrm = s.id();
    let p_out_col = s.id();
    s.emit(65, &[t_ptr_ssbo_out_v4f, p_out_pos, out_var, c0, gid, c0]);
    s.emit(65, &[t_ptr_ssbo_out_v4f, p_out_nrm, out_var, c0, gid, c1]);
    s.emit(65, &[t_ptr_ssbo_out_v4f, p_out_col, out_var, c0, gid, c2]);
    s.emit(62, &[p_out_pos, out_p4]);
    s.emit(62, &[p_out_nrm, out_n4]);
    s.emit(62, &[p_out_col, v_col4]);

    let p_proc = s.id();
    let old_proc = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_proc, stats_var, c0, c2]);
    s.emit(234, &[t_u32, old_proc, p_proc, c1, c0, c1]);
    s.emit(249, &[done_lbl]);

    s.emit(248, &[done_lbl]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds a 1-invocation Compute SPIR-V 1.5 shader resetting the GPU-written `VkDrawIndirectCommand`
/// (`vertexCount = 6`, `instanceCount = 0`, `firstVertex = 0`, `firstInstance = 0`) before Pass 2.
#[must_use]
pub fn build_m6_particle_reset_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let ind_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_u32 = s.id();
    let t_rt_u32 = s.id();
    let t_ssbo_u32 = s.id();
    let t_ptr_ssbo_buf = s.id();
    let t_ptr_ssbo_u32 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(5, main_id, "main", &[]);
    s.emit(16, &[main_id, 17, 1, 1, 1]);

    s.emit(71, &[t_rt_u32, 6, 4]);
    s.emit(71, &[t_ssbo_u32, 2]);
    s.emit(72, &[t_ssbo_u32, 0, 35, 0]);
    s.emit(71, &[ind_var, 34, 0]);
    s.emit(71, &[ind_var, 33, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(29, &[t_rt_u32, t_u32]);
    s.emit(30, &[t_ssbo_u32, t_rt_u32]);
    s.emit(32, &[t_ptr_ssbo_buf, 12, t_ssbo_u32]);
    s.emit(32, &[t_ptr_ssbo_u32, 12, t_u32]);

    let c0 = s.id();
    let c1 = s.id();
    let c2 = s.id();
    let c3 = s.id();
    let c6 = s.id();
    s.emit(43, &[t_u32, c0, 0]);
    s.emit(43, &[t_u32, c1, 1]);
    s.emit(43, &[t_u32, c2, 2]);
    s.emit(43, &[t_u32, c3, 3]);
    s.emit(43, &[t_u32, c6, 6]);

    s.emit(59, &[t_ptr_ssbo_buf, ind_var, 12]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    s.emit(248, &[entry_lbl]);

    for (idx, val) in [(c0, c6), (c1, c0), (c2, c0), (c3, c0)] {
        let p = s.id();
        s.emit(65, &[t_ptr_ssbo_u32, p, ind_var, c0, idx]);
        s.emit(62, &[p, val]);
    }
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 2 Compute SPIR-V 1.5 shader simulating `4,096` 3D physics particles across
/// ping-pong SSBOs (gravity, floor bounce with restitution, lifetime decay, deterministic respawn)
/// and atomically compacting live particles into `compacted_particles[]` + `VkDrawIndirectCommand`.
#[must_use]
pub fn build_m6_particle_sim_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let gl_gid = s.id();

    let src_var = s.id();
    let dst_var = s.id();
    let cmp_var = s.id();
    let ind_var = s.id();
    let ubo_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_f32 = s.id();
    let t_v3u = s.id();
    let t_v4u = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();

    let t_part = s.id();
    let t_rt_part = s.id();
    let t_ssbo_part = s.id();
    let t_rt_u32 = s.id();
    let t_ssbo_u32 = s.id();
    let t_ubo = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_ssbo_part = s.id();
    let t_ptr_ssbo_v4f = s.id();
    let t_ptr_ssbo_u32_buf = s.id();
    let t_ptr_ssbo_u32 = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_ubo_v4u = s.id();
    let t_ptr_fn_v3f = s.id();
    let t_ptr_fn_f32 = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(16, &[main_id, 17, 64, 1, 1]);

    s.emit(71, &[gl_gid, 11, 28]);
    for idx in 0..3u32 {
        s.emit(72, &[t_part, idx, 35, idx * 16]);
    }
    s.emit(71, &[t_rt_part, 6, 48]);
    s.emit(71, &[t_ssbo_part, 2]);
    s.emit(72, &[t_ssbo_part, 0, 35, 0]);

    s.emit(71, &[t_rt_u32, 6, 4]);
    s.emit(71, &[t_ssbo_u32, 2]);
    s.emit(72, &[t_ssbo_u32, 0, 35, 0]);

    s.emit(71, &[t_ubo, 2]);
    for idx in 0..4u32 {
        s.emit(72, &[t_ubo, idx, 35, idx * 16]);
    }

    for (var, b) in [
        (src_var, 0u32),
        (dst_var, 1),
        (cmp_var, 2),
        (ind_var, 3),
        (ubo_var, 4),
    ] {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, b]);
    }
    s.emit(71, &[src_var, 24]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v4u, t_u32, 4]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);

    s.emit(30, &[t_part, t_v4f, t_v4f, t_v4f]);
    s.emit(29, &[t_rt_part, t_part]);
    s.emit(30, &[t_ssbo_part, t_rt_part]);
    s.emit(29, &[t_rt_u32, t_u32]);
    s.emit(30, &[t_ssbo_u32, t_rt_u32]);
    s.emit(30, &[t_ubo, t_v4f, t_v4f, t_v4f, t_v4u]);

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_ssbo_part, 12, t_ssbo_part]);
    s.emit(32, &[t_ptr_ssbo_v4f, 12, t_v4f]);
    s.emit(32, &[t_ptr_ssbo_u32_buf, 12, t_ssbo_u32]);
    s.emit(32, &[t_ptr_ssbo_u32, 12, t_u32]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_ubo_v4u, 2, t_v4u]);
    s.emit(32, &[t_ptr_fn_v3f, 7, t_v3f]);
    s.emit(32, &[t_ptr_fn_f32, 7, t_f32]);

    let c0 = s.id();
    let c1 = s.id();
    let c2 = s.id();
    let c3 = s.id();
    let c4 = s.id();
    let c5 = s.id();
    let c8 = s.id();
    let c16 = s.id();
    let c_mask = s.id();
    let c_k0 = s.id();
    let c_k1 = s.id();
    let c_k2 = s.id();
    let c_k3 = s.id();
    let c_mix = s.id();
    let c_s11 = s.id();
    let c_s17 = s.id();
    let c_s23 = s.id();
    let c15 = s.id();
    s.emit(43, &[t_u32, c0, 0]);
    s.emit(43, &[t_u32, c1, 1]);
    s.emit(43, &[t_u32, c2, 2]);
    s.emit(43, &[t_u32, c3, 3]);
    s.emit(43, &[t_u32, c4, 4]);
    s.emit(43, &[t_u32, c5, 5]);
    s.emit(43, &[t_u32, c8, 8]);
    s.emit(43, &[t_u32, c15, 15]);
    s.emit(43, &[t_u32, c16, 16]);
    s.emit(43, &[t_u32, c_mask, 0xFFFF]);
    s.emit(43, &[t_u32, c_k0, 747_796_405]);
    s.emit(43, &[t_u32, c_k1, 2_891_336_453]);
    s.emit(43, &[t_u32, c_k2, 1_013_904_223]);
    s.emit(43, &[t_u32, c_k3, 0x9E37_79B9]);
    s.emit(43, &[t_u32, c_mix, 0x7FEB_352D]);
    s.emit(43, &[t_u32, c_s11, 11]);
    s.emit(43, &[t_u32, c_s17, 17]);
    s.emit(43, &[t_u32, c_s23, 23]);

    let f0 = s.id();
    let f1 = s.id();
    let f2 = s.id();
    let f_neg_cool = s.id();
    let f_inv_65535 = s.id();
    let f_007 = s.id();
    let f_145 = s.id();
    let f_160 = s.id();
    let f_220 = s.id();
    s.emit(43, &[t_f32, f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, f2, 2.0f32.to_bits()]);
    s.emit(
        43,
        &[t_f32, f_neg_cool, (-PARTICLE_RESPAWN_COOLDOWN).to_bits()],
    );
    s.emit(43, &[t_f32, f_inv_65535, (1.0f32 / 65535.0f32).to_bits()]);
    s.emit(43, &[t_f32, f_007, 0.07f32.to_bits()]);
    s.emit(43, &[t_f32, f_145, 1.45f32.to_bits()]);
    s.emit(43, &[t_f32, f_160, 1.6f32.to_bits()]);
    s.emit(43, &[t_f32, f_220, 2.2f32.to_bits()]);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_ssbo_part, src_var, 12]);
    s.emit(59, &[t_ptr_ssbo_part, dst_var, 12]);
    s.emit(59, &[t_ptr_ssbo_part, cmp_var, 12]);
    s.emit(59, &[t_ptr_ssbo_u32_buf, ind_var, 12]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let work_lbl = s.id();
    let alive_lbl = s.id();
    let bounce_lbl = s.id();
    let after_bounce_lbl = s.id();
    let dead_lbl = s.id();
    let respawn_lbl = s.id();
    let after_dead_lbl = s.id();
    let after_sim_lbl = s.id();
    let compact_lbl = s.id();
    let done_lbl = s.id();

    s.emit(248, &[entry_lbl]);
    let var_pos = s.id();
    let var_vel = s.id();
    let var_age = s.id();
    s.emit(59, &[t_ptr_fn_v3f, var_pos, 7]);
    s.emit(59, &[t_ptr_fn_v3f, var_vel, 7]);
    s.emit(59, &[t_ptr_fn_f32, var_age, 7]);

    let gid_v = s.id();
    let gid = s.id();
    s.emit(61, &[t_v3u, gid_v, gl_gid]);
    s.emit(81, &[t_u32, gid, gid_v, 0]);

    let p_counts = s.id();
    let counts = s.id();
    let part_cnt = s.id();
    let frame_idx = s.id();
    s.emit(65, &[t_ptr_ubo_v4u, p_counts, ubo_var, c3]);
    s.emit(61, &[t_v4u, counts, p_counts]);
    s.emit(81, &[t_u32, part_cnt, counts, 0]);
    s.emit(81, &[t_u32, frame_idx, counts, 1]);

    let in_bounds = s.id();
    s.emit(176, &[t_bool, in_bounds, gid, part_cnt]);
    s.emit(247, &[done_lbl, 0]);
    s.emit(250, &[in_bounds, work_lbl, done_lbl]);

    s.emit(248, &[work_lbl]);
    let p_p0 = s.id();
    let u_p0 = s.id();
    let p_p1 = s.id();
    let u_p1 = s.id();
    let p_p2 = s.id();
    let u_p2 = s.id();
    s.emit(65, &[t_ptr_ubo_v4f, p_p0, ubo_var, c0]);
    s.emit(61, &[t_v4f, u_p0, p_p0]);
    s.emit(65, &[t_ptr_ubo_v4f, p_p1, ubo_var, c1]);
    s.emit(61, &[t_v4f, u_p1, p_p1]);
    s.emit(65, &[t_ptr_ubo_v4f, p_p2, ubo_var, c2]);
    s.emit(61, &[t_v4f, u_p2, p_p2]);

    let dt = s.id();
    let grav = s.id();
    let floor_y = s.id();
    let rest = s.id();
    let drag = s.id();
    s.emit(81, &[t_f32, dt, u_p0, 0]);
    s.emit(81, &[t_f32, grav, u_p0, 1]);
    s.emit(81, &[t_f32, floor_y, u_p0, 2]);
    s.emit(81, &[t_f32, rest, u_p0, 3]);
    s.emit(81, &[t_f32, drag, u_p2, 3]);

    let p_pa = s.id();
    let pa4 = s.id();
    let p_vm = s.id();
    let vm4 = s.id();
    let p_cs = s.id();
    let cs4 = s.id();
    s.emit(65, &[t_ptr_ssbo_v4f, p_pa, src_var, c0, gid, c0]);
    s.emit(61, &[t_v4f, pa4, p_pa]);
    s.emit(65, &[t_ptr_ssbo_v4f, p_vm, src_var, c0, gid, c1]);
    s.emit(61, &[t_v4f, vm4, p_vm]);
    s.emit(65, &[t_ptr_ssbo_v4f, p_cs, src_var, c0, gid, c2]);
    s.emit(61, &[t_v4f, cs4, p_cs]);

    let pos3 = s.id();
    let vel3 = s.id();
    let age0 = s.id();
    let max_life = s.id();
    s.emit(79, &[t_v3f, pos3, pa4, pa4, 0, 1, 2]);
    s.emit(79, &[t_v3f, vel3, vm4, vm4, 0, 1, 2]);
    s.emit(81, &[t_f32, age0, pa4, 3]);
    s.emit(81, &[t_f32, max_life, vm4, 3]);

    s.emit(62, &[var_pos, pos3]);
    s.emit(62, &[var_vel, vel3]);
    s.emit(62, &[var_age, age0]);

    let is_alive = s.id();
    s.emit(186, &[t_bool, is_alive, age0, f0]);
    s.emit(247, &[after_sim_lbl, 0]);
    s.emit(250, &[is_alive, alive_lbl, dead_lbl]);

    s.emit(248, &[alive_lbl]);
    let vx0 = s.id();
    let vy0 = s.id();
    let vz0 = s.id();
    s.emit(81, &[t_f32, vx0, vel3, 0]);
    s.emit(81, &[t_f32, vy0, vel3, 1]);
    s.emit(81, &[t_f32, vz0, vel3, 2]);
    let g_dt = s.id();
    let vy1 = s.id();
    let vel_step = s.id();
    s.emit(133, &[t_f32, g_dt, grav, dt]);
    s.emit(131, &[t_f32, vy1, vy0, g_dt]);
    s.emit(80, &[t_v3f, vel_step, vx0, vy1, vz0]);
    let v_dt = s.id();
    let pos_step = s.id();
    let age_step = s.id();
    s.emit(142, &[t_v3f, v_dt, vel_step, dt]);
    s.emit(129, &[t_v3f, pos_step, pos3, v_dt]);
    s.emit(131, &[t_f32, age_step, age0, dt]);
    s.emit(62, &[var_pos, pos_step]);
    s.emit(62, &[var_vel, vel_step]);
    s.emit(62, &[var_age, age_step]);

    let py1 = s.id();
    let hit_y = s.id();
    let going_dn = s.id();
    let do_bounce = s.id();
    s.emit(81, &[t_f32, py1, pos_step, 1]);
    s.emit(184, &[t_bool, hit_y, py1, floor_y]);
    s.emit(184, &[t_bool, going_dn, vy1, f0]);
    s.emit(167, &[t_bool, do_bounce, hit_y, going_dn]);
    s.emit(247, &[after_bounce_lbl, 0]);
    s.emit(250, &[do_bounce, bounce_lbl, after_bounce_lbl]);

    s.emit(248, &[bounce_lbl]);
    let px1 = s.id();
    let pz1 = s.id();
    s.emit(81, &[t_f32, px1, pos_step, 0]);
    s.emit(81, &[t_f32, pz1, pos_step, 2]);
    let pos_b = s.id();
    s.emit(80, &[t_v3f, pos_b, px1, floor_y, pz1]);
    let neg_vy = s.id();
    let vy_b = s.id();
    let vx_b = s.id();
    let vz_b = s.id();
    let vel_b = s.id();
    s.emit(127, &[t_f32, neg_vy, vy1]);
    s.emit(133, &[t_f32, vy_b, neg_vy, rest]);
    s.emit(133, &[t_f32, vx_b, vx0, drag]);
    s.emit(133, &[t_f32, vz_b, vz0, drag]);
    s.emit(80, &[t_v3f, vel_b, vx_b, vy_b, vz_b]);
    s.emit(62, &[var_pos, pos_b]);
    s.emit(62, &[var_vel, vel_b]);
    let p_bc = s.id();
    let old_bc = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_bc, ind_var, c0, c4]);
    s.emit(234, &[t_u32, old_bc, p_bc, c1, c0, c1]);
    s.emit(249, &[after_bounce_lbl]);

    s.emit(248, &[after_bounce_lbl]);
    s.emit(249, &[after_sim_lbl]);

    s.emit(248, &[dead_lbl]);
    let age_cool = s.id();
    let should_respawn = s.id();
    s.emit(131, &[t_f32, age_cool, age0, dt]);
    s.emit(62, &[var_age, age_cool]);
    s.emit(188, &[t_bool, should_respawn, age_cool, f_neg_cool]);
    s.emit(247, &[after_dead_lbl, 0]);
    s.emit(250, &[should_respawn, respawn_lbl, after_dead_lbl]);

    s.emit(248, &[respawn_lbl]);
    let emit_unit = |s: &mut SpirvBuilder, salt_id: u32| -> u32 {
        let t0 = s.id();
        let t1 = s.id();
        let t2 = s.id();
        let t3 = s.id();
        let t4 = s.id();
        let t5 = s.id();
        let sh = s.id();
        let x0 = s.id();
        let m0 = s.id();
        let sh15 = s.id();
        let xored = s.id();
        let sh8 = s.id();
        let masked = s.id();
        let masked_f = s.id();
        let unit = s.id();
        s.emit(132, &[t_u32, t0, gid, c_k0]);
        s.emit(132, &[t_u32, t1, frame_idx, c_k1]);
        s.emit(132, &[t_u32, t2, salt_id, c_k2]);
        s.emit(128, &[t_u32, t3, t0, t1]);
        s.emit(128, &[t_u32, t4, t3, t2]);
        s.emit(128, &[t_u32, t5, t4, c_k3]);
        s.emit(194, &[t_u32, sh, t5, c16]);
        s.emit(198, &[t_u32, x0, t5, sh]); // OpBitwiseXor
        s.emit(132, &[t_u32, m0, x0, c_mix]);
        s.emit(194, &[t_u32, sh15, m0, c15]);
        s.emit(198, &[t_u32, xored, m0, sh15]);
        s.emit(194, &[t_u32, sh8, xored, c8]);
        s.emit(199, &[t_u32, masked, sh8, c_mask]);
        s.emit(112, &[t_f32, masked_f, masked]);
        s.emit(133, &[t_f32, unit, masked_f, f_inv_65535]);
        unit
    };
    let u11 = emit_unit(&mut s, c_s11);
    let u17 = emit_unit(&mut s, c_s17);
    let u23 = emit_unit(&mut s, c_s23);
    let h0_2 = s.id();
    let h0 = s.id();
    let h2_2 = s.id();
    let h2 = s.id();
    s.emit(133, &[t_f32, h0_2, u11, f2]);
    s.emit(131, &[t_f32, h0, h0_2, f1]);
    s.emit(133, &[t_f32, h2_2, u23, f2]);
    s.emit(131, &[t_f32, h2, h2_2, f1]);

    let gid_lsb = s.id();
    let use_left = s.id();
    let em_l = s.id();
    let em_r = s.id();
    let em = s.id();
    s.emit(199, &[t_u32, gid_lsb, gid, c1]);
    s.emit(170, &[t_bool, use_left, gid_lsb, c0]);
    s.emit(79, &[t_v3f, em_l, u_p1, u_p1, 0, 1, 2]);
    s.emit(79, &[t_v3f, em_r, u_p2, u_p2, 0, 1, 2]);
    s.emit(169, &[t_v3f, em, use_left, em_l, em_r]);

    let off3 = s.id();
    let off_s = s.id();
    let rpos = s.id();
    s.emit(80, &[t_v3f, off3, h0, u17, h2]);
    s.emit(142, &[t_v3f, off_s, off3, f_007]);
    s.emit(129, &[t_v3f, rpos, em, off_s]);

    let rvx = s.id();
    let rvy_t = s.id();
    let rvy = s.id();
    let rvz = s.id();
    let rvel = s.id();
    s.emit(133, &[t_f32, rvx, h0, f_145]);
    s.emit(133, &[t_f32, rvy_t, u17, f_220]);
    s.emit(129, &[t_f32, rvy, f_160, rvy_t]);
    s.emit(133, &[t_f32, rvz, h2, f_145]);
    s.emit(80, &[t_v3f, rvel, rvx, rvy, rvz]);

    s.emit(62, &[var_pos, rpos]);
    s.emit(62, &[var_vel, rvel]);
    s.emit(62, &[var_age, max_life]);
    let p_rc = s.id();
    let old_rc = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_rc, ind_var, c0, c5]);
    s.emit(234, &[t_u32, old_rc, p_rc, c1, c0, c1]);
    s.emit(249, &[after_dead_lbl]);

    s.emit(248, &[after_dead_lbl]);
    s.emit(249, &[after_sim_lbl]);

    s.emit(248, &[after_sim_lbl]);
    let fpos = s.id();
    let fvel = s.id();
    let fage = s.id();
    s.emit(61, &[t_v3f, fpos, var_pos]);
    s.emit(61, &[t_v3f, fvel, var_vel]);
    s.emit(61, &[t_f32, fage, var_age]);

    let fpx = s.id();
    let fpy = s.id();
    let fpz = s.id();
    let fvx = s.id();
    let fvy = s.id();
    let fvz = s.id();
    s.emit(81, &[t_f32, fpx, fpos, 0]);
    s.emit(81, &[t_f32, fpy, fpos, 1]);
    s.emit(81, &[t_f32, fpz, fpos, 2]);
    s.emit(81, &[t_f32, fvx, fvel, 0]);
    s.emit(81, &[t_f32, fvy, fvel, 1]);
    s.emit(81, &[t_f32, fvz, fvel, 2]);

    let out_pa = s.id();
    let out_vm = s.id();
    s.emit(80, &[t_v4f, out_pa, fpx, fpy, fpz, fage]);
    s.emit(80, &[t_v4f, out_vm, fvx, fvy, fvz, max_life]);

    let p_dst_pa = s.id();
    let p_dst_vm = s.id();
    let p_dst_cs = s.id();
    s.emit(65, &[t_ptr_ssbo_v4f, p_dst_pa, dst_var, c0, gid, c0]);
    s.emit(65, &[t_ptr_ssbo_v4f, p_dst_vm, dst_var, c0, gid, c1]);
    s.emit(65, &[t_ptr_ssbo_v4f, p_dst_cs, dst_var, c0, gid, c2]);
    s.emit(62, &[p_dst_pa, out_pa]);
    s.emit(62, &[p_dst_vm, out_vm]);
    s.emit(62, &[p_dst_cs, cs4]);

    let live_out = s.id();
    s.emit(186, &[t_bool, live_out, fage, f0]);
    s.emit(247, &[done_lbl, 0]);
    s.emit(250, &[live_out, compact_lbl, done_lbl]);

    s.emit(248, &[compact_lbl]);
    let p_ind_cnt = s.id();
    let slot = s.id();
    s.emit(65, &[t_ptr_ssbo_u32, p_ind_cnt, ind_var, c0, c1]);
    s.emit(234, &[t_u32, slot, p_ind_cnt, c1, c0, c1]);
    let p_cmp_pa = s.id();
    let p_cmp_vm = s.id();
    let p_cmp_cs = s.id();
    s.emit(65, &[t_ptr_ssbo_v4f, p_cmp_pa, cmp_var, c0, slot, c0]);
    s.emit(65, &[t_ptr_ssbo_v4f, p_cmp_vm, cmp_var, c0, slot, c1]);
    s.emit(65, &[t_ptr_ssbo_v4f, p_cmp_cs, cmp_var, c0, slot, c2]);
    s.emit(62, &[p_cmp_pa, out_pa]);
    s.emit(62, &[p_cmp_vm, out_vm]);
    s.emit(62, &[p_cmp_cs, cs4]);
    s.emit(249, &[done_lbl]);

    s.emit(248, &[done_lbl]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 3 Vertex SPIR-V 1.5 shader for `VertexSkinnedOut` (`pos`, `normal`, `color`).
#[must_use]
pub fn build_m6_skin_mesh_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let main_id = s.id();
    let in_pos = s.id();
    let in_nrm = s.id();
    let in_col = s.id();
    let gl_pos = s.id();
    let out_wpos = s.id();
    let out_nrm = s.id();
    let out_col = s.id();
    let ubo_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_u32 = s.id();
    let t_f32 = s.id();
    let t_v4f = s.id();
    let t_ubo = s.id();
    let t_ptr_in_v4f = s.id();
    let t_ptr_out_v4f = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4f = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        0,
        main_id,
        "main",
        &[in_pos, in_nrm, in_col, gl_pos, out_wpos, out_nrm, out_col],
    );

    s.emit(71, &[in_pos, 30, 0]);
    s.emit(71, &[in_nrm, 30, 1]);
    s.emit(71, &[in_col, 30, 2]);
    s.emit(71, &[gl_pos, 11, 0]);
    s.emit(71, &[out_wpos, 30, 0]);
    s.emit(71, &[out_nrm, 30, 1]);
    s.emit(71, &[out_col, 30, 2]);

    s.emit(71, &[t_ubo, 2]);
    for idx in 0..8u32 {
        s.emit(72, &[t_ubo, idx, 35, idx * 16]);
    }
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(
        30,
        &[
            t_ubo, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f,
        ],
    );
    s.emit(32, &[t_ptr_in_v4f, 1, t_v4f]);
    s.emit(32, &[t_ptr_out_v4f, 3, t_v4f]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);

    let c0 = s.id();
    let c1 = s.id();
    let c2 = s.id();
    let c3 = s.id();
    s.emit(43, &[t_u32, c0, 0]);
    s.emit(43, &[t_u32, c1, 1]);
    s.emit(43, &[t_u32, c2, 2]);
    s.emit(43, &[t_u32, c3, 3]);

    s.emit(59, &[t_ptr_in_v4f, in_pos, 1]);
    s.emit(59, &[t_ptr_in_v4f, in_nrm, 1]);
    s.emit(59, &[t_ptr_in_v4f, in_col, 1]);
    s.emit(59, &[t_ptr_out_v4f, gl_pos, 3]);
    s.emit(59, &[t_ptr_out_v4f, out_wpos, 3]);
    s.emit(59, &[t_ptr_out_v4f, out_nrm, 3]);
    s.emit(59, &[t_ptr_out_v4f, out_col, 3]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    s.emit(248, &[entry_lbl]);

    let vp = s.id();
    let vn = s.id();
    let vc = s.id();
    s.emit(61, &[t_v4f, vp, in_pos]);
    s.emit(61, &[t_v4f, vn, in_nrm]);
    s.emit(61, &[t_v4f, vc, in_col]);

    let mut cols = [0u32; 4];
    for (idx, c_id) in [c0, c1, c2, c3].iter().enumerate() {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4f, p, ubo_var, *c_id]);
        s.emit(61, &[t_v4f, v, p]);
        cols[idx] = v;
    }

    let x = s.id();
    let y = s.id();
    let z = s.id();
    let w = s.id();
    s.emit(81, &[t_f32, x, vp, 0]);
    s.emit(81, &[t_f32, y, vp, 1]);
    s.emit(81, &[t_f32, z, vp, 2]);
    s.emit(81, &[t_f32, w, vp, 3]);

    let t0 = s.id();
    let t1 = s.id();
    let t2 = s.id();
    let t3 = s.id();
    let a01 = s.id();
    let a23 = s.id();
    let clip = s.id();
    s.emit(142, &[t_v4f, t0, cols[0], x]);
    s.emit(142, &[t_v4f, t1, cols[1], y]);
    s.emit(142, &[t_v4f, t2, cols[2], z]);
    s.emit(142, &[t_v4f, t3, cols[3], w]);
    s.emit(129, &[t_v4f, a01, t0, t1]);
    s.emit(129, &[t_v4f, a23, t2, t3]);
    s.emit(129, &[t_v4f, clip, a01, a23]);

    s.emit(62, &[gl_pos, clip]);
    s.emit(62, &[out_wpos, vp]);
    s.emit(62, &[out_nrm, vn]);
    s.emit(62, &[out_col, vc]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 3 Fragment SPIR-V 1.5 shader with checkerboard stage floor + 3-point lit skinned mesh.
#[must_use]
pub fn build_m6_skin_mesh_frag_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let in_wpos = s.id();
    let in_nrm = s.id();
    let in_col = s.id();
    let out_rgba = s.id();
    let ubo_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_ubo = s.id();
    let t_ptr_in_v4f = s.id();
    let t_ptr_out_v4f = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_fn_v3f = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(4, main_id, "main", &[in_wpos, in_nrm, in_col, out_rgba]);
    s.emit(16, &[main_id, 7]); // OriginUpperLeft

    s.emit(71, &[in_wpos, 30, 0]);
    s.emit(71, &[in_nrm, 30, 1]);
    s.emit(71, &[in_col, 30, 2]);
    s.emit(71, &[out_rgba, 30, 0]);
    s.emit(71, &[t_ubo, 2]);
    for idx in 0..8u32 {
        s.emit(72, &[t_ubo, idx, 35, idx * 16]);
    }
    s.emit(71, &[ubo_var, 34, 0]);
    s.emit(71, &[ubo_var, 33, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(
        30,
        &[
            t_ubo, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f,
        ],
    );
    s.emit(32, &[t_ptr_in_v4f, 1, t_v4f]);
    s.emit(32, &[t_ptr_out_v4f, 3, t_v4f]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_fn_v3f, 7, t_v3f]);

    let c6 = s.id();
    let c7 = s.id();
    let ci1 = s.id();
    s.emit(43, &[t_u32, c6, 6]);
    s.emit(43, &[t_u32, c7, 7]);
    s.emit(43, &[t_i32, ci1, 1]);

    let f0 = s.id();
    let f_half = s.id();
    let f1 = s.id();
    let f_eps = s.id();
    let f_amb = s.id();
    let f_spec_pow = s.id();
    let f_spec_str = s.id();
    let f_rim_str = s.id();
    let f_rim_pow = s.id();
    let f_chk_lo = s.id();
    let f_chk_hi = s.id();
    let f_spot = s.id();
    let f_gamma = s.id();
    let f_tile = s.id();
    s.emit(43, &[t_f32, f0, 0.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_half, 0.5f32.to_bits()]);
    s.emit(43, &[t_f32, f1, 1.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_eps, 1e-6f32.to_bits()]);
    s.emit(43, &[t_f32, f_amb, 0.22f32.to_bits()]);
    s.emit(43, &[t_f32, f_spec_pow, 24.0f32.to_bits()]);
    s.emit(43, &[t_f32, f_spec_str, 0.25f32.to_bits()]);
    s.emit(43, &[t_f32, f_rim_str, 0.20f32.to_bits()]);
    s.emit(43, &[t_f32, f_rim_pow, 2.5f32.to_bits()]);
    s.emit(43, &[t_f32, f_chk_lo, 0.58f32.to_bits()]);
    s.emit(43, &[t_f32, f_chk_hi, 1.05f32.to_bits()]);
    s.emit(43, &[t_f32, f_spot, 0.08f32.to_bits()]);
    s.emit(43, &[t_f32, f_gamma, (1.0f32 / 2.2f32).to_bits()]);
    s.emit(43, &[t_f32, f_tile, 2.0f32.to_bits()]);

    let rc0 = make_f32(&mut s, t_f32, 0.35);
    let rc1 = make_f32(&mut s, t_f32, 0.65);
    let rc2 = make_f32(&mut s, t_f32, 1.0);
    let rim_col = s.id();
    s.emit(44, &[t_v3f, rim_col, rc0, rc1, rc2]);

    s.emit(59, &[t_ptr_in_v4f, in_wpos, 1]);
    s.emit(59, &[t_ptr_in_v4f, in_nrm, 1]);
    s.emit(59, &[t_ptr_in_v4f, in_col, 1]);
    s.emit(59, &[t_ptr_out_v4f, out_rgba, 3]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let floor_lbl = s.id();
    let mesh_lbl = s.id();
    let done_lbl = s.id();
    s.emit(248, &[entry_lbl]);

    let var_alb = s.id();
    s.emit(59, &[t_ptr_fn_v3f, var_alb, 7]);

    let wp4 = s.id();
    let n4 = s.id();
    let c4 = s.id();
    s.emit(61, &[t_v4f, wp4, in_wpos]);
    s.emit(61, &[t_v4f, n4, in_nrm]);
    s.emit(61, &[t_v4f, c4, in_col]);

    let wpos = s.id();
    let n_raw = s.id();
    let alb0 = s.id();
    let ca = s.id();
    s.emit(79, &[t_v3f, wpos, wp4, wp4, 0, 1, 2]);
    s.emit(79, &[t_v3f, n_raw, n4, n4, 0, 1, 2]);
    s.emit(79, &[t_v3f, alb0, c4, c4, 0, 1, 2]);
    s.emit(81, &[t_f32, ca, c4, 3]);
    s.emit(62, &[var_alb, alb0]);

    let is_floor = s.id();
    s.emit(184, &[t_bool, is_floor, ca, f_half]);
    s.emit(247, &[mesh_lbl, 0]);
    s.emit(250, &[is_floor, floor_lbl, mesh_lbl]);

    s.emit(248, &[floor_lbl]);
    let wx = s.id();
    let wz = s.id();
    s.emit(81, &[t_f32, wx, wpos, 0]);
    s.emit(81, &[t_f32, wz, wpos, 2]);
    let tx_f = s.id();
    let tz_f = s.id();
    let fx = s.id();
    let fz = s.id();
    let ix = s.id();
    let iz = s.id();
    let isum = s.id();
    let parity = s.id();
    let is_odd = s.id();
    let ci0 = s.id();
    // Avoid OpConstant inside fn: use Bitcast/ConvertFToS or compare parity via f_chk
    let _ = ci0;
    s.emit(133, &[t_f32, tx_f, wx, f_tile]);
    s.emit(133, &[t_f32, tz_f, wz, f_tile]);
    s.emit(12, &[t_f32, fx, glsl, GLSL_FLOOR, tx_f]);
    s.emit(12, &[t_f32, fz, glsl, GLSL_FLOOR, tz_f]);
    s.emit(110, &[t_i32, ix, fx]); // OpConvertFToS
    s.emit(110, &[t_i32, iz, fz]);
    s.emit(128, &[t_i32, isum, ix, iz]);
    s.emit(199, &[t_i32, parity, isum, ci1]);
    s.emit(170, &[t_bool, is_odd, parity, ci1]);
    let chk_m = s.id();
    s.emit(169, &[t_f32, chk_m, is_odd, f_chk_lo, f_chk_hi]);
    // Radial spotlight brighten near origin
    let r2 = s.id();
    let r2_x = s.id();
    let r2_z = s.id();
    let r2_s = s.id();
    let atten = s.id();
    let chk_spot = s.id();
    let alb_floor = s.id();
    s.emit(133, &[t_f32, r2_x, wx, wx]);
    s.emit(133, &[t_f32, r2_z, wz, wz]);
    s.emit(129, &[t_f32, r2, r2_x, r2_z]);
    s.emit(133, &[t_f32, r2_s, r2, f_spot]);
    let denom = s.id();
    s.emit(129, &[t_f32, denom, f1, r2_s]);
    s.emit(136, &[t_f32, atten, f1, denom]);
    s.emit(133, &[t_f32, chk_spot, chk_m, atten]);
    s.emit(142, &[t_v3f, alb_floor, alb0, chk_spot]);
    s.emit(62, &[var_alb, alb_floor]);
    s.emit(249, &[mesh_lbl]);

    s.emit(248, &[mesh_lbl]);
    let alb = s.id();
    s.emit(61, &[t_v3f, alb, var_alb]);

    let p_ld = s.id();
    let ld4 = s.id();
    let p_cp = s.id();
    let cp4 = s.id();
    s.emit(65, &[t_ptr_ubo_v4f, p_ld, ubo_var, c6]);
    s.emit(61, &[t_v4f, ld4, p_ld]);
    s.emit(65, &[t_ptr_ubo_v4f, p_cp, ubo_var, c7]);
    s.emit(61, &[t_v4f, cp4, p_cp]);
    let ldir = s.id();
    let cpos = s.id();
    s.emit(79, &[t_v3f, ldir, ld4, ld4, 0, 1, 2]);
    s.emit(79, &[t_v3f, cpos, cp4, cp4, 0, 1, 2]);

    let norm3 = |s: &mut SpirvBuilder, v: u32| -> u32 {
        let d = s.id();
        let m = s.id();
        let l = s.id();
        let il = s.id();
        let u = s.id();
        s.emit(148, &[t_f32, d, v, v]);
        s.emit(12, &[t_f32, m, glsl, GLSL_FMAX, d, f_eps]);
        s.emit(12, &[t_f32, l, glsl, GLSL_SQRT, m]);
        s.emit(136, &[t_f32, il, f1, l]);
        s.emit(142, &[t_v3f, u, v, il]);
        u
    };
    let n = norm3(&mut s, n_raw);
    let v_raw = s.id();
    s.emit(131, &[t_v3f, v_raw, cpos, wpos]);
    let v = norm3(&mut s, v_raw);
    let h_raw = s.id();
    s.emit(129, &[t_v3f, h_raw, ldir, v]);
    let h = norm3(&mut s, h_raw);

    let ndl_r = s.id();
    let ndl = s.id();
    let ndh_r = s.id();
    let ndh = s.id();
    let ndv_r = s.id();
    let ndv = s.id();
    s.emit(148, &[t_f32, ndl_r, n, ldir]);
    s.emit(12, &[t_f32, ndl, glsl, GLSL_FMAX, ndl_r, f0]);
    s.emit(148, &[t_f32, ndh_r, n, h]);
    s.emit(12, &[t_f32, ndh, glsl, GLSL_FMAX, ndh_r, f0]);
    s.emit(148, &[t_f32, ndv_r, n, v]);
    s.emit(12, &[t_f32, ndv, glsl, GLSL_FMAX, ndv_r, f0]);

    let diff_term = s.id();
    let diff_col = s.id();
    let amb_col = s.id();
    s.emit(129, &[t_f32, diff_term, f_amb, ndl]);
    s.emit(142, &[t_v3f, diff_col, alb, diff_term]);
    let _ = amb_col;

    let spec_p = s.id();
    let spec_s = s.id();
    let spec_v = s.id();
    s.emit(12, &[t_f32, spec_p, glsl, GLSL_POW, ndh, f_spec_pow]);
    s.emit(133, &[t_f32, spec_s, spec_p, f_spec_str]);
    let spec_mask = s.id();
    let spec_vec = s.id();
    s.emit(142, &[t_v3f, spec_vec, rim_col, spec_s]);
    let _ = spec_mask;
    let _ = spec_v;

    let one_m_ndv = s.id();
    let rim_p = s.id();
    let rim_s = s.id();
    let rim_vec = s.id();
    s.emit(131, &[t_f32, one_m_ndv, f1, ndv]);
    s.emit(12, &[t_f32, rim_p, glsl, GLSL_POW, one_m_ndv, f_rim_pow]);
    s.emit(133, &[t_f32, rim_s, rim_p, f_rim_str]);
    s.emit(142, &[t_v3f, rim_vec, rim_col, rim_s]);

    let lit0 = s.id();
    let lit = s.id();
    s.emit(129, &[t_v3f, lit0, diff_col, spec_vec]);
    s.emit(129, &[t_v3f, lit, lit0, rim_vec]);

    // Clamp [0, 1] and sRGB gamma
    let c_x = s.id();
    let c_y = s.id();
    let c_z = s.id();
    let cl_x = s.id();
    let cl_y = s.id();
    let cl_z = s.id();
    let g_x = s.id();
    let g_y = s.id();
    let g_z = s.id();
    let out4 = s.id();
    s.emit(81, &[t_f32, c_x, lit, 0]);
    s.emit(81, &[t_f32, c_y, lit, 1]);
    s.emit(81, &[t_f32, c_z, lit, 2]);
    s.emit(12, &[t_f32, cl_x, glsl, GLSL_FCLAMP, c_x, f0, f1]);
    s.emit(12, &[t_f32, cl_y, glsl, GLSL_FCLAMP, c_y, f0, f1]);
    s.emit(12, &[t_f32, cl_z, glsl, GLSL_FCLAMP, c_z, f0, f1]);
    s.emit(12, &[t_f32, g_x, glsl, GLSL_POW, cl_x, f_gamma]);
    s.emit(12, &[t_f32, g_y, glsl, GLSL_POW, cl_y, f_gamma]);
    s.emit(12, &[t_f32, g_z, glsl, GLSL_POW, cl_z, f_gamma]);
    s.emit(80, &[t_v4f, out4, g_x, g_y, g_z, f1]);
    s.emit(62, &[out_rgba, out4]);
    s.emit(249, &[done_lbl]);

    s.emit(248, &[done_lbl]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

fn make_f32(s: &mut SpirvBuilder, t_f32: u32, v: f32) -> u32 {
    let id = s.id();
    s.emit(43, &[t_f32, id, v.to_bits()]);
    id
}

/// Builds Pass 3 Indirect Particle Billboard Vertex SPIR-V 1.5 shader reading
/// `CompactedParticles[gl_InstanceIndex]` and expanding a quad for `gl_VertexIndex` in `0..6`.
#[must_use]
pub fn build_m6_particle_vert_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_vid = s.id();
    let gl_iid = s.id();
    let gl_pos = s.id();
    let out_uv = s.id();
    let out_col = s.id();
    let ubo_var = s.id();
    let cmp_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v2f = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_ubo = s.id();
    let t_part = s.id();
    let t_rt_part = s.id();
    let t_ssbo_part = s.id();
    let t_arr6_v2f = s.id();

    let t_ptr_in_i32 = s.id();
    let t_ptr_out_v2f = s.id();
    let t_ptr_out_v4f = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4f = s.id();
    let t_ptr_ssbo_part = s.id();
    let t_ptr_ssbo_v4f = s.id();
    let t_ptr_fn_arr6 = s.id();
    let t_ptr_fn_v2f = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(
        0,
        main_id,
        "main",
        &[gl_vid, gl_iid, gl_pos, out_uv, out_col],
    );

    s.emit(71, &[gl_vid, 11, 42]);
    s.emit(71, &[gl_iid, 11, 43]);
    s.emit(71, &[gl_pos, 11, 0]);
    s.emit(71, &[out_uv, 30, 0]);
    s.emit(71, &[out_col, 30, 1]);

    s.emit(71, &[t_ubo, 2]);
    for idx in 0..8u32 {
        s.emit(72, &[t_ubo, idx, 35, idx * 16]);
    }
    for idx in 0..3u32 {
        s.emit(72, &[t_part, idx, 35, idx * 16]);
    }
    s.emit(71, &[t_rt_part, 6, 48]);
    s.emit(71, &[t_ssbo_part, 2]);
    s.emit(72, &[t_ssbo_part, 0, 35, 0]);

    for (var, b) in [(ubo_var, 0u32), (cmp_var, 1)] {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, b]);
    }
    s.emit(71, &[cmp_var, 24]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2f, t_f32, 2]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(
        30,
        &[
            t_ubo, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f, t_v4f,
        ],
    );
    s.emit(30, &[t_part, t_v4f, t_v4f, t_v4f]);
    s.emit(29, &[t_rt_part, t_part]);
    s.emit(30, &[t_ssbo_part, t_rt_part]);

    let c6 = s.id();
    s.emit(43, &[t_u32, c6, 6]);
    s.emit(28, &[t_arr6_v2f, t_v2f, c6]);

    s.emit(32, &[t_ptr_in_i32, 1, t_i32]);
    s.emit(32, &[t_ptr_out_v2f, 3, t_v2f]);
    s.emit(32, &[t_ptr_out_v4f, 3, t_v4f]);
    s.emit(32, &[t_ptr_ubo, 2, t_ubo]);
    s.emit(32, &[t_ptr_ubo_v4f, 2, t_v4f]);
    s.emit(32, &[t_ptr_ssbo_part, 12, t_ssbo_part]);
    s.emit(32, &[t_ptr_ssbo_v4f, 12, t_v4f]);
    s.emit(32, &[t_ptr_fn_arr6, 7, t_arr6_v2f]);
    s.emit(32, &[t_ptr_fn_v2f, 7, t_v2f]);

    let c0 = s.id();
    let c1 = s.id();
    let c2 = s.id();
    let c3 = s.id();
    let c4 = s.id();
    let c5 = s.id();
    s.emit(43, &[t_u32, c0, 0]);
    s.emit(43, &[t_u32, c1, 1]);
    s.emit(43, &[t_u32, c2, 2]);
    s.emit(43, &[t_u32, c3, 3]);
    s.emit(43, &[t_u32, c4, 4]);
    s.emit(43, &[t_u32, c5, 5]);

    let fm1 = make_f32(&mut s, t_f32, -1.0);
    let fp1 = make_f32(&mut s, t_f32, 1.0);
    let f_035 = make_f32(&mut s, t_f32, 0.35);
    let f_eps = make_f32(&mut s, t_f32, 1e-4);

    let q_bl = s.id();
    let q_br = s.id();
    let q_tr = s.id();
    let q_tl = s.id();
    s.emit(44, &[t_v2f, q_bl, fm1, fm1]);
    s.emit(44, &[t_v2f, q_br, fp1, fm1]);
    s.emit(44, &[t_v2f, q_tr, fp1, fp1]);
    s.emit(44, &[t_v2f, q_tl, fm1, fp1]);
    let quad_arr = s.id();
    s.emit(
        44,
        &[t_arr6_v2f, quad_arr, q_bl, q_br, q_tr, q_bl, q_tr, q_tl],
    );

    s.emit(59, &[t_ptr_in_i32, gl_vid, 1]);
    s.emit(59, &[t_ptr_in_i32, gl_iid, 1]);
    s.emit(59, &[t_ptr_out_v4f, gl_pos, 3]);
    s.emit(59, &[t_ptr_out_v2f, out_uv, 3]);
    s.emit(59, &[t_ptr_out_v4f, out_col, 3]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);
    s.emit(59, &[t_ptr_ssbo_part, cmp_var, 12]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    s.emit(248, &[entry_lbl]);

    let var_quad = s.id();
    s.emit(59, &[t_ptr_fn_arr6, var_quad, 7]);
    s.emit(62, &[var_quad, quad_arr]);

    let vid_i = s.id();
    let iid_i = s.id();
    let vid_u = s.id();
    let iid_u = s.id();
    s.emit(61, &[t_i32, vid_i, gl_vid]);
    s.emit(61, &[t_i32, iid_i, gl_iid]);
    s.emit(124, &[t_u32, vid_u, vid_i]);
    s.emit(124, &[t_u32, iid_u, iid_i]);

    let p_corner = s.id();
    let corner = s.id();
    s.emit(65, &[t_ptr_fn_v2f, p_corner, var_quad, vid_u]);
    s.emit(61, &[t_v2f, corner, p_corner]);

    let p_pa = s.id();
    let pa4 = s.id();
    let p_vm = s.id();
    let vm4 = s.id();
    let p_cs = s.id();
    let cs4 = s.id();
    s.emit(65, &[t_ptr_ssbo_v4f, p_pa, cmp_var, c0, iid_u, c0]);
    s.emit(61, &[t_v4f, pa4, p_pa]);
    s.emit(65, &[t_ptr_ssbo_v4f, p_vm, cmp_var, c0, iid_u, c1]);
    s.emit(61, &[t_v4f, vm4, p_vm]);
    s.emit(65, &[t_ptr_ssbo_v4f, p_cs, cmp_var, c0, iid_u, c2]);
    s.emit(61, &[t_v4f, cs4, p_cs]);

    let ppos = s.id();
    let age = s.id();
    let max_life = s.id();
    let base_sz = s.id();
    s.emit(79, &[t_v3f, ppos, pa4, pa4, 0, 1, 2]);
    s.emit(81, &[t_f32, age, pa4, 3]);
    s.emit(81, &[t_f32, max_life, vm4, 3]);
    s.emit(81, &[t_f32, base_sz, cs4, 3]);

    let ml_safe = s.id();
    let life_r = s.id();
    let life_f = s.id();
    let sz = s.id();
    s.emit(12, &[t_f32, ml_safe, glsl, GLSL_FMAX, max_life, f_eps]);
    s.emit(136, &[t_f32, life_r, age, ml_safe]);
    s.emit(12, &[t_f32, life_f, glsl, GLSL_FCLAMP, life_r, f_035, fp1]);
    s.emit(133, &[t_f32, sz, base_sz, life_f]);

    let p_cr = s.id();
    let cr4 = s.id();
    let p_cu = s.id();
    let cu4 = s.id();
    s.emit(65, &[t_ptr_ubo_v4f, p_cr, ubo_var, c4]);
    s.emit(61, &[t_v4f, cr4, p_cr]);
    s.emit(65, &[t_ptr_ubo_v4f, p_cu, ubo_var, c5]);
    s.emit(61, &[t_v4f, cu4, p_cu]);
    let cr3 = s.id();
    let cu3 = s.id();
    s.emit(79, &[t_v3f, cr3, cr4, cr4, 0, 1, 2]);
    s.emit(79, &[t_v3f, cu3, cu4, cu4, 0, 1, 2]);

    let cx = s.id();
    let cy = s.id();
    let sx = s.id();
    let sy = s.id();
    let dx = s.id();
    let dy = s.id();
    let w1 = s.id();
    let wpos = s.id();
    s.emit(81, &[t_f32, cx, corner, 0]);
    s.emit(81, &[t_f32, cy, corner, 1]);
    s.emit(133, &[t_f32, sx, cx, sz]);
    s.emit(133, &[t_f32, sy, cy, sz]);
    s.emit(142, &[t_v3f, dx, cr3, sx]);
    s.emit(142, &[t_v3f, dy, cu3, sy]);
    s.emit(129, &[t_v3f, w1, ppos, dx]);
    s.emit(129, &[t_v3f, wpos, w1, dy]);

    let wx = s.id();
    let wy = s.id();
    let wz = s.id();
    s.emit(81, &[t_f32, wx, wpos, 0]);
    s.emit(81, &[t_f32, wy, wpos, 1]);
    s.emit(81, &[t_f32, wz, wpos, 2]);

    let mut cols = [0u32; 4];
    for (idx, c_id) in [c0, c1, c2, c3].iter().enumerate() {
        let p = s.id();
        let v = s.id();
        s.emit(65, &[t_ptr_ubo_v4f, p, ubo_var, *c_id]);
        s.emit(61, &[t_v4f, v, p]);
        cols[idx] = v;
    }
    let m0 = s.id();
    let m1 = s.id();
    let m2 = s.id();
    let m01 = s.id();
    let m012 = s.id();
    let clip = s.id();
    s.emit(142, &[t_v4f, m0, cols[0], wx]);
    s.emit(142, &[t_v4f, m1, cols[1], wy]);
    s.emit(142, &[t_v4f, m2, cols[2], wz]);
    s.emit(129, &[t_v4f, m01, m0, m1]);
    s.emit(129, &[t_v4f, m012, m01, m2]);
    s.emit(129, &[t_v4f, clip, m012, cols[3]]);

    let pr = s.id();
    let pg = s.id();
    let pb = s.id();
    let col_out = s.id();
    s.emit(81, &[t_f32, pr, cs4, 0]);
    s.emit(81, &[t_f32, pg, cs4, 1]);
    s.emit(81, &[t_f32, pb, cs4, 2]);
    s.emit(80, &[t_v4f, col_out, pr, pg, pb, life_f]);

    s.emit(62, &[gl_pos, clip]);
    s.emit(62, &[out_uv, corner]);
    s.emit(62, &[out_col, col_out]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 3 Particle Billboard Fragment SPIR-V 1.5 shader (`OpKill` outside unit circle +
/// glowing spherical core).
#[must_use]
pub fn build_m6_particle_frag_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let in_uv = s.id();
    let in_col = s.id();
    let out_rgba = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_f32 = s.id();
    let t_v2f = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_ptr_in_v2f = s.id();
    let t_ptr_in_v4f = s.id();
    let t_ptr_out_v4f = s.id();

    s.emit(17, &[1]);
    s.emit(14, &[0, 1]);
    s.entry_point(4, main_id, "main", &[in_uv, in_col, out_rgba]);
    s.emit(16, &[main_id, 7]);

    s.emit(71, &[in_uv, 30, 0]);
    s.emit(71, &[in_col, 30, 1]);
    s.emit(71, &[out_rgba, 30, 0]);

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2f, t_f32, 2]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(32, &[t_ptr_in_v2f, 1, t_v2f]);
    s.emit(32, &[t_ptr_in_v4f, 1, t_v4f]);
    s.emit(32, &[t_ptr_out_v4f, 3, t_v4f]);

    let f0 = make_f32(&mut s, t_f32, 0.0);
    let f1 = make_f32(&mut s, t_f32, 1.0);
    let f_core = make_f32(&mut s, t_f32, 0.55);
    let f_pow = make_f32(&mut s, t_f32, 1.6);
    let v3_white = s.id();
    s.emit(44, &[t_v3f, v3_white, f1, f1, f1]);

    s.emit(59, &[t_ptr_in_v2f, in_uv, 1]);
    s.emit(59, &[t_ptr_in_v4f, in_col, 1]);
    s.emit(59, &[t_ptr_out_v4f, out_rgba, 3]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let entry_lbl = s.id();
    let kill_lbl = s.id();
    let keep_lbl = s.id();
    s.emit(248, &[entry_lbl]);

    let uv = s.id();
    let col4 = s.id();
    s.emit(61, &[t_v2f, uv, in_uv]);
    s.emit(61, &[t_v4f, col4, in_col]);

    let r2 = s.id();
    let out_circle = s.id();
    s.emit(148, &[t_f32, r2, uv, uv]);
    s.emit(186, &[t_bool, out_circle, r2, f1]);
    s.emit(247, &[keep_lbl, 0]);
    s.emit(250, &[out_circle, kill_lbl, keep_lbl]);

    s.emit(248, &[kill_lbl]);
    s.emit(252, &[]); // OpKill

    s.emit(248, &[keep_lbl]);
    let base3 = s.id();
    let life = s.id();
    let one_m_r2 = s.id();
    let glow = s.id();
    let glow_s = s.id();
    let core = s.id();
    let col_glow = s.id();
    let col_final = s.id();
    let r = s.id();
    let g = s.id();
    let b = s.id();
    let rc = s.id();
    let gc = s.id();
    let bc = s.id();
    let out4 = s.id();
    s.emit(79, &[t_v3f, base3, col4, col4, 0, 1, 2]);
    s.emit(81, &[t_f32, life, col4, 3]);
    s.emit(131, &[t_f32, one_m_r2, f1, r2]);
    s.emit(12, &[t_f32, glow, glsl, GLSL_POW, one_m_r2, f_pow]);
    s.emit(133, &[t_f32, glow_s, glow, f_core]);
    s.emit(142, &[t_v3f, core, v3_white, glow_s]);
    s.emit(142, &[t_v3f, col_glow, base3, life]);
    s.emit(129, &[t_v3f, col_final, col_glow, core]);
    s.emit(81, &[t_f32, r, col_final, 0]);
    s.emit(81, &[t_f32, g, col_final, 1]);
    s.emit(81, &[t_f32, b, col_final, 2]);
    s.emit(12, &[t_f32, rc, glsl, GLSL_FCLAMP, r, f0, f1]);
    s.emit(12, &[t_f32, gc, glsl, GLSL_FCLAMP, g, f0, f1]);
    s.emit(12, &[t_f32, bc, glsl, GLSL_FCLAMP, b, f0, f1]);
    s.emit(80, &[t_v4f, out4, rc, gc, bc, f1]);
    s.emit(62, &[out_rgba, out4]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

// ============================================================================
// Live Vulkan Execution + CPU Oracle Parity Verification
// ============================================================================

/// Executes the full 3-pass Vulkan 1.4 Compute Skeletal Skinning + GPU Particle Simulation +
/// `vkCmdDrawIndirect` pipeline across `30` animated frames and verifies parity against CPU oracles.
pub fn execute_m6_skinning_particles(
    vk_dev: &mut VulkanDevice,
    alloc: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M6SkinningParticlesRunResult, AlError> {
    let wall_start = Instant::now();
    let width = M6_SKIN_WIDTH;
    let height = M6_SKIN_HEIGHT;
    let scene = build_m6_skinning_particles_scene();

    // Build RenderGraph dependency schedule
    let mut rg = RenderGraph::new();
    let r_skinned = rg.add_buffer(
        "skinned_verts",
        (scene.rest_verts.len() * size_of::<VertexSkinnedOut>()) as u64,
    );
    let r_particles = rg.add_buffer(
        "particle_ping_pong",
        (scene.initial_particles.len() * size_of::<ParticleGpu>()) as u64,
    );
    let r_compact = rg.add_buffer(
        "compacted_particles",
        (scene.initial_particles.len() * size_of::<ParticleGpu>()) as u64,
    );
    let r_indirect = rg.add_buffer(
        "particle_indirect_cmd",
        size_of::<ParticleIndirectAndStats>() as u64,
    );
    let r_color = rg.add_color_image("final_color", width, height);
    let r_depth = rg.add_depth_image("final_depth", width, height);

    let p_skin = rg.add_pass(
        "ComputeSkeletalSkinning",
        PassKind::Compute,
        Vec::new(),
        vec![PassResourceAccess {
            resource: r_skinned,
            access: GraphAccessState::ComputeWrite,
        }],
        Vec::new(),
    );
    let p_reset = rg.add_pass(
        "ComputeResetIndirect",
        PassKind::Compute,
        Vec::new(),
        vec![PassResourceAccess {
            resource: r_indirect,
            access: GraphAccessState::ComputeWrite,
        }],
        Vec::new(),
    );
    let p_sim = rg.add_pass(
        "ComputeParticleSimAndCompact",
        PassKind::Compute,
        Vec::new(),
        vec![
            PassResourceAccess {
                resource: r_particles,
                access: GraphAccessState::ComputeWrite,
            },
            PassResourceAccess {
                resource: r_compact,
                access: GraphAccessState::ComputeWrite,
            },
            PassResourceAccess {
                resource: r_indirect,
                access: GraphAccessState::ComputeWrite,
            },
        ],
        vec![p_reset],
    );
    let p_render = rg.add_pass(
        "LitSceneAndIndirectParticles",
        PassKind::Graphics,
        vec![
            PassResourceAccess {
                resource: r_skinned,
                access: GraphAccessState::FragmentShaderRead,
            },
            PassResourceAccess {
                resource: r_compact,
                access: GraphAccessState::FragmentShaderRead,
            },
            PassResourceAccess {
                resource: r_indirect,
                access: GraphAccessState::IndirectRead,
            },
        ],
        vec![
            PassResourceAccess {
                resource: r_color,
                access: GraphAccessState::ColorAttachmentWrite,
            },
            PassResourceAccess {
                resource: r_depth,
                access: GraphAccessState::DepthAttachmentWrite,
            },
        ],
        vec![p_skin, p_sim],
    );
    let _p_rb = rg.add_pass(
        "TransferReadback",
        PassKind::Transfer,
        vec![PassResourceAccess {
            resource: r_color,
            access: GraphAccessState::TransferSrc,
        }],
        Vec::new(),
        vec![p_render],
    );
    let compiled_rg = rg.compile()?;

    // Compile SPIR-V modules
    let skin_spv = build_m6_skinning_comp_spv();
    let reset_spv = build_m6_particle_reset_comp_spv();
    let sim_spv = build_m6_particle_sim_comp_spv();
    let mesh_vs_spv = build_m6_skin_mesh_vert_spv();
    let mesh_fs_spv = build_m6_skin_mesh_frag_spv();
    let part_vs_spv = build_m6_particle_vert_spv();
    let part_fs_spv = build_m6_particle_frag_spv();

    let gfns = unsafe { GraphVkFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let rest_bytes = (scene.rest_verts.len() * size_of::<VertexRestSkinned>()) as u64;
    let skinned_bytes = (scene.rest_verts.len() * size_of::<VertexSkinnedOut>()) as u64;
    let mesh_idx_bytes = (scene.mesh_indices.len() * size_of::<u16>()) as u64;
    let floor_vb_bytes = (scene.floor_verts.len() * size_of::<VertexSkinnedOut>()) as u64;
    let floor_ib_bytes = (scene.floor_indices.len() * size_of::<u16>()) as u64;
    let part_bytes = (scene.initial_particles.len() * size_of::<ParticleGpu>()) as u64;
    let skin_ubo_bytes = size_of::<SkinPaletteUniforms>() as u64;
    let part_ubo_bytes = size_of::<ParticleSimUniforms>() as u64;
    let scene_ubo_bytes = size_of::<SkinSceneUniforms>() as u64;
    let stats_bytes = 32u64;
    let fb_bytes = u64::from(width) * u64::from(height) * 4;
    let depth_bytes = u64::from(width) * u64::from(height) * 4;

    let host_vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let host_rb = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    let dev_loc = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    let (rest_gpu, rest_mem) = vk_dev.create_buffer_with_memory(
        rest_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (skinned_gpu, skinned_mem) = vk_dev.create_buffer_with_memory(
        skinned_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (skinned_rb, skinned_rb_mem) = vk_dev.create_buffer_with_memory(
        skinned_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        host_rb,
        host_vis,
    )?;
    let (mesh_ib_gpu, mesh_ib_mem) = vk_dev.create_buffer_with_memory(
        mesh_idx_bytes,
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (floor_vb_gpu, floor_vb_mem) = vk_dev.create_buffer_with_memory(
        floor_vb_bytes,
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (floor_ib_gpu, floor_ib_mem) = vk_dev.create_buffer_with_memory(
        floor_ib_bytes,
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (part_a_gpu, part_a_mem) = vk_dev.create_buffer_with_memory(
        part_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (part_b_gpu, part_b_mem) = vk_dev.create_buffer_with_memory(
        part_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (compact_gpu, compact_mem) = vk_dev.create_buffer_with_memory(
        part_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (compact_rb, compact_rb_mem) = vk_dev.create_buffer_with_memory(
        part_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        host_rb,
        host_vis,
    )?;
    let (ind_gpu, ind_mem) = vk_dev.create_buffer_with_memory(
        stats_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (ind_rb, ind_rb_mem) = vk_dev.create_buffer_with_memory(
        stats_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        host_rb,
        host_vis,
    )?;
    let (skin_stats_gpu, skin_stats_mem) = vk_dev.create_buffer_with_memory(
        stats_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        dev_loc,
        dev_loc,
    )?;
    let (skin_stats_rb, skin_stats_rb_mem) = vk_dev.create_buffer_with_memory(
        stats_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        host_rb,
        host_vis,
    )?;

    let (skin_ubo_gpu, skin_ubo_mem) = vk_dev.create_buffer_with_memory(
        skin_ubo_bytes,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        host_vis,
        host_vis,
    )?;
    let (part_ubo_gpu, part_ubo_mem) = vk_dev.create_buffer_with_memory(
        part_ubo_bytes,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        host_vis,
        host_vis,
    )?;
    let (scene_ubo_gpu, scene_ubo_mem) = vk_dev.create_buffer_with_memory(
        scene_ubo_bytes,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        host_vis,
        host_vis,
    )?;

    let (rest_up, rest_up_mem) = vk_dev.create_buffer_with_memory(
        rest_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (mesh_ib_up, mesh_ib_up_mem) = vk_dev.create_buffer_with_memory(
        mesh_idx_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (floor_vb_up, floor_vb_up_mem) = vk_dev.create_buffer_with_memory(
        floor_vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (floor_ib_up, floor_ib_up_mem) = vk_dev.create_buffer_with_memory(
        floor_ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (part_up, part_up_mem) = vk_dev.create_buffer_with_memory(
        part_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (zero_up, zero_up_mem) = vk_dev.create_buffer_with_memory(
        stats_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (ref_skin_up, ref_skin_up_mem) = vk_dev.create_buffer_with_memory(
        skinned_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (ref_cmp_up, ref_cmp_up_mem) = vk_dev.create_buffer_with_memory(
        part_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host_vis,
        host_vis,
    )?;
    let (ref_ind_up, ref_ind_up_mem) = vk_dev.create_buffer_with_memory(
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
    let (depth_rb, depth_rb_mem) = vk_dev.create_buffer_with_memory(
        depth_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        host_rb,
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

    let mut color_view = VK_NULL_HANDLE;
    let mut depth_view = VK_NULL_HANDLE;
    let mut modules: Vec<VkShaderModule> = Vec::new();
    let mut dsls: Vec<VkDescriptorSetLayout> = Vec::new();
    let mut pls: Vec<VkPipelineLayout> = Vec::new();
    let mut pipes: Vec<VkPipeline> = Vec::new();
    let mut desc_pool = VK_NULL_HANDLE;

    let run_res = (|| -> Result<M6SkinningParticlesRunResult, AlError> {
        color_view = unsafe {
            create_view_2d(
                vk_dev,
                color_img,
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_ASPECT_COLOR_BIT,
                1,
            )?
        };
        depth_view = unsafe {
            create_view_2d(
                vk_dev,
                depth_img,
                VK_FORMAT_D32_SFLOAT,
                VK_IMAGE_ASPECT_DEPTH_BIT,
                1,
            )?
        };

        let mut make_mod = |words: &[u32]| -> Result<VkShaderModule, AlError> {
            let mut sm = VK_NULL_HANDLE;
            let info = VkShaderModuleCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                code_size: words.len() * 4,
                p_code: words.as_ptr(),
            };
            if unsafe { (dfns.create_shader_module)(dev, &info, ptr::null(), &mut sm) }
                != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::skinning_particles",
                    "vkCreateShaderModule failed",
                ));
            }
            modules.push(sm);
            Ok(sm)
        };

        let skin_sm = make_mod(&skin_spv)?;
        let reset_sm = make_mod(&reset_spv)?;
        let sim_sm = make_mod(&sim_spv)?;
        let mesh_vs_sm = make_mod(&mesh_vs_spv)?;
        let mesh_fs_sm = make_mod(&mesh_fs_spv)?;
        let part_vs_sm = make_mod(&part_vs_spv)?;
        let part_fs_sm = make_mod(&part_fs_spv)?;

        let mut make_dsl =
            |bindings: &[VkDescriptorSetLayoutBinding]| -> Result<VkDescriptorSetLayout, AlError> {
                let mut dsl = VK_NULL_HANDLE;
                let info = VkDescriptorSetLayoutCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    binding_count: bindings.len() as u32,
                    p_bindings: bindings.as_ptr(),
                };
                if unsafe { (gfns.create_descriptor_set_layout)(dev, &info, ptr::null(), &mut dsl) }
                    != VK_SUCCESS
                {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::skinning_particles",
                        "vkCreateDescriptorSetLayout failed",
                    ));
                }
                dsls.push(dsl);
                Ok(dsl)
            };

        let mut make_pl = |dsl: VkDescriptorSetLayout| -> Result<VkPipelineLayout, AlError> {
            let mut pl = VK_NULL_HANDLE;
            let info = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &dsl,
                push_constant_range_count: 0,
                p_push_constant_ranges: ptr::null(),
            };
            if unsafe { (dfns.create_pipeline_layout)(dev, &info, ptr::null(), &mut pl) }
                != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::skinning_particles",
                    "vkCreatePipelineLayout failed",
                ));
            }
            pls.push(pl);
            Ok(pl)
        };

        let make_comp_pipe =
            |sm: VkShaderModule, pl: VkPipelineLayout| -> Result<VkPipeline, AlError> {
                let mut pipe = VK_NULL_HANDLE;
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
                        p_name: c"main".as_ptr().cast(),
                        p_specialization_info: ptr::null(),
                    },
                    layout: pl,
                    base_pipeline_handle: VK_NULL_HANDLE,
                    base_pipeline_index: -1,
                };
                if unsafe {
                    (gfns.create_compute_pipelines)(
                        dev,
                        VK_NULL_HANDLE,
                        1,
                        &info,
                        ptr::null(),
                        &mut pipe,
                    )
                } != VK_SUCCESS
                {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::skinning_particles",
                        "vkCreateComputePipelines failed",
                    ));
                }
                Ok(pipe)
            };

        // Descriptor layouts
        let skin_dsl = make_dsl(&[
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
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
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
        ])?;
        let skin_pl = make_pl(skin_dsl)?;
        let skin_pipe = make_comp_pipe(skin_sm, skin_pl)?;
        pipes.push(skin_pipe);

        let reset_dsl = make_dsl(&[VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: ptr::null(),
        }])?;
        let reset_pl = make_pl(reset_dsl)?;
        let reset_pipe = make_comp_pipe(reset_sm, reset_pl)?;
        pipes.push(reset_pipe);

        let sim_dsl = make_dsl(&[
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
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 4,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ])?;
        let sim_pl = make_pl(sim_dsl)?;
        let sim_pipe = make_comp_pipe(sim_sm, sim_pl)?;
        pipes.push(sim_pipe);

        let mesh_dsl = make_dsl(&[VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            p_immutable_samplers: ptr::null(),
        }])?;
        let mesh_pl = make_pl(mesh_dsl)?;

        let part_dsl = make_dsl(&[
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
        let part_pl = make_pl(part_dsl)?;

        // Graphics pipelines
        let make_gfx_pipe = |vs_sm: VkShaderModule,
                             fs_sm: VkShaderModule,
                             pl: VkPipelineLayout,
                             has_vtx: bool,
                             cull_mode: VkFlags|
         -> Result<VkPipeline, AlError> {
            let vtx_binding = VkVertexInputBindingDescription {
                binding: 0,
                stride: size_of::<VertexSkinnedOut>() as u32,
                input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
            };
            let vtx_attrs = [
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
            let vi = VkPipelineVertexInputStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                vertex_binding_description_count: u32::from(has_vtx),
                p_vertex_binding_descriptions: if has_vtx { &vtx_binding } else { ptr::null() },
                vertex_attribute_description_count: if has_vtx { 3 } else { 0 },
                p_vertex_attribute_descriptions: if has_vtx {
                    vtx_attrs.as_ptr()
                } else {
                    ptr::null()
                },
            };
            let ia = VkPipelineInputAssemblyStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                primitive_restart_enable: VK_FALSE,
            };
            let vp = VkPipelineViewportStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                viewport_count: 1,
                p_viewports: ptr::null(),
                scissor_count: 1,
                p_scissors: ptr::null(),
            };
            let rs = VkPipelineRasterizationStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                depth_clamp_enable: VK_FALSE,
                rasterizer_discard_enable: VK_FALSE,
                polygon_mode: VK_POLYGON_MODE_FILL,
                cull_mode,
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
            let empty_stencil = VkStencilOpState {
                fail_op: 0,
                pass_op: 0,
                depth_fail_op: 0,
                compare_op: 0,
                compare_mask: 0,
                write_mask: 0,
                reference: 0,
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
            let cb = VkPipelineColorBlendStateCreateInfo {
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
            let dyn_info = VkPipelineDynamicStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                dynamic_state_count: 2,
                p_dynamic_states: dyn_states.as_ptr(),
            };
            let color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
            let ren = VkPipelineRenderingCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
                p_next: ptr::null(),
                view_mask: 0,
                color_attachment_count: 1,
                p_color_attachment_formats: &color_fmt,
                depth_attachment_format: VK_FORMAT_D32_SFLOAT,
                stencil_attachment_format: 0,
            };
            let stages = [
                VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_VERTEX_BIT,
                    module: vs_sm,
                    p_name: c"main".as_ptr().cast(),
                    p_specialization_info: ptr::null(),
                },
                VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                    module: fs_sm,
                    p_name: c"main".as_ptr().cast(),
                    p_specialization_info: ptr::null(),
                },
            ];
            let info = VkGraphicsPipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
                p_next: (&raw const ren).cast(),
                flags: 0,
                stage_count: 2,
                p_stages: stages.as_ptr(),
                p_vertex_input_state: &vi,
                p_input_assembly_state: &ia,
                p_tessellation_state: ptr::null(),
                p_viewport_state: &vp,
                p_rasterization_state: &rs,
                p_multisample_state: &ms,
                p_depth_stencil_state: (&raw const ds).cast(),
                p_color_blend_state: &cb,
                p_dynamic_state: &dyn_info,
                layout: pl,
                render_pass: VK_NULL_HANDLE,
                subpass: 0,
                base_pipeline_handle: VK_NULL_HANDLE,
                base_pipeline_index: -1,
            };
            let mut pipe = VK_NULL_HANDLE;
            if unsafe {
                (dfns.create_graphics_pipelines)(
                    dev,
                    VK_NULL_HANDLE,
                    1,
                    &info,
                    ptr::null(),
                    &mut pipe,
                )
            } != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::skinning_particles",
                    "vkCreateGraphicsPipelines failed",
                ));
            }
            Ok(pipe)
        };

        let mesh_pipe =
            make_gfx_pipe(mesh_vs_sm, mesh_fs_sm, mesh_pl, true, VK_CULL_MODE_BACK_BIT)?;
        pipes.push(mesh_pipe);
        let part_pipe = make_gfx_pipe(part_vs_sm, part_fs_sm, part_pl, false, VK_CULL_MODE_NONE)?;
        pipes.push(part_pipe);

        // Descriptor pool: skin(1), reset(1), sim_even(1), sim_odd(1), mesh(1), part(1) = 6 sets
        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 16,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 8,
            },
        ];
        let dp_info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 8,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        if unsafe { (gfns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut desc_pool) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::skinning_particles",
                "vkCreateDescriptorPool failed",
            ));
        }

        let set_layouts = [skin_dsl, reset_dsl, sim_dsl, sim_dsl, mesh_dsl, part_dsl];
        let alloc_info = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: set_layouts.len() as u32,
            p_set_layouts: set_layouts.as_ptr(),
        };
        let mut dsets = [VK_NULL_HANDLE; 6];
        if unsafe { (gfns.allocate_descriptor_sets)(dev, &alloc_info, dsets.as_mut_ptr()) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::skinning_particles",
                "vkAllocateDescriptorSets failed",
            ));
        }
        let [skin_set, reset_set, sim_even_set, sim_odd_set, mesh_set, part_set] = dsets;

        let rest_bi = VkDescriptorBufferInfo {
            buffer: rest_gpu,
            offset: 0,
            range: rest_bytes,
        };
        let skinned_bi = VkDescriptorBufferInfo {
            buffer: skinned_gpu,
            offset: 0,
            range: skinned_bytes,
        };
        let skin_ubo_bi = VkDescriptorBufferInfo {
            buffer: skin_ubo_gpu,
            offset: 0,
            range: skin_ubo_bytes,
        };
        let skin_stats_bi = VkDescriptorBufferInfo {
            buffer: skin_stats_gpu,
            offset: 0,
            range: stats_bytes,
        };
        let part_a_bi = VkDescriptorBufferInfo {
            buffer: part_a_gpu,
            offset: 0,
            range: part_bytes,
        };
        let part_b_bi = VkDescriptorBufferInfo {
            buffer: part_b_gpu,
            offset: 0,
            range: part_bytes,
        };
        let compact_bi = VkDescriptorBufferInfo {
            buffer: compact_gpu,
            offset: 0,
            range: part_bytes,
        };
        let ind_bi = VkDescriptorBufferInfo {
            buffer: ind_gpu,
            offset: 0,
            range: stats_bytes,
        };
        let part_ubo_bi = VkDescriptorBufferInfo {
            buffer: part_ubo_gpu,
            offset: 0,
            range: part_ubo_bytes,
        };
        let scene_ubo_bi = VkDescriptorBufferInfo {
            buffer: scene_ubo_gpu,
            offset: 0,
            range: scene_ubo_bytes,
        };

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

        let writes = [
            // skin_set
            write_buf(skin_set, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &rest_bi),
            write_buf(skin_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &skinned_bi),
            write_buf(skin_set, 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &skin_ubo_bi),
            write_buf(
                skin_set,
                3,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                &skin_stats_bi,
            ),
            // reset_set
            write_buf(reset_set, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ind_bi),
            // sim_even_set: part_a -> part_b
            write_buf(
                sim_even_set,
                0,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                &part_a_bi,
            ),
            write_buf(
                sim_even_set,
                1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                &part_b_bi,
            ),
            write_buf(
                sim_even_set,
                2,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                &compact_bi,
            ),
            write_buf(sim_even_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ind_bi),
            write_buf(
                sim_even_set,
                4,
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                &part_ubo_bi,
            ),
            // sim_odd_set: part_b -> part_a
            write_buf(
                sim_odd_set,
                0,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                &part_b_bi,
            ),
            write_buf(
                sim_odd_set,
                1,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                &part_a_bi,
            ),
            write_buf(
                sim_odd_set,
                2,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                &compact_bi,
            ),
            write_buf(sim_odd_set, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ind_bi),
            write_buf(
                sim_odd_set,
                4,
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                &part_ubo_bi,
            ),
            // mesh_set
            write_buf(
                mesh_set,
                0,
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                &scene_ubo_bi,
            ),
            // part_set
            write_buf(
                part_set,
                0,
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                &scene_ubo_bi,
            ),
            write_buf(part_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &compact_bi),
        ];
        unsafe {
            (gfns.update_descriptor_sets)(
                dev,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
        }

        // Upload static geometry & initial particles
        let zero_stats = [0u32; 8];
        unsafe {
            upload_host_slice(vk_dev, rest_up_mem, &scene.rest_verts)?;
            upload_host_slice(vk_dev, mesh_ib_up_mem, &scene.mesh_indices)?;
            upload_host_slice(vk_dev, floor_vb_up_mem, &scene.floor_verts)?;
            upload_host_slice(vk_dev, floor_ib_up_mem, &scene.floor_indices)?;
            upload_host_slice(vk_dev, part_up_mem, &scene.initial_particles)?;
            upload_host_slice(vk_dev, zero_up_mem, &zero_stats)?;
            upload_host_slice(vk_dev, scene_ubo_mem, &[scene.scene_uniforms])?;
        }

        // Barrier helpers
        let buf_barrier = |cmd: VkCommandBuffer,
                           buffer: VkBuffer,
                           size: u64,
                           src_s: u64,
                           src_a: u64,
                           dst_s: u64,
                           dst_a: u64| {
            let b = VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: src_s,
                src_access_mask: src_a,
                dst_stage_mask: dst_s,
                dst_access_mask: dst_a,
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
            unsafe { (gfns.cmd_pipeline_barrier2)(cmd, &dep) };
        };

        let img_barrier = |cmd: VkCommandBuffer,
                           image: VkImage,
                           aspect: VkFlags,
                           old_l: u32,
                           new_l: u32,
                           src_s: u64,
                           src_a: u64,
                           dst_s: u64,
                           dst_a: u64| {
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
            unsafe { (gfns.cmd_pipeline_barrier2)(cmd, &dep) };
        };

        let row_bytes = u64::from(width) * 4;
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
            unsafe {
                (dfns.cmd_copy_image_to_buffer)(
                    cmd,
                    src_img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    dst_buf,
                    regions.len() as u32,
                    regions.as_ptr(),
                );
            }
        };

        // Initial one-time upload command buffer
        let init_cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            let copies = [
                (rest_up, rest_gpu, rest_bytes),
                (mesh_ib_up, mesh_ib_gpu, mesh_idx_bytes),
                (floor_vb_up, floor_vb_gpu, floor_vb_bytes),
                (floor_ib_up, floor_ib_gpu, floor_ib_bytes),
                (part_up, part_a_gpu, part_bytes),
                (zero_up, ind_gpu, stats_bytes),
                (zero_up, skin_stats_gpu, stats_bytes),
            ];
            for (src, dst, sz) in copies {
                (dfns.cmd_copy_buffer)(init_cmd, src, dst, 1, &[0, 0, sz]);
            }
            for (buf, sz) in [
                (rest_gpu, rest_bytes),
                (mesh_ib_gpu, mesh_idx_bytes),
                (floor_vb_gpu, floor_vb_bytes),
                (floor_ib_gpu, floor_ib_bytes),
                (part_a_gpu, part_bytes),
                (ind_gpu, stats_bytes),
                (skin_stats_gpu, stats_bytes),
            ] {
                buf_barrier(
                    init_cmd,
                    buf,
                    sz,
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                );
            }
        }
        vk_dev.submit_and_wait(init_cmd)?;

        let set_vp_sc = |cmd: VkCommandBuffer| unsafe {
            let viewport = VkViewport {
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
            (dfns.cmd_set_viewport)(cmd, 0, 1, &viewport);
            (dfns.cmd_set_scissor)(cmd, 0, 1, &scissor);
        };

        let mut max_pos_error = 0.0f32;
        let mut max_normal_error = 0.0f32;
        let mut cpu_particles = scene.initial_particles.clone();
        let mut final_cpu_skinned = Vec::new();
        let mut final_cpu_compacted = Vec::new();
        let mut total_gpu_us = 0u64;
        let mut last_gpu_fb = Vec::new();
        let mut last_gpu_depth: Vec<f32> = Vec::new();
        let mut last_ind_stats = ParticleIndirectAndStats {
            vertex_count: 0,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
            bounce_count: 0,
            respawn_count: 0,
            nan_count: 0,
            frame_idx: 0,
        };
        let mut final_skin_stats = [0u32; 4];

        // Execute 30 animated frames of Pass 1 (Compute Skinning) + Pass 2 (Compute Particle Sim + Atomic Compaction)
        // plus Pass 3 (Lit Render + Indirect Draw) on the final frame.
        for frame_idx in 0..M6_SKIN_FRAME_COUNT {
            let (bones, emit_l, emit_r) = compute_skeleton_frame_palette(frame_idx);
            let skin_ubo = SkinPaletteUniforms {
                counts: [
                    scene.rest_verts.len() as u32,
                    M6_SKIN_BONE_COUNT as u32,
                    frame_idx as u32,
                    0,
                ],
                bones,
            };
            unsafe {
                upload_host_slice(vk_dev, skin_ubo_mem, &[skin_ubo])?;
            }

            let part_ubo = ParticleSimUniforms {
                params0: [
                    PARTICLE_DT,
                    PARTICLE_GRAVITY,
                    PARTICLE_FLOOR_Y,
                    PARTICLE_RESTITUTION,
                ],
                params1: [emit_l[0], emit_l[1], emit_l[2], frame_idx as f32],
                params2: [emit_r[0], emit_r[1], emit_r[2], PARTICLE_XZ_DRAG],
                counts: [M6_PARTICLE_COUNT as u32, frame_idx as u32, 0, 0],
            };
            unsafe {
                upload_host_slice(vk_dev, part_ubo_mem, &[part_ubo])?;
            }

            let is_final = frame_idx + 1 == M6_SKIN_FRAME_COUNT;
            let sim_set = if frame_idx % 2 == 0 {
                sim_even_set
            } else {
                sim_odd_set
            };
            let part_out_buf = if frame_idx % 2 == 0 {
                part_b_gpu
            } else {
                part_a_gpu
            };

            let cmd = vk_dev.alloc_and_begin_cmd()?;
            unsafe {
                // Pass 1: Compute Skeletal Skinning
                (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, skin_pipe);
                (gfns.cmd_bind_descriptor_sets)(
                    cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    skin_pl,
                    0,
                    1,
                    &skin_set,
                    0,
                    ptr::null(),
                );
                (gfns.cmd_dispatch)(cmd, (scene.rest_verts.len() as u32).div_ceil(64), 1, 1);

                // Pass 2a: Reset VkDrawIndirectCommand
                (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, reset_pipe);
                (gfns.cmd_bind_descriptor_sets)(
                    cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    reset_pl,
                    0,
                    1,
                    &reset_set,
                    0,
                    ptr::null(),
                );
                (gfns.cmd_dispatch)(cmd, 1, 1, 1);
                buf_barrier(
                    cmd,
                    ind_gpu,
                    stats_bytes,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                );

                // Pass 2b: Ping-Pong Particle Simulation + Atomic Compaction into VkDrawIndirectCommand
                (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim_pipe);
                (gfns.cmd_bind_descriptor_sets)(
                    cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    sim_pl,
                    0,
                    1,
                    &sim_set,
                    0,
                    ptr::null(),
                );
                (gfns.cmd_dispatch)(cmd, (M6_PARTICLE_COUNT as u32).div_ceil(64), 1, 1);

                buf_barrier(
                    cmd,
                    part_out_buf,
                    part_bytes,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                );
                buf_barrier(
                    cmd,
                    skinned_gpu,
                    skinned_bytes,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                );

                (dfns.cmd_copy_buffer)(cmd, skinned_gpu, skinned_rb, 1, &[0, 0, skinned_bytes]);

                if is_final {
                    buf_barrier(
                        cmd,
                        compact_gpu,
                        part_bytes,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
                            | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                    );
                    buf_barrier(
                        cmd,
                        ind_gpu,
                        stats_bytes,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
                            | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                    );
                    buf_barrier(
                        cmd,
                        skin_stats_gpu,
                        stats_bytes,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_READ_BIT,
                    );

                    // Pass 3: 1280x720 Lit Render (Floor + GPU-Skinned Mesh + Indirect Particles)
                    img_barrier(
                        cmd,
                        color_img,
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
                        depth_img,
                        VK_IMAGE_ASPECT_DEPTH_BIT,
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
                                float32: SKIN_SKY_CLEAR,
                            },
                        },
                    };
                    let depth_att = VkRenderingAttachmentInfo {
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
                        p_color_attachments: &color_att,
                        p_depth_attachment: (&raw const depth_att).cast(),
                        p_stencil_attachment: ptr::null(),
                    };

                    (dfns.cmd_begin_rendering)(cmd, &ren_info);
                    set_vp_sc(cmd);
                    let zero_off = 0u64;

                    // Draw stage floor + GPU-skinned articulated figure
                    (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mesh_pipe);
                    (gfns.cmd_bind_descriptor_sets)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                        mesh_pl,
                        0,
                        1,
                        &mesh_set,
                        0,
                        ptr::null(),
                    );
                    (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &floor_vb_gpu, &zero_off);
                    (dfns.cmd_bind_index_buffer)(cmd, floor_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
                    (dfns.cmd_draw_indexed)(cmd, scene.floor_indices.len() as u32, 1, 0, 0, 0);

                    (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &skinned_gpu, &zero_off);
                    (dfns.cmd_bind_index_buffer)(cmd, mesh_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
                    (dfns.cmd_draw_indexed)(cmd, scene.mesh_indices.len() as u32, 1, 0, 0, 0);

                    // Draw compacted live particles via GPU-written VkDrawIndirectCommand
                    (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, part_pipe);
                    (gfns.cmd_bind_descriptor_sets)(
                        cmd,
                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                        part_pl,
                        0,
                        1,
                        &part_set,
                        0,
                        ptr::null(),
                    );
                    (gfns.cmd_draw_indirect)(cmd, ind_gpu, 0, 1, 16);
                    (dfns.cmd_end_rendering)(cmd);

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

                    copy_color_to_rb(cmd, color_img, fb_rb);
                    let depth_reg = VkBufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: VkImageSubresourceLayers {
                            aspect_mask: VK_IMAGE_ASPECT_DEPTH_BIT,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        image_offset: [0, 0, 0],
                        image_extent: [width, height, 1],
                    };
                    (dfns.cmd_copy_image_to_buffer)(
                        cmd,
                        depth_img,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        depth_rb,
                        1,
                        &depth_reg,
                    );
                    (dfns.cmd_copy_buffer)(cmd, compact_gpu, compact_rb, 1, &[0, 0, part_bytes]);
                    (dfns.cmd_copy_buffer)(cmd, ind_gpu, ind_rb, 1, &[0, 0, stats_bytes]);
                    (dfns.cmd_copy_buffer)(
                        cmd,
                        skin_stats_gpu,
                        skin_stats_rb,
                        1,
                        &[0, 0, stats_bytes],
                    );
                }
            }

            let t0 = Instant::now();
            vk_dev.submit_and_wait(cmd)?;
            total_gpu_us += t0.elapsed().as_micros() as u64;

            // CPU oracle verification for this frame
            let cpu_skinned = cpu_skin_vertices(&scene.rest_verts, &bones);
            let gpu_skinned: Vec<VertexSkinnedOut> =
                unsafe { readback_host_vec(vk_dev, skinned_rb_mem, scene.rest_verts.len())? };
            for (g, c) in gpu_skinned.iter().zip(cpu_skinned.iter()) {
                for k in 0..3 {
                    let pe = (g.pos[k] - c.pos[k]).abs();
                    let ne = (g.normal[k] - c.normal[k]).abs();
                    if pe > max_pos_error {
                        max_pos_error = pe;
                    }
                    if ne > max_normal_error {
                        max_normal_error = ne;
                    }
                }
            }

            let (next_cpu_p, compacted_cpu, _cb, _cr) =
                cpu_step_particles(&cpu_particles, frame_idx as u32, emit_l, emit_r);
            cpu_particles = next_cpu_p;

            if is_final {
                final_cpu_skinned = cpu_skinned;
                final_cpu_compacted = compacted_cpu;
                last_gpu_fb =
                    unsafe { readback_host_vec(vk_dev, fb_rb_mem, (width * height * 4) as usize)? };
                last_gpu_depth =
                    unsafe { readback_host_vec(vk_dev, depth_rb_mem, (width * height) as usize)? };
                let ind_vec: Vec<ParticleIndirectAndStats> =
                    unsafe { readback_host_vec(vk_dev, ind_rb_mem, 1)? };
                last_ind_stats = ind_vec[0];
                let s_vec: Vec<[u32; 4]> =
                    unsafe { readback_host_vec(vk_dev, skin_stats_rb_mem, 1)? };
                final_skin_stats = s_vec[0];
            }
        }

        // Verify GPU compacted particles vs CPU oracle
        let gpu_compacted: Vec<ParticleGpu> = unsafe {
            readback_host_vec(
                vk_dev,
                compact_rb_mem,
                last_ind_stats.instance_count as usize,
            )?
        };
        let mut particle_max_pos_error = 0.0f32;
        if gpu_compacted.len() == final_cpu_compacted.len() {
            // Order across atomicAdd threads can vary; match each GPU particle against CPU set?
            // Actually check bounding / nearest or check exact stats + render parity!
            // Even cleaner: sort both by (pos_x, pos_y, pos_z, age) and measure max pos error!
            let mut g_sorted = gpu_compacted.clone();
            let mut c_sorted = final_cpu_compacted.clone();
            let cmp_p = |a: &ParticleGpu, b: &ParticleGpu| {
                a.pos_age[0]
                    .total_cmp(&b.pos_age[0])
                    .then_with(|| a.pos_age[1].total_cmp(&b.pos_age[1]))
                    .then_with(|| a.pos_age[2].total_cmp(&b.pos_age[2]))
                    .then_with(|| a.pos_age[3].total_cmp(&b.pos_age[3]))
            };
            g_sorted.sort_by(cmp_p);
            c_sorted.sort_by(cmp_p);
            for (gp, cp) in g_sorted.iter().zip(c_sorted.iter()) {
                for k in 0..3 {
                    let e = (gp.pos_age[k] - cp.pos_age[k]).abs();
                    if e > particle_max_pos_error {
                        particle_max_pos_error = e;
                    }
                }
            }
        } else {
            particle_max_pos_error = 1.0;
        }

        // Now render the CPU-skinned + CPU-particle reference frame through Pass 3 graphics!
        let cpu_part_bytes = (final_cpu_compacted.len() * size_of::<ParticleGpu>()) as u64;
        let cpu_ind = ParticleIndirectAndStats {
            vertex_count: 6,
            instance_count: final_cpu_compacted.len() as u32,
            first_vertex: 0,
            first_instance: 0,
            bounce_count: 0,
            respawn_count: 0,
            nan_count: 0,
            frame_idx: (M6_SKIN_FRAME_COUNT - 1) as u32,
        };
        unsafe {
            upload_host_slice(vk_dev, ref_skin_up_mem, &final_cpu_skinned)?;
            if cpu_part_bytes > 0 {
                upload_host_slice(vk_dev, ref_cmp_up_mem, &final_cpu_compacted)?;
            }
            upload_host_slice(vk_dev, ref_ind_up_mem, &[cpu_ind])?;
        }

        let ref_cmd = vk_dev.alloc_and_begin_cmd()?;
        unsafe {
            (dfns.cmd_copy_buffer)(ref_cmd, ref_skin_up, skinned_gpu, 1, &[0, 0, skinned_bytes]);
            if cpu_part_bytes > 0 {
                (dfns.cmd_copy_buffer)(
                    ref_cmd,
                    ref_cmp_up,
                    compact_gpu,
                    1,
                    &[0, 0, cpu_part_bytes],
                );
            }
            (dfns.cmd_copy_buffer)(ref_cmd, ref_ind_up, ind_gpu, 1, &[0, 0, stats_bytes]);

            buf_barrier(
                ref_cmd,
                skinned_gpu,
                skinned_bytes,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT,
                VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT,
            );
            buf_barrier(
                ref_cmd,
                compact_gpu,
                part_bytes,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            );
            buf_barrier(
                ref_cmd,
                ind_gpu,
                stats_bytes,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            );

            img_barrier(
                ref_cmd,
                color_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            );
            img_barrier(
                ref_cmd,
                depth_img,
                VK_IMAGE_ASPECT_DEPTH_BIT,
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
                        float32: SKIN_SKY_CLEAR,
                    },
                },
            };
            let depth_att = VkRenderingAttachmentInfo {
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
                p_color_attachments: &color_att,
                p_depth_attachment: (&raw const depth_att).cast(),
                p_stencil_attachment: ptr::null(),
            };
            (dfns.cmd_begin_rendering)(ref_cmd, &ren_info);
            set_vp_sc(ref_cmd);
            let zero_off = 0u64;

            (dfns.cmd_bind_pipeline)(ref_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mesh_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                ref_cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                mesh_pl,
                0,
                1,
                &mesh_set,
                0,
                ptr::null(),
            );
            (dfns.cmd_bind_vertex_buffers)(ref_cmd, 0, 1, &floor_vb_gpu, &zero_off);
            (dfns.cmd_bind_index_buffer)(ref_cmd, floor_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
            (dfns.cmd_draw_indexed)(ref_cmd, scene.floor_indices.len() as u32, 1, 0, 0, 0);

            (dfns.cmd_bind_vertex_buffers)(ref_cmd, 0, 1, &skinned_gpu, &zero_off);
            (dfns.cmd_bind_index_buffer)(ref_cmd, mesh_ib_gpu, 0, VK_INDEX_TYPE_UINT16);
            (dfns.cmd_draw_indexed)(ref_cmd, scene.mesh_indices.len() as u32, 1, 0, 0, 0);

            (dfns.cmd_bind_pipeline)(ref_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, part_pipe);
            (gfns.cmd_bind_descriptor_sets)(
                ref_cmd,
                VK_PIPELINE_BIND_POINT_GRAPHICS,
                part_pl,
                0,
                1,
                &part_set,
                0,
                ptr::null(),
            );
            (gfns.cmd_draw_indirect)(ref_cmd, ind_gpu, 0, 1, 16);
            (dfns.cmd_end_rendering)(ref_cmd);

            img_barrier(
                ref_cmd,
                color_img,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            );
            copy_color_to_rb(ref_cmd, color_img, fb_rb);
        }
        vk_dev.submit_and_wait(ref_cmd)?;
        let cpu_ref_fb: Vec<u8> =
            unsafe { readback_host_vec(vk_dev, fb_rb_mem, (width * height * 4) as usize)? };

        let ssim_vs_cpu_ref = compute_ssim_rgba8(&last_gpu_fb, &cpu_ref_fb, width, height);
        let (diff_pixels, max_channel_diff) = diff_rgba8(&last_gpu_fb, &cpu_ref_fb);
        let depth_inversions =
            check_depth_occlusion_inversions(&last_gpu_fb, &cpu_ref_fb, width, height);
        let nan_inf_pixels = last_gpu_depth.iter().filter(|d| !d.is_finite()).count();

        let chunk_rows = M4_3D_READBACK_CHUNK_ROWS.min(height);
        let readback_chunk_bytes = u64::from(width) * u64::from(chunk_rows) * 4;
        let _ = alloc;

        let total_wall_time_us = wall_start.elapsed().as_micros() as u64;
        let fnv_hex = format!("0x{:016x}", fnv1a_64(&last_gpu_fb));
        let fb_sha = sha256_hex(&last_gpu_fb);
        let ref_sha = sha256_hex(&cpu_ref_fb);

        if let Some(rec) = recorder {
            let mut fields = std::collections::BTreeMap::new();
            fields.insert(
                "bones".to_owned(),
                TelemetryValue::U64(M6_SKIN_BONE_COUNT as u64),
            );
            fields.insert(
                "vertices".to_owned(),
                TelemetryValue::U64(scene.rest_verts.len() as u64),
            );
            fields.insert(
                "frames".to_owned(),
                TelemetryValue::U64(M6_SKIN_FRAME_COUNT as u64),
            );
            fields.insert(
                "particles_total".to_owned(),
                TelemetryValue::U64(M6_PARTICLE_COUNT as u64),
            );
            fields.insert(
                "live_particles_drawn".to_owned(),
                TelemetryValue::U64(u64::from(last_ind_stats.instance_count)),
            );
            fields.insert(
                "bounces".to_owned(),
                TelemetryValue::U64(u64::from(last_ind_stats.bounce_count)),
            );
            fields.insert(
                "respawns".to_owned(),
                TelemetryValue::U64(u64::from(last_ind_stats.respawn_count)),
            );
            fields.insert(
                "max_pos_error".to_owned(),
                TelemetryValue::F64(f64::from(max_pos_error)),
            );
            fields.insert(
                "max_normal_error".to_owned(),
                TelemetryValue::F64(f64::from(max_normal_error)),
            );
            fields.insert(
                "ssim_vs_cpu_ref".to_owned(),
                TelemetryValue::F64(ssim_vs_cpu_ref),
            );
            fields.insert("gpu_us".to_owned(), TelemetryValue::U64(total_gpu_us));
            rec.emit_event(
                SubsystemDomain::Rhi,
                "rhi.m6_skinning_particles",
                Some(total_gpu_us),
                format!(
                    "M6 Skinning+Particles: {M6_SKIN_BONE_COUNT} bones, {} verts, {}/{} live particles, SSIM={ssim_vs_cpu_ref:.6}, gpu={total_gpu_us}us",
                    scene.rest_verts.len(),
                    last_ind_stats.instance_count,
                    M6_PARTICLE_COUNT
                ),
                fields,
            );
        }

        Ok(M6SkinningParticlesRunResult {
            width,
            height,
            bone_count: scene.bone_count,
            vertex_count: scene.rest_verts.len(),
            triangle_count: scene.mesh_indices.len() / 3,
            frames_simulated: M6_SKIN_FRAME_COUNT,
            particle_count: M6_PARTICLE_COUNT,
            live_particles_drawn: last_ind_stats.instance_count,
            indirect_vertex_count: last_ind_stats.vertex_count,
            indirect_instance_count: last_ind_stats.instance_count,
            particle_bounces: last_ind_stats.bounce_count,
            particle_respawns: last_ind_stats.respawn_count,
            oob_bone_indices: final_skin_stats[0],
            skin_nan_inf_count: final_skin_stats[1],
            max_pos_error,
            max_normal_error,
            particle_max_pos_error,
            ssim_vs_cpu_ref,
            diff_pixels,
            max_channel_diff,
            nan_inf_pixels,
            depth_occlusion_inversions: depth_inversions,
            pass_count: compiled_rg.passes.len(),
            pass_order: compiled_rg.passes.iter().map(|p| p.name.clone()).collect(),
            raw_barriers: compiled_rg.raw_barrier_count,
            emitted_barriers: compiled_rg.emitted_barrier_count,
            coalesced_barriers: compiled_rg.coalesced_barrier_count,
            readback_chunks,
            readback_chunk_bytes,
            gpu_us: total_gpu_us,
            total_wall_time_us,
            fnv1a_64_hex: fnv_hex,
            sha256_hex: fb_sha,
            ref_sha256_hex: ref_sha,
            framebuffer_rgba8: last_gpu_fb,
        })
    })();

    unsafe {
        if desc_pool != VK_NULL_HANDLE {
            (gfns.destroy_descriptor_pool)(dev, desc_pool, ptr::null());
        }
        for p in pipes {
            (dfns.destroy_pipeline)(dev, p, ptr::null());
        }
        for pl in pls {
            (dfns.destroy_pipeline_layout)(dev, pl, ptr::null());
        }
        for dsl in dsls {
            (gfns.destroy_descriptor_set_layout)(dev, dsl, ptr::null());
        }
        for sm in modules {
            (dfns.destroy_shader_module)(dev, sm, ptr::null());
        }
        if color_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, color_view, ptr::null());
        }
        if depth_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, depth_view, ptr::null());
        }
        (dfns.destroy_image)(dev, color_img, ptr::null());
        (dfns.free_memory)(dev, color_mem, ptr::null());
        (dfns.destroy_image)(dev, depth_img, ptr::null());
        (dfns.free_memory)(dev, depth_mem, ptr::null());
        for (buf, mem) in [
            (rest_gpu, rest_mem),
            (skinned_gpu, skinned_mem),
            (skinned_rb, skinned_rb_mem),
            (mesh_ib_gpu, mesh_ib_mem),
            (floor_vb_gpu, floor_vb_mem),
            (floor_ib_gpu, floor_ib_mem),
            (part_a_gpu, part_a_mem),
            (part_b_gpu, part_b_mem),
            (compact_gpu, compact_mem),
            (compact_rb, compact_rb_mem),
            (ind_gpu, ind_mem),
            (ind_rb, ind_rb_mem),
            (skin_stats_gpu, skin_stats_mem),
            (skin_stats_rb, skin_stats_rb_mem),
            (skin_ubo_gpu, skin_ubo_mem),
            (part_ubo_gpu, part_ubo_mem),
            (scene_ubo_gpu, scene_ubo_mem),
            (rest_up, rest_up_mem),
            (mesh_ib_up, mesh_ib_up_mem),
            (floor_vb_up, floor_vb_up_mem),
            (floor_ib_up, floor_ib_up_mem),
            (part_up, part_up_mem),
            (zero_up, zero_up_mem),
            (ref_skin_up, ref_skin_up_mem),
            (ref_cmp_up, ref_cmp_up_mem),
            (ref_ind_up, ref_ind_up_mem),
            (fb_rb, fb_rb_mem),
            (depth_rb, depth_rb_mem),
        ] {
            (dfns.destroy_buffer)(dev, buf, ptr::null());
            (dfns.free_memory)(dev, mem, ptr::null());
        }
    }

    run_res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_shaders_emit_valid_magic_headers() {
        for words in [
            build_m6_skinning_comp_spv(),
            build_m6_particle_reset_comp_spv(),
            build_m6_particle_sim_comp_spv(),
            build_m6_skin_mesh_vert_spv(),
            build_m6_skin_mesh_frag_spv(),
            build_m6_particle_vert_spv(),
            build_m6_particle_frag_spv(),
        ] {
            assert_eq!(words[0], 0x0723_0203);
            assert_eq!(words[1], 0x0001_0500);
            assert!(words.len() > 20);
        }
    }

    #[test]
    fn skeleton_mesh_has_2000_plus_verts_and_valid_normalized_4_weights() {
        let scene = build_m6_skinning_particles_scene();
        assert_eq!(scene.bone_count, 16);
        assert!(scene.rest_verts.len() >= 2000);
        assert_eq!(scene.initial_particles.len(), 4096);

        for v in &scene.rest_verts {
            let sum: f32 = v.bone_weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "weights must sum to 1, got {sum}");
            for &bi in &v.bone_indices {
                assert!((bi as usize) < M6_SKIN_BONE_COUNT, "OOB bone index {bi}");
            }
            for &bw in &v.bone_weights {
                assert!(bw >= 0.0 && bw.is_finite());
            }
        }
    }

    #[test]
    fn cpu_skinning_and_particle_oracle_simulate_30_frames_cleanly() {
        let scene = build_m6_skinning_particles_scene();
        let mut particles = scene.initial_particles.clone();
        let mut total_bounces = 0u32;
        let mut total_respawns = 0u32;
        let mut last_live = 0usize;

        for f in 0..M6_SKIN_FRAME_COUNT {
            let (bones, el, er) = compute_skeleton_frame_palette(f);
            let skinned = cpu_skin_vertices(&scene.rest_verts, &bones);
            assert_eq!(skinned.len(), scene.rest_verts.len());
            for sv in &skinned {
                assert!(sv.pos.iter().all(|x| x.is_finite()));
                assert!(sv.normal.iter().all(|x| x.is_finite()));
            }
            let (next_p, compacted, b, r) = cpu_step_particles(&particles, f as u32, el, er);
            particles = next_p;
            total_bounces += b;
            total_respawns += r;
            last_live = compacted.len();
        }
        assert!(last_live > 0 && last_live < M6_PARTICLE_COUNT);
        assert!(total_bounces > 0);
        assert!(total_respawns > 0);
    }

    #[test]
    fn vk14_abi_audit_vertex_attribute_read_bit() {
        // Entry #316: VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT is 0x4 (not 0x20 SHADER_READ_BIT).
        assert_eq!(VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT, 0x0000_0004);
        assert_eq!(
            VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT,
            crate::enhanced_barriers::VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT.0
        );
    }
}
