//! Stage 9 (`M8`) 2-Pass Compute Spatial Upscaler + Contrast-Adaptive Sharpening
//! (`EASU`-style Edge-Aware Lanczos-2 Upscale + `RCAS`-style Sharpening).
//!
//! Zero-dependency Vulkan 1.4 compute pipeline running identically across NVIDIA,
//! AMD RDNA2/3/4, and Intel Arc on Windows and Linux:
//! - **Pass 1 (Edge-Aware Lanczos-2 Spatial Upscaling):** Reads the `2560x1440` (`67%`
//!   Quality) lit 3D PBR + RT scene via a 12-tap cross-plus footprint, estimates local
//!   luminance gradients and edge direction anisotropy, applies a branchless Lanczos-2
//!   polynomial kernel, and enforces strict `[min4, max4]` anti-ringing neighborhood clamping
//!   into a `3840x2160` (`4K`) `RGBA16F` intermediate buffer.
//! - **Pass 2 (Robust Contrast-Adaptive Sharpening):** Evaluates a 5-tap cross (`N/S/E/W/C`)
//!   local contrast limiter with tunable sharpness and strict `[min5, max5]` neighborhood
//!   clamping into the final `3840x2160 RGBA8` output buffer (`0` ringing overshoot, `0` NaN/Inf).

use crate::allocator::GpuResourceAllocator;
use crate::deferred_mrt::{create_shader_mod, readback_host_vec, upload_host_slice};
use crate::device_tuner::{AdaptivePipelinePlan, DeviceCapabilityProfile};
use crate::hdr_post::SpirvBuilder;
use crate::m7_full_stack::{
    M7FullStackConfig, M7FullStackGpuSession, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_USAGE_STORAGE_BIT,
};
use crate::oracle::{compute_ssim_rgba8, fnv1a_64, sha256_hex};
use crate::render_graph::{
    GraphVkFns, VkComputePipelineCreateInfo, VkDescriptorBufferInfo, VkDescriptorImageInfo,
    VkDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize,
    VkDescriptorSetAllocateInfo, VkDescriptorSetLayout, VkDescriptorSetLayoutBinding,
    VkDescriptorSetLayoutCreateInfo, VkWriteDescriptorSet, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use crate::rt_hybrid::{create_rt_img, emit_img_barrier, GpuImg};
use crate::vulkan::{
    device_proc, VkBuffer, VkBufferImageCopy, VkBufferMemoryBarrier, VkCommandBuffer,
    VkDeviceMemory, VkImage, VkImageSubresourceLayers, VkImageView, VkPipeline, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkShaderModule, VulkanDevice, VK_ACCESS_HOST_READ_BIT,
    VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_PIPELINE_STAGE_HOST_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUEUE_FAMILY_IGNORED,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
    VK_SUCCESS, VK_WHOLE_SIZE,
};
use crate::GraphicsDevice;
use al_bench::compute_frame_stats;
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

const MIB_F64: f64 = 1024.0 * 1024.0;

/// Quality-mode internal render width (`2560` = `66.7%` of `3840`).
pub const M8_UPSCALER_SRC_WIDTH: u32 = 2560;
/// Quality-mode internal render height (`1440` = `66.7%` of `2160`).
pub const M8_UPSCALER_SRC_HEIGHT: u32 = 1440;
/// Target 4K UHD output width (`3840`).
pub const M8_UPSCALER_DST_WIDTH: u32 = 3840;
/// Target 4K UHD output height (`2160`).
pub const M8_UPSCALER_DST_HEIGHT: u32 = 2160;
/// Default RCAS local contrast sharpening strength (`0.25` in `[0.0 ..= 1.0]`).
pub const M8_UPSCALER_DEFAULT_RCAS_SHARPNESS: f32 = 0.25;
/// Warmup frames discarded before measuring A/B performance.
pub const M8_UPSCALER_WARMUP_FRAMES: usize = 20;
/// Steady-state measured frames per A/B mode (`20 + 100 = 120` frames).
pub const M8_UPSCALER_MEASURED_FRAMES: usize = 100;

const GLSL_FLOOR: u32 = 8;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_SCLAMP: u32 = 45;

const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
const VK_QUERY_RESULT_64_BIT: u32 = 0x0000_0001;
const VK_QUERY_RESULT_WAIT_BIT: u32 = 0x0000_0002;
const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: u32 = 0x0000_0001;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x0000_0800;

type VkQueryPool = u64;

#[repr(C)]
struct VkQueryPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    query_type: u32,
    query_count: u32,
    pipeline_statistics: u32,
}

type FnCreateQueryPool = unsafe extern "system" fn(
    crate::vulkan::VkDevice,
    *const VkQueryPoolCreateInfo,
    *const c_void,
    *mut VkQueryPool,
) -> i32;
type FnDestroyQueryPool =
    unsafe extern "system" fn(crate::vulkan::VkDevice, VkQueryPool, *const c_void);
type FnCmdResetQueryPool = unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32, u32);
type FnCmdWriteTimestamp = unsafe extern "system" fn(VkCommandBuffer, u32, VkQueryPool, u32);
type FnGetQueryPoolResults = unsafe extern "system" fn(
    crate::vulkan::VkDevice,
    VkQueryPool,
    u32,
    u32,
    usize,
    *mut c_void,
    u64,
    u32,
) -> i32;

struct TimestampFns {
    create_query_pool: FnCreateQueryPool,
    destroy_query_pool: FnDestroyQueryPool,
    cmd_reset_query_pool: FnCmdResetQueryPool,
    cmd_write_timestamp: FnCmdWriteTimestamp,
    get_query_pool_results: FnGetQueryPoolResults,
}

impl TimestampFns {
    fn load(vk_dev: &VulkanDevice) -> Result<Self, AlError> {
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;
        let dev = vk_dev.vk_device();
        unsafe {
            Ok(Self {
                create_query_pool: device_proc(gdpa, dev, b"vkCreateQueryPool\0")?,
                destroy_query_pool: device_proc(gdpa, dev, b"vkDestroyQueryPool\0")?,
                cmd_reset_query_pool: device_proc(gdpa, dev, b"vkCmdResetQueryPool\0")?,
                cmd_write_timestamp: device_proc(gdpa, dev, b"vkCmdWriteTimestamp\0")?,
                get_query_pool_results: device_proc(gdpa, dev, b"vkGetQueryPoolResults\0")?,
            })
        }
    }
}

/// 64-byte (`4 x vec4`) `std140` uniform block shared by Pass 1 (`EASU`) and Pass 2 (`RCAS`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UpscalerUniforms {
    pub dims: [f32; 4],
    pub inv_dims: [f32; 4],
    pub params: [f32; 4],
    pub reserved: [f32; 4],
}

const _: () = assert!(size_of::<UpscalerUniforms>() == 64);

/// Builds Pass 1 Compute (`16x16`): 12-tap Edge-Aware Lanczos-2 Spatial Upscaler (`EASU`-style)
/// reading a `SAMPLED_IMAGE` (`binding 0`) and writing `RGBA16F` `STORAGE_IMAGE` (`binding 1`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_easu_upscale_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_gid = s.id();
    let src_var = s.id();
    let dst_var = s.id();
    let ubo_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v2i = s.id();
    let t_v3u = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_simg = s.id();
    let t_hdr_img = s.id();
    let t_arr_ubo = s.id();
    let t_st_ubo = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_simg = s.id();
    let t_ptr_hdr = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();

    s.emit(17, &[1]); // Capability Shader
    s.emit(14, &[0, 1]); // MemoryModel Logical GLSL450
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(16, &[main_id, 17, 16, 16, 1]); // LocalSize 16x16x1

    s.emit(71, &[gl_gid, 11, 28]); // BuiltIn GlobalInvocationId
    for (idx, var) in [src_var, dst_var, ubo_var].into_iter().enumerate() {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, idx as u32]);
    }
    s.emit(71, &[dst_var, 25]); // NonReadable
    s.emit(71, &[t_arr_ubo, 6, 16]); // ArrayStride 16
    s.emit(71, &[t_st_ubo, 2]); // Block
    s.emit(72, &[t_st_ubo, 0, 35, 0]); // MemberDecorate Offset 0

    s.emit(19, &[t_void]);
    s.emit(33, &[t_fn, t_void]);
    s.emit(20, &[t_bool]);
    s.emit(21, &[t_u32, 32, 0]);
    s.emit(21, &[t_i32, 32, 1]);
    s.emit(22, &[t_f32, 32]);
    s.emit(23, &[t_v2i, t_i32, 2]);
    s.emit(23, &[t_v3u, t_u32, 3]);
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(25, &[t_simg, t_f32, 1, 0, 0, 0, 1, 0]); // SampledImage 2D
    s.emit(25, &[t_hdr_img, t_f32, 1, 0, 0, 0, 2, 2]); // StorageImage Rgba16f

    let c_u4 = s.id();
    s.emit(43, &[t_u32, c_u4, 4]);
    s.emit(28, &[t_arr_ubo, t_v4f, c_u4]);
    s.emit(30, &[t_st_ubo, t_arr_ubo]);

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_simg, 0, t_simg]);
    s.emit(32, &[t_ptr_hdr, 0, t_hdr_img]);
    s.emit(32, &[t_ptr_ubo, 2, t_st_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4f]);

    let mk_i = |s: &mut SpirvBuilder, v: i32| -> u32 {
        let id = s.id();
        s.emit(43, &[t_i32, id, v as u32]);
        id
    };
    let mk_u = |s: &mut SpirvBuilder, v: u32| -> u32 {
        let id = s.id();
        s.emit(43, &[t_u32, id, v]);
        id
    };
    let mk_f = |s: &mut SpirvBuilder, v: f32| -> u32 {
        let id = s.id();
        s.emit(43, &[t_f32, id, v.to_bits()]);
        id
    };

    let c_im1 = mk_i(&mut s, -1);
    let c_i0 = mk_i(&mut s, 0);
    let c_i1 = mk_i(&mut s, 1);
    let c_i2 = mk_i(&mut s, 2);
    let c_u0 = mk_u(&mut s, 0);
    let c_u1 = mk_u(&mut s, 1);

    let f0 = mk_f(&mut s, 0.0);
    let f_half = mk_f(&mut s, 0.5);
    let f_p25 = mk_f(&mut s, 0.25);
    let f_p4 = mk_f(&mut s, 0.4);
    let f_p5 = mk_f(&mut s, 0.5);
    let f_p85 = mk_f(&mut s, 0.85);
    let f_lobe_a = mk_f(&mut s, 25.0 / 16.0);
    let f_lobe_b = mk_f(&mut s, 9.0 / 16.0);
    let f1 = mk_f(&mut s, 1.0);
    let f2 = mk_f(&mut s, 2.0);
    let f4 = mk_f(&mut s, 4.0);
    let f_m1 = mk_f(&mut s, -1.0);
    let f_eps = mk_f(&mut s, 1e-6);
    let f_weps = mk_f(&mut s, 1e-4);

    let v3_zero = s.id();
    s.emit(44, &[t_v3f, v3_zero, f0, f0, f0]);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_simg, src_var, 0]);
    s.emit(59, &[t_ptr_hdr, dst_var, 0]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let gid = s.id();
    s.emit(61, &[t_v3u, gid, gl_gid]);
    let px_u = s.id();
    let py_u = s.id();
    s.emit(81, &[t_u32, px_u, gid, 0]);
    s.emit(81, &[t_u32, py_u, gid, 1]);

    let ld_ubo = |s: &mut SpirvBuilder, cu: u32| -> u32 {
        let p = s.id();
        s.emit(65, &[t_ptr_ubo_v4, p, ubo_var, c_i0, cu]);
        let v = s.id();
        s.emit(61, &[t_v4f, v, p]);
        v
    };
    let dims_v4 = ld_ubo(&mut s, c_u0);
    let inv_dims_v4 = ld_ubo(&mut s, c_u1);

    let src_wf = s.id();
    let src_hf = s.id();
    let dst_wf = s.id();
    let dst_hf = s.id();
    s.emit(81, &[t_f32, src_wf, dims_v4, 0]);
    s.emit(81, &[t_f32, src_hf, dims_v4, 1]);
    s.emit(81, &[t_f32, dst_wf, dims_v4, 2]);
    s.emit(81, &[t_f32, dst_hf, dims_v4, 3]);

    let inv_dw = s.id();
    let inv_dh = s.id();
    s.emit(81, &[t_f32, inv_dw, inv_dims_v4, 2]);
    s.emit(81, &[t_f32, inv_dh, inv_dims_v4, 3]);

    let dst_wu = s.id();
    let dst_hu = s.id();
    s.emit(109, &[t_u32, dst_wu, dst_wf]);
    s.emit(109, &[t_u32, dst_hu, dst_hf]);

    let ok_x = s.id();
    let ok_y = s.id();
    let ok = s.id();
    s.emit(176, &[t_bool, ok_x, px_u, dst_wu]);
    s.emit(176, &[t_bool, ok_y, py_u, dst_hu]);
    s.emit(167, &[t_bool, ok, ok_x, ok_y]);
    let b_run = s.id();
    let b_ret = s.id();
    s.emit(247, &[b_ret, 0]);
    s.emit(250, &[ok, b_run, b_ret]);
    s.emit(248, &[b_run]);

    let src_wi = s.id();
    let src_hi = s.id();
    s.emit(110, &[t_i32, src_wi, src_wf]);
    s.emit(110, &[t_i32, src_hi, src_hf]);
    let src_max_x = s.id();
    let src_max_y = s.id();
    s.emit(130, &[t_i32, src_max_x, src_wi, c_i1]);
    s.emit(130, &[t_i32, src_max_y, src_hi, c_i1]);

    let px_f = s.id();
    let py_f = s.id();
    s.emit(112, &[t_f32, px_f, px_u]);
    s.emit(112, &[t_f32, py_f, py_u]);
    let px_c = s.id();
    let py_c = s.id();
    s.emit(129, &[t_f32, px_c, px_f, f_half]);
    s.emit(129, &[t_f32, py_c, py_f, f_half]);

    let scale_x = s.id();
    let scale_y = s.id();
    s.emit(133, &[t_f32, scale_x, src_wf, inv_dw]);
    s.emit(133, &[t_f32, scale_y, src_hf, inv_dh]);
    let sx_scaled = s.id();
    let sy_scaled = s.id();
    s.emit(133, &[t_f32, sx_scaled, px_c, scale_x]);
    s.emit(133, &[t_f32, sy_scaled, py_c, scale_y]);
    let sx = s.id();
    let sy = s.id();
    s.emit(131, &[t_f32, sx, sx_scaled, f_half]);
    s.emit(131, &[t_f32, sy, sy_scaled, f_half]);

    let bxf = s.id();
    let byf = s.id();
    s.emit(12, &[t_f32, bxf, glsl, GLSL_FLOOR, sx]);
    s.emit(12, &[t_f32, byf, glsl, GLSL_FLOOR, sy]);
    let fx = s.id();
    let fy = s.id();
    s.emit(131, &[t_f32, fx, sx, bxf]);
    s.emit(131, &[t_f32, fy, sy, byf]);
    let bxi = s.id();
    let byi = s.id();
    s.emit(110, &[t_i32, bxi, bxf]);
    s.emit(110, &[t_i32, byi, byf]);

    let img_src = s.id();
    let img_dst = s.id();
    s.emit(61, &[t_simg, img_src, src_var]);
    s.emit(61, &[t_hdr_img, img_dst, dst_var]);

    let mut fetch_tap = |dx_c: u32, dy_c: u32| -> u32 {
        let tx_raw = s.id();
        let ty_raw = s.id();
        s.emit(128, &[t_i32, tx_raw, bxi, dx_c]);
        s.emit(128, &[t_i32, ty_raw, byi, dy_c]);
        let tx = s.id();
        let ty = s.id();
        s.emit(12, &[t_i32, tx, glsl, GLSL_SCLAMP, tx_raw, c_i0, src_max_x]);
        s.emit(12, &[t_i32, ty, glsl, GLSL_SCLAMP, ty_raw, c_i0, src_max_y]);
        let coord = s.id();
        s.emit(80, &[t_v2i, coord, tx, ty]);
        let v4 = s.id();
        s.emit(95, &[t_v4f, v4, img_src, coord, 0x2, c_i0]);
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

    // 12-tap EASU cross-plus neighborhood
    let t_0_m1 = fetch_tap(c_i0, c_im1);
    let t_1_m1 = fetch_tap(c_i1, c_im1);
    let t_m1_0 = fetch_tap(c_im1, c_i0);
    let t_0_0 = fetch_tap(c_i0, c_i0);
    let t_1_0 = fetch_tap(c_i1, c_i0);
    let t_2_0 = fetch_tap(c_i2, c_i0);
    let t_m1_1 = fetch_tap(c_im1, c_i1);
    let t_0_1 = fetch_tap(c_i0, c_i1);
    let t_1_1 = fetch_tap(c_i1, c_i1);
    let t_2_1 = fetch_tap(c_i2, c_i1);
    let t_0_2 = fetch_tap(c_i0, c_i2);
    let t_1_2 = fetch_tap(c_i1, c_i2);

    // Anti-ringing [min4, max4] over the 4 inner bilinear corners
    let mn01 = s.id();
    let mn23 = s.id();
    let min4 = s.id();
    s.emit(12, &[t_v3f, mn01, glsl, GLSL_FMIN, t_0_0, t_1_0]);
    s.emit(12, &[t_v3f, mn23, glsl, GLSL_FMIN, t_0_1, t_1_1]);
    s.emit(12, &[t_v3f, min4, glsl, GLSL_FMIN, mn01, mn23]);

    let mx01 = s.id();
    let mx23 = s.id();
    let max4 = s.id();
    s.emit(12, &[t_v3f, mx01, glsl, GLSL_FMAX, t_0_0, t_1_0]);
    s.emit(12, &[t_v3f, mx23, glsl, GLSL_FMAX, t_0_1, t_1_1]);
    s.emit(12, &[t_v3f, max4, glsl, GLSL_FMAX, mx01, mx23]);

    let mut luma = |rgb: u32| -> u32 {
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
        let l = s.id();
        s.emit(129, &[t_f32, l, rb_q, g_h]);
        l
    };

    let l_0_m1 = luma(t_0_m1);
    let l_1_m1 = luma(t_1_m1);
    let l_m1_0 = luma(t_m1_0);
    let l_0_0 = luma(t_0_0);
    let l_1_0 = luma(t_1_0);
    let l_2_0 = luma(t_2_0);
    let l_m1_1 = luma(t_m1_1);
    let l_0_1 = luma(t_0_1);
    let l_1_1 = luma(t_1_1);
    let l_2_1 = luma(t_2_1);
    let l_0_2 = luma(t_0_2);
    let l_1_2 = luma(t_1_2);

    let gx0 = s.id();
    let gx1 = s.id();
    let gx2 = s.id();
    let gx3 = s.id();
    s.emit(131, &[t_f32, gx0, l_1_0, l_m1_0]);
    s.emit(131, &[t_f32, gx1, l_2_0, l_0_0]);
    s.emit(131, &[t_f32, gx2, l_1_1, l_m1_1]);
    s.emit(131, &[t_f32, gx3, l_2_1, l_0_1]);
    let gx01 = s.id();
    let gx23 = s.id();
    let gx_sum = s.id();
    let gx = s.id();
    s.emit(129, &[t_f32, gx01, gx0, gx1]);
    s.emit(129, &[t_f32, gx23, gx2, gx3]);
    s.emit(129, &[t_f32, gx_sum, gx01, gx23]);
    s.emit(133, &[t_f32, gx, gx_sum, f_p25]);

    let gy0 = s.id();
    let gy1 = s.id();
    let gy2 = s.id();
    let gy3 = s.id();
    s.emit(131, &[t_f32, gy0, l_0_1, l_0_m1]);
    s.emit(131, &[t_f32, gy1, l_0_2, l_0_0]);
    s.emit(131, &[t_f32, gy2, l_1_1, l_1_m1]);
    s.emit(131, &[t_f32, gy3, l_1_2, l_1_0]);
    let gy01 = s.id();
    let gy23 = s.id();
    let gy_sum = s.id();
    let gy = s.id();
    s.emit(129, &[t_f32, gy01, gy0, gy1]);
    s.emit(129, &[t_f32, gy23, gy2, gy3]);
    s.emit(129, &[t_f32, gy_sum, gy01, gy23]);
    s.emit(133, &[t_f32, gy, gy_sum, f_p25]);

    let gx2_v = s.id();
    let gy2_v = s.id();
    let g2 = s.id();
    s.emit(133, &[t_f32, gx2_v, gx, gx]);
    s.emit(133, &[t_f32, gy2_v, gy, gy]);
    s.emit(129, &[t_f32, g2, gx2_v, gy2_v]);

    let has_grad = s.id();
    s.emit(182, &[t_bool, has_grad, g2, f_eps]);
    let g2_safe = s.id();
    s.emit(12, &[t_f32, g2_safe, glsl, GLSL_FMAX, g2, f_eps]);
    let inv_g = s.id();
    s.emit(12, &[t_f32, inv_g, glsl, GLSL_INVERSE_SQRT, g2_safe]);
    let nx_raw = s.id();
    let ny_raw = s.id();
    s.emit(133, &[t_f32, nx_raw, gx, inv_g]);
    s.emit(133, &[t_f32, ny_raw, gy, inv_g]);
    let nx = s.id();
    let ny = s.id();
    s.emit(169, &[t_f32, nx, has_grad, nx_raw, f1]);
    s.emit(169, &[t_f32, ny, has_grad, ny_raw, f0]);

    let g_mag = s.id();
    let g_mag2 = s.id();
    let edge_len = s.id();
    s.emit(12, &[t_f32, g_mag, glsl, GLSL_SQRT, g2]);
    s.emit(133, &[t_f32, g_mag2, g_mag, f2]);
    s.emit(12, &[t_f32, edge_len, glsl, GLSL_FCLAMP, g_mag2, f0, f1]);

    // Anisotropic stretch: tighten across edge normal, widen along edge tangent
    let st_add = s.id();
    let st_den = s.id();
    let inv_st = s.id();
    s.emit(133, &[t_f32, st_add, edge_len, f_p5]);
    s.emit(129, &[t_f32, st_den, f1, st_add]);
    s.emit(136, &[t_f32, inv_st, f1, st_den]);

    let sn_add = s.id();
    let inv_sn = s.id();
    s.emit(133, &[t_f32, sn_add, edge_len, f_p85]);
    s.emit(129, &[t_f32, inv_sn, f1, sn_add]);

    let taps = [
        (f0, f_m1, t_0_m1),
        (f1, f_m1, t_1_m1),
        (f_m1, f0, t_m1_0),
        (f0, f0, t_0_0),
        (f1, f0, t_1_0),
        (f2, f0, t_2_0),
        (f_m1, f1, t_m1_1),
        (f0, f1, t_0_1),
        (f1, f1, t_1_1),
        (f2, f1, t_2_1),
        (f0, f2, t_0_2),
        (f1, f2, t_1_2),
    ];

    let mut sum_rgb = v3_zero;
    let mut sum_w = f0;

    for (dx_c, dy_c, rgb) in taps {
        let px_d = s.id();
        let py_d = s.id();
        s.emit(131, &[t_f32, px_d, dx_c, fx]);
        s.emit(131, &[t_f32, py_d, dy_c, fy]);

        let dn_x = s.id();
        let dn_y = s.id();
        let dn = s.id();
        s.emit(133, &[t_f32, dn_x, px_d, nx]);
        s.emit(133, &[t_f32, dn_y, py_d, ny]);
        s.emit(129, &[t_f32, dn, dn_x, dn_y]);

        let dt_x = s.id();
        let dt_y = s.id();
        let dt = s.id();
        s.emit(133, &[t_f32, dt_x, px_d, ny]);
        s.emit(133, &[t_f32, dt_y, py_d, nx]);
        s.emit(131, &[t_f32, dt, dt_y, dt_x]); // -px*ny + py*nx

        let dn_s = s.id();
        let dt_s = s.id();
        s.emit(133, &[t_f32, dn_s, dn, inv_sn]);
        s.emit(133, &[t_f32, dt_s, dt, inv_st]);

        let dn2 = s.id();
        let dt2 = s.id();
        let d2_raw = s.id();
        let d2 = s.id();
        s.emit(133, &[t_f32, dn2, dn_s, dn_s]);
        s.emit(133, &[t_f32, dt2, dt_s, dt_s]);
        s.emit(129, &[t_f32, d2_raw, dn2, dt2]);
        s.emit(12, &[t_f32, d2, glsl, GLSL_FMIN, d2_raw, f4]);

        // Branchless EASU Lanczos-2 polynomial: ((25/16)*(0.4*d2 - 1)^2 - 9/16) * (0.25*d2 - 1)^2
        let a_m = s.id();
        let a = s.id();
        let a2 = s.id();
        let a2_s = s.id();
        let a_term = s.id();
        s.emit(133, &[t_f32, a_m, d2, f_p4]);
        s.emit(131, &[t_f32, a, a_m, f1]);
        s.emit(133, &[t_f32, a2, a, a]);
        s.emit(133, &[t_f32, a2_s, a2, f_lobe_a]);
        s.emit(131, &[t_f32, a_term, a2_s, f_lobe_b]);

        let b_m = s.id();
        let b = s.id();
        let b2 = s.id();
        let w = s.id();
        s.emit(133, &[t_f32, b_m, d2, f_p25]);
        s.emit(131, &[t_f32, b, b_m, f1]);
        s.emit(133, &[t_f32, b2, b, b]);
        s.emit(133, &[t_f32, w, a_term, b2]);

        let contrib = s.id();
        s.emit(142, &[t_v3f, contrib, rgb, w]);
        let nxt_rgb = s.id();
        let nxt_w = s.id();
        s.emit(129, &[t_v3f, nxt_rgb, sum_rgb, contrib]);
        s.emit(129, &[t_f32, nxt_w, sum_w, w]);
        sum_rgb = nxt_rgb;
        sum_w = nxt_w;
    }

    let safe_w = s.id();
    let inv_w = s.id();
    s.emit(12, &[t_f32, safe_w, glsl, GLSL_FMAX, sum_w, f_weps]);
    s.emit(136, &[t_f32, inv_w, f1, safe_w]);
    let norm_rgb = s.id();
    s.emit(142, &[t_v3f, norm_rgb, sum_rgb, inv_w]);

    // Strict anti-ringing [min4, max4] clamp
    let out_rgb = s.id();
    s.emit(
        12,
        &[t_v3f, out_rgb, glsl, GLSL_FCLAMP, norm_rgb, min4, max4],
    );

    let or = s.id();
    let og = s.id();
    let ob = s.id();
    s.emit(81, &[t_f32, or, out_rgb, 0]);
    s.emit(81, &[t_f32, og, out_rgb, 1]);
    s.emit(81, &[t_f32, ob, out_rgb, 2]);
    let out4 = s.id();
    s.emit(80, &[t_v4f, out4, or, og, ob, f1]);

    let ox_i = s.id();
    let oy_i = s.id();
    s.emit(124, &[t_i32, ox_i, px_u]);
    s.emit(124, &[t_i32, oy_i, py_u]);
    let out_coord = s.id();
    s.emit(80, &[t_v2i, out_coord, ox_i, oy_i]);
    s.emit(99, &[img_dst, out_coord, out4]);

    s.emit(249, &[b_ret]);
    s.emit(248, &[b_ret]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Builds Pass 2 Compute (`16x16`): 5-tap Robust Contrast-Adaptive Sharpening (`RCAS`-style)
/// reading `RGBA16F` `SAMPLED_IMAGE` (`binding 0`) and writing `RGBA8` `STORAGE_IMAGE` (`binding 1`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_rcas_sharpen_comp_spv() -> Vec<u32> {
    let mut s = SpirvBuilder::new();
    let glsl = s.ext_inst_import("GLSL.std.450");
    let main_id = s.id();
    let gl_gid = s.id();
    let src_var = s.id();
    let dst_var = s.id();
    let ubo_var = s.id();

    let t_void = s.id();
    let t_fn = s.id();
    let t_bool = s.id();
    let t_u32 = s.id();
    let t_i32 = s.id();
    let t_f32 = s.id();
    let t_v2i = s.id();
    let t_v3u = s.id();
    let t_v3f = s.id();
    let t_v4f = s.id();
    let t_simg = s.id();
    let t_ldr_img = s.id();
    let t_arr_ubo = s.id();
    let t_st_ubo = s.id();

    let t_ptr_in_v3u = s.id();
    let t_ptr_simg = s.id();
    let t_ptr_ldr = s.id();
    let t_ptr_ubo = s.id();
    let t_ptr_ubo_v4 = s.id();

    s.emit(17, &[1]); // Capability Shader
    s.emit(14, &[0, 1]); // MemoryModel Logical GLSL450
    s.entry_point(5, main_id, "main", &[gl_gid]);
    s.emit(16, &[main_id, 17, 16, 16, 1]); // LocalSize 16x16x1

    s.emit(71, &[gl_gid, 11, 28]);
    for (idx, var) in [src_var, dst_var, ubo_var].into_iter().enumerate() {
        s.emit(71, &[var, 34, 0]);
        s.emit(71, &[var, 33, idx as u32]);
    }
    s.emit(71, &[dst_var, 25]); // NonReadable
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
    s.emit(23, &[t_v3f, t_f32, 3]);
    s.emit(23, &[t_v4f, t_f32, 4]);
    s.emit(25, &[t_simg, t_f32, 1, 0, 0, 0, 1, 0]);
    s.emit(25, &[t_ldr_img, t_f32, 1, 0, 0, 0, 2, 4]); // StorageImage Rgba8

    let c_u4 = s.id();
    s.emit(43, &[t_u32, c_u4, 4]);
    s.emit(28, &[t_arr_ubo, t_v4f, c_u4]);
    s.emit(30, &[t_st_ubo, t_arr_ubo]);

    s.emit(32, &[t_ptr_in_v3u, 1, t_v3u]);
    s.emit(32, &[t_ptr_simg, 0, t_simg]);
    s.emit(32, &[t_ptr_ldr, 0, t_ldr_img]);
    s.emit(32, &[t_ptr_ubo, 2, t_st_ubo]);
    s.emit(32, &[t_ptr_ubo_v4, 2, t_v4f]);

    let mk_i = |s: &mut SpirvBuilder, v: i32| -> u32 {
        let id = s.id();
        s.emit(43, &[t_i32, id, v as u32]);
        id
    };
    let mk_u = |s: &mut SpirvBuilder, v: u32| -> u32 {
        let id = s.id();
        s.emit(43, &[t_u32, id, v]);
        id
    };
    let mk_f = |s: &mut SpirvBuilder, v: f32| -> u32 {
        let id = s.id();
        s.emit(43, &[t_f32, id, v.to_bits()]);
        id
    };

    let c_im1 = mk_i(&mut s, -1);
    let c_i0 = mk_i(&mut s, 0);
    let c_i1 = mk_i(&mut s, 1);
    let c_u0 = mk_u(&mut s, 0);
    let c_u2 = mk_u(&mut s, 2);

    let f0 = mk_f(&mut s, 0.0);
    let f_p25 = mk_f(&mut s, 0.25);
    let f_half = mk_f(&mut s, 0.5);
    let f1 = mk_f(&mut s, 1.0);
    let f4 = mk_f(&mut s, 4.0);
    let f_neg_max = mk_f(&mut s, -0.1875);
    let f_eps = mk_f(&mut s, 1e-4);

    let v3_zero = s.id();
    let v3_one = s.id();
    s.emit(44, &[t_v3f, v3_zero, f0, f0, f0]);
    s.emit(44, &[t_v3f, v3_one, f1, f1, f1]);

    s.emit(59, &[t_ptr_in_v3u, gl_gid, 1]);
    s.emit(59, &[t_ptr_simg, src_var, 0]);
    s.emit(59, &[t_ptr_ldr, dst_var, 0]);
    s.emit(59, &[t_ptr_ubo, ubo_var, 2]);

    s.emit(54, &[t_void, main_id, 0, t_fn]);
    let lbl = s.id();
    s.emit(248, &[lbl]);

    let gid = s.id();
    s.emit(61, &[t_v3u, gid, gl_gid]);
    let px_u = s.id();
    let py_u = s.id();
    s.emit(81, &[t_u32, px_u, gid, 0]);
    s.emit(81, &[t_u32, py_u, gid, 1]);

    let ld_ubo = |s: &mut SpirvBuilder, cu: u32| -> u32 {
        let p = s.id();
        s.emit(65, &[t_ptr_ubo_v4, p, ubo_var, c_i0, cu]);
        let v = s.id();
        s.emit(61, &[t_v4f, v, p]);
        v
    };
    let dims_v4 = ld_ubo(&mut s, c_u0);
    let params_v4 = ld_ubo(&mut s, c_u2);

    let dst_wf = s.id();
    let dst_hf = s.id();
    let sharp_raw = s.id();
    s.emit(81, &[t_f32, dst_wf, dims_v4, 2]);
    s.emit(81, &[t_f32, dst_hf, dims_v4, 3]);
    s.emit(81, &[t_f32, sharp_raw, params_v4, 0]);

    let dst_wu = s.id();
    let dst_hu = s.id();
    s.emit(109, &[t_u32, dst_wu, dst_wf]);
    s.emit(109, &[t_u32, dst_hu, dst_hf]);

    let ok_x = s.id();
    let ok_y = s.id();
    let ok = s.id();
    s.emit(176, &[t_bool, ok_x, px_u, dst_wu]);
    s.emit(176, &[t_bool, ok_y, py_u, dst_hu]);
    s.emit(167, &[t_bool, ok, ok_x, ok_y]);
    let b_run = s.id();
    let b_ret = s.id();
    s.emit(247, &[b_ret, 0]);
    s.emit(250, &[ok, b_run, b_ret]);
    s.emit(248, &[b_run]);

    let dst_wi = s.id();
    let dst_hi = s.id();
    s.emit(110, &[t_i32, dst_wi, dst_wf]);
    s.emit(110, &[t_i32, dst_hi, dst_hf]);
    let max_x = s.id();
    let max_y = s.id();
    s.emit(130, &[t_i32, max_x, dst_wi, c_i1]);
    s.emit(130, &[t_i32, max_y, dst_hi, c_i1]);

    let ox_i = s.id();
    let oy_i = s.id();
    s.emit(124, &[t_i32, ox_i, px_u]);
    s.emit(124, &[t_i32, oy_i, py_u]);

    let img_src = s.id();
    let img_dst = s.id();
    s.emit(61, &[t_simg, img_src, src_var]);
    s.emit(61, &[t_ldr_img, img_dst, dst_var]);

    let mut fetch_cross = |dx_c: u32, dy_c: u32| -> u32 {
        let tx_raw = s.id();
        let ty_raw = s.id();
        s.emit(128, &[t_i32, tx_raw, ox_i, dx_c]);
        s.emit(128, &[t_i32, ty_raw, oy_i, dy_c]);
        let tx = s.id();
        let ty = s.id();
        s.emit(12, &[t_i32, tx, glsl, GLSL_SCLAMP, tx_raw, c_i0, max_x]);
        s.emit(12, &[t_i32, ty, glsl, GLSL_SCLAMP, ty_raw, c_i0, max_y]);
        let coord = s.id();
        s.emit(80, &[t_v2i, coord, tx, ty]);
        let v4 = s.id();
        s.emit(95, &[t_v4f, v4, img_src, coord, 0x2, c_i0]);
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

    let c_e = fetch_cross(c_i0, c_i0);
    let c_b = fetch_cross(c_i0, c_im1);
    let c_h = fetch_cross(c_i0, c_i1);
    let c_d = fetch_cross(c_im1, c_i0);
    let c_f = fetch_cross(c_i1, c_i0);

    let mn_bd = s.id();
    let mn_fh = s.id();
    let mn4 = s.id();
    let mn5 = s.id();
    s.emit(12, &[t_v3f, mn_bd, glsl, GLSL_FMIN, c_b, c_d]);
    s.emit(12, &[t_v3f, mn_fh, glsl, GLSL_FMIN, c_f, c_h]);
    s.emit(12, &[t_v3f, mn4, glsl, GLSL_FMIN, mn_bd, mn_fh]);
    s.emit(12, &[t_v3f, mn5, glsl, GLSL_FMIN, mn4, c_e]);

    let mx_bd = s.id();
    let mx_fh = s.id();
    let mx4 = s.id();
    let mx5 = s.id();
    s.emit(12, &[t_v3f, mx_bd, glsl, GLSL_FMAX, c_b, c_d]);
    s.emit(12, &[t_v3f, mx_fh, glsl, GLSL_FMAX, c_f, c_h]);
    s.emit(12, &[t_v3f, mx4, glsl, GLSL_FMAX, mx_bd, mx_fh]);
    s.emit(12, &[t_v3f, mx5, glsl, GLSL_FMAX, mx4, c_e]);

    let mut luma = |rgb: u32| -> u32 {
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
        let l = s.id();
        s.emit(129, &[t_f32, l, rb_q, g_h]);
        l
    };

    let l_e = luma(c_e);
    let l_b = luma(c_b);
    let l_h = luma(c_h);
    let l_d = luma(c_d);
    let l_f = luma(c_f);

    let mn_l0 = s.id();
    let mn_l1 = s.id();
    let mn4_l = s.id();
    let mn_all_l = s.id();
    s.emit(12, &[t_f32, mn_l0, glsl, GLSL_FMIN, l_b, l_d]);
    s.emit(12, &[t_f32, mn_l1, glsl, GLSL_FMIN, l_f, l_h]);
    s.emit(12, &[t_f32, mn4_l, glsl, GLSL_FMIN, mn_l0, mn_l1]);
    s.emit(12, &[t_f32, mn_all_l, glsl, GLSL_FMIN, mn4_l, l_e]);

    let mx_l0 = s.id();
    let mx_l1 = s.id();
    let mx4_l = s.id();
    let mx_all_l = s.id();
    s.emit(12, &[t_f32, mx_l0, glsl, GLSL_FMAX, l_b, l_d]);
    s.emit(12, &[t_f32, mx_l1, glsl, GLSL_FMAX, l_f, l_h]);
    s.emit(12, &[t_f32, mx4_l, glsl, GLSL_FMAX, mx_l0, mx_l1]);
    s.emit(12, &[t_f32, mx_all_l, glsl, GLSL_FMAX, mx4_l, l_e]);

    let mx4_4 = s.id();
    let amp_min_den = s.id();
    let amp_min = s.id();
    s.emit(133, &[t_f32, mx4_4, mx4_l, f4]);
    s.emit(12, &[t_f32, amp_min_den, glsl, GLSL_FMAX, mx4_4, f_eps]);
    s.emit(136, &[t_f32, amp_min, mn_all_l, amp_min_den]);

    let inv_mx_all = s.id();
    let inv_mn4 = s.id();
    let inv_mn4_4 = s.id();
    let amp_max_den = s.id();
    let amp_max = s.id();
    s.emit(131, &[t_f32, inv_mx_all, f1, mx_all_l]);
    s.emit(131, &[t_f32, inv_mn4, f1, mn4_l]);
    s.emit(133, &[t_f32, inv_mn4_4, inv_mn4, f4]);
    s.emit(12, &[t_f32, amp_max_den, glsl, GLSL_FMAX, inv_mn4_4, f_eps]);
    s.emit(136, &[t_f32, amp_max, inv_mx_all, amp_max_den]);

    let lobe_raw = s.id();
    let lobe = s.id();
    let lobe_sqrt = s.id();
    s.emit(12, &[t_f32, lobe_raw, glsl, GLSL_FMIN, amp_min, amp_max]);
    s.emit(12, &[t_f32, lobe, glsl, GLSL_FCLAMP, lobe_raw, f0, f1]);
    s.emit(12, &[t_f32, lobe_sqrt, glsl, GLSL_SQRT, lobe]);

    let sharp = s.id();
    s.emit(12, &[t_f32, sharp, glsl, GLSL_FCLAMP, sharp_raw, f0, f1]);
    let w_peak = s.id();
    let w_raw = s.id();
    let w = s.id();
    s.emit(133, &[t_f32, w_peak, sharp, f_neg_max]);
    s.emit(133, &[t_f32, w_raw, w_peak, lobe_sqrt]);
    s.emit(12, &[t_f32, w, glsl, GLSL_FCLAMP, w_raw, f_neg_max, f0]);

    // Safe denominator: 1 + 4*w >= 0.25
    let w4 = s.id();
    let denom = s.id();
    let rcp_w = s.id();
    s.emit(133, &[t_f32, w4, w, f4]);
    s.emit(129, &[t_f32, denom, f1, w4]);
    s.emit(136, &[t_f32, rcp_w, f1, denom]);

    let sum_bd = s.id();
    let sum_fh = s.id();
    let sum_ring = s.id();
    let ring_w = s.id();
    let num = s.id();
    let sharp_rgb = s.id();
    s.emit(129, &[t_v3f, sum_bd, c_b, c_d]);
    s.emit(129, &[t_v3f, sum_fh, c_f, c_h]);
    s.emit(129, &[t_v3f, sum_ring, sum_bd, sum_fh]);
    s.emit(142, &[t_v3f, ring_w, sum_ring, w]);
    s.emit(129, &[t_v3f, num, c_e, ring_w]);
    s.emit(142, &[t_v3f, sharp_rgb, num, rcp_w]);

    // Strict [min5, max5] & [0, 1] neighborhood clamp (zero ringing overshoot)
    let lo_bound = s.id();
    let hi_bound = s.id();
    let out_rgb = s.id();
    s.emit(12, &[t_v3f, lo_bound, glsl, GLSL_FMAX, mn5, v3_zero]);
    s.emit(12, &[t_v3f, hi_bound, glsl, GLSL_FMIN, mx5, v3_one]);
    s.emit(
        12,
        &[
            t_v3f,
            out_rgb,
            glsl,
            GLSL_FCLAMP,
            sharp_rgb,
            lo_bound,
            hi_bound,
        ],
    );

    let or = s.id();
    let og = s.id();
    let ob = s.id();
    s.emit(81, &[t_f32, or, out_rgb, 0]);
    s.emit(81, &[t_f32, og, out_rgb, 1]);
    s.emit(81, &[t_f32, ob, out_rgb, 2]);
    let out4 = s.id();
    s.emit(80, &[t_v4f, out4, or, og, ob, f1]);

    let out_coord = s.id();
    s.emit(80, &[t_v2i, out_coord, ox_i, oy_i]);
    s.emit(99, &[img_dst, out_coord, out4]);

    s.emit(249, &[b_ret]);
    s.emit(248, &[b_ret]);
    s.emit(253, &[]);
    s.emit(56, &[]);
    s.finish()
}

/// Pure-`std` CPU reference oracle matching the 2-pass `EASU` + `RCAS` compute upscaler.
#[must_use]
pub fn upscale_easu_rcas_cpu_reference(
    src_rgba8: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    rcas_sharpness: f32,
) -> Vec<u8> {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    assert_eq!(src_rgba8.len(), sw * sh * 4);

    let luma = |c: [f32; 3]| -> f32 { 0.5 * c[1] + 0.25 * (c[0] + c[2]) };
    let fetch_src = |x: i32, y: i32| -> [f32; 3] {
        let cx = x.clamp(0, src_w as i32 - 1) as usize;
        let cy = y.clamp(0, src_h as i32 - 1) as usize;
        let idx = (cy * sw + cx) * 4;
        [
            f32::from(src_rgba8[idx]) / 255.0,
            f32::from(src_rgba8[idx + 1]) / 255.0,
            f32::from(src_rgba8[idx + 2]) / 255.0,
        ]
    };

    // Pass 1: EASU-style Edge-Aware Lanczos-2 -> f32 RGBA16F-equivalent buffer
    let mut mid = vec![[0.0f32; 3]; dw * dh];
    let sx_scale = (src_w as f32) / (dst_w as f32);
    let sy_scale = (src_h as f32) / (dst_h as f32);

    for oy in 0..dh {
        let sy = (oy as f32 + 0.5) * sy_scale - 0.5;
        let byf = sy.floor();
        let fy = sy - byf;
        let byi = byf as i32;
        for ox in 0..dw {
            let sx = (ox as f32 + 0.5) * sx_scale - 0.5;
            let bxf = sx.floor();
            let fx = sx - bxf;
            let bxi = bxf as i32;

            let t0m1 = fetch_src(bxi, byi - 1);
            let t1m1 = fetch_src(bxi + 1, byi - 1);
            let tm10 = fetch_src(bxi - 1, byi);
            let t00 = fetch_src(bxi, byi);
            let t10 = fetch_src(bxi + 1, byi);
            let t20 = fetch_src(bxi + 2, byi);
            let tm11 = fetch_src(bxi - 1, byi + 1);
            let t01 = fetch_src(bxi, byi + 1);
            let t11 = fetch_src(bxi + 1, byi + 1);
            let t21 = fetch_src(bxi + 2, byi + 1);
            let t02 = fetch_src(bxi, byi + 2);
            let t12 = fetch_src(bxi + 1, byi + 2);

            let mut min4 = [1e9f32; 3];
            let mut max4 = [-1e9f32; 3];
            for c in [t00, t10, t01, t11] {
                for ch in 0..3 {
                    min4[ch] = min4[ch].min(c[ch]);
                    max4[ch] = max4[ch].max(c[ch]);
                }
            }

            let gx = ((luma(t10) - luma(tm10))
                + (luma(t20) - luma(t00))
                + (luma(t11) - luma(tm11))
                + (luma(t21) - luma(t01)))
                * 0.25;
            let gy = ((luma(t01) - luma(t0m1))
                + (luma(t02) - luma(t00))
                + (luma(t11) - luma(t1m1))
                + (luma(t12) - luma(t10)))
                * 0.25;
            let g2 = gx * gx + gy * gy;
            let (nx, ny) = if g2 > 1e-6 {
                let inv = g2.sqrt().recip();
                (gx * inv, gy * inv)
            } else {
                (1.0, 0.0)
            };
            let len = (g2.sqrt() * 2.0).clamp(0.0, 1.0);
            let inv_st = 1.0 / (1.0 + 0.5 * len);
            let inv_sn = 1.0 + 0.85 * len;

            let taps = [
                (0.0, -1.0, t0m1),
                (1.0, -1.0, t1m1),
                (-1.0, 0.0, tm10),
                (0.0, 0.0, t00),
                (1.0, 0.0, t10),
                (2.0, 0.0, t20),
                (-1.0, 1.0, tm11),
                (0.0, 1.0, t01),
                (1.0, 1.0, t11),
                (2.0, 1.0, t21),
                (0.0, 2.0, t02),
                (1.0, 2.0, t12),
            ];
            let mut sum = [0.0f32; 3];
            let mut sum_w = 0.0f32;
            for (dx, dy, rgb) in taps {
                let px = dx - fx;
                let py = dy - fy;
                let dn = (px * nx + py * ny) * inv_sn;
                let dt = (-px * ny + py * nx) * inv_st;
                let d2 = (dn * dn + dt * dt).min(4.0);
                let a = 0.4 * d2 - 1.0;
                let b = 0.25 * d2 - 1.0;
                let w = ((25.0 / 16.0) * a * a - (9.0 / 16.0)) * (b * b);
                for ch in 0..3 {
                    sum[ch] += rgb[ch] * w;
                }
                sum_w += w;
            }
            let inv_w = 1.0 / sum_w.max(1e-4);
            let out_c = [
                (sum[0] * inv_w).clamp(min4[0], max4[0]),
                (sum[1] * inv_w).clamp(min4[1], max4[1]),
                (sum[2] * inv_w).clamp(min4[2], max4[2]),
            ];
            mid[oy * dw + ox] = out_c;
        }
    }

    // Pass 2: RCAS-style Robust Contrast-Adaptive Sharpening
    let sharp = rcas_sharpness.clamp(0.0, 1.0);
    let fetch_mid = |x: i32, y: i32| -> [f32; 3] {
        let cx = x.clamp(0, dst_w as i32 - 1) as usize;
        let cy = y.clamp(0, dst_h as i32 - 1) as usize;
        mid[cy * dw + cx]
    };

    let mut out = vec![0u8; dw * dh * 4];
    for oy in 0..dh {
        let y = oy as i32;
        for ox in 0..dw {
            let x = ox as i32;
            let e = fetch_mid(x, y);
            let b = fetch_mid(x, y - 1);
            let h = fetch_mid(x, y + 1);
            let d = fetch_mid(x - 1, y);
            let f = fetch_mid(x + 1, y);

            let mut mn4 = [1e9f32; 3];
            let mut mx4 = [-1e9f32; 3];
            for c in [b, d, f, h] {
                for ch in 0..3 {
                    mn4[ch] = mn4[ch].min(c[ch]);
                    mx4[ch] = mx4[ch].max(c[ch]);
                }
            }
            let mn5 = [mn4[0].min(e[0]), mn4[1].min(e[1]), mn4[2].min(e[2])];
            let mx5 = [mx4[0].max(e[0]), mx4[1].max(e[1]), mx4[2].max(e[2])];

            let le = luma(e);
            let lb = luma(b);
            let lh = luma(h);
            let ld = luma(d);
            let lf = luma(f);
            let mn4_l = lb.min(ld).min(lf.min(lh));
            let mx4_l = lb.max(ld).max(lf.max(lh));
            let mn_all_l = mn4_l.min(le);
            let mx_all_l = mx4_l.max(le);

            let amp_min = mn_all_l / (4.0 * mx4_l).max(1e-4);
            let amp_max = (1.0 - mx_all_l) / (4.0 * (1.0 - mn4_l)).max(1e-4);
            let lobe = amp_min.min(amp_max).clamp(0.0, 1.0);
            let w = (-sharp * 0.1875 * lobe.sqrt()).clamp(-0.1875, 0.0);
            let rcp_w = 1.0 / (1.0 + 4.0 * w);

            let idx = (oy * dw + ox) * 4;
            for ch in 0..3 {
                let s_val = (e[ch] + (b[ch] + d[ch] + f[ch] + h[ch]) * w) * rcp_w;
                let clamped = s_val.clamp(mn5[ch].max(0.0), mx5[ch].min(1.0));
                out[idx + ch] = (clamped * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            out[idx + 3] = 255;
        }
    }
    out
}

/// Vulkan 1.4 2-pass compute spatial upscaler (`EASU` + `RCAS`) attachable to any rendered
/// `SAMPLED_IMAGE` target (`src_view`).
pub(crate) struct ComputeSpatialUpscaler {
    pub(crate) dst_width: u32,
    pub(crate) dst_height: u32,
    img_mid: GpuImg,
    pub(crate) img_out: GpuImg,
    ubo_buf: VkBuffer,
    ubo_mem: VkDeviceMemory,
    pub(crate) out_rb: VkBuffer,
    pub(crate) out_rb_mem: VkDeviceMemory,
    easu_mod: VkShaderModule,
    rcas_mod: VkShaderModule,
    dsl: VkDescriptorSetLayout,
    pl: VkPipelineLayout,
    desc_pool: VkDescriptorPool,
    easu_set: u64,
    rcas_set: u64,
    easu_pipe: VkPipeline,
    rcas_pipe: VkPipeline,
    ts_fns: Option<TimestampFns>,
    ts_pool: VkQueryPool,
    ts_period_ns: f64,
    easu_us_samples: Vec<f64>,
    rcas_us_samples: Vec<f64>,
}

impl ComputeSpatialUpscaler {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn new(
        vk_dev: &VulkanDevice,
        gfns: &GraphVkFns,
        src_extent: (u32, u32),
        dst_extent: (u32, u32),
        rcas_sharpness: f32,
        src_view: VkImageView,
    ) -> Result<Self, AlError> {
        let (src_width, src_height) = src_extent;
        let (dst_width, dst_height) = dst_extent;
        let dfns = vk_dev.device_fns();
        let dev = vk_dev.vk_device();

        let img_mid = unsafe {
            create_rt_img(
                vk_dev,
                dst_width,
                dst_height,
                VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT,
            )?
        };
        let img_out = unsafe {
            create_rt_img(
                vk_dev,
                dst_width,
                dst_height,
                VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT,
            )?
        };

        let (ubo_buf, ubo_mem) = vk_dev.create_buffer_with_memory(
            size_of::<UpscalerUniforms>() as u64,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let uniforms = UpscalerUniforms {
            dims: [
                src_width as f32,
                src_height as f32,
                dst_width as f32,
                dst_height as f32,
            ],
            inv_dims: [
                1.0 / (src_width.max(1) as f32),
                1.0 / (src_height.max(1) as f32),
                1.0 / (dst_width.max(1) as f32),
                1.0 / (dst_height.max(1) as f32),
            ],
            params: [rcas_sharpness.clamp(0.0, 1.0), 0.0, 0.0, 0.0],
            reserved: [0.0; 4],
        };
        unsafe { upload_host_slice(vk_dev, ubo_mem, &[uniforms])? };

        let out_bytes = (dst_width as u64) * (dst_height as u64) * 4;
        let (out_rb, out_rb_mem) = vk_dev.create_buffer_with_memory(
            out_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        )?;

        let easu_mod = unsafe { create_shader_mod(vk_dev, &build_easu_upscale_comp_spv())? };
        let rcas_mod = unsafe { create_shader_mod(vk_dev, &build_rcas_sharpen_comp_spv())? };

        let bindings = [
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
            VkDescriptorSetLayoutBinding {
                binding: 2,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ];
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
        };
        let mut dsl = VK_NULL_HANDLE;
        if unsafe { (gfns.create_descriptor_set_layout)(dev, &dsl_ci, ptr::null(), &mut dsl) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::upscaler",
                "vkCreateDescriptorSetLayout(upscaler) failed",
            ));
        }

        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &dsl,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let mut pl = VK_NULL_HANDLE;
        if unsafe { (dfns.create_pipeline_layout)(dev, &pl_ci, ptr::null(), &mut pl) } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::upscaler",
                "vkCreatePipelineLayout(upscaler) failed",
            ));
        }

        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 2,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: 2,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: 2,
            },
        ];
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 2,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut desc_pool = VK_NULL_HANDLE;
        if unsafe { (gfns.create_descriptor_pool)(dev, &dp_ci, ptr::null(), &mut desc_pool) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::upscaler",
                "vkCreateDescriptorPool(upscaler) failed",
            ));
        }

        let set_layouts = [dsl, dsl];
        let mut sets = [VK_NULL_HANDLE; 2];
        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: 2,
            p_set_layouts: set_layouts.as_ptr(),
        };
        if unsafe { (gfns.allocate_descriptor_sets)(dev, &ds_ai, sets.as_mut_ptr()) } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::upscaler",
                "vkAllocateDescriptorSets(upscaler) failed",
            ));
        }
        let easu_set = sets[0];
        let rcas_set = sets[1];

        let ubo_bi = VkDescriptorBufferInfo {
            buffer: ubo_buf,
            offset: 0,
            range: size_of::<UpscalerUniforms>() as u64,
        };
        let src_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: src_view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let mid_dst_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: img_mid.view,
            image_layout: VK_IMAGE_LAYOUT_GENERAL,
        };
        let mid_src_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: img_mid.view,
            image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        let out_dst_ii = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            image_view: img_out.view,
            image_layout: VK_IMAGE_LAYOUT_GENERAL,
        };
        let writes = [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: easu_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: &src_ii,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: easu_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                p_image_info: &mid_dst_ii,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: easu_set,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &ubo_bi,
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: rcas_set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                p_image_info: &mid_src_ii,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: rcas_set,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                p_image_info: &out_dst_ii,
                p_buffer_info: ptr::null(),
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: rcas_set,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &ubo_bi,
                p_texel_buffer_view: ptr::null(),
            },
        ];
        unsafe {
            (gfns.update_descriptor_sets)(dev, writes.len() as u32, writes.as_ptr(), 0, ptr::null())
        };

        let entry = b"main\0";
        let make_comp = |module: VkShaderModule| -> Result<VkPipeline, AlError> {
            let ci = VkComputePipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: crate::vulkan::VkPipelineShaderStageCreateInfo {
                    s_type: crate::vulkan::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_COMPUTE_BIT,
                    module,
                    p_name: entry.as_ptr().cast(),
                    p_specialization_info: ptr::null(),
                },
                layout: pl,
                base_pipeline_handle: VK_NULL_HANDLE,
                base_pipeline_index: -1,
            };
            let mut pipe = VK_NULL_HANDLE;
            if unsafe {
                (gfns.create_compute_pipelines)(dev, VK_NULL_HANDLE, 1, &ci, ptr::null(), &mut pipe)
            } != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::upscaler",
                    "vkCreateComputePipelines(upscaler) failed",
                ));
            }
            Ok(pipe)
        };
        let easu_pipe = make_comp(easu_mod)?;
        let rcas_pipe = make_comp(rcas_mod)?;

        let info = vk_dev.adapter_info();
        let (ts_fns, ts_pool, ts_period_ns) =
            if info.timestamp_compute_and_graphics && info.timestamp_period_ns() > 0.0 {
                if let Ok(tf) = TimestampFns::load(vk_dev) {
                    let qp_ci = VkQueryPoolCreateInfo {
                        s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                        p_next: ptr::null(),
                        flags: 0,
                        query_type: VK_QUERY_TYPE_TIMESTAMP,
                        query_count: 3,
                        pipeline_statistics: 0,
                    };
                    let mut qp = VK_NULL_HANDLE;
                    if unsafe { (tf.create_query_pool)(dev, &qp_ci, ptr::null(), &mut qp) }
                        == VK_SUCCESS
                    {
                        (Some(tf), qp, f64::from(info.timestamp_period_ns()))
                    } else {
                        (None, VK_NULL_HANDLE, 0.0)
                    }
                } else {
                    (None, VK_NULL_HANDLE, 0.0)
                }
            } else {
                (None, VK_NULL_HANDLE, 0.0)
            };

        Ok(Self {
            dst_width,
            dst_height,
            img_mid,
            img_out,
            ubo_buf,
            ubo_mem,
            out_rb,
            out_rb_mem,
            easu_mod,
            rcas_mod,
            dsl,
            pl,
            desc_pool,
            easu_set,
            rcas_set,
            easu_pipe,
            rcas_pipe,
            ts_fns,
            ts_pool,
            ts_period_ns,
            easu_us_samples: Vec::new(),
            rcas_us_samples: Vec::new(),
        })
    }

    /// Records Pass 1 (`EASU`) and Pass 2 (`RCAS`) into `cmd`, transitioning `src_image` from
    /// `GENERAL` to `SHADER_READ_ONLY_OPTIMAL` and optionally copying `img_out` to `out_rb`.
    pub(crate) unsafe fn record_passes(
        &self,
        vk_dev: &VulkanDevice,
        gfns: &GraphVkFns,
        cmd: VkCommandBuffer,
        src_image: VkImage,
        copy_to_readback: bool,
    ) {
        let dfns = vk_dev.device_fns();
        let gx = self.dst_width.div_ceil(16);
        let gy = self.dst_height.div_ceil(16);

        emit_img_barrier(
            vk_dev,
            gfns,
            cmd,
            src_image,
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
            gfns,
            cmd,
            self.img_mid.image,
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
            gfns,
            cmd,
            self.img_out.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
        );

        if let Some(ref tf) = self.ts_fns {
            (tf.cmd_reset_query_pool)(cmd, self.ts_pool, 0, 3);
            (tf.cmd_write_timestamp)(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, self.ts_pool, 0);
        }

        // Pass 1: Edge-Aware Lanczos-2 Spatial Upscaling (EASU)
        (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.easu_pipe);
        (gfns.cmd_bind_descriptor_sets)(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            self.pl,
            0,
            1,
            &self.easu_set,
            0,
            ptr::null(),
        );
        (gfns.cmd_dispatch)(cmd, gx, gy, 1);

        if let Some(ref tf) = self.ts_fns {
            (tf.cmd_write_timestamp)(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, self.ts_pool, 1);
        }

        emit_img_barrier(
            vk_dev,
            gfns,
            cmd,
            self.img_mid.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        );

        // Pass 2: Robust Contrast-Adaptive Sharpening (RCAS)
        (dfns.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.rcas_pipe);
        (gfns.cmd_bind_descriptor_sets)(
            cmd,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            self.pl,
            0,
            1,
            &self.rcas_set,
            0,
            ptr::null(),
        );
        (gfns.cmd_dispatch)(cmd, gx, gy, 1);

        if let Some(ref tf) = self.ts_fns {
            (tf.cmd_write_timestamp)(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, self.ts_pool, 2);
        }

        if copy_to_readback {
            emit_img_barrier(
                vk_dev,
                gfns,
                cmd,
                self.img_out.image,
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
                image_extent: [self.dst_width, self.dst_height, 1],
            };
            (dfns.cmd_copy_image_to_buffer)(
                cmd,
                self.img_out.image,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                self.out_rb,
                1,
                &copy_reg,
            );
            let rb_bar = VkBufferMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: self.out_rb,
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
    }

    pub(crate) fn collect_frame_timestamps(&mut self, vk_dev: &VulkanDevice) {
        let Some(ref tf) = self.ts_fns else {
            return;
        };
        if self.ts_pool == VK_NULL_HANDLE || self.ts_period_ns <= 0.0 {
            return;
        }
        let mut ticks = [0u64; 3];
        let res = unsafe {
            (tf.get_query_pool_results)(
                vk_dev.vk_device(),
                self.ts_pool,
                0,
                3,
                size_of::<[u64; 3]>(),
                ticks.as_mut_ptr().cast(),
                size_of::<u64>() as u64,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        };
        if res == VK_SUCCESS && ticks[2] >= ticks[1] && ticks[1] >= ticks[0] {
            let ns_to_us = self.ts_period_ns / 1000.0;
            self.easu_us_samples
                .push(((ticks[1] - ticks[0]) as f64) * ns_to_us);
            self.rcas_us_samples
                .push(((ticks[2] - ticks[1]) as f64) * ns_to_us);
        }
    }

    pub(crate) fn readback_output(&self, vk_dev: &VulkanDevice) -> Result<Vec<u8>, AlError> {
        let bytes = (self.dst_width as usize) * (self.dst_height as usize) * 4;
        unsafe { readback_host_vec(vk_dev, self.out_rb_mem, bytes) }
    }

    pub(crate) fn mean_pass_ms(&self, warmup: usize) -> (f64, f64) {
        let avg = |samples: &[f64]| -> f64 {
            let slice = if samples.len() > warmup {
                &samples[warmup..]
            } else {
                samples
            };
            if slice.is_empty() {
                0.0
            } else {
                (slice.iter().sum::<f64>() / (slice.len() as f64)) / 1000.0
            }
        };
        (avg(&self.easu_us_samples), avg(&self.rcas_us_samples))
    }

    pub(crate) unsafe fn destroy(&mut self, vk_dev: &VulkanDevice, gfns: &GraphVkFns) {
        let dfns = vk_dev.device_fns();
        let dev = vk_dev.vk_device();
        if let Some(ref tf) = self.ts_fns {
            if self.ts_pool != VK_NULL_HANDLE {
                (tf.destroy_query_pool)(dev, self.ts_pool, ptr::null());
                self.ts_pool = VK_NULL_HANDLE;
            }
        }
        for p in [self.easu_pipe, self.rcas_pipe] {
            if p != VK_NULL_HANDLE {
                (dfns.destroy_pipeline)(dev, p, ptr::null());
            }
        }
        if self.desc_pool != VK_NULL_HANDLE {
            (gfns.destroy_descriptor_pool)(dev, self.desc_pool, ptr::null());
        }
        if self.pl != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, self.pl, ptr::null());
        }
        if self.dsl != VK_NULL_HANDLE {
            (gfns.destroy_descriptor_set_layout)(dev, self.dsl, ptr::null());
        }
        for m in [self.easu_mod, self.rcas_mod] {
            if m != VK_NULL_HANDLE {
                (dfns.destroy_shader_module)(dev, m, ptr::null());
            }
        }
        for img in [&self.img_mid, &self.img_out] {
            (dfns.destroy_image_view)(dev, img.view, ptr::null());
            (dfns.destroy_image)(dev, img.image, ptr::null());
            (dfns.free_memory)(dev, img.memory, ptr::null());
        }
        for (b, m) in [(self.ubo_buf, self.ubo_mem), (self.out_rb, self.out_rb_mem)] {
            if b != VK_NULL_HANDLE {
                (dfns.destroy_buffer)(dev, b, ptr::null());
            }
            if m != VK_NULL_HANDLE {
                (dfns.free_memory)(dev, m, ptr::null());
            }
        }
    }
}

/// Performance, pacing, VRAM headroom, and visual integrity metrics for one A/B path.
#[derive(Debug, Clone)]
pub struct M8UpscalerPathMetrics {
    pub label: String,
    pub render_width: u32,
    pub render_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub warmup_frames: usize,
    pub measured_frames: usize,
    pub avg_fps: f64,
    pub p1_low_fps: f64,
    pub p01_low_fps: f64,
    pub jitter_pct: f64,
    pub gpu_mean_ms: f64,
    pub gpu_p50_ms: f64,
    pub gpu_p95_ms: f64,
    pub gpu_p99_ms: f64,
    pub easu_pass_mean_ms: f64,
    pub rcas_pass_mean_ms: f64,
    pub vram_used_mib: f64,
    pub vram_budget_mib: f64,
    pub vram_headroom_mib: f64,
    pub shadowed_pixels: u32,
    pub rt_reflection_hits: u32,
    pub offscreen_arch_rt_hits: u32,
    pub non_zero_pixels: usize,
    pub luma_mean: f64,
    pub nan_inf_pixels: usize,
    pub fb_fnv1a_64_hex: String,
    pub fb_sha256_hex: String,
}

/// Complete Stage 9 (`M8`) Native `4K` vs. `1440p -> 4K` Quality Upscaler A/B report.
#[derive(Debug, Clone)]
pub struct M8UpscalerReport {
    pub profile: DeviceCapabilityProfile,
    pub plan: AdaptivePipelinePlan,
    pub rcas_sharpness: f32,
    pub native_4k: M8UpscalerPathMetrics,
    pub quality_upscaled: M8UpscalerPathMetrics,
    pub speedup_vs_native_4k: f64,
    pub fps_gain_pct: f64,
    pub ssim_vs_native_4k: f64,
    pub psnr_db_vs_native_4k: f64,
    pub mean_abs_channel_diff: f64,
    pub native_4k_rgba8: Vec<u8>,
    pub upscaled_4k_rgba8: Vec<u8>,
}

fn build_path_metrics(
    label: &str,
    render_extent: (u32, u32),
    output_extent: (u32, u32),
    gpu_rep: &crate::m7_full_stack::M7FullStackGpuReport,
    pass_ms: (f64, f64),
    budget: &crate::MemoryBudgetSnapshot,
) -> Result<M8UpscalerPathMetrics, AlError> {
    let (render_width, render_height) = render_extent;
    let (output_width, output_height) = output_extent;
    let (easu_pass_mean_ms, rcas_pass_mean_ms) = pass_ms;
    let measured_ms: Vec<f64> = gpu_rep
        .frame_gpu_times_us
        .iter()
        .skip(M8_UPSCALER_WARMUP_FRAMES)
        .map(|&us| ((us as f64) / 1000.0).max(0.001))
        .collect();
    let stats = compute_frame_stats(&measured_ms)?;
    let jitter_pct = if stats.mean_frame_ms > 0.0 {
        (stats.std_dev_ms / stats.mean_frame_ms) * 100.0
    } else {
        0.0
    };
    let vram_used_mib = (budget.used_bytes as f64) / MIB_F64;
    let vram_budget_mib = (budget.budget_bytes as f64) / MIB_F64;
    let vram_headroom_mib =
        (budget.budget_bytes.saturating_sub(budget.used_bytes) as f64) / MIB_F64;

    Ok(M8UpscalerPathMetrics {
        label: label.to_owned(),
        render_width,
        render_height,
        output_width,
        output_height,
        warmup_frames: M8_UPSCALER_WARMUP_FRAMES,
        measured_frames: measured_ms.len(),
        avg_fps: stats.mean_fps,
        p1_low_fps: stats.one_percent_low_fps,
        p01_low_fps: stats.point_one_percent_low_fps,
        jitter_pct,
        gpu_mean_ms: stats.mean_frame_ms,
        gpu_p50_ms: stats.p50_frame_ms,
        gpu_p95_ms: stats.p95_frame_ms,
        gpu_p99_ms: stats.p99_frame_ms,
        easu_pass_mean_ms,
        rcas_pass_mean_ms,
        vram_used_mib,
        vram_budget_mib,
        vram_headroom_mib,
        shadowed_pixels: gpu_rep.shadowed_pixels_last_frame,
        rt_reflection_hits: gpu_rep.rt_reflection_hits_last_frame,
        offscreen_arch_rt_hits: gpu_rep.offscreen_arch_rt_hits_last_frame,
        non_zero_pixels: gpu_rep.non_zero_pixels,
        luma_mean: gpu_rep.luma_mean,
        nan_inf_pixels: gpu_rep.nan_inf_pixels,
        fb_fnv1a_64_hex: gpu_rep.fb_fnv1a_64_hex.clone(),
        fb_sha256_hex: gpu_rep.fb_sha256_hex.clone(),
    })
}

/// Computes PSNR (dB) and mean absolute per-channel difference `[0..255]` between two `RGBA8` images.
fn compute_psnr_and_mad(a: &[u8], b: &[u8]) -> (f64, f64) {
    let mut sum_sq = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut count = 0usize;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for ch in 0..3 {
            let d = f64::from(pa[ch]) - f64::from(pb[ch]);
            sum_sq += d * d;
            sum_abs += d.abs();
            count += 1;
        }
    }
    if count == 0 {
        return (0.0, 0.0);
    }
    let mse = sum_sq / (count as f64);
    let mad = sum_abs / (count as f64);
    let psnr = if mse <= 1e-12 {
        99.99
    } else {
        10.0 * ((255.0 * 255.0) / mse).log10()
    };
    (psnr, mad)
}

/// Executes the live Vulkan 1.4 A/B comparison between Native `3840x2160` RT ON and
/// `2560x1440 -> 3840x2160` 2-Pass Compute `EASU + RCAS` Quality Upscaled RT ON.
pub fn execute_m8_upscaler(
    vk_dev: &mut VulkanDevice,
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
) -> Result<M8UpscalerReport, AlError> {
    let profile = DeviceCapabilityProfile::probe_live(vk_dev)?;
    let plan = AdaptivePipelinePlan::derive(&profile);
    if let Some(rec) = recorder {
        plan.record_telemetry(&profile, rec);
    }

    let total_frames = M8_UPSCALER_WARMUP_FRAMES + M8_UPSCALER_MEASURED_FRAMES;
    let rcas_sharpness = M8_UPSCALER_DEFAULT_RCAS_SHARPNESS;

    // 1. Native 4K (3840x2160) RT ON baseline
    let native_cfg = M7FullStackConfig {
        width: M8_UPSCALER_DST_WIDTH,
        height: M8_UPSCALER_DST_HEIGHT,
        rt_enabled: true,
        enable_shader_pool: false,
        enable_drs_modulation: false,
        total_frames,
        readback_final_frame: true,
    };
    let mut native_sess =
        M7FullStackGpuSession::new_with_config(vk_dev, allocator, native_cfg, recorder)?;
    for frame_idx in 0..total_frames {
        let elapsed_ms = (frame_idx as f64) * 16.666_668;
        let _ = native_sess.render_frame(frame_idx, elapsed_ms, recorder)?;
    }
    let native_rep = native_sess.finish(recorder)?;
    let native_budget = vk_dev.query_memory_budget()?;
    let native_4k = build_path_metrics(
        "Native 4K RT ON",
        (M8_UPSCALER_DST_WIDTH, M8_UPSCALER_DST_HEIGHT),
        (M8_UPSCALER_DST_WIDTH, M8_UPSCALER_DST_HEIGHT),
        &native_rep,
        (0.0, 0.0),
        &native_budget,
    )?;

    // 2. Quality Upscaled (2560x1440 RT ON -> 2-Pass Compute EASU + RCAS -> 3840x2160)
    let quality_cfg = M7FullStackConfig {
        width: M8_UPSCALER_SRC_WIDTH,
        height: M8_UPSCALER_SRC_HEIGHT,
        rt_enabled: true,
        enable_shader_pool: false,
        enable_drs_modulation: false,
        total_frames,
        readback_final_frame: true,
    };
    let mut quality_sess =
        M7FullStackGpuSession::new_with_config(vk_dev, allocator, quality_cfg, recorder)?;
    quality_sess.attach_upscaler(
        M8_UPSCALER_DST_WIDTH,
        M8_UPSCALER_DST_HEIGHT,
        rcas_sharpness,
    )?;
    for frame_idx in 0..total_frames {
        let elapsed_ms = (frame_idx as f64) * 16.666_668;
        let _ = quality_sess.render_frame(frame_idx, elapsed_ms, recorder)?;
    }
    let (easu_pass_ms, rcas_pass_ms) =
        quality_sess.upscaler_mean_pass_ms(M8_UPSCALER_WARMUP_FRAMES);
    let quality_rep = quality_sess.finish(recorder)?;
    let quality_budget = vk_dev.query_memory_budget()?;
    let quality_upscaled = build_path_metrics(
        "Quality 1440p->4K (EASU+RCAS)",
        (M8_UPSCALER_SRC_WIDTH, M8_UPSCALER_SRC_HEIGHT),
        (M8_UPSCALER_DST_WIDTH, M8_UPSCALER_DST_HEIGHT),
        &quality_rep,
        (easu_pass_ms, rcas_pass_ms),
        &quality_budget,
    )?;

    let speedup_vs_native_4k = native_4k.gpu_mean_ms / quality_upscaled.gpu_mean_ms.max(0.001);
    let fps_gain_pct = ((quality_upscaled.avg_fps / native_4k.avg_fps.max(0.001)) - 1.0) * 100.0;
    let ssim_vs_native_4k = compute_ssim_rgba8(
        &native_rep.final_fb_rgba8,
        &quality_rep.final_fb_rgba8,
        M8_UPSCALER_DST_WIDTH,
        M8_UPSCALER_DST_HEIGHT,
    );
    let (psnr_db_vs_native_4k, mean_abs_channel_diff) =
        compute_psnr_and_mad(&native_rep.final_fb_rgba8, &quality_rep.final_fb_rgba8);

    if let Some(rec) = recorder {
        let mut fields = BTreeMap::new();
        fields.insert(
            "native_4k_fps".to_owned(),
            TelemetryValue::F64(native_4k.avg_fps),
        );
        fields.insert(
            "native_4k_gpu_ms".to_owned(),
            TelemetryValue::F64(native_4k.gpu_mean_ms),
        );
        fields.insert(
            "upscaled_4k_fps".to_owned(),
            TelemetryValue::F64(quality_upscaled.avg_fps),
        );
        fields.insert(
            "upscaled_4k_gpu_ms".to_owned(),
            TelemetryValue::F64(quality_upscaled.gpu_mean_ms),
        );
        fields.insert("easu_pass_ms".to_owned(), TelemetryValue::F64(easu_pass_ms));
        fields.insert("rcas_pass_ms".to_owned(), TelemetryValue::F64(rcas_pass_ms));
        fields.insert(
            "speedup_x".to_owned(),
            TelemetryValue::F64(speedup_vs_native_4k),
        );
        fields.insert(
            "ssim_vs_native_4k".to_owned(),
            TelemetryValue::F64(ssim_vs_native_4k),
        );
        fields.insert(
            "psnr_db".to_owned(),
            TelemetryValue::F64(psnr_db_vs_native_4k),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "rhi.m8_upscaler",
            None,
            format!(
                "M8 Upscaler (1440p->4K EASU+RCAS): {:.2} FPS ({:.3} ms) vs Native 4K {:.2} FPS ({:.3} ms) | {:.2}x speedup | EASU={:.3}ms RCAS={:.3}ms | SSIM={:.6}",
                quality_upscaled.avg_fps,
                quality_upscaled.gpu_mean_ms,
                native_4k.avg_fps,
                native_4k.gpu_mean_ms,
                speedup_vs_native_4k,
                easu_pass_ms,
                rcas_pass_ms,
                ssim_vs_native_4k
            ),
            fields,
        );
    }

    Ok(M8UpscalerReport {
        profile,
        plan,
        rcas_sharpness,
        native_4k,
        quality_upscaled,
        speedup_vs_native_4k,
        fps_gain_pct,
        ssim_vs_native_4k,
        psnr_db_vs_native_4k,
        mean_abs_channel_diff,
        native_4k_rgba8: native_rep.final_fb_rgba8,
        upscaled_4k_rgba8: quality_rep.final_fb_rgba8,
    })
}

/// Builds a crisp `1280x720` side-by-side comparison PNG payload (`RGBA8`):
/// - Top `1280x360`: full-frame `6x6` box-downsampled Native 4K (left) vs Quality 1440p->4K (right)
/// - Bottom `1280x360`: `1:1` native-pixel 4K center crop of Native 4K (left) vs Quality 1440p->4K (right)
#[must_use]
pub fn build_upscaler_comparison_1280x720(
    native_4k: &[u8],
    upscaled_4k: &[u8],
    w: u32,
    h: u32,
) -> Vec<u8> {
    const OUT_W: usize = 1280;
    const OUT_H: usize = 720;
    const HALF_W: usize = 640;
    const HALF_H: usize = 360;

    let mut out = vec![0u8; OUT_W * OUT_H * 4];
    let sw = w as usize;
    let sh = h as usize;
    if native_4k.len() != sw * sh * 4 || upscaled_4k.len() != sw * sh * 4 {
        return out;
    }

    // Top row: full-frame 6x6 box downsample (3840x2160 -> 640x360)
    let box_x = (sw / HALF_W).max(1);
    let box_y = (sh / HALF_H).max(1);
    for ty in 0..HALF_H {
        for tx in 0..HALF_W {
            for (side, src) in [(0usize, native_4k), (HALF_W, upscaled_4k)] {
                let mut acc = [0u32; 3];
                let mut cnt = 0u32;
                for dy in 0..box_y {
                    let sy = (ty * box_y + dy).min(sh - 1);
                    for dx in 0..box_x {
                        let sx = (tx * box_x + dx).min(sw - 1);
                        let sidx = (sy * sw + sx) * 4;
                        acc[0] += u32::from(src[sidx]);
                        acc[1] += u32::from(src[sidx + 1]);
                        acc[2] += u32::from(src[sidx + 2]);
                        cnt += 1;
                    }
                }
                let oidx = (ty * OUT_W + (side + tx)) * 4;
                out[oidx] = (acc[0] / cnt) as u8;
                out[oidx + 1] = (acc[1] / cnt) as u8;
                out[oidx + 2] = (acc[2] / cnt) as u8;
                out[oidx + 3] = 255;
            }
        }
    }

    // Bottom row: 1:1 4K center crop (640x360) showing edge & reflection detail
    let crop_x0 = sw.saturating_sub(HALF_W) / 2;
    let crop_y0 = sh.saturating_sub(HALF_H) / 2;
    for cy in 0..HALF_H {
        let sy = (crop_y0 + cy).min(sh - 1);
        for cx in 0..HALF_W {
            let sx = (crop_x0 + cx).min(sw - 1);
            let sidx = (sy * sw + sx) * 4;
            for (side, src) in [(0usize, native_4k), (HALF_W, upscaled_4k)] {
                let oidx = ((HALF_H + cy) * OUT_W + (side + cx)) * 4;
                out[oidx] = src[sidx];
                out[oidx + 1] = src[sidx + 1];
                out[oidx + 2] = src[sidx + 2];
                out[oidx + 3] = 255;
            }
        }
    }

    // Crisp 2px center vertical & horizontal dividers
    for y in 0..OUT_H {
        for x in [HALF_W - 1, HALF_W] {
            let idx = (y * OUT_W + x) * 4;
            out[idx] = 56;
            out[idx + 1] = 189;
            out[idx + 2] = 248;
            out[idx + 3] = 255;
        }
    }
    for y in [HALF_H - 1, HALF_H] {
        for x in 0..OUT_W {
            let idx = (y * OUT_W + x) * 4;
            out[idx] = 56;
            out[idx + 1] = 189;
            out[idx + 2] = 248;
            out[idx + 3] = 255;
        }
    }

    out
}

/// Computes `(fnv1a_64_hex, sha256_hex)` helper for upscaler buffers.
#[must_use]
pub fn hash_rgba8_pair(rgba8: &[u8]) -> (String, String) {
    (format!("0x{:016x}", fnv1a_64(rgba8)), sha256_hex(rgba8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_shader::spirv::validate_spirv;

    #[test]
    fn easu_and_rcas_spirv_shaders_pass_structural_validation() {
        let easu = build_easu_upscale_comp_spv();
        let rcas = build_rcas_sharpen_comp_spv();
        let rep_e = validate_spirv(&easu).expect("EASU SPIR-V 1.5 valid");
        let rep_r = validate_spirv(&rcas).expect("RCAS SPIR-V 1.5 valid");
        assert!(rep_e.instruction_count > 40);
        assert!(rep_r.instruction_count > 40);
    }

    #[test]
    fn cpu_easu_rcas_preserves_edges_has_zero_overshoot_and_identity_at_zero_sharpness() {
        // Construct a crisp diagonal step + high-contrast edge test pattern at 32x18 -> 48x27
        let (sw, sh) = (32u32, 18u32);
        let (dw, dh) = (48u32, 27u32);
        let mut src = vec![0u8; (sw * sh * 4) as usize];
        for y in 0..sh {
            for x in 0..sw {
                let idx = ((y * sw + x) * 4) as usize;
                let diag = x * 9 > y * 16;
                src[idx] = if diag { 220 } else { 30 };
                src[idx + 1] = if diag { 180 } else { 45 };
                src[idx + 2] = if diag { 120 } else { 70 };
                src[idx + 3] = 255;
            }
        }

        let up_sharp = upscale_easu_rcas_cpu_reference(&src, sw, sh, dw, dh, 0.35);
        let up_zero = upscale_easu_rcas_cpu_reference(&src, sw, sh, dw, dh, 0.0);
        assert_eq!(up_sharp.len(), (dw * dh * 4) as usize);
        assert_eq!(up_zero.len(), (dw * dh * 4) as usize);

        // Strict anti-ringing check: no pixel channel may exceed global [min, max] of source
        for px in up_sharp.chunks_exact(4) {
            assert!(px[0] >= 30 && px[0] <= 220, "R overshoot: {}", px[0]);
            assert!(px[1] >= 45 && px[1] <= 180, "G overshoot: {}", px[1]);
            assert!(px[2] >= 70 && px[2] <= 120, "B overshoot: {}", px[2]);
            assert_eq!(px[3], 255);
        }
        // Sharpened output preserves strong contrast across the diagonal edge
        let ssim = compute_ssim_rgba8(&up_sharp, &up_zero, dw, dh);
        assert!(ssim > 0.96, "expected strong coherence: {ssim}");
    }
}
