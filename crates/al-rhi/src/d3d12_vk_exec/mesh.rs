//! Modular `VK_EXT_mesh_shader` helpers for Amplification (`TaskEXT`) + Mesh (`MeshEXT`)
//! shader modules, pipeline stages, descriptor stage masks, and `vkCmdDrawMeshTasksEXT`.

use super::ffi::{VK_SHADER_STAGE_MESH_BIT_EXT, VK_SHADER_STAGE_TASK_BIT_EXT};
use super::types::D3d12ExecGraphicsPsoSpec;
use super::D3d12VkExecutor;
use crate::vulkan::{
    VkCommandBuffer, VkFlags, VkPipelineShaderStageCreateInfo, VkShaderModule,
    VK_SHADER_STAGE_FRAGMENT_BIT, VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
};
use al_core::{AlError, ErrorKind};
use std::borrow::Cow;
use std::ptr;

const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_OP_DECORATE: u16 = 71;
const SPV_OP_MEMBER_DECORATE: u16 = 72;
const SPV_DECORATION_INVARIANT: u32 = 15;

#[inline]
#[must_use]
pub(super) fn is_llvmpipe_mesh_adapter(vendor_id: u32, device_name: &str) -> bool {
    if vendor_id == 0x10005 {
        return true;
    }
    let lower = device_name.to_ascii_lowercase();
    lower.contains("llvmpipe") || lower.contains("lavapipe")
}

/// Removes `OpDecorate %id Invariant` and `OpMemberDecorate %id %m Invariant`
/// from a `MeshEXT` SPIR-V module.
///
/// Mesa `llvmpipe` (LLVM 21.1.8, `mesa-vulkan-drivers 26.0.8-1ubuntu0.3`) leaves
/// `Location 0` vertex attributes as non-deterministic uninitialized memory when
/// `BuiltIn Position` in a `MeshEXT` shader carries the `Invariant` decoration
/// (either on the output array variable or on the `Block` struct member).
/// Zero-allocation fast path when no `Invariant` decoration is present.
#[must_use]
pub(super) fn strip_invariant_decorations(spirv: &[u32]) -> Cow<'_, [u32]> {
    if spirv.len() < 5 || spirv[0] != SPV_MAGIC {
        return Cow::Borrowed(spirv);
    }
    let is_invariant_dec = |words: &[u32], idx: usize, wc: usize, op: u16| -> bool {
        (op == SPV_OP_DECORATE && wc == 3 && words[idx + 2] == SPV_DECORATION_INVARIANT)
            || (op == SPV_OP_MEMBER_DECORATE
                && wc == 4
                && words[idx + 3] == SPV_DECORATION_INVARIANT)
    };
    let mut found = false;
    let mut i = 5usize;
    while i < spirv.len() {
        let wc = (spirv[i] >> 16) as usize;
        let op = (spirv[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > spirv.len() {
            break;
        }
        if is_invariant_dec(spirv, i, wc, op) {
            found = true;
            break;
        }
        i += wc;
    }
    if !found {
        return Cow::Borrowed(spirv);
    }
    let mut out = Vec::with_capacity(spirv.len());
    out.extend_from_slice(&spirv[..5]);
    let mut j = 5usize;
    while j < spirv.len() {
        let wc = (spirv[j] >> 16) as usize;
        let op = (spirv[j] & 0xFFFF) as u16;
        if wc == 0 || j + wc > spirv.len() {
            out.extend_from_slice(&spirv[j..]);
            break;
        }
        if !is_invariant_dec(spirv, j, wc, op) {
            out.extend_from_slice(&spirv[j..j + wc]);
        }
        j += wc;
    }
    Cow::Owned(out)
}

/// Returns descriptor set layout stage flags compatible with Mesh (+ optional Task) + Fragment
/// graphics pipelines (`VK_SHADER_STAGE_ALL_GRAPHICS` omits Task/Mesh stage bits).
#[must_use]
pub(super) const fn mesh_descriptor_stage_flags(has_task: bool, supports_task: bool) -> VkFlags {
    let mut flags = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;
    if has_task && supports_task {
        flags |= VK_SHADER_STAGE_TASK_BIT_EXT;
    }
    flags
}

/// Validates hardware `VK_EXT_mesh_shader` capability and compiles Task/Mesh SPIR-V modules.
pub(super) fn create_mesh_modules(
    exec: &D3d12VkExecutor,
    spec: &D3d12ExecGraphicsPsoSpec,
    ms_spirv: &[u32],
    layout: &super::descriptors::CompiledPsoSetLayout,
) -> Result<(Option<VkShaderModule>, VkShaderModule), AlError> {
    if !exec.vk_dev.supports_mesh_shader() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::d3d12_vk_exec::mesh",
            "Vulkan device does not expose VK_EXT_mesh_shader",
        ));
    }
    let as_mod = if let Some(as_words) = &spec.as_spirv {
        if !exec.vk_dev.supports_task_shader() {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12_vk_exec::mesh",
                "Vulkan device does not expose VK_EXT_mesh_shader taskShader feature",
            ));
        }
        let remapped = layout.remap_spirv(as_words);
        Some(exec.create_shader_module(&remapped)?)
    } else {
        None
    };
    let remapped_ms = layout.remap_spirv(ms_spirv);
    let info = exec.vk_dev.adapter_info();
    let final_ms = if is_llvmpipe_mesh_adapter(info.vendor_id, &info.device_name) {
        strip_invariant_decorations(&remapped_ms)
    } else {
        Cow::Borrowed(&remapped_ms[..])
    };
    let ms_mod = match exec.create_shader_module(&final_ms) {
        Ok(m) => m,
        Err(err) => {
            if let Some(am) = as_mod {
                unsafe {
                    (exec.vk_dev.device_fns().destroy_shader_module)(
                        exec.vk_dev.vk_device(),
                        am,
                        ptr::null(),
                    );
                }
            }
            return Err(err);
        }
    };
    Ok((as_mod, ms_mod))
}

/// Appends Task (`AS`) and Mesh (`MS`) pipeline stages to a graphics pipeline stage list.
pub(super) fn append_mesh_shader_stages(
    stages: &mut Vec<VkPipelineShaderStageCreateInfo>,
    entry: &[u8],
    as_mod: Option<VkShaderModule>,
    ms_mod: VkShaderModule,
) {
    if let Some(as_m) = as_mod {
        stages.push(VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_TASK_BIT_EXT,
            module: as_m,
            p_name: entry.as_ptr(),
            p_specialization_info: ptr::null(),
        });
    }
    stages.push(VkPipelineShaderStageCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        stage: VK_SHADER_STAGE_MESH_BIT_EXT,
        module: ms_mod,
        p_name: entry.as_ptr(),
        p_specialization_info: ptr::null(),
    });
}

/// Records `vkCmdDrawMeshTasksIndirectEXT` with alignment and bounds checks, or returns
/// `ErrorKind::Unsupported` if the Vulkan device lacks `VK_EXT_mesh_shader`.
pub(super) fn record_draw_mesh_tasks_indirect(
    exec: &D3d12VkExecutor,
    vk_cmd: VkCommandBuffer,
    arg_buf_id: u64,
    arg_offset: u64,
    draw_count: u32,
    stride: u32,
) -> Result<(), AlError> {
    let Some(draw_fn) = exec.fns.cmd_draw_mesh_tasks_indirect_ext else {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::d3d12_vk_exec::mesh",
            "vkCmdDrawMeshTasksIndirectEXT unavailable on this Vulkan device",
        ));
    };
    if draw_count == 0 {
        return Ok(());
    }
    if (arg_offset & 3) != 0 {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            format!("indirect mesh draw arg_offset {arg_offset} is not 4-byte aligned"),
        ));
    }
    // VkDrawMeshTasksIndirectCommandEXT is 3 x u32 = 12 bytes.
    let eff_stride = if stride == 0 { 12 } else { stride };
    if eff_stride < 12 || (eff_stride & 3) != 0 {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            format!("indirect mesh draw stride {eff_stride} must be 4-byte aligned and >= 12"),
        ));
    }
    let Some(arg_b) = exec.buffers.get(&arg_buf_id) else {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            format!("indirect mesh draw buffer {arg_buf_id} does not exist"),
        ));
    };
    let Some(needed_bytes) = u64::from(draw_count - 1)
        .checked_mul(u64::from(eff_stride))
        .and_then(|n| n.checked_add(12))
    else {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            "indirect mesh draw byte range overflow",
        ));
    };
    if !arg_offset
        .checked_add(needed_bytes)
        .is_some_and(|end| end <= arg_b.size_bytes)
    {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            format!(
                "indirect mesh draw range [{arg_offset}..+{needed_bytes}] exceeds buffer size {}",
                arg_b.size_bytes
            ),
        ));
    }
    unsafe { draw_fn(vk_cmd, arg_b.buffer, arg_offset, draw_count, eff_stride) };
    Ok(())
}

/// Records `vkCmdDrawMeshTasksIndirectCountEXT` with alignment and bounds checks on both
/// the indirect argument buffer and the GPU-driven count buffer, or returns
/// `ErrorKind::Unsupported` if the Vulkan device lacks `VK_EXT_mesh_shader`.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_draw_mesh_tasks_indirect_count(
    exec: &D3d12VkExecutor,
    vk_cmd: VkCommandBuffer,
    arg_buf_id: u64,
    arg_offset: u64,
    count_buf_id: u64,
    count_offset: u64,
    max_count: u32,
    stride: u32,
) -> Result<(), AlError> {
    let Some(count_fn) = exec.fns.cmd_draw_mesh_tasks_indirect_count_ext else {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::d3d12_vk_exec::mesh",
            "vkCmdDrawMeshTasksIndirectCountEXT unavailable on this Vulkan device",
        ));
    };
    if max_count == 0 {
        return Ok(());
    }
    if (arg_offset & 3) != 0 {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            format!("indirect mesh draw arg_offset {arg_offset} is not 4-byte aligned"),
        ));
    }
    if (count_offset & 3) != 0 {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            format!("indirect mesh draw count_offset {count_offset} is not 4-byte aligned"),
        ));
    }
    // VkDrawMeshTasksIndirectCommandEXT is 3 x u32 = 12 bytes.
    let eff_stride = if stride == 0 { 12 } else { stride };
    if eff_stride < 12 || (eff_stride & 3) != 0 {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            format!("indirect mesh draw stride {eff_stride} must be 4-byte aligned and >= 12"),
        ));
    }
    let Some(arg_b) = exec.buffers.get(&arg_buf_id) else {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            format!("indirect mesh draw buffer {arg_buf_id} does not exist"),
        ));
    };
    let Some(cnt_b) = exec.buffers.get(&count_buf_id) else {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            format!("indirect mesh draw count buffer {count_buf_id} does not exist"),
        ));
    };
    let Some(needed_bytes) = u64::from(max_count - 1)
        .checked_mul(u64::from(eff_stride))
        .and_then(|n| n.checked_add(12))
    else {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            "indirect mesh draw byte range overflow",
        ));
    };
    if !arg_offset
        .checked_add(needed_bytes)
        .is_some_and(|end| end <= arg_b.size_bytes)
    {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            format!(
                "indirect mesh draw range [{arg_offset}..+{needed_bytes}] exceeds buffer size {}",
                arg_b.size_bytes
            ),
        ));
    }
    if !count_offset
        .checked_add(4)
        .is_some_and(|end| end <= cnt_b.size_bytes)
    {
        return Err(AlError::invalid_input(
            "rhi::d3d12_vk_exec::mesh",
            format!(
                "indirect mesh draw count range [{count_offset}..+4] exceeds buffer size {}",
                cnt_b.size_bytes
            ),
        ));
    }
    unsafe {
        count_fn(
            vk_cmd,
            arg_b.buffer,
            arg_offset,
            cnt_b.buffer,
            count_offset,
            max_count,
            eff_stride,
        );
    }
    Ok(())
}

/// Records `vkCmdDrawMeshTasksEXT(vk_cmd, x, y, z)` or fails cleanly if unsupported.
pub(super) fn record_draw_mesh_tasks(
    exec: &D3d12VkExecutor,
    vk_cmd: VkCommandBuffer,
    x: u32,
    y: u32,
    z: u32,
) -> Result<(), AlError> {
    let Some(draw_fn) = exec.fns.cmd_draw_mesh_tasks_ext else {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::d3d12_vk_exec::mesh",
            "vkCmdDrawMeshTasksEXT unavailable on this Vulkan device",
        ));
    };
    unsafe { draw_fn(vk_cmd, x, y, z) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d12_vk_exec::types::AS_SPIRV_BINDING_OFFSET;
    use crate::vulkan::{
        VkPhysicalDeviceMeshShaderFeaturesEXT,
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
    };

    #[test]
    fn mesh_stage_flags_and_feature_struct_layout_match_vulkan_spec() {
        assert_eq!(AS_SPIRV_BINDING_OFFSET, 300);
        assert_eq!(VK_SHADER_STAGE_TASK_BIT_EXT, 0x0000_0040);
        assert_eq!(VK_SHADER_STAGE_MESH_BIT_EXT, 0x0000_0080);
        assert_eq!(
            mesh_descriptor_stage_flags(false, true),
            VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT
        );
        assert_eq!(
            mesh_descriptor_stage_flags(true, true),
            VK_SHADER_STAGE_TASK_BIT_EXT
                | VK_SHADER_STAGE_MESH_BIT_EXT
                | VK_SHADER_STAGE_FRAGMENT_BIT
        );
        assert_eq!(
            mesh_descriptor_stage_flags(true, false),
            VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT
        );
        assert_eq!(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
            1_000_328_000
        );
        assert_eq!(
            std::mem::size_of::<VkPhysicalDeviceMeshShaderFeaturesEXT>(),
            36usize.next_multiple_of(align_of::<*mut std::ffi::c_void>())
        );
    }

    fn spv_inst(out: &mut Vec<u32>, op: u16, operands: &[u32]) {
        out.push((((operands.len() + 1) as u32) << 16) | u32::from(op));
        out.extend_from_slice(operands);
    }

    fn spv_str(out: &mut Vec<u32>, s: &str) {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        for c in bytes.chunks_exact(4) {
            out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
    }

    fn build_minimal_mesh_triangle_spirv() -> (Vec<u32>, Vec<u32>) {
        // Minimal MeshEXT shader (LocalSize 128, maxVerts 64, maxPrims 126) emitting 1 fullscreen
        // triangle using whole-vec4 Position stores for cross-driver software/hardware parity.
        let mut ms = vec![0x0723_0203u32, 0x0001_0500, 0, 64, 0];
        spv_inst(&mut ms, 17, &[5283]); // MeshShadingEXT
        let mut ext = Vec::new();
        spv_str(&mut ext, "SPV_EXT_mesh_shader");
        spv_inst(&mut ms, 10, &ext);
        spv_inst(&mut ms, 14, &[0, 1]);
        let mut ep = vec![5365, 1];
        spv_str(&mut ep, "main");
        ep.extend_from_slice(&[20, 21]);
        spv_inst(&mut ms, 15, &ep);
        spv_inst(&mut ms, 16, &[1, 17, 128, 1, 1]);
        spv_inst(&mut ms, 16, &[1, 26, 64]);
        spv_inst(&mut ms, 16, &[1, 5270, 126]);
        spv_inst(&mut ms, 16, &[1, 5298]);
        spv_inst(&mut ms, 71, &[12, 2]);
        spv_inst(&mut ms, 72, &[12, 0, 11, 0]);
        spv_inst(&mut ms, 71, &[21, 11, 5296]);
        spv_inst(&mut ms, 19, &[2]);
        spv_inst(&mut ms, 33, &[3, 2]);
        spv_inst(&mut ms, 22, &[4, 32]);
        spv_inst(&mut ms, 23, &[5, 4, 4]);
        spv_inst(&mut ms, 21, &[6, 32, 0]);
        spv_inst(&mut ms, 23, &[7, 6, 3]);
        spv_inst(&mut ms, 43, &[6, 8, 0]);
        spv_inst(&mut ms, 43, &[6, 9, 1]);
        spv_inst(&mut ms, 43, &[6, 10, 2]);
        spv_inst(&mut ms, 43, &[6, 11, 3]);
        spv_inst(&mut ms, 43, &[6, 50, 64]);
        spv_inst(&mut ms, 43, &[6, 51, 126]);
        spv_inst(&mut ms, 30, &[12, 5]);
        spv_inst(&mut ms, 28, &[13, 12, 50]);
        spv_inst(&mut ms, 28, &[14, 7, 51]);
        spv_inst(&mut ms, 32, &[15, 3, 13]);
        spv_inst(&mut ms, 32, &[16, 3, 14]);
        spv_inst(&mut ms, 32, &[17, 3, 5]);
        spv_inst(&mut ms, 32, &[18, 3, 7]);
        spv_inst(&mut ms, 59, &[15, 20, 3]);
        spv_inst(&mut ms, 59, &[16, 21, 3]);
        spv_inst(&mut ms, 43, &[4, 30, (-1.0f32).to_bits()]);
        spv_inst(&mut ms, 43, &[4, 31, 0.0f32.to_bits()]);
        spv_inst(&mut ms, 43, &[4, 32, 1.0f32.to_bits()]);
        spv_inst(&mut ms, 43, &[4, 33, 3.0f32.to_bits()]);
        spv_inst(&mut ms, 44, &[5, 34, 30, 30, 31, 32]);
        spv_inst(&mut ms, 44, &[5, 35, 33, 30, 31, 32]);
        spv_inst(&mut ms, 44, &[5, 36, 30, 33, 31, 32]);
        spv_inst(&mut ms, 44, &[7, 37, 8, 9, 10]);
        spv_inst(&mut ms, 54, &[2, 1, 0, 3]);
        spv_inst(&mut ms, 248, &[40]);
        spv_inst(&mut ms, 5295, &[11, 9]);
        for (i, (idx_c, pos_c)) in [(8, 34), (9, 35), (10, 36)].into_iter().enumerate() {
            let pid = 41 + i as u32;
            spv_inst(&mut ms, 65, &[17, pid, 20, idx_c, 8]);
            spv_inst(&mut ms, 62, &[pid, pos_c]);
        }
        spv_inst(&mut ms, 65, &[18, 44, 21, 8]);
        spv_inst(&mut ms, 62, &[44, 37]);
        spv_inst(&mut ms, 253, &[]);
        spv_inst(&mut ms, 56, &[]);

        let mut fs = vec![0x0723_0203u32, 0x0001_0500, 0, 32, 0];
        spv_inst(&mut fs, 17, &[1]);
        spv_inst(&mut fs, 14, &[0, 1]);
        let mut fep = vec![4, 1];
        spv_str(&mut fep, "main");
        fep.push(10);
        spv_inst(&mut fs, 15, &fep);
        spv_inst(&mut fs, 16, &[1, 7]);
        spv_inst(&mut fs, 71, &[10, 30, 0]);
        spv_inst(&mut fs, 19, &[2]);
        spv_inst(&mut fs, 33, &[3, 2]);
        spv_inst(&mut fs, 22, &[4, 32]);
        spv_inst(&mut fs, 23, &[5, 4, 4]);
        spv_inst(&mut fs, 32, &[6, 3, 5]);
        spv_inst(&mut fs, 59, &[6, 10, 3]);
        spv_inst(&mut fs, 43, &[4, 11, 0.0f32.to_bits()]);
        spv_inst(&mut fs, 43, &[4, 12, 1.0f32.to_bits()]);
        spv_inst(&mut fs, 44, &[5, 13, 12, 11, 11, 12]);
        spv_inst(&mut fs, 54, &[2, 1, 0, 3]);
        spv_inst(&mut fs, 248, &[20]);
        spv_inst(&mut fs, 62, &[10, 13]);
        spv_inst(&mut fs, 253, &[]);
        spv_inst(&mut fs, 56, &[]);
        (ms, fs)
    }

    #[test]
    fn live_vulkan_minimal_mesh_triangle_probe() {
        use crate::d3d12_vk_exec::types::{
            D3d12ExecCommand, D3d12ExecRenderTarget, D3d12ExecResourceKind, D3d12ExecResourceSpec,
            D3d12ExecStencilOpDesc,
        };
        let Ok(vk_dev) = crate::vulkan::VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        if !vk_dev.supports_mesh_shader() {
            return;
        }
        let (ms_spirv, ps_spirv) = build_minimal_mesh_triangle_spirv();
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
        let rt_id = 8100u64;
        let rb_id = 8101u64;
        let pso_spec = D3d12ExecGraphicsPsoSpec {
            id: 8102,
            vs_spirv: Vec::new(),
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: Some(ms_spirv),
            ps_spirv: Some(ps_spirv),
            bindings: Vec::new(),
            vs_inputs: Vec::new(),
            input_elements: Vec::new(),
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 8,
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
        };
        let resources = vec![
            D3d12ExecResourceSpec {
                id: rt_id,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: rb_id,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: rt_id,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 1.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::DispatchMesh {
                pso_id: 8102,
                bindings: Vec::new(),
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: rb_id,
                dst_offset: 0,
                row_pitch: 256,
                width: 4,
                height: 4,
                src_tex_id: rt_id,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let res = exec
            .execute_batch(
                &resources,
                &[],
                &[(rb_id, 256 * 4)],
                &[pso_spec],
                &[],
                &cmds,
                None,
            )
            .expect("mesh probe batch");
        let px = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == rb_id)
            .unwrap()
            .1[0..4];
        assert_eq!(
            px,
            [255, 0, 0, 255],
            "expected solid red from minimal MeshEXT"
        );
    }

    fn build_task_mesh_payload_triangle_spirv() -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        // TaskEXT writes vec4(0, 1, 0, 1) into TaskPayloadWorkgroupEXT and dispatches (1, 1, 1).
        let mut ts = vec![0x0723_0203u32, 0x0001_0500, 0, 64, 0];
        spv_inst(&mut ts, 17, &[1]); // Shader
        spv_inst(&mut ts, 17, &[5283]); // MeshShadingEXT
        let mut ext = Vec::new();
        spv_str(&mut ext, "SPV_EXT_mesh_shader");
        spv_inst(&mut ts, 10, &ext);
        spv_inst(&mut ts, 14, &[0, 1]);
        let mut tep = vec![5364, 1]; // TaskEXT
        spv_str(&mut tep, "main");
        tep.push(10);
        spv_inst(&mut ts, 15, &tep);
        spv_inst(&mut ts, 16, &[1, 17, 1, 1, 1]); // LocalSize 1,1,1
        spv_inst(&mut ts, 19, &[2]);
        spv_inst(&mut ts, 33, &[3, 2]);
        spv_inst(&mut ts, 22, &[4, 32]);
        spv_inst(&mut ts, 23, &[5, 4, 4]);
        spv_inst(&mut ts, 21, &[6, 32, 0]);
        spv_inst(&mut ts, 30, &[7, 5]);
        spv_inst(&mut ts, 32, &[8, 5402, 7]); // TaskPayloadWorkgroupEXT
        spv_inst(&mut ts, 32, &[9, 5402, 5]);
        spv_inst(&mut ts, 59, &[8, 10, 5402]);
        spv_inst(&mut ts, 43, &[6, 11, 0]);
        spv_inst(&mut ts, 43, &[6, 12, 1]);
        spv_inst(&mut ts, 43, &[4, 13, 0.0f32.to_bits()]);
        spv_inst(&mut ts, 43, &[4, 14, 1.0f32.to_bits()]);
        spv_inst(&mut ts, 44, &[5, 15, 13, 14, 13, 14]); // green
        spv_inst(&mut ts, 54, &[2, 1, 0, 3]);
        spv_inst(&mut ts, 248, &[20]);
        spv_inst(&mut ts, 65, &[9, 21, 10, 11]);
        spv_inst(&mut ts, 62, &[21, 15]);
        spv_inst(&mut ts, 5294, &[12, 12, 12, 10]); // OpEmitMeshTasksEXT
        spv_inst(&mut ts, 56, &[]);

        // MeshEXT reads TaskPayloadWorkgroupEXT color and emits 1 fullscreen triangle.
        let mut ms = vec![0x0723_0203u32, 0x0001_0500, 0, 80, 0];
        spv_inst(&mut ms, 17, &[1]); // Shader
        spv_inst(&mut ms, 17, &[5283]);
        let mut mext = Vec::new();
        spv_str(&mut mext, "SPV_EXT_mesh_shader");
        spv_inst(&mut ms, 10, &mext);
        spv_inst(&mut ms, 14, &[0, 1]);
        let mut mep = vec![5365, 1]; // MeshEXT
        spv_str(&mut mep, "main");
        mep.extend_from_slice(&[20, 21, 22, 23]);
        spv_inst(&mut ms, 15, &mep);
        spv_inst(&mut ms, 16, &[1, 17, 1, 1, 1]);
        spv_inst(&mut ms, 16, &[1, 26, 3]); // OutputVertices 3
        spv_inst(&mut ms, 16, &[1, 5270, 1]); // OutputPrimitivesEXT 1
        spv_inst(&mut ms, 16, &[1, 5298]); // OutputTrianglesEXT
        spv_inst(&mut ms, 71, &[12, 2]);
        spv_inst(&mut ms, 72, &[12, 0, 11, 0]);
        spv_inst(&mut ms, 71, &[21, 11, 5296]);
        spv_inst(&mut ms, 71, &[22, 30, 0]);
        spv_inst(&mut ms, 19, &[2]);
        spv_inst(&mut ms, 33, &[3, 2]);
        spv_inst(&mut ms, 22, &[4, 32]);
        spv_inst(&mut ms, 23, &[5, 4, 4]);
        spv_inst(&mut ms, 21, &[6, 32, 0]);
        spv_inst(&mut ms, 23, &[7, 6, 3]);
        spv_inst(&mut ms, 43, &[6, 8, 0]);
        spv_inst(&mut ms, 43, &[6, 9, 1]);
        spv_inst(&mut ms, 43, &[6, 10, 2]);
        spv_inst(&mut ms, 43, &[6, 11, 3]);
        spv_inst(&mut ms, 30, &[12, 5]);
        spv_inst(&mut ms, 28, &[13, 12, 11]);
        spv_inst(&mut ms, 28, &[14, 7, 9]);
        spv_inst(&mut ms, 32, &[15, 3, 13]);
        spv_inst(&mut ms, 32, &[16, 3, 14]);
        spv_inst(&mut ms, 32, &[17, 3, 5]);
        spv_inst(&mut ms, 32, &[18, 3, 7]);
        spv_inst(&mut ms, 28, &[19, 5, 11]);
        spv_inst(&mut ms, 32, &[24, 3, 19]);
        spv_inst(&mut ms, 30, &[25, 5]);
        spv_inst(&mut ms, 32, &[26, 5402, 25]);
        spv_inst(&mut ms, 32, &[27, 5402, 5]);
        spv_inst(&mut ms, 59, &[15, 20, 3]);
        spv_inst(&mut ms, 59, &[16, 21, 3]);
        spv_inst(&mut ms, 59, &[24, 22, 3]);
        spv_inst(&mut ms, 59, &[26, 23, 5402]);
        spv_inst(&mut ms, 43, &[4, 30, (-1.0f32).to_bits()]);
        spv_inst(&mut ms, 43, &[4, 31, 0.0f32.to_bits()]);
        spv_inst(&mut ms, 43, &[4, 32, 1.0f32.to_bits()]);
        spv_inst(&mut ms, 43, &[4, 33, 3.0f32.to_bits()]);
        spv_inst(&mut ms, 44, &[5, 34, 30, 30, 31, 32]);
        spv_inst(&mut ms, 44, &[5, 35, 33, 30, 31, 32]);
        spv_inst(&mut ms, 44, &[5, 36, 30, 33, 31, 32]);
        spv_inst(&mut ms, 44, &[7, 37, 8, 9, 10]);
        spv_inst(&mut ms, 54, &[2, 1, 0, 3]);
        spv_inst(&mut ms, 248, &[40]);
        spv_inst(&mut ms, 5295, &[11, 9]); // OpSetMeshOutputsEXT 3, 1
        spv_inst(&mut ms, 65, &[27, 49, 23, 8]);
        spv_inst(&mut ms, 61, &[5, 50, 49]);
        for (i, (idx_c, pos_c)) in [(8, 34), (9, 35), (10, 36)].into_iter().enumerate() {
            let pid = 41 + i as u32;
            let cid = 45 + i as u32;
            spv_inst(&mut ms, 65, &[17, pid, 20, idx_c, 8]);
            spv_inst(&mut ms, 62, &[pid, pos_c]);
            spv_inst(&mut ms, 65, &[17, cid, 22, idx_c]);
            spv_inst(&mut ms, 62, &[cid, 50]);
        }
        spv_inst(&mut ms, 65, &[18, 44, 21, 8]);
        spv_inst(&mut ms, 62, &[44, 37]);
        spv_inst(&mut ms, 253, &[]);
        spv_inst(&mut ms, 56, &[]);

        // Fragment shader forwards Location 0 input color to Location 0 output.
        let mut fs = vec![0x0723_0203u32, 0x0001_0500, 0, 32, 0];
        spv_inst(&mut fs, 17, &[1]);
        spv_inst(&mut fs, 14, &[0, 1]);
        let mut fep = vec![4, 1];
        spv_str(&mut fep, "main");
        fep.extend_from_slice(&[10, 11]);
        spv_inst(&mut fs, 15, &fep);
        spv_inst(&mut fs, 16, &[1, 7]);
        spv_inst(&mut fs, 71, &[10, 30, 0]);
        spv_inst(&mut fs, 71, &[11, 30, 0]);
        spv_inst(&mut fs, 19, &[2]);
        spv_inst(&mut fs, 33, &[3, 2]);
        spv_inst(&mut fs, 22, &[4, 32]);
        spv_inst(&mut fs, 23, &[5, 4, 4]);
        spv_inst(&mut fs, 32, &[6, 3, 5]);
        spv_inst(&mut fs, 32, &[7, 1, 5]);
        spv_inst(&mut fs, 59, &[6, 10, 3]);
        spv_inst(&mut fs, 59, &[7, 11, 1]);
        spv_inst(&mut fs, 54, &[2, 1, 0, 3]);
        spv_inst(&mut fs, 248, &[20]);
        spv_inst(&mut fs, 61, &[5, 21, 11]);
        spv_inst(&mut fs, 62, &[10, 21]);
        spv_inst(&mut fs, 253, &[]);
        spv_inst(&mut fs, 56, &[]);
        (ts, ms, fs)
    }

    fn build_fullscreen_vs_and_msaa_spec_fs() -> (Vec<u32>, Vec<u32>) {
        // Minimal VS emitting a fullscreen triangle from VertexIndex (0, 1, 2).
        let mut vs = vec![0x0723_0203u32, 0x0001_0500, 0, 48, 0];
        spv_inst(&mut vs, 17, &[1]);
        spv_inst(&mut vs, 14, &[0, 1]);
        let mut vep = vec![0, 1];
        spv_str(&mut vep, "main");
        vep.extend_from_slice(&[10, 11]);
        spv_inst(&mut vs, 15, &vep);
        spv_inst(&mut vs, 71, &[10, 11, 42]); // VertexIndex
        spv_inst(&mut vs, 71, &[11, 11, 0]); // Position
        spv_inst(&mut vs, 19, &[2]);
        spv_inst(&mut vs, 33, &[3, 2]);
        spv_inst(&mut vs, 22, &[4, 32]);
        spv_inst(&mut vs, 23, &[5, 4, 4]);
        spv_inst(&mut vs, 21, &[6, 32, 0]);
        spv_inst(&mut vs, 32, &[7, 1, 6]); // ptr Input u32
        spv_inst(&mut vs, 32, &[8, 3, 5]); // ptr Output vec4
        spv_inst(&mut vs, 59, &[7, 10, 1]);
        spv_inst(&mut vs, 59, &[8, 11, 3]);
        spv_inst(&mut vs, 43, &[6, 12, 1]);
        spv_inst(&mut vs, 43, &[6, 13, 2]);
        spv_inst(&mut vs, 43, &[4, 14, 2.0f32.to_bits()]);
        spv_inst(&mut vs, 43, &[4, 15, (-1.0f32).to_bits()]);
        spv_inst(&mut vs, 43, &[4, 16, 0.0f32.to_bits()]);
        spv_inst(&mut vs, 43, &[4, 17, 1.0f32.to_bits()]);
        spv_inst(&mut vs, 54, &[2, 1, 0, 3]);
        spv_inst(&mut vs, 248, &[20]);
        // u = float((vid << 1) & 2), v = float(vid & 2), pos = vec4(u*2-1, v*2-1, 0, 1)
        spv_inst(&mut vs, 61, &[6, 21, 10]);
        spv_inst(&mut vs, 196, &[6, 22, 21, 12]); // Shl 1
        spv_inst(&mut vs, 199, &[6, 23, 22, 13]); // And 2
        spv_inst(&mut vs, 199, &[6, 24, 21, 13]); // And 2
        spv_inst(&mut vs, 112, &[4, 25, 23]); // ConvertUToF
        spv_inst(&mut vs, 112, &[4, 26, 24]);
        spv_inst(&mut vs, 133, &[4, 27, 25, 14]);
        spv_inst(&mut vs, 129, &[4, 28, 27, 15]);
        spv_inst(&mut vs, 133, &[4, 29, 26, 14]);
        spv_inst(&mut vs, 129, &[4, 30, 29, 15]);
        spv_inst(&mut vs, 80, &[5, 31, 28, 30, 16, 17]);
        spv_inst(&mut vs, 62, &[11, 31]);
        spv_inst(&mut vs, 253, &[]);
        spv_inst(&mut vs, 56, &[]);

        // Fragment shader declaring SpecId 0 (u32, default 1):
        //   1 -> red (1,0,0,1), 4 -> green (0,1,0,1), other -> blue (0,0,1,1).
        let mut fs = vec![0x0723_0203u32, 0x0001_0500, 0, 48, 0];
        spv_inst(&mut fs, 17, &[1]);
        spv_inst(&mut fs, 14, &[0, 1]);
        let mut fep = vec![4, 1];
        spv_str(&mut fep, "main");
        fep.push(10);
        spv_inst(&mut fs, 15, &fep);
        spv_inst(&mut fs, 16, &[1, 7]);
        spv_inst(&mut fs, 71, &[10, 30, 0]); // Location 0
        spv_inst(&mut fs, 71, &[14, 1, 0]); // SpecId 0
        spv_inst(&mut fs, 19, &[2]);
        spv_inst(&mut fs, 33, &[3, 2]);
        spv_inst(&mut fs, 22, &[4, 32]);
        spv_inst(&mut fs, 23, &[5, 4, 4]);
        spv_inst(&mut fs, 32, &[6, 3, 5]);
        spv_inst(&mut fs, 21, &[7, 32, 0]); // u32
        spv_inst(&mut fs, 20, &[8]); // bool
        spv_inst(&mut fs, 59, &[6, 10, 3]);
        spv_inst(&mut fs, 43, &[4, 11, 0.0f32.to_bits()]);
        spv_inst(&mut fs, 43, &[4, 12, 1.0f32.to_bits()]);
        spv_inst(&mut fs, 43, &[7, 13, 1]);
        spv_inst(&mut fs, 50, &[7, 14, 1]); // OpSpecConstant u32 = 1
        spv_inst(&mut fs, 43, &[7, 15, 4]);
        spv_inst(&mut fs, 44, &[5, 16, 12, 11, 11, 12]); // red
        spv_inst(&mut fs, 44, &[5, 17, 11, 12, 11, 12]); // green
        spv_inst(&mut fs, 44, &[5, 18, 11, 11, 12, 12]); // blue
        spv_inst(&mut fs, 54, &[2, 1, 0, 3]);
        spv_inst(&mut fs, 248, &[20]);
        spv_inst(&mut fs, 170, &[8, 21, 14, 13]);
        spv_inst(&mut fs, 170, &[8, 22, 14, 15]);
        spv_inst(&mut fs, 169, &[5, 23, 22, 17, 18]);
        spv_inst(&mut fs, 169, &[5, 24, 21, 16, 23]);
        spv_inst(&mut fs, 62, &[10, 24]);
        spv_inst(&mut fs, 253, &[]);
        spv_inst(&mut fs, 56, &[]);
        (vs, fs)
    }

    fn build_spirv_with_uniform_binding(binding: u32) -> Vec<u32> {
        let mut spv = vec![0x0723_0203u32, 0x0001_0500, 0, 32, 0];
        spv_inst(&mut spv, 17, &[1]);
        spv_inst(&mut spv, 14, &[0, 1]);
        spv_inst(&mut spv, 71, &[10, 34, 0]); // DescriptorSet 0
        spv_inst(&mut spv, 71, &[10, 33, binding]); // Binding
        spv_inst(&mut spv, 22, &[2, 32]);
        spv_inst(&mut spv, 30, &[3, 2]);
        spv_inst(&mut spv, 32, &[4, 2, 3]); // Uniform
        spv_inst(&mut spv, 59, &[4, 10, 2]); // OpVariable Uniform
        spv
    }

    #[test]
    fn entry274_task_mesh_fragment_binding_validation_and_vuid_omission() {
        use crate::d3d12_vk_exec::descriptors::validate_spirv_declared_bindings;
        use crate::d3d12_vk_exec::pipelines::build_graphics_pipeline_stages;
        use crate::d3d12_vk_exec::types::{D3d12ExecShaderBindingSpec, PS_SPIRV_BINDING_OFFSET};

        let as_spv = build_spirv_with_uniform_binding(AS_SPIRV_BINDING_OFFSET);
        let ms_spv = build_spirv_with_uniform_binding(0);
        let ps_spv = build_spirv_with_uniform_binding(PS_SPIRV_BINDING_OFFSET);

        let full_bindings = [
            D3d12ExecShaderBindingSpec {
                kind: 0,
                register: 0,
                space: 0,
                spirv_binding: 0,
            },
            D3d12ExecShaderBindingSpec {
                kind: 0,
                register: 0,
                space: 0,
                spirv_binding: PS_SPIRV_BINDING_OFFSET,
            },
            D3d12ExecShaderBindingSpec {
                kind: 0,
                register: 0,
                space: 0,
                spirv_binding: AS_SPIRV_BINDING_OFFSET,
            },
        ];
        validate_spirv_declared_bindings("as", 1, &as_spv, &full_bindings).expect("as valid");
        validate_spirv_declared_bindings("ms", 1, &ms_spv, &full_bindings).expect("ms valid");
        validate_spirv_declared_bindings("ps", 1, &ps_spv, &full_bindings).expect("ps valid");

        // Missing AS binding must fail cleanly with InvalidInput.
        let no_as = &full_bindings[..2];
        let err = validate_spirv_declared_bindings("as", 1, &as_spv, no_as)
            .expect_err("undeclared AS binding must fail");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);

        // Missing MS binding must fail cleanly with InvalidInput.
        let no_ms = &full_bindings[1..];
        let err = validate_spirv_declared_bindings("ms", 1, &ms_spv, no_ms)
            .expect_err("undeclared MS binding must fail");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);

        // Verify VkPipelineShaderStageCreateInfo list and vertex-input omission flag.
        let entry = b"main\0";
        let (task_mesh_ps, is_mesh_tm) = build_graphics_pipeline_stages(
            entry,
            Some(1),
            None,
            None,
            Some(2),
            Some(3),
            Some(4),
            Some(5),
            ptr::null(),
        );
        assert!(is_mesh_tm);
        let stage_bits_tm: Vec<u32> = task_mesh_ps.iter().map(|s| s.stage).collect();
        assert_eq!(
            stage_bits_tm,
            vec![
                VK_SHADER_STAGE_TASK_BIT_EXT,
                VK_SHADER_STAGE_MESH_BIT_EXT,
                VK_SHADER_STAGE_FRAGMENT_BIT,
            ]
        );
        let modules_tm: Vec<VkShaderModule> = task_mesh_ps.iter().map(|s| s.module).collect();
        assert_eq!(modules_tm, vec![3, 4, 5]);

        let (mesh_only_ps, is_mesh_m) = build_graphics_pipeline_stages(
            entry,
            None,
            None,
            None,
            None,
            None,
            Some(4),
            Some(5),
            ptr::null(),
        );
        assert!(is_mesh_m);
        assert_eq!(
            mesh_only_ps.iter().map(|s| s.stage).collect::<Vec<_>>(),
            vec![VK_SHADER_STAGE_MESH_BIT_EXT, VK_SHADER_STAGE_FRAGMENT_BIT]
        );

        let (vs_ps, is_mesh_vs) = build_graphics_pipeline_stages(
            entry,
            Some(1),
            None,
            None,
            None,
            None,
            None,
            Some(5),
            ptr::null(),
        );
        assert!(!is_mesh_vs);
        assert_eq!(
            vs_ps.iter().map(|s| s.stage).collect::<Vec<_>>(),
            vec![
                crate::vulkan::VK_SHADER_STAGE_VERTEX_BIT,
                VK_SHADER_STAGE_FRAGMENT_BIT,
            ]
        );

        // Verify VS + TCS (HS) + TES (DS) + GS + PS ordering.
        let (tess_ps, is_mesh_tess) = build_graphics_pipeline_stages(
            entry,
            Some(1),
            Some(6),
            Some(7),
            Some(2),
            None,
            None,
            Some(5),
            ptr::null(),
        );
        assert!(!is_mesh_tess);
        assert_eq!(
            tess_ps.iter().map(|s| s.stage).collect::<Vec<_>>(),
            vec![
                crate::vulkan::VK_SHADER_STAGE_VERTEX_BIT,
                crate::vulkan::VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                crate::vulkan::VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                crate::d3d12_vk_exec::ffi::VK_SHADER_STAGE_GEOMETRY_BIT,
                VK_SHADER_STAGE_FRAGMENT_BIT,
            ]
        );
        assert_eq!(
            tess_ps.iter().map(|s| s.module).collect::<Vec<_>>(),
            vec![1, 6, 7, 2, 5]
        );
    }

    #[test]
    fn entry274_msaa_spec_constant_detection_and_vk_info_layout() {
        use crate::d3d12_vk_exec::pipelines::{
            spirv_declares_u32_spec_const, MsaaSpecConstant, MSAA_SAMPLE_COUNT_SPEC_ID,
        };
        use crate::vulkan::{VkSpecializationInfo, VkSpecializationMapEntry};

        assert_eq!(MSAA_SAMPLE_COUNT_SPEC_ID, 0);
        assert_eq!(std::mem::size_of::<VkSpecializationMapEntry>(), 16);
        assert_eq!(std::mem::align_of::<VkSpecializationMapEntry>(), 8);
        assert_eq!(std::mem::size_of::<VkSpecializationInfo>(), 32);
        assert_eq!(std::mem::align_of::<VkSpecializationInfo>(), 8);

        let (_vs, spec_fs) = build_fullscreen_vs_and_msaa_spec_fs();
        let (_ms, plain_fs) = build_minimal_mesh_triangle_spirv();

        assert!(spirv_declares_u32_spec_const(&spec_fs, 0));
        assert!(!spirv_declares_u32_spec_const(&spec_fs, 1));
        assert!(!spirv_declares_u32_spec_const(&plain_fs, 0));
        assert!(!spirv_declares_u32_spec_const(&[], 0));
        assert!(!spirv_declares_u32_spec_const(&[0xDEAD_BEEF; 8], 0));

        // Non-integer bool spec constant at SpecId 0 must NOT trigger a u32 specialization entry.
        let mut bool_spec = vec![0x0723_0203u32, 0x0001_0500, 0, 16, 0];
        spv_inst(&mut bool_spec, 71, &[5, 1, 0]);
        spv_inst(&mut bool_spec, 20, &[2]);
        spv_inst(&mut bool_spec, 48, &[2, 5]); // OpSpecConstantTrue
        assert!(!spirv_declares_u32_spec_const(&bool_spec, 0));

        assert!(MsaaSpecConstant::for_shader(Some(&plain_fs), 4).is_none());
        assert!(MsaaSpecConstant::for_shader(None, 4).is_none());

        for (raw, expected) in [(1, 1), (2, 2), (4, 4), (8, 8), (16, 16), (0, 1), (3, 1)] {
            let sc = MsaaSpecConstant::for_shader(Some(&spec_fs), raw).expect("spec constant");
            assert_eq!(sc.entry.constant_id, 0);
            assert_eq!(sc.entry.offset, 0);
            assert_eq!(sc.entry.size, 4);
            assert_eq!(sc.sample_count, expected);
            let info = sc.as_vk_info();
            assert_eq!(info.map_entry_count, 1);
            assert_eq!(info.data_size, 4);
            let read_back = unsafe { *info.p_data.cast::<u32>() };
            assert_eq!(read_back, expected);
        }
    }

    #[test]
    fn entry274_mesh_prewarm_key_and_alpc_cache_roundtrip() {
        use crate::d3d12_vk_exec::cache::{
            decode_pipeline_cache_blob, decode_spirv_blob, encode_pipeline_cache_blob,
            encode_spirv_blob, infer_shader_stage_tag, PipelineCacheDeviceKey,
        };
        use crate::d3d12_vk_exec::pipelines::{gfx_pipeline_prewarm_key, GfxPipelineKey};
        use crate::d3d12_vk_exec::types::{D3d12ExecStencilOpDesc, D3d12ShaderContainerKind};
        use al_shader::{CompiledDxbcShader, ShaderStage, SpirvCompileResult};

        let (ts, ms, fs) = build_task_mesh_payload_triangle_spirv();
        let base_spec = D3d12ExecGraphicsPsoSpec {
            id: 9001,
            vs_spirv: Vec::new(),
            gs_spirv: None,
            as_spirv: Some(ts.clone()),
            ms_spirv: Some(ms.clone()),
            ps_spirv: Some(fs),
            bindings: Vec::new(),
            vs_inputs: Vec::new(),
            input_elements: Vec::new(),
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 8,
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
        };
        let key_1x = GfxPipelineKey {
            pso_id: 9001,
            strides: Vec::new(),
            topology: 0,
            rt_formats: vec![28],
            depth_format: 0,
            sample_count: 1,
            primitive_restart_enable: false,
        };
        let key_4x = GfxPipelineKey {
            sample_count: 4,
            ..key_1x.clone()
        };
        let mut no_task = base_spec.clone();
        no_task.as_spirv = None;
        let mut diff_ms = base_spec.clone();
        diff_ms.ms_spirv = Some(build_minimal_mesh_triangle_spirv().0);
        let mut with_gs = base_spec.clone();
        with_gs.gs_spirv = Some(vec![0x0723_0203u32, 0x0001_0500, 0, 1, 0]);

        let no_ext = crate::d3d12_vk_exec::D3d12ExecGraphicsPsoExt::default();
        let with_tess_ext = no_ext.clone().with_tessellation(
            vec![0x0723_0203u32, 0x0001_0500, 0, 1, 0],
            vec![0x0723_0203u32, 0x0001_0500, 0, 2, 0],
            3,
        );
        let with_cons_ext = no_ext
            .clone()
            .with_conservative_raster(crate::d3d12_vk_exec::D3d12ExecConservativeRasterMode::On);
        let with_logic_xor_ext = no_ext
            .clone()
            .with_logic_op(true, crate::d3d12_vk_exec::D3d12ExecLogicOp::Xor);
        let with_logic_or_ext = no_ext
            .clone()
            .with_logic_op(true, crate::d3d12_vk_exec::D3d12ExecLogicOp::Or);
        let p_base = gfx_pipeline_prewarm_key(&key_1x, &base_spec, &no_ext);
        assert_eq!(
            p_base,
            gfx_pipeline_prewarm_key(&key_1x, &base_spec, &no_ext)
        );
        assert_ne!(
            p_base,
            gfx_pipeline_prewarm_key(&key_4x, &base_spec, &no_ext)
        );
        assert_ne!(p_base, gfx_pipeline_prewarm_key(&key_1x, &no_task, &no_ext));
        assert_ne!(p_base, gfx_pipeline_prewarm_key(&key_1x, &diff_ms, &no_ext));
        assert_ne!(p_base, gfx_pipeline_prewarm_key(&key_1x, &with_gs, &no_ext));
        assert_ne!(
            p_base,
            gfx_pipeline_prewarm_key(&key_1x, &base_spec, &with_tess_ext)
        );
        assert_ne!(
            p_base,
            gfx_pipeline_prewarm_key(&key_1x, &base_spec, &with_cons_ext)
        );
        let p_xor = gfx_pipeline_prewarm_key(&key_1x, &base_spec, &with_logic_xor_ext);
        let p_or = gfx_pipeline_prewarm_key(&key_1x, &base_spec, &with_logic_or_ext);
        assert_ne!(p_base, p_xor);
        assert_ne!(p_xor, p_or);

        // ALPC cache key round-trip.
        let dev_key = PipelineCacheDeviceKey {
            vendor_id: 0x10005,
            device_id: 0,
            driver_version: 24,
            pipeline_cache_uuid: [0x27; 16],
        };
        let payload = b"mesh-task-vk-pipeline-cache-payload";
        let alpc = encode_pipeline_cache_blob(&dev_key, payload);
        assert_eq!(
            decode_pipeline_cache_blob(&alpc, &dev_key).as_deref(),
            Some(&payload[..])
        );

        // ALSP round-trip for Amplification and Mesh shader stages.
        for (stage, words, name) in [
            (ShaderStage::Amplification, ts, "entry274_task"),
            (ShaderStage::Mesh, ms, "entry274_mesh"),
        ] {
            let validation = al_shader::validate_spirv(&words).expect("valid mesh/task SPIR-V");
            let compiled = CompiledDxbcShader {
                name: name.to_string(),
                stage,
                wave_target: al_shader::WaveTarget::Wave32,
                decoded_instruction_count: 1,
                lowered_ir_ops: 1,
                has_dxil: true,
                bindings: Vec::new(),
                workgroup_size: [1, 1, 1],
                input_signature: Vec::new(),
                output_signature: Vec::new(),
                spirv: SpirvCompileResult {
                    words: words.clone(),
                    validation,
                },
            };
            let digest = [0x42u8; 32];
            let blob =
                encode_spirv_blob(&digest, D3d12ShaderContainerKind::DxilContainer, &compiled);
            let (kind, decoded) = decode_spirv_blob(&blob, &digest, name).expect("ALSP decode");
            assert_eq!(kind, D3d12ShaderContainerKind::DxilContainer);
            assert_eq!(decoded.stage, stage);
            assert_eq!(decoded.spirv.words, words);
        }

        // infer_shader_stage_tag handles DXIL stage codes 13 (Mesh) and 14 (Amplification).
        let make_dxil_stub = |stage_code: u32| -> Vec<u8> {
            let mut b = Vec::with_capacity(64);
            b.extend_from_slice(b"DXBC");
            b.extend_from_slice(&[0u8; 24]);
            b.extend_from_slice(&1u32.to_le_bytes()); // chunk count
            b.extend_from_slice(&36u32.to_le_bytes()); // chunk offset
            b.extend_from_slice(b"DXIL");
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(stage_code << 16 | 0x0065).to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes());
            b
        };
        assert_eq!(infer_shader_stage_tag(&make_dxil_stub(13), "x"), "ms");
        assert_eq!(infer_shader_stage_tag(&make_dxil_stub(14), "x"), "as");
        assert_eq!(infer_shader_stage_tag(&[], "shadow_mesh"), "ms");
        assert_eq!(infer_shader_stage_tag(&[], "cull_task"), "as");
    }

    #[test]
    fn entry274_live_lavapipe_task_mesh_and_msaa_spec_const_conformance() {
        use crate::d3d12_vk_exec::types::{
            D3d12ExecCommand, D3d12ExecRenderTarget, D3d12ExecResourceKind, D3d12ExecResourceSpec,
            D3d12ExecStencilOpDesc,
        };
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = crate::vulkan::VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let has_mesh = vk_dev.supports_mesh_shader();
        let has_task = vk_dev.supports_task_shader();
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let make_pso = |id: u64,
                        vs: Vec<u32>,
                        as_s: Option<Vec<u32>>,
                        ms_s: Option<Vec<u32>>,
                        ps_s: Option<Vec<u32>>,
                        sample_count: u32| D3d12ExecGraphicsPsoSpec {
            id,
            vs_spirv: vs,
            gs_spirv: None,
            as_spirv: as_s,
            ms_spirv: ms_s,
            ps_spirv: ps_s,
            bindings: Vec::new(),
            vs_inputs: Vec::new(),
            input_elements: Vec::new(),
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 8,
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
        };

        let (ts_spirv, ms_spirv, tm_ps_spirv) = build_task_mesh_payload_triangle_spirv();
        // Amplification shader without a mesh shader must always be rejected as InvalidInput.
        let bad_as_pso = make_pso(8200, Vec::new(), Some(ts_spirv.clone()), None, None, 1);
        let err = exec
            .ensure_graphics_pso_data(&bad_as_pso)
            .expect_err("AS without MS must fail");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);

        if !has_mesh {
            let mesh_pso = make_pso(8201, Vec::new(), None, Some(ms_spirv), Some(tm_ps_spirv), 1);
            let err = exec
                .ensure_graphics_pso_data(&mesh_pso)
                .expect_err("unsupported mesh shader must fail gracefully");
            assert_eq!(err.kind(), ErrorKind::Unsupported);
        } else if has_task {
            let rt_id = 8210u64;
            let rb_id = 8211u64;
            let tm_pso = make_pso(
                8212,
                Vec::new(),
                Some(ts_spirv),
                Some(ms_spirv),
                Some(tm_ps_spirv),
                1,
            );
            let resources = vec![
                D3d12ExecResourceSpec {
                    id: rt_id,
                    kind: D3d12ExecResourceKind::Texture2D {
                        width: 4,
                        height: 4,
                        mip_levels: 1,
                        dxgi_format: 28,
                        is_depth: false,
                        is_rtv: true,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: rb_id,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256 * 4,
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                },
            ];
            let cmds = vec![
                D3d12ExecCommand::ClearRtv {
                    resource_id: rt_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.0, 0.0, 0.0, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![D3d12ExecRenderTarget::mip(rt_id, 0)],
                    dsv: None,
                },
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                D3d12ExecCommand::DispatchMesh {
                    pso_id: 8212,
                    bindings: Vec::new(),
                    x: 1,
                    y: 1,
                    z: 1,
                },
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: rb_id,
                    dst_offset: 0,
                    row_pitch: 256,
                    width: 4,
                    height: 4,
                    src_tex_id: rt_id,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ];
            let res = exec
                .execute_batch(
                    &resources,
                    &[],
                    &[(rb_id, 256 * 4)],
                    &[tm_pso],
                    &[],
                    &cmds,
                    None,
                )
                .expect("Task+Mesh+Fragment payload draw");
            let px = &res
                .readback_buffers
                .iter()
                .find(|(id, _)| *id == rb_id)
                .unwrap()
                .1[0..4];
            assert_eq!(
                px,
                [0, 255, 0, 255],
                "expected green from TaskPayloadWorkgroupEXT -> MeshEXT -> Fragment"
            );
        }

        // Dynamic SpecId 0 MSAA specialization constant verification (1x -> red, 4x -> green).
        let (fs_vs, spec_fs) = build_fullscreen_vs_and_msaa_spec_fs();
        let pso_1x = make_pso(8220, fs_vs.clone(), None, None, Some(spec_fs.clone()), 1);
        let pso_4x = make_pso(8221, fs_vs, None, None, Some(spec_fs), 4);
        let resources = vec![
            D3d12ExecResourceSpec {
                id: 8230,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 8231,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 8232,
                kind: D3d12ExecResourceKind::Texture2DMsaa {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    sample_count: 4,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 8233,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 8234,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];
        let cmds = vec![
            // 1x pass
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(8230, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 8220,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 8231,
                dst_offset: 0,
                row_pitch: 256,
                width: 4,
                height: 4,
                src_tex_id: 8230,
                src_mip: 0,
                src_array_slice: 0,
            },
            // 4x MSAA pass -> resolve -> readback
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(8232, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 8221,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ResolveSubresource {
                dst_id: 8233,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [0, 0],
                src_id: 8232,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [0, 0],
                extent: [4, 4],
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 8234,
                dst_offset: 0,
                row_pitch: 256,
                width: 4,
                height: 4,
                src_tex_id: 8233,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let res = exec
            .execute_batch(
                &resources,
                &[],
                &[(8231, 256 * 4), (8234, 256 * 4)],
                &[pso_1x, pso_4x],
                &[],
                &cmds,
                None,
            )
            .expect("SpecId 0 MSAA draw batch");
        let px_1x = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 8231)
            .unwrap()
            .1[0..4];
        let px_4x = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 8234)
            .unwrap()
            .1[0..4];
        assert_eq!(px_1x, [255, 0, 0, 255], "expected red for SpecId 0 == 1");
        assert_eq!(px_4x, [0, 255, 0, 255], "expected green for SpecId 0 == 4");

        // Exercise vkCmdDrawMeshTasksIndirectEXT validation helper cleanly.
        let indirect_res =
            record_draw_mesh_tasks_indirect(&exec, ptr::null_mut(), 999_999, 2, 1, 12);
        if exec.fns.cmd_draw_mesh_tasks_indirect_ext.is_some() {
            assert_eq!(
                indirect_res.expect_err("unaligned").kind(),
                ErrorKind::InvalidInput
            );
            assert!(
                record_draw_mesh_tasks_indirect(&exec, ptr::null_mut(), 999_999, 0, 0, 12).is_ok()
            );
            assert_eq!(
                record_draw_mesh_tasks_indirect(&exec, ptr::null_mut(), 999_999, 0, 1, 10)
                    .expect_err("unaligned stride")
                    .kind(),
                ErrorKind::InvalidInput
            );
            assert_eq!(
                record_draw_mesh_tasks_indirect(&exec, ptr::null_mut(), 999_999, 0, 1, 8)
                    .expect_err("too-small stride")
                    .kind(),
                ErrorKind::InvalidInput
            );
        } else {
            assert_eq!(
                indirect_res.expect_err("unsupported").kind(),
                ErrorKind::Unsupported
            );
        }

        // Exercise vkCmdDrawMeshTasksIndirectCountEXT validation helper cleanly.
        let count_res = record_draw_mesh_tasks_indirect_count(
            &exec,
            ptr::null_mut(),
            999_999,
            0,
            999_998,
            2,
            1,
            12,
        );
        if exec.fns.cmd_draw_mesh_tasks_indirect_count_ext.is_some() {
            assert_eq!(
                count_res.expect_err("unaligned count offset").kind(),
                ErrorKind::InvalidInput
            );
            assert!(record_draw_mesh_tasks_indirect_count(
                &exec,
                ptr::null_mut(),
                999_999,
                0,
                999_998,
                0,
                0,
                12
            )
            .is_ok());
            assert_eq!(
                record_draw_mesh_tasks_indirect_count(
                    &exec,
                    ptr::null_mut(),
                    999_999,
                    0,
                    999_998,
                    0,
                    1,
                    8
                )
                .expect_err("too-small stride")
                .kind(),
                ErrorKind::InvalidInput
            );
        } else {
            assert_eq!(
                count_res.expect_err("unsupported").kind(),
                ErrorKind::Unsupported
            );
        }
    }

    #[test]
    fn strip_invariant_decorations_removes_only_invariant_for_llvmpipe() {
        assert!(is_llvmpipe_mesh_adapter(0x10005, "software"));
        assert!(is_llvmpipe_mesh_adapter(
            0,
            "llvmpipe (LLVM 21.1.8, 256 bits)"
        ));
        assert!(!is_llvmpipe_mesh_adapter(
            0x10de,
            "NVIDIA GeForce RTX 4060 Ti"
        ));

        let mut spv = vec![SPV_MAGIC, 0x0001_0500, 0, 32, 0];
        // OpDecorate %14 Location 0 (must stay)
        spv_inst(&mut spv, SPV_OP_DECORATE, &[14, 30, 0]);
        // OpDecorate %14 Invariant (must be removed)
        spv_inst(&mut spv, SPV_OP_DECORATE, &[14, SPV_DECORATION_INVARIANT]);
        // OpMemberDecorate %10 0 BuiltIn Position (must stay)
        spv_inst(&mut spv, SPV_OP_MEMBER_DECORATE, &[10, 0, 11, 0]);
        // OpMemberDecorate %10 0 Invariant (must be removed)
        spv_inst(
            &mut spv,
            SPV_OP_MEMBER_DECORATE,
            &[10, 0, SPV_DECORATION_INVARIANT],
        );
        // OpDecorate %15 NoPerspective (decoration 13, must stay)
        spv_inst(&mut spv, SPV_OP_DECORATE, &[15, 13]);

        let stripped = strip_invariant_decorations(&spv);
        assert!(matches!(stripped, Cow::Owned(_)));
        assert_eq!(stripped.len(), spv.len() - 7);

        // Calling again hits the zero-alloc borrowed fast path.
        let again = strip_invariant_decorations(&stripped);
        assert!(matches!(again, Cow::Borrowed(_)));

        // Non-SPIR-V input passes through unchanged.
        let raw = [1u32, 2, 3];
        assert!(matches!(
            strip_invariant_decorations(&raw),
            Cow::Borrowed(_)
        ));
    }
}
