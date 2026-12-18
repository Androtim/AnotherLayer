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
use std::ptr;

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
    let ms_mod = match exec.create_shader_module(&remapped_ms) {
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
}
