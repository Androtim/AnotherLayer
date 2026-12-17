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
}
