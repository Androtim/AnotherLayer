//! Graphics and compute PSO compilation, vertex input translation, shader module creation,
//! and Vulkan `VkPipelineCache` integration.

use super::descriptors::CompiledPsoSetLayout;
use super::ffi::{
    d3d12_blend_op_to_vk, d3d12_blend_to_vk, d3d12_cmp_to_vk, d3d12_stencil_op_to_vk,
    d3d12_topology_to_vk, dxgi_format_byte_size, dxgi_to_vk_vertex_format, vk_format_has_stencil,
    VkComputePipelineCreateInfo, VkDescriptorSetLayout, VK_CULL_MODE_BACK_BIT,
    VK_CULL_MODE_FRONT_BIT, VK_CULL_MODE_NONE, VK_FRONT_FACE_CLOCKWISE,
    VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_POLYGON_MODE_FILL, VK_POLYGON_MODE_LINE,
    VK_SHADER_STAGE_ALL_GRAPHICS, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
};
use super::mesh;
use super::types::{
    D3d12ExecComputePsoSpec, D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement,
    D3d12ExecStencilOpDesc,
};
use super::D3d12VkExecutor;
use crate::vulkan::{
    VkGraphicsPipelineCreateInfo, VkPipeline, VkPipelineColorBlendAttachmentState,
    VkPipelineColorBlendStateCreateInfo, VkPipelineDepthStencilStateCreateInfo,
    VkPipelineDynamicStateCreateInfo, VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout,
    VkPipelineMultisampleStateCreateInfo, VkPipelineRasterizationStateCreateInfo,
    VkPipelineRenderingCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPipelineVertexInputStateCreateInfo, VkPipelineViewportStateCreateInfo, VkShaderModule,
    VkShaderModuleCreateInfo, VkStencilOpState, VkVertexInputAttributeDescription,
    VkVertexInputBindingDescription, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
    VK_DYNAMIC_STATE_DEPTH_BOUNDS, VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR,
    VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_VIEWPORT,
    VK_NULL_HANDLE, VK_SAMPLE_COUNT_1_BIT, VK_SHADER_STAGE_FRAGMENT_BIT,
    VK_SHADER_STAGE_VERTEX_BIT, VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL, VK_SUCCESS, VK_VERTEX_INPUT_RATE_INSTANCE,
    VK_VERTEX_INPUT_RATE_VERTEX,
};
use al_core::{AlError, ErrorKind};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct GfxPipelineKey {
    pub pso_id: u64,
    pub strides: Vec<(u32, u32)>,
    pub topology: u32,
    pub rt_formats: Vec<u32>,
    pub depth_format: u32,
    pub sample_count: u32,
}

pub(super) struct CachedComputePipe {
    pub layout: CompiledPsoSetLayout,
    pub shader: VkShaderModule,
    pub pipeline: VkPipeline,
}

pub(super) struct CachedGraphicsPsoData {
    pub spec: D3d12ExecGraphicsPsoSpec,
    pub layout: CompiledPsoSetLayout,
    pub vs_mod: Option<VkShaderModule>,
    pub gs_mod: Option<VkShaderModule>,
    pub as_mod: Option<VkShaderModule>,
    pub ms_mod: Option<VkShaderModule>,
    pub ps_mod: Option<VkShaderModule>,
}

pub(super) type ResolvedGfxPipeline = (
    VkPipeline,
    VkPipelineLayout,
    VkDescriptorSetLayout,
    Vec<(u32, u32, u32)>,
);

/// Builds Vulkan vertex binding and attribute descriptions from D3D12 input elements,
/// preserving `PER_INSTANCE_DATA` vs `PER_VERTEX_DATA` input rates per slot.
pub(super) fn build_vertex_input_descs(
    input_elements: &[D3d12ExecInputElement],
    vs_inputs: &[(String, u32, u32)],
    vb_strides: &BTreeMap<u32, u32>,
) -> (
    Vec<VkVertexInputBindingDescription>,
    Vec<VkVertexInputAttributeDescription>,
) {
    let mut running_offsets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut attr_descs = Vec::new();
    let mut used_slots = BTreeSet::new();
    let mut slot_per_instance: BTreeMap<u32, bool> = BTreeMap::new();
    for elem in input_elements {
        let offset = if elem.aligned_byte_offset == u32::MAX {
            *running_offsets.get(&elem.input_slot).unwrap_or(&0)
        } else {
            elem.aligned_byte_offset
        };
        let fmt_bytes = dxgi_format_byte_size(elem.dxgi_format).max(4);
        running_offsets.insert(elem.input_slot, offset + fmt_bytes);
        used_slots.insert(elem.input_slot);
        if elem.input_slot_class == 1 {
            slot_per_instance.insert(elem.input_slot, true);
        }
        let loc = vs_inputs
            .iter()
            .find(|(name, idx, _)| {
                name.eq_ignore_ascii_case(&elem.semantic_name) && *idx == elem.semantic_index
            })
            .map(|&(_, _, reg)| reg);
        if let Some(location) = loc {
            attr_descs.push(VkVertexInputAttributeDescription {
                location,
                binding: elem.input_slot,
                format: dxgi_to_vk_vertex_format(elem.dxgi_format),
                offset,
            });
        }
    }
    let mut binding_descs = Vec::new();
    for &slot in &used_slots {
        let stride = vb_strides
            .get(&slot)
            .copied()
            .unwrap_or_else(|| running_offsets.get(&slot).copied().unwrap_or(16));
        let input_rate = if slot_per_instance.get(&slot).copied().unwrap_or(false) {
            VK_VERTEX_INPUT_RATE_INSTANCE
        } else {
            VK_VERTEX_INPUT_RATE_VERTEX
        };
        binding_descs.push(VkVertexInputBindingDescription {
            binding: slot,
            stride,
            input_rate,
        });
    }
    (binding_descs, attr_descs)
}

impl D3d12VkExecutor {
    pub(super) fn create_shader_module(&self, words: &[u32]) -> Result<VkShaderModule, AlError> {
        let ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: std::mem::size_of_val(words),
            p_code: words.as_ptr(),
        };
        let mut sm: VkShaderModule = VK_NULL_HANDLE;
        if unsafe {
            (self.vk_dev.device_fns().create_shader_module)(
                self.vk_dev.vk_device(),
                &ci,
                ptr::null(),
                &mut sm,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateShaderModule failed",
            ));
        }
        Ok(sm)
    }

    pub(super) fn ensure_compute_pso(
        &mut self,
        spec: &D3d12ExecComputePsoSpec,
    ) -> Result<(), AlError> {
        if self.cmp_pipelines.contains_key(&spec.id) {
            return Ok(());
        }
        let layout = self.build_layout_for_bindings(&spec.bindings, VK_SHADER_STAGE_COMPUTE_BIT)?;
        let cs_words = layout.remap_spirv(&spec.cs_spirv);
        let shader = match self.create_shader_module(&cs_words) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    (self.vk_dev.device_fns().destroy_pipeline_layout)(
                        self.vk_dev.vk_device(),
                        layout.pipe_layout,
                        ptr::null(),
                    );
                    (self.fns.destroy_descriptor_set_layout)(
                        self.vk_dev.vk_device(),
                        layout.set_layout,
                        ptr::null(),
                    );
                }
                return Err(e);
            }
        };
        let entry = b"main\0";
        let ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: layout.pipe_layout,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = VK_NULL_HANDLE;
        if unsafe {
            (self.fns.create_compute_pipelines)(
                self.vk_dev.vk_device(),
                self.pipeline_cache,
                1,
                &ci,
                ptr::null(),
                &mut pipeline,
            )
        } != VK_SUCCESS
        {
            unsafe {
                (self.vk_dev.device_fns().destroy_shader_module)(
                    self.vk_dev.vk_device(),
                    shader,
                    ptr::null(),
                );
                (self.vk_dev.device_fns().destroy_pipeline_layout)(
                    self.vk_dev.vk_device(),
                    layout.pipe_layout,
                    ptr::null(),
                );
                (self.fns.destroy_descriptor_set_layout)(
                    self.vk_dev.vk_device(),
                    layout.set_layout,
                    ptr::null(),
                );
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateComputePipelines failed",
            ));
        }
        self.pipelines_compiled_since_flush += 1;
        if let Ok(mut st) = self.cache_stats.lock() {
            st.pipelines_compiled += 1;
        }
        self.cmp_pipelines.insert(
            spec.id,
            CachedComputePipe {
                layout,
                shader,
                pipeline,
            },
        );
        Ok(())
    }

    pub(super) fn ensure_graphics_pso_data(
        &mut self,
        spec: &D3d12ExecGraphicsPsoSpec,
    ) -> Result<(), AlError> {
        if self.gfx_pso_data.contains_key(&spec.id) {
            return Ok(());
        }
        let is_mesh = spec.ms_spirv.is_some();
        let stage_flags = if is_mesh {
            mesh::mesh_descriptor_stage_flags(
                spec.as_spirv.is_some(),
                self.vk_dev.supports_task_shader(),
            )
        } else {
            VK_SHADER_STAGE_ALL_GRAPHICS
        };
        let layout = self.build_layout_for_bindings(&spec.bindings, stage_flags)?;
        let (vs_mod, gs_mod, as_mod, ms_mod) = if let Some(ms_words) = &spec.ms_spirv {
            let (as_m, ms_m) = mesh::create_mesh_modules(self, spec, ms_words, &layout)?;
            (None, None, as_m, Some(ms_m))
        } else {
            let vs_words = layout.remap_spirv(&spec.vs_spirv);
            let vs = self.create_shader_module(&vs_words)?;
            let gs = match &spec.gs_spirv {
                Some(words) => {
                    let gs_words = layout.remap_spirv(words);
                    Some(self.create_shader_module(&gs_words)?)
                }
                None => None,
            };
            (Some(vs), gs, None, None)
        };
        let ps_mod = match &spec.ps_spirv {
            Some(words) => {
                let ps_words = layout.remap_spirv(words);
                Some(self.create_shader_module(&ps_words)?)
            }
            None => None,
        };
        self.gfx_pso_data.insert(
            spec.id,
            CachedGraphicsPsoData {
                spec: spec.clone(),
                layout,
                vs_mod,
                gs_mod,
                as_mod,
                ms_mod,
                ps_mod,
            },
        );
        Ok(())
    }

    pub(super) fn get_or_create_graphics_pipeline(
        &mut self,
        pso_id: u64,
        vb_strides: &BTreeMap<u32, u32>,
        d3d_topology: u32,
        rt_formats: &[u32],
        depth_format: u32,
        sample_count: u32,
    ) -> Result<ResolvedGfxPipeline, AlError> {
        let pso_data = self.gfx_pso_data.get(&pso_id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("missing graphics PSO {pso_id}"),
            )
        })?;
        let is_mesh = pso_data.ms_mod.is_some();
        let mut strides_vec: Vec<(u32, u32)> = if is_mesh {
            Vec::new()
        } else {
            vb_strides.iter().map(|(&k, &v)| (k, v)).collect()
        };
        strides_vec.sort_by_key(|x| x.0);
        let eff_samples = match sample_count {
            2 | 4 | 8 | 16 => sample_count,
            _ => match pso_data.spec.sample_count {
                2 | 4 | 8 | 16 => pso_data.spec.sample_count,
                _ => 1,
            },
        };
        let key = GfxPipelineKey {
            pso_id,
            strides: strides_vec,
            topology: if is_mesh { 0 } else { d3d_topology },
            rt_formats: rt_formats.to_vec(),
            depth_format,
            sample_count: eff_samples,
        };
        let pipe_layout = pso_data.layout.pipe_layout;
        let set_layout = pso_data.layout.set_layout;
        let binding_defs = pso_data.layout.binding_defs.clone();
        if let Some(&pipe) = self.gfx_pipelines.get(&key) {
            return Ok((pipe, pipe_layout, set_layout, binding_defs));
        }

        let spec = &pso_data.spec;
        let entry = b"main\0";
        let mut stages = Vec::with_capacity(4);
        if let Some(ms) = pso_data.ms_mod {
            mesh::append_mesh_shader_stages(&mut stages, entry, pso_data.as_mod, ms);
        } else {
            if let Some(vs) = pso_data.vs_mod {
                stages.push(VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_VERTEX_BIT,
                    module: vs,
                    p_name: entry.as_ptr(),
                    p_specialization_info: ptr::null(),
                });
            }
            if let Some(gs) = pso_data.gs_mod {
                stages.push(VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_GEOMETRY_BIT,
                    module: gs,
                    p_name: entry.as_ptr(),
                    p_specialization_info: ptr::null(),
                });
            }
        }
        if let Some(ps) = pso_data.ps_mod {
            stages.push(VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: ps,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            });
        }

        let (binding_descs, attr_descs) =
            build_vertex_input_descs(&spec.input_elements, &spec.vs_inputs, vb_strides);

        let vi = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: binding_descs.len() as u32,
            p_vertex_binding_descriptions: if binding_descs.is_empty() {
                ptr::null()
            } else {
                binding_descs.as_ptr()
            },
            vertex_attribute_description_count: attr_descs.len() as u32,
            p_vertex_attribute_descriptions: if attr_descs.is_empty() {
                ptr::null()
            } else {
                attr_descs.as_ptr()
            },
        };
        let ia = VkPipelineInputAssemblyStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            topology: d3d12_topology_to_vk(d3d_topology),
            primitive_restart_enable: 0,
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
            depth_clamp_enable: 0,
            rasterizer_discard_enable: 0,
            polygon_mode: if spec.fill_mode == 2 {
                VK_POLYGON_MODE_LINE
            } else {
                VK_POLYGON_MODE_FILL
            },
            cull_mode: match spec.cull_mode {
                1 => VK_CULL_MODE_NONE,
                2 => VK_CULL_MODE_FRONT_BIT,
                3 => VK_CULL_MODE_BACK_BIT,
                _ => VK_CULL_MODE_NONE,
            },
            front_face: if spec.front_ccw {
                VK_FRONT_FACE_COUNTER_CLOCKWISE
            } else {
                VK_FRONT_FACE_CLOCKWISE
            },
            depth_bias_enable: u32::from(
                spec.depth_bias != 0 || spec.slope_scaled_depth_bias != 0.0,
            ),
            depth_bias_constant_factor: spec.depth_bias as f32,
            depth_bias_clamp: 0.0,
            depth_bias_slope_factor: spec.slope_scaled_depth_bias,
            line_width: 1.0,
        };
        let raster_samples = match eff_samples {
            2 => 2,
            4 => 4,
            8 => 8,
            16 => 16,
            _ => VK_SAMPLE_COUNT_1_BIT,
        };
        let ms = VkPipelineMultisampleStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            rasterization_samples: raster_samples,
            sample_shading_enable: 0,
            min_sample_shading: 1.0,
            p_sample_mask: ptr::null(),
            alpha_to_coverage_enable: 0,
            alpha_to_one_enable: 0,
        };
        let has_stencil = vk_format_has_stencil(depth_format);
        let to_vk_stencil = |op: &D3d12ExecStencilOpDesc| VkStencilOpState {
            fail_op: d3d12_stencil_op_to_vk(op.fail_op),
            pass_op: d3d12_stencil_op_to_vk(op.pass_op),
            depth_fail_op: d3d12_stencil_op_to_vk(op.depth_fail_op),
            compare_op: d3d12_cmp_to_vk(op.func),
            compare_mask: u32::from(spec.stencil_read_mask),
            write_mask: u32::from(spec.stencil_write_mask),
            reference: 0,
        };
        let ds = VkPipelineDepthStencilStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            depth_test_enable: u32::from(spec.depth_enable && depth_format != 0),
            depth_write_enable: u32::from(spec.depth_write && depth_format != 0),
            depth_compare_op: d3d12_cmp_to_vk(spec.depth_func),
            depth_bounds_test_enable: u32::from(
                spec.depth_bounds_test_enable && self.vk_dev.supports_depth_bounds(),
            ),
            stencil_test_enable: u32::from(spec.stencil_enable && has_stencil),
            front: to_vk_stencil(&spec.front_stencil),
            back: to_vk_stencil(&spec.back_stencil),
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
        };

        let mut blend_atts = Vec::with_capacity(rt_formats.len());
        for i in 0..rt_formats.len() {
            let slot = i.min(7);
            let wm = u32::from(spec.write_mask[slot] & 0xF);
            blend_atts.push(VkPipelineColorBlendAttachmentState {
                blend_enable: u32::from(spec.blend_enable[slot]),
                src_color_blend_factor: d3d12_blend_to_vk(spec.src_blend[slot]),
                dst_color_blend_factor: d3d12_blend_to_vk(spec.dst_blend[slot]),
                color_blend_op: d3d12_blend_op_to_vk(spec.blend_op[slot]),
                src_alpha_blend_factor: d3d12_blend_to_vk(spec.src_blend_alpha[slot]),
                dst_alpha_blend_factor: d3d12_blend_to_vk(spec.dst_blend_alpha[slot]),
                alpha_blend_op: d3d12_blend_op_to_vk(spec.blend_op_alpha[slot]),
                color_write_mask: wm,
            });
        }
        let cb = VkPipelineColorBlendStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            logic_op_enable: 0,
            logic_op: 0,
            attachment_count: blend_atts.len() as u32,
            p_attachments: if blend_atts.is_empty() {
                ptr::null()
            } else {
                blend_atts.as_ptr()
            },
            blend_constants: [0.0; 4],
        };
        let mut dyn_states = Vec::with_capacity(6);
        dyn_states.push(VK_DYNAMIC_STATE_VIEWPORT);
        dyn_states.push(VK_DYNAMIC_STATE_SCISSOR);
        dyn_states.push(VK_DYNAMIC_STATE_BLEND_CONSTANTS);
        dyn_states.push(VK_DYNAMIC_STATE_STENCIL_REFERENCE);
        if self.vk_dev.supports_fragment_shading_rate() {
            dyn_states.push(VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR);
        }
        if self.vk_dev.supports_depth_bounds() {
            dyn_states.push(VK_DYNAMIC_STATE_DEPTH_BOUNDS);
        }
        let dyn_ci = VkPipelineDynamicStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            dynamic_state_count: dyn_states.len() as u32,
            p_dynamic_states: dyn_states.as_ptr(),
        };
        let rendering_ci = VkPipelineRenderingCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
            p_next: ptr::null(),
            view_mask: 0,
            color_attachment_count: rt_formats.len() as u32,
            p_color_attachment_formats: if rt_formats.is_empty() {
                ptr::null()
            } else {
                rt_formats.as_ptr()
            },
            depth_attachment_format: depth_format,
            stencil_attachment_format: if has_stencil { depth_format } else { 0 },
        };
        let gp_ci = VkGraphicsPipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
            p_next: (&rendering_ci as *const VkPipelineRenderingCreateInfo).cast::<c_void>(),
            flags: 0,
            stage_count: stages.len() as u32,
            p_stages: stages.as_ptr(),
            p_vertex_input_state: if is_mesh { ptr::null() } else { &vi },
            p_input_assembly_state: if is_mesh { ptr::null() } else { &ia },
            p_tessellation_state: ptr::null(),
            p_viewport_state: &vp,
            p_rasterization_state: &rs,
            p_multisample_state: &ms,
            p_depth_stencil_state: (&ds as *const VkPipelineDepthStencilStateCreateInfo)
                .cast::<c_void>(),
            p_color_blend_state: &cb,
            p_dynamic_state: &dyn_ci,
            layout: pipe_layout,
            render_pass: 0,
            subpass: 0,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = VK_NULL_HANDLE;
        let vk_res = unsafe {
            (self.vk_dev.device_fns().create_graphics_pipelines)(
                self.vk_dev.vk_device(),
                self.pipeline_cache,
                1,
                &gp_ci,
                ptr::null(),
                &mut pipeline,
            )
        };
        if vk_res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!(
                    "vkCreateGraphicsPipelines failed (res={vk_res}, pso={pso_id}, rts={rt_formats:?}, ds={depth_format}, cull={}, inputs={:?}, attrs={}, binds={})",
                    spec.cull_mode,
                    spec.vs_inputs,
                    attr_descs.len(),
                    binding_descs.len()
                ),
            ));
        }
        self.pipelines_compiled_since_flush += 1;
        if let Ok(mut st) = self.cache_stats.lock() {
            st.pipelines_compiled += 1;
        }
        self.gfx_pipelines.insert(key, pipeline);
        Ok((pipeline, pipe_layout, set_layout, binding_defs))
    }
}
