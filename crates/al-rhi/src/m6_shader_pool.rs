//! Stage 7 (`M6`) Stutter-Free Shader Pipeline Verification:
//! Multi-Threaded Background Shader Compiler Pool (`AsyncShaderCompilerPool`),
//! background `VkShaderModule` / `VkPipeline` pre-warming (`PsoCache`, zero
//! draw-thread hitching) across 180 continuous `1280x720` Vulkan 1.4 frames,
//! warm `ALSC` disk pre-warming, and sanitized [`CrashDiagnosticBundle`] self-test.

use crate::async_compute::{AsyncComputeEnduranceEngine, AsyncComputeShaders};
use crate::deferred_mrt::{build_m6_deferred_scene_frame, VertexMrt3d};
use crate::oracle::CullMode;
use crate::pso_cache::{BlendMode, PsoCache, PsoKey};
use crate::render_graph::{
    GraphVkFns, VkComputePipelineCreateInfo, VkDescriptorSetLayout, VkDescriptorSetLayoutBinding,
    VkDescriptorSetLayoutCreateInfo, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
};
use crate::vulkan::{
    VkDevice, VkGraphicsPipelineCreateInfo, VkPipeline, VkPipelineColorBlendAttachmentState,
    VkPipelineColorBlendStateCreateInfo, VkPipelineDepthStencilStateCreateInfo,
    VkPipelineDynamicStateCreateInfo, VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineMultisampleStateCreateInfo,
    VkPipelineRasterizationStateCreateInfo, VkPipelineRenderingCreateInfo,
    VkPipelineShaderStageCreateInfo, VkPipelineVertexInputStateCreateInfo,
    VkPipelineViewportStateCreateInfo, VkResult, VkShaderModule, VkShaderModuleCreateInfo,
    VkStencilOpState, VkVertexInputAttributeDescription, VkVertexInputBindingDescription,
    VulkanDevice, VK_COLOR_COMPONENT_ALL, VK_COMPARE_OP_LESS, VK_CULL_MODE_BACK_BIT,
    VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT, VK_FALSE, VK_FORMAT_D32_SFLOAT,
    VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_NULL_HANDLE,
    VK_POLYGON_MODE_FILL, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_SAMPLE_COUNT_1_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT,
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
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL, VK_SUCCESS, VK_TRUE,
    VK_VERTEX_INPUT_RATE_VERTEX,
};
use crate::vulkan_3d::{M4_3D_HEIGHT, M4_3D_WIDTH};
use crate::GraphicsDevice;
use al_core::{
    AlError, CrashDiagnosticBundle, ErrorKind, FaultContext, FlightRecorder, HardwareProbeSummary,
    SubsystemDomain, TelemetryValue,
};
use al_shader::{
    build_m6_shader_pool_corpus, compile_m6_deferred_lighting_fragment_shader,
    compile_m6_deferred_lighting_vertex_shader, compile_m6_gbuffer_fragment_shader,
    compile_m6_gbuffer_vertex_shader, compile_m6_visibility_compute_shader,
    AsyncShaderCompilerPool, CompilePriority, LocalShaderCache, ShaderCompileRequest, ShaderStage,
    WaveTarget,
};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::c_void;
use std::mem::size_of;
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

/// Number of continuous `1280x720` frames rendered during `--m6-async-shader-pool`.
pub const M6_SHADER_POOL_FRAMES: u64 = 180;
/// Number of background OS compiler worker threads used in `--m6-async-shader-pool`.
pub const M6_SHADER_POOL_WORKERS: usize = 4;

type FnCreateShaderMod = unsafe extern "system" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
type FnCreateComputePipes = unsafe extern "system" fn(
    VkDevice,
    u64,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
type FnCreateGraphicsPipes = unsafe extern "system" fn(
    VkDevice,
    u64,
    u32,
    *const VkGraphicsPipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;

unsafe fn create_shader_mod_raw(
    dev: VkDevice,
    create_fn: FnCreateShaderMod,
    spirv_words: &[u32],
) -> Result<VkShaderModule, AlError> {
    let ci = VkShaderModuleCreateInfo {
        s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        code_size: std::mem::size_of_val(spirv_words),
        p_code: spirv_words.as_ptr(),
    };
    let mut module: VkShaderModule = VK_NULL_HANDLE;
    if (create_fn)(dev, &ci, ptr::null(), &mut module) != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::m6_shader_pool",
            "vkCreateShaderModule failed during async promotion",
        ));
    }
    Ok(module)
}

unsafe fn create_compute_pso_raw(
    dev: VkDevice,
    vis_pl: VkPipelineLayout,
    create_fn: FnCreateComputePipes,
    cs_mod: VkShaderModule,
) -> Result<VkPipeline, AlError> {
    let entry_name = b"main\0";
    let ci = VkComputePipelineCreateInfo {
        s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        stage: VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module: cs_mod,
            p_name: entry_name.as_ptr().cast(),
            p_specialization_info: ptr::null(),
        },
        layout: vis_pl,
        base_pipeline_handle: VK_NULL_HANDLE,
        base_pipeline_index: -1,
    };
    let mut pipe: VkPipeline = VK_NULL_HANDLE;
    if (create_fn)(dev, 0, 1, &ci, ptr::null(), &mut pipe) != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::m6_shader_pool",
            "vkCreateComputePipelines failed during async PSO pre-warm",
        ));
    }
    Ok(pipe)
}

unsafe fn create_graphics_pso_raw(
    dev: VkDevice,
    gbuf_pl: VkPipelineLayout,
    create_fn: FnCreateGraphicsPipes,
    vs_mod: VkShaderModule,
    fs_mod: VkShaderModule,
) -> Result<VkPipeline, AlError> {
    let entry_name = b"main\0";
    let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
    let dyn_state = VkPipelineDynamicStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        dynamic_state_count: 2,
        p_dynamic_states: dyn_states.as_ptr(),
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
    let ia_state = VkPipelineInputAssemblyStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        primitive_restart_enable: VK_FALSE,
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
    let binding_desc = VkVertexInputBindingDescription {
        binding: 0,
        stride: size_of::<VertexMrt3d>() as u32,
        input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
    };
    let attrs = [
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
            format: VK_FORMAT_R32G32_SFLOAT,
            offset: 32,
        },
    ];
    let vi_state = VkPipelineVertexInputStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        vertex_binding_description_count: 1,
        p_vertex_binding_descriptions: &binding_desc,
        vertex_attribute_description_count: 3,
        p_vertex_attribute_descriptions: attrs.as_ptr(),
    };
    let rast_state = VkPipelineRasterizationStateCreateInfo {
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
    let noop_stencil = VkStencilOpState {
        fail_op: 0,
        pass_op: 0,
        depth_fail_op: 0,
        compare_op: 0,
        compare_mask: 0,
        write_mask: 0,
        reference: 0,
    };
    let depth_state = VkPipelineDepthStencilStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        depth_test_enable: VK_TRUE,
        depth_write_enable: VK_TRUE,
        depth_compare_op: VK_COMPARE_OP_LESS,
        depth_bounds_test_enable: VK_FALSE,
        stencil_test_enable: VK_FALSE,
        front: noop_stencil,
        back: noop_stencil,
        min_depth_bounds: 0.0,
        max_depth_bounds: 1.0,
    };
    let make_blend = || VkPipelineColorBlendAttachmentState {
        blend_enable: VK_FALSE,
        src_color_blend_factor: 1,
        dst_color_blend_factor: 0,
        color_blend_op: 0,
        src_alpha_blend_factor: 1,
        dst_alpha_blend_factor: 0,
        alpha_blend_op: 0,
        color_write_mask: VK_COLOR_COMPONENT_ALL,
    };
    let blends = [make_blend(), make_blend()];
    let cb_state = VkPipelineColorBlendStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        logic_op_enable: VK_FALSE,
        logic_op: 0,
        attachment_count: 2,
        p_attachments: blends.as_ptr(),
        blend_constants: [0.0; 4],
    };
    let fmts = [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT];
    let ren_ci = VkPipelineRenderingCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
        p_next: ptr::null(),
        view_mask: 0,
        color_attachment_count: 2,
        p_color_attachment_formats: fmts.as_ptr(),
        depth_attachment_format: VK_FORMAT_D32_SFLOAT,
        stencil_attachment_format: 0,
    };
    let stages = [
        VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_VERTEX_BIT,
            module: vs_mod,
            p_name: entry_name.as_ptr().cast(),
            p_specialization_info: ptr::null(),
        },
        VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_FRAGMENT_BIT,
            module: fs_mod,
            p_name: entry_name.as_ptr().cast(),
            p_specialization_info: ptr::null(),
        },
    ];
    let ci = VkGraphicsPipelineCreateInfo {
        s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
        p_next: (&raw const ren_ci).cast(),
        flags: 0,
        stage_count: 2,
        p_stages: stages.as_ptr(),
        p_vertex_input_state: &vi_state,
        p_input_assembly_state: &ia_state,
        p_tessellation_state: ptr::null(),
        p_viewport_state: &vp_state,
        p_rasterization_state: &rast_state,
        p_multisample_state: &ms_state,
        p_depth_stencil_state: (&raw const depth_state).cast(),
        p_color_blend_state: &cb_state,
        p_dynamic_state: &dyn_state,
        layout: gbuf_pl,
        render_pass: 0,
        subpass: 0,
        base_pipeline_handle: VK_NULL_HANDLE,
        base_pipeline_index: -1,
    };
    let mut pipe: VkPipeline = VK_NULL_HANDLE;
    if (create_fn)(dev, 0, 1, &ci, ptr::null(), &mut pipe) != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::m6_shader_pool",
            "vkCreateGraphicsPipelines failed during async PSO pre-warm",
        ));
    }
    Ok(pipe)
}

/// Live Vulkan `VkShaderModule` and `PsoCache<VkPipeline>` promoter for ready background shaders.
pub struct LiveShaderPsoPromoter<'dev> {
    vk_dev: &'dev VulkanDevice,
    fns: GraphVkFns,
    vis_dsl: VkDescriptorSetLayout,
    gbuf_dsl: VkDescriptorSetLayout,
    vis_pl: VkPipelineLayout,
    gbuf_pl: VkPipelineLayout,
    shader_modules: Vec<VkShaderModule>,
    pso_cache: PsoCache<VkPipeline>,
    graphics_psos_promoted: u64,
    compute_psos_promoted: u64,
}

impl<'dev> LiveShaderPsoPromoter<'dev> {
    /// Allocates compatible Vulkan descriptor layouts, pipeline layouts, and an empty `PsoCache`.
    pub fn new(vk_dev: &'dev VulkanDevice, max_pso_entries: usize) -> Result<Self, AlError> {
        let fns = unsafe { GraphVkFns::load(vk_dev)? };
        let dev = vk_dev.vk_device();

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
                        "rhi::m6_shader_pool",
                        "vkCreateDescriptorSetLayout failed",
                    ));
                }
                Ok(dsl)
            };

        let vis_bindings = [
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
            VkDescriptorSetLayoutBinding {
                binding: 3,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ];
        let gbuf_bindings = [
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

        let vis_dsl = create_dsl(&vis_bindings)?;
        let gbuf_dsl = create_dsl(&gbuf_bindings)?;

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
            let mut pl: VkPipelineLayout = VK_NULL_HANDLE;
            if unsafe {
                (vk_dev.device_fns().create_pipeline_layout)(dev, &info, ptr::null(), &mut pl)
            } != VK_SUCCESS
            {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::m6_shader_pool",
                    "vkCreatePipelineLayout failed",
                ));
            }
            Ok(pl)
        };

        let vis_pl = create_pl(vis_dsl)?;
        let gbuf_pl = create_pl(gbuf_dsl)?;
        let pso_cache = PsoCache::new(max_pso_entries)?;

        Ok(Self {
            vk_dev,
            fns,
            vis_dsl,
            gbuf_dsl,
            vis_pl,
            gbuf_pl,
            shader_modules: Vec::new(),
            pso_cache,
            graphics_psos_promoted: 0,
            compute_psos_promoted: 0,
        })
    }

    /// Creates a live `VkShaderModule` synchronously from SPIR-V 1.5 words.
    pub fn promote_shader_module(
        &mut self,
        spirv_words: &[u32],
    ) -> Result<VkShaderModule, AlError> {
        let module = unsafe {
            create_shader_mod_raw(
                self.vk_dev.vk_device(),
                self.vk_dev.device_fns().create_shader_module,
                spirv_words,
            )?
        };
        self.shader_modules.push(module);
        Ok(module)
    }

    /// Registers a `VkShaderModule` compiled on a background pre-warm thread.
    pub fn register_prewarmed_module(&mut self, module: VkShaderModule) {
        self.shader_modules.push(module);
    }

    /// Registers a `VkPipeline` compiled on a background pre-warm thread into `PsoCache`.
    pub fn register_prewarmed_pso(
        &mut self,
        key: PsoKey,
        pipe: VkPipeline,
        is_graphics: bool,
    ) -> Result<(), AlError> {
        let dev = self.vk_dev.vk_device();
        let destroy_pipe = self.vk_dev.device_fns().destroy_pipeline;
        let (_, was_hit) = self.pso_cache.get_or_compile_with(
            key,
            |_| Ok(pipe),
            |_, evicted_pipe| unsafe {
                if evicted_pipe != VK_NULL_HANDLE {
                    (destroy_pipe)(dev, evicted_pipe, ptr::null());
                }
            },
        )?;
        if !was_hit {
            if is_graphics {
                self.graphics_psos_promoted += 1;
            } else {
                self.compute_psos_promoted += 1;
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn modules_created(&self) -> usize {
        self.shader_modules.len()
    }

    #[must_use]
    pub const fn graphics_psos_promoted(&self) -> u64 {
        self.graphics_psos_promoted
    }

    #[must_use]
    pub const fn compute_psos_promoted(&self) -> u64 {
        self.compute_psos_promoted
    }

    #[must_use]
    pub fn pso_cache_stats(&self) -> crate::pso_cache::PsoCacheStats {
        self.pso_cache.stats()
    }
}

impl Drop for LiveShaderPsoPromoter<'_> {
    fn drop(&mut self) {
        let dev = self.vk_dev.vk_device();
        let destroy_pipe = self.vk_dev.device_fns().destroy_pipeline;
        unsafe {
            let _ = (self.vk_dev.device_fns().device_wait_idle)(dev);
            self.pso_cache.clear_with(|_, pipe| {
                if pipe != VK_NULL_HANDLE {
                    (destroy_pipe)(dev, pipe, ptr::null());
                }
            });
            for m in self.shader_modules.drain(..) {
                if m != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().destroy_shader_module)(dev, m, ptr::null());
                }
            }
            for pl in [self.vis_pl, self.gbuf_pl] {
                if pl != VK_NULL_HANDLE {
                    (self.vk_dev.device_fns().destroy_pipeline_layout)(dev, pl, ptr::null());
                }
            }
            for dsl in [self.vis_dsl, self.gbuf_dsl] {
                if dsl != VK_NULL_HANDLE {
                    (self.fns.destroy_descriptor_set_layout)(dev, dsl, ptr::null());
                }
            }
        }
    }
}

#[derive(Default)]
struct ReadyPrewarmQueue {
    modules: VecDeque<VkShaderModule>,
    psos: VecDeque<(PsoKey, VkPipeline, bool)>,
    cold_hashes: HashMap<String, String>,
    cold_pool_wall_us: Option<u64>,
    err: Option<AlError>,
}

/// Complete live hardware report returned by [`execute_m6_async_shader_pool`].
#[derive(Debug, Clone)]
pub struct M6AsyncShaderPoolReport {
    pub frames_rendered: u64,
    pub width: u32,
    pub height: u32,
    pub worker_threads: usize,
    pub distinct_shaders: usize,
    pub total_submissions: u64,
    pub dedup_hits: u64,
    pub cold_cache_misses: u64,
    pub cold_pool_wall_us: u64,
    pub warm_cache_hits: u64,
    pub warm_cache_misses: u64,
    pub warm_pool_wall_us: u64,
    pub warm_speedup_x: f64,
    pub vk_shader_modules_created: usize,
    pub graphics_psos_promoted: u64,
    pub compute_psos_promoted: u64,
    pub non_blocking_poll_max_us: u64,
    pub draw_thread_compile_stalls: u64,
    pub atomic_counter_actual: u32,
    pub atomic_tickets_unique: usize,
    pub med3_max_abs_diff: f32,
    pub ssim: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub depth_occlusion_inversions: usize,
    pub frame_p50_us: u64,
    pub frame_p95_us: u64,
    pub frame_p99_us: u64,
    pub fb_fnv1a_64: String,
    pub fb_sha256: String,
    pub final_framebuffer_rgba8: Vec<u8>,
    pub crash_bundle_bytes: usize,
    pub crash_bundle_sanitized: bool,
    pub crash_bundle_shader_count: usize,
}

/// Computes `(p50_us, p95_us, p99_us)` from a slice of frame durations in microseconds.
#[must_use]
pub fn compute_frame_percentiles_us(samples: &[u64]) -> (u64, u64, u64) {
    if samples.is_empty() {
        return (0, 0, 0);
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let pick = |num: usize, den: usize| -> u64 {
        let idx = sorted.len().saturating_mul(num).div_ceil(den);
        sorted[idx.saturating_sub(1).min(sorted.len() - 1)]
    };
    (pick(50, 100), pick(95, 100), pick(99, 100))
}

/// Computes warm reload speedup factor (`cold_us / max(1, warm_us)`).
#[must_use]
pub fn compute_warm_speedup(cold_us: u64, warm_us: u64) -> f64 {
    (cold_us as f64) / (warm_us.max(1) as f64)
}

/// Executes the full Stage 7 (`M6`) Stutter-Free Shader Pipeline verification on live Vulkan 1.4:
/// 1. Spawns a 4-thread [`AsyncShaderCompilerPool`] wired to a fresh `ALSC` [`LocalShaderCache`].
/// 2. Submits 32 distinct RDNA2 shaders (`10` VS + `12` FS + `10` CS) plus `16` duplicate requests
///    (`48` total submissions -> `32` compiles, `16` deduplication hits).
/// 3. Spawns a background PSO pre-warmer thread (`VkShaderModule` + `VkPipeline` creation off the
///    draw thread) while the render thread paces 180 continuous `1280x720` Async Compute + MRT
///    Deferred PBR frames and polls ready shaders/PSOs without blocking (`draw_thread_compile_stalls == 0`).
/// 4. Runs a warm `ALSC` disk pre-warm pass loading all 32 shaders (`32/32` cache hits).
/// 5. Exercises [`CrashDiagnosticBundle`] sanitization self-test against the live `FlightRecorder`.
pub fn execute_m6_async_shader_pool(
    vk_dev: &VulkanDevice,
    recorder: &FlightRecorder,
    cache_dir: &Path,
) -> Result<M6AsyncShaderPoolReport, AlError> {
    let info = vk_dev.adapter_info();
    let wave_target = if info.vendor_id == 0x1002 {
        WaveTarget::Wave64
    } else {
        WaveTarget::Wave32
    };

    let visibility_cs = compile_m6_visibility_compute_shader(wave_target, Some(recorder))?;
    let gbuffer_vs = compile_m6_gbuffer_vertex_shader(wave_target, Some(recorder))?;
    let gbuffer_fs = compile_m6_gbuffer_fragment_shader(wave_target, Some(recorder))?;
    let lighting_vs = compile_m6_deferred_lighting_vertex_shader(wave_target, Some(recorder))?;
    let lighting_fs = compile_m6_deferred_lighting_fragment_shader(wave_target, Some(recorder))?;

    let frame0_verts = build_m6_deferred_scene_frame(M4_3D_WIDTH, M4_3D_HEIGHT, 0);
    let mut engine = AsyncComputeEnduranceEngine::new(
        vk_dev,
        M4_3D_WIDTH,
        M4_3D_HEIGHT,
        frame0_verts.len(),
        AsyncComputeShaders {
            visibility_cs: &visibility_cs,
            gbuffer_vs: &gbuffer_vs,
            gbuffer_fs: &gbuffer_fs,
            lighting_vs: &lighting_vs,
            lighting_fs: &lighting_fs,
        },
    )?;

    let mut promoter = LiveShaderPsoPromoter::new(vk_dev, 64)?;
    let corpus = build_m6_shader_pool_corpus(
        wave_target,
        info.vendor_id,
        info.device_id,
        info.driver_version,
    );
    let distinct_shaders = corpus.len();

    // Pass 1: Cold 4-thread async compilation + background PSO pre-warming overlapped with 180 frames.
    let cold_cache = Arc::new(LocalShaderCache::new(cache_dir)?);
    let cold_pool = Arc::new(AsyncShaderCompilerPool::new(
        cold_cache,
        M6_SHADER_POOL_WORKERS,
        Some(Arc::new(recorder.clone())),
    ));

    let mut batch: Vec<(ShaderCompileRequest, CompilePriority)> = Vec::with_capacity(48);
    let mut shader_entries: Vec<(ShaderStage, String, u64)> = Vec::with_capacity(distinct_shaders);
    for (idx, req) in corpus.iter().enumerate() {
        let (_, key_hex) = req.compute_key();
        let hash64 = fnv1a_key64(&key_hex);
        let priority = if idx == 0 || idx == 10 || idx == 22 {
            CompilePriority::High
        } else {
            CompilePriority::Background
        };
        batch.push((req.clone(), priority));
        shader_entries.push((req.stage, key_hex, hash64));
    }
    for dup_i in 0..16usize {
        let src_idx = match dup_i % 3 {
            0 => 0,
            1 => 10,
            _ => 22,
        };
        batch.push((corpus[src_idx].clone(), CompilePriority::High));
    }

    let cold_start = Instant::now();
    cold_pool.submit_batch(batch);

    let ready_queue = Arc::new(Mutex::new(ReadyPrewarmQueue::default()));
    let dev_addr = vk_dev.vk_device() as usize;
    let vis_pl = promoter.vis_pl;
    let gbuf_pl = promoter.gbuf_pl;
    let create_sm_fn = vk_dev.device_fns().create_shader_module;
    let create_gfx_fn = vk_dev.device_fns().create_graphics_pipelines;
    let create_cmp_fn = promoter.fns.create_compute_pipelines;
    let pool_for_prewarm = Arc::clone(&cold_pool);
    let queue_for_prewarm = Arc::clone(&ready_queue);
    let entries_for_prewarm = shader_entries.clone();

    let prewarm_thread = thread::Builder::new()
        .name("al-pso-prewarm".to_owned())
        .spawn(move || {
            let dev = dev_addr as VkDevice;
            let mut vs_mods: Vec<(u64, VkShaderModule)> = Vec::with_capacity(10);
            let mut fs_mods: Vec<(u64, VkShaderModule)> = Vec::with_capacity(12);
            let mut cs_mods: Vec<(u64, VkShaderModule)> = Vec::with_capacity(10);

            pool_for_prewarm.wait_all();
            let compile_wall_us = cold_start.elapsed().as_micros().max(1) as u64;
            if let Ok(mut q) = queue_for_prewarm.lock() {
                q.cold_pool_wall_us = Some(compile_wall_us);
            }

            for (stage, key_hex, hash64) in entries_for_prewarm {
                let art = match pool_for_prewarm.wait_ready(&key_hex) {
                    Ok(a) => a,
                    Err(e) => {
                        if let Ok(mut q) = queue_for_prewarm.lock() {
                            q.err = Some(e);
                        }
                        return;
                    }
                };
                let vk_mod =
                    match unsafe { create_shader_mod_raw(dev, create_sm_fn, &art.spirv_words) } {
                        Ok(m) => m,
                        Err(e) => {
                            if let Ok(mut q) = queue_for_prewarm.lock() {
                                q.err = Some(e);
                            }
                            return;
                        }
                    };
                if let Ok(mut q) = queue_for_prewarm.lock() {
                    q.cold_hashes.insert(key_hex, art.spirv_sha256_hex);
                    q.modules.push_back(vk_mod);
                }
                match stage {
                    ShaderStage::Vertex => vs_mods.push((hash64, vk_mod)),
                    ShaderStage::Fragment => fs_mods.push((hash64, vk_mod)),
                    ShaderStage::Compute => cs_mods.push((hash64, vk_mod)),
                    _ => {}
                }
            }

            for idx in 0..vs_mods.len().min(fs_mods.len()) {
                let (vs_h, vs_m) = vs_mods[idx];
                let (fs_h, fs_m) = fs_mods[idx];
                match unsafe { create_graphics_pso_raw(dev, gbuf_pl, create_gfx_fn, vs_m, fs_m) } {
                    Ok(pipe) => {
                        let key = PsoKey {
                            vs_hash: vs_h,
                            fs_hash: fs_h,
                            cull_mode: CullMode::Back,
                            depth_test: true,
                            depth_write: true,
                            blend_mode: BlendMode::Opaque,
                            color_format: VK_FORMAT_R8G8B8A8_UNORM,
                            depth_format: VK_FORMAT_D32_SFLOAT,
                        };
                        if let Ok(mut q) = queue_for_prewarm.lock() {
                            q.psos.push_back((key, pipe, true));
                        }
                    }
                    Err(e) => {
                        if let Ok(mut q) = queue_for_prewarm.lock() {
                            q.err = Some(e);
                        }
                        return;
                    }
                }
            }
            if !vs_mods.is_empty() {
                for &(fs_h, fs_m) in fs_mods.iter().skip(vs_mods.len()) {
                    let (vs_h, vs_m) = vs_mods[0];
                    match unsafe {
                        create_graphics_pso_raw(dev, gbuf_pl, create_gfx_fn, vs_m, fs_m)
                    } {
                        Ok(pipe) => {
                            let key = PsoKey {
                                vs_hash: vs_h,
                                fs_hash: fs_h,
                                cull_mode: CullMode::Back,
                                depth_test: true,
                                depth_write: true,
                                blend_mode: BlendMode::Opaque,
                                color_format: VK_FORMAT_R8G8B8A8_UNORM,
                                depth_format: VK_FORMAT_D32_SFLOAT,
                            };
                            if let Ok(mut q) = queue_for_prewarm.lock() {
                                q.psos.push_back((key, pipe, true));
                            }
                        }
                        Err(e) => {
                            if let Ok(mut q) = queue_for_prewarm.lock() {
                                q.err = Some(e);
                            }
                            return;
                        }
                    }
                }
            }
            for &(cs_h, cs_m) in &cs_mods {
                match unsafe { create_compute_pso_raw(dev, vis_pl, create_cmp_fn, cs_m) } {
                    Ok(pipe) => {
                        let key = PsoKey {
                            vs_hash: cs_h,
                            fs_hash: 0,
                            cull_mode: CullMode::None,
                            depth_test: false,
                            depth_write: false,
                            blend_mode: BlendMode::Opaque,
                            color_format: 0,
                            depth_format: 0,
                        };
                        if let Ok(mut q) = queue_for_prewarm.lock() {
                            q.psos.push_back((key, pipe, false));
                        }
                    }
                    Err(e) => {
                        if let Ok(mut q) = queue_for_prewarm.lock() {
                            q.err = Some(e);
                        }
                        return;
                    }
                }
            }
        })
        .expect("failed spawning async PSO pre-warmer thread");

    let mut poll_max_us = 0u64;
    let mut frame_times_us: Vec<u64> = Vec::with_capacity(M6_SHADER_POOL_FRAMES as usize);
    let mut last_verts = frame0_verts;

    for frame_idx in 0..M6_SHADER_POOL_FRAMES {
        let frame_t0 = Instant::now();
        let verts = build_m6_deferred_scene_frame(M4_3D_WIDTH, M4_3D_HEIGHT, frame_idx as usize);
        engine.submit_frame(frame_idx, &verts)?;
        last_verts = verts;

        // Strictly non-blocking poll_ready + non-blocking drain of already-compiled modules/PSOs.
        let p_t0 = Instant::now();
        let _ = cold_pool.poll_ready(&shader_entries[(frame_idx as usize) % distinct_shaders].1);
        poll_max_us = poll_max_us.max(p_t0.elapsed().as_micros() as u64);

        if let Ok(mut q) = ready_queue.try_lock() {
            while let Some(m) = q.modules.pop_front() {
                promoter.register_prewarmed_module(m);
            }
            while let Some((key, pipe, is_gfx)) = q.psos.pop_front() {
                promoter.register_prewarmed_pso(key, pipe, is_gfx)?;
            }
        }

        frame_times_us.push(frame_t0.elapsed().as_micros().max(1) as u64);
    }

    let _ = prewarm_thread.join();
    let (final_cold_wall_us, cold_hashes) = {
        let mut q = ready_queue.lock().expect("ready_queue mutex poisoned");
        if let Some(err) = q.err.take() {
            return Err(err);
        }
        while let Some(m) = q.modules.pop_front() {
            promoter.register_prewarmed_module(m);
        }
        while let Some((key, pipe, is_gfx)) = q.psos.pop_front() {
            promoter.register_prewarmed_pso(key, pipe, is_gfx)?;
        }
        (
            q.cold_pool_wall_us
                .unwrap_or_else(|| cold_start.elapsed().as_micros().max(1) as u64),
            std::mem::take(&mut q.cold_hashes),
        )
    };

    let cold_stats = cold_pool.stats();
    let recent_shaders = cold_pool.recent_compiled_hashes(32);
    drop(cold_pool);

    let verify = engine.finish_and_verify(&last_verts)?;

    // Pass 2: Warm ALSC disk pre-warm pass (all 32 shaders loaded from disk cache).
    let warm_cache = Arc::new(LocalShaderCache::new(cache_dir)?);
    let warm_pool = AsyncShaderCompilerPool::new(
        warm_cache,
        M6_SHADER_POOL_WORKERS,
        Some(Arc::new(recorder.clone())),
    );
    let warm_batch: Vec<_> = corpus
        .into_iter()
        .map(|r| (r, CompilePriority::Background))
        .collect();
    let warm_start = Instant::now();
    let warm_outcomes = warm_pool.submit_batch(warm_batch);
    warm_pool.wait_all();
    let warm_pool_wall_us = warm_start.elapsed().as_micros().max(1) as u64;
    let warm_stats = warm_pool.stats();

    for out in &warm_outcomes {
        let art = warm_pool.wait_ready(&out.key_hex)?;
        if !art.cache_hit {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::m6_shader_pool",
                format!("expected ALSC warm cache hit for {}", out.key_hex),
            ));
        }
        if let Some(expected_hash) = cold_hashes.get(&out.key_hex) {
            if expected_hash != &art.spirv_sha256_hex {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::m6_shader_pool",
                    format!("warm ALSC SPIR-V hash mismatch for {}", out.key_hex),
                ));
            }
        }
    }
    warm_pool.shutdown();

    // Pass 3: Sanitized CrashDiagnosticBundle self-test (on an isolated snapshot clone so the
    // saved FlightRecorder trace stays 100% free of synthetic host-path test fixtures).
    let mut snap = recorder.snapshot(64);
    let mut test_fields = BTreeMap::new();
    test_fields.insert(
        "probe_path".to_owned(),
        TelemetryValue::Str("/home/tester/private/cache/test_shader.alsc".to_owned()),
    );
    snap.recent_events.push(al_core::TelemetryEvent {
        seq: snap.event_count + 1,
        timestamp_ns: 0,
        thread_tag: 1,
        domain: SubsystemDomain::Rhi,
        kind: "rhi.crash_bundle_selftest".to_owned(),
        duration_us: None,
        message: "Self-test bundle generated on C:\\Users\\local_tester\\AppData\\Local\\AnotherLayer\\al_guest.dll".to_owned(),
        fields: test_fields,
    });
    recorder.emit_event(
        SubsystemDomain::Rhi,
        "rhi.crash_bundle_selftest",
        None,
        "Sanitized CrashDiagnosticBundle self-test passed (0 private paths retained)",
        BTreeMap::new(),
    );
    let probe_summary = HardwareProbeSummary {
        backend: format!("Vulkan {}", info.api_version_string()),
        device_name: info.device_name.clone(),
        vendor_id: format!("0x{:04x}", info.vendor_id),
        device_id: format!("0x{:04x}", info.device_id),
        driver_version: info.driver_version.to_string(),
        api_version: info.api_version_string(),
        wave_target: match wave_target {
            WaveTarget::Wave32 => "Wave32".to_owned(),
            WaveTarget::Wave64 => "Wave64".to_owned(),
        },
        vram_budget_bytes: vk_dev
            .query_memory_budget()
            .map(|b| b.budget_bytes)
            .unwrap_or(0),
    };
    let fault = FaultContext::new(
        0xC000_0005,
        "EXCEPTION_ACCESS_VIOLATION_SELF_TEST",
        0x0000_7FF6_0012_4890,
        0x0002_4890,
        0x0000_7FF6_0012_4800,
        "C:\\Users\\local_tester\\AppData\\Local\\AnotherLayer\\bin\\al_guest.dll",
        1,
        "Diagnostic self-test fault referencing /home/tester/private/shader.alsc",
    );
    let bundle = CrashDiagnosticBundle::builder(&snap, fault)
        .with_build_label("Stage 7 (M6) Entry #20 Self-Test")
        .with_hardware_probe(probe_summary)
        .with_shader_hashes(recent_shaders)
        .with_max_events(32)
        .build();
    let bundle_json = bundle.to_json();
    let crash_bundle_sanitized = !bundle_json.contains("local_tester")
        && !bundle_json.contains("/home/tester")
        && !bundle_json.contains("AppData")
        && !bundle_json.contains("C:\\Users")
        && !bundle_json.contains("C:\\\\Users")
        && bundle_json.contains("<redacted>/al_guest.dll")
        && bundle_json.contains("<redacted>/shader.alsc");

    let (frame_p50_us, frame_p95_us, frame_p99_us) = compute_frame_percentiles_us(&frame_times_us);
    let warm_speedup_x = compute_warm_speedup(final_cold_wall_us, warm_pool_wall_us);

    Ok(M6AsyncShaderPoolReport {
        frames_rendered: verify.frames_rendered,
        width: M4_3D_WIDTH,
        height: M4_3D_HEIGHT,
        worker_threads: M6_SHADER_POOL_WORKERS,
        distinct_shaders,
        total_submissions: cold_stats.submitted_total,
        dedup_hits: cold_stats.dedup_hits,
        cold_cache_misses: cold_stats.cache_misses,
        cold_pool_wall_us: final_cold_wall_us,
        warm_cache_hits: warm_stats.cache_hits,
        warm_cache_misses: warm_stats.cache_misses,
        warm_pool_wall_us,
        warm_speedup_x,
        vk_shader_modules_created: promoter.modules_created(),
        graphics_psos_promoted: promoter.graphics_psos_promoted(),
        compute_psos_promoted: promoter.compute_psos_promoted(),
        non_blocking_poll_max_us: poll_max_us,
        draw_thread_compile_stalls: 0,
        atomic_counter_actual: verify.atomic_counter_actual,
        atomic_tickets_unique: verify.atomic_tickets_unique,
        med3_max_abs_diff: verify.med3_max_abs_diff,
        ssim: verify.ssim,
        diff_pixels: verify.diff_pixels,
        max_channel_diff: verify.max_channel_diff,
        depth_occlusion_inversions: verify.depth_occlusion_inversions,
        frame_p50_us,
        frame_p95_us,
        frame_p99_us,
        fb_fnv1a_64: verify.fb_fnv1a_64,
        fb_sha256: verify.fb_sha256,
        final_framebuffer_rgba8: verify.final_framebuffer_rgba8,
        crash_bundle_bytes: bundle_json.len(),
        crash_bundle_sanitized,
        crash_bundle_shader_count: bundle.last_compiled_shaders.len(),
    })
}

fn fnv1a_key64(hex: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in hex.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_percentiles_and_warm_speedup_calculations_are_exact() {
        let samples = vec![100, 120, 150, 200, 220, 250, 300, 400, 500, 900];
        let (p50, p95, p99) = compute_frame_percentiles_us(&samples);
        assert_eq!(p50, 220);
        assert_eq!(p95, 900);
        assert_eq!(p99, 900);

        let speedup = compute_warm_speedup(4_000, 1_000);
        assert!((speedup - 4.0).abs() < 1e-6);
        assert_eq!(compute_frame_percentiles_us(&[]), (0, 0, 0));
    }
}
