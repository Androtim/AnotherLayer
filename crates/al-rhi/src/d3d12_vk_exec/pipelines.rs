//! Graphics and compute PSO compilation, vertex input translation, shader module creation,
//! and Vulkan `VkPipelineCache` integration.

use super::descriptors::{
    extract_spirv_entry_point_name, scan_spirv_descriptor_meta, CompiledPsoSetLayout,
    DescriptorArrayLen, StorageImageScalarKind,
};
use super::ffi::{
    d3d12_blend_op_to_vk, d3d12_blend_to_vk_checked, d3d12_cmp_to_vk, d3d12_logic_op_to_vk,
    d3d12_stencil_op_to_vk, d3d12_topology_to_vk, dxgi_format_byte_size, dxgi_to_vk_image_format,
    dxgi_to_vk_vertex_format, resolve_tessellation_patch_control_points, vk_format_has_stencil,
    vk_format_is_integer, VkComputePipelineCreateInfo, VkDescriptorSetLayout, VkPipelineCache,
    VK_CULL_MODE_BACK_BIT, VK_CULL_MODE_FRONT_BIT, VK_CULL_MODE_NONE, VK_FRONT_FACE_CLOCKWISE,
    VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_POLYGON_MODE_FILL, VK_POLYGON_MODE_LINE,
    VK_SHADER_STAGE_ALL_GRAPHICS, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
};
use super::mesh;
use super::types::{
    D3d12ExecComputePsoSpec, D3d12ExecConservativeRasterMode, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecInputElement, D3d12ExecStencilOpDesc,
    D3d12ExecStripCutValue,
};
use super::D3d12VkExecutor;
use crate::pso_prewarm::{PipelineKey, PrewarmPriority, PrewarmSubmitStatus, PsoCompiler};
use crate::vulkan::{
    FnCreateGraphicsPipelines, VkDevice, VkGraphicsPipelineCreateInfo, VkPipeline,
    VkPipelineColorBlendAttachmentState, VkPipelineColorBlendStateCreateInfo,
    VkPipelineDepthStencilStateCreateInfo, VkPipelineDynamicStateCreateInfo,
    VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout, VkPipelineMultisampleStateCreateInfo,
    VkPipelineRasterizationConservativeStateCreateInfoEXT,
    VkPipelineRasterizationDepthClipStateCreateInfoEXT, VkPipelineRasterizationStateCreateInfo,
    VkPipelineRenderingCreateInfo, VkPipelineShaderStageCreateInfo,
    VkPipelineTessellationStateCreateInfo, VkPipelineVertexInputDivisorStateCreateInfoEXT,
    VkPipelineVertexInputStateCreateInfo, VkPipelineViewportStateCreateInfo, VkShaderModule,
    VkShaderModuleCreateInfo, VkSpecializationInfo, VkSpecializationMapEntry, VkStencilOpState,
    VkVertexInputAttributeDescription, VkVertexInputBindingDescription,
    VkVertexInputBindingDivisorDescriptionEXT, VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT,
    VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_DEPTH_BOUNDS,
    VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR, VK_DYNAMIC_STATE_LINE_WIDTH,
    VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
    VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_VIEWPORT,
    VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, VK_NULL_HANDLE, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
    VK_SAMPLE_COUNT_1_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
    VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_VERTEX_BIT,
    VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT,
    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT,
    VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL, VK_SUCCESS, VK_VERTEX_INPUT_RATE_INSTANCE,
    VK_VERTEX_INPUT_RATE_VERTEX,
};
use al_core::{sha256, AlError, ErrorKind};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

#[derive(Clone)]
pub(super) enum InlineKeyList<T: Copy, const N: usize> {
    Inline { len: u8, data: [T; N] },
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> InlineKeyList<T, N> {
    pub(super) fn from_slice(src: &[T]) -> Self {
        if src.len() <= N {
            let mut data = [T::default(); N];
            data[..src.len()].copy_from_slice(src);
            Self::Inline {
                len: src.len() as u8,
                data,
            }
        } else {
            Self::Heap(src.to_vec())
        }
    }

    pub(super) fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { len, data } => &data[..(*len as usize)],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

impl<T: Copy + Default, const N: usize> std::ops::Deref for InlineKeyList<T, N> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T: Copy + Default + PartialEq, const N: usize> PartialEq for InlineKeyList<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Default + Eq, const N: usize> Eq for InlineKeyList<T, N> {}

impl<T: Copy + Default + PartialOrd, const N: usize> PartialOrd for InlineKeyList<T, N> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.as_slice().partial_cmp(other.as_slice())
    }
}

impl<T: Copy + Default + Ord, const N: usize> Ord for InlineKeyList<T, N> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_slice().cmp(other.as_slice())
    }
}

impl<T: Copy + Default + std::hash::Hash, const N: usize> std::hash::Hash for InlineKeyList<T, N> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct GfxPipelineKey {
    pub pso_id: u64,
    pub strides: InlineKeyList<(u32, u32), 4>,
    pub topology: u32,
    pub rt_formats: InlineKeyList<u32, 8>,
    pub depth_format: u32,
    pub sample_count: u32,
    pub primitive_restart_enable: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct GfxPipelineMeta {
    pub depth_bias: f32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
    pub depth_bounds_test_enable: bool,
    pub has_storage_image_kinds: bool,
    pub has_binding_counts: bool,
}

pub(super) struct CachedComputePipe {
    pub layout: CompiledPsoSetLayout,
    pub pipeline: VkPipeline,
}

pub(super) struct CachedGraphicsPsoData {
    pub spec: D3d12ExecGraphicsPsoSpec,
    pub ext: D3d12ExecGraphicsPsoExt,
    pub layout: CompiledPsoSetLayout,
    pub vs_mod: Option<VkShaderModule>,
    pub hs_mod: Option<VkShaderModule>,
    pub ds_mod: Option<VkShaderModule>,
    pub gs_mod: Option<VkShaderModule>,
    pub as_mod: Option<VkShaderModule>,
    pub ms_mod: Option<VkShaderModule>,
    pub ps_mod: Option<VkShaderModule>,
}

pub(super) type ResolvedGfxPipeline = (
    VkPipeline,
    VkPipelineLayout,
    VkDescriptorSetLayout,
    Arc<[(u32, u32, u32)]>,
    bool,
    GfxPipelineMeta,
);

/// Single-slot fast cache for the most recently resolved graphics pipeline variant, avoiding
/// `InlineKeyList` construction and `FxHashMap` probing across repeated consecutive draws.
#[derive(Clone)]
pub(super) struct LastGfxPipeHit {
    pub pso_id: u64,
    pub d3d_topology: u32,
    pub depth_format: u32,
    pub sample_count: u32,
    pub ib_dxgi_format: Option<u32>,
    pub strides: InlineKeyList<(u32, u32), 4>,
    pub rt_formats: InlineKeyList<u32, 8>,
    pub resolved: ResolvedGfxPipeline,
}

#[derive(Clone)]
pub(super) struct ExecGfxPrewarmDesc {
    pub spec: D3d12ExecGraphicsPsoSpec,
    pub ext: D3d12ExecGraphicsPsoExt,
    pub pipe_layout: VkPipelineLayout,
    pub vs_mod: Option<VkShaderModule>,
    pub hs_mod: Option<VkShaderModule>,
    pub ds_mod: Option<VkShaderModule>,
    pub gs_mod: Option<VkShaderModule>,
    pub as_mod: Option<VkShaderModule>,
    pub ms_mod: Option<VkShaderModule>,
    pub ps_mod: Option<VkShaderModule>,
    pub vb_strides: BTreeMap<u32, u32>,
    pub d3d_topology: u32,
    pub rt_formats: Vec<u32>,
    pub depth_format: u32,
    pub eff_samples: u32,
    pub primitive_restart_enable: bool,
}

// SAFETY: Shader modules and pipeline layouts referenced inside `ExecGfxPrewarmDesc` belong to
// `D3d12VkExecutor` and stay valid until after `D3d12VkExecutor::drop` calls
// `PsoPrewarmer::cancel_and_shutdown()`, joining all background worker threads.
unsafe impl Send for ExecGfxPrewarmDesc {}

pub(super) struct ExecGfxPsoCompiler {
    pub vk_device: VkDevice,
    pub create_graphics_pipelines: FnCreateGraphicsPipelines,
    pub pipeline_cache: VkPipelineCache,
    pub depth_bounds_supported: bool,
    pub dual_src_blend_supported: bool,
    pub independent_blend_supported: bool,
    pub dynamic_viewport_count_supported: bool,
    pub fragment_shading_rate_supported: bool,
    pub fragment_shading_rate_attachment_supported: bool,
    pub max_tessellation_patch_size: u32,
    pub conservative_raster_supported: bool,
    pub depth_clamp_supported: bool,
    pub depth_bias_clamp_supported: bool,
    pub depth_clip_enable_supported: bool,
    pub fill_mode_non_solid_supported: bool,
    pub sample_rate_shading_supported: bool,
    pub logic_op_supported: bool,
    pub vertex_divisor_supported: bool,
    pub vertex_zero_divisor_supported: bool,
}

// SAFETY: `VkDevice`, `VkPipelineCache`, and `create_graphics_pipelines` remain live until after
// `D3d12VkExecutor::drop` joins `PsoPrewarmer`. Standard `VkPipelineCache` (flags = 0) is
// thread-safe for concurrent `vkCreateGraphicsPipelines` calls.
unsafe impl Send for ExecGfxPsoCompiler {}
unsafe impl Sync for ExecGfxPsoCompiler {}

impl PsoCompiler for ExecGfxPsoCompiler {
    type Desc = ExecGfxPrewarmDesc;
    type Output = VkPipeline;

    fn compile(&self, _key: PipelineKey, desc: &Self::Desc) -> Result<Self::Output, AlError> {
        compile_graphics_pipeline_raw(
            self.vk_device,
            self.create_graphics_pipelines,
            self.pipeline_cache,
            self.depth_bounds_supported,
            self.dual_src_blend_supported,
            self.independent_blend_supported,
            self.dynamic_viewport_count_supported,
            self.fragment_shading_rate_supported,
            self.fragment_shading_rate_attachment_supported,
            self.max_tessellation_patch_size,
            self.conservative_raster_supported,
            self.depth_clamp_supported,
            self.depth_bias_clamp_supported,
            self.depth_clip_enable_supported,
            self.fill_mode_non_solid_supported,
            self.sample_rate_shading_supported,
            self.logic_op_supported,
            self.vertex_divisor_supported,
            self.vertex_zero_divisor_supported,
            &desc.spec,
            &desc.ext,
            desc.pipe_layout,
            desc.vs_mod,
            desc.hs_mod,
            desc.ds_mod,
            desc.gs_mod,
            desc.as_mod,
            desc.ms_mod,
            desc.ps_mod,
            &desc.vb_strides,
            desc.d3d_topology,
            &desc.rt_formats,
            desc.depth_format,
            desc.eff_samples,
            desc.primitive_restart_enable,
        )
    }
}

/// Returns `true` when `spec` enables blending on RT0 with any D3D12 dual-source factor
/// (`SRC1_COLOR`, `INV_SRC1_COLOR`, `SRC1_ALPHA`, `INV_SRC1_ALPHA`).
#[inline]
#[must_use]
pub(super) const fn spec_uses_dual_src_blend(spec: &D3d12ExecGraphicsPsoSpec) -> bool {
    if !spec.blend_enable[0] {
        return false;
    }
    matches!(spec.src_blend[0], 16..=19)
        || matches!(spec.dst_blend[0], 16..=19)
        || matches!(spec.src_blend_alpha[0], 16..=19)
        || matches!(spec.dst_blend_alpha[0], 16..=19)
}

/// Resolves whether Vulkan `primitiveRestartEnable` should be active for a draw given
/// `D3D12_INDEX_BUFFER_STRIP_CUT_VALUE`, D3D12 topology, bound index buffer DXGI format
/// (`57` = `R16_UINT`, `42` = `R32_UINT`), and whether tessellation is active.
///
/// Vulkan core requires `primitiveRestartEnable == VK_FALSE` on list/patch topologies, and
/// D3D12 only cuts when the bound index buffer width matches `IBStripCutValue`.
#[inline]
#[must_use]
pub(super) const fn resolve_primitive_restart_enable(
    strip_cut: D3d12ExecStripCutValue,
    d3d_topology: u32,
    ib_dxgi_format: Option<u32>,
    is_tess: bool,
) -> bool {
    if is_tess || !matches!(d3d_topology, 3 | 5) {
        return false;
    }
    match strip_cut {
        D3d12ExecStripCutValue::Disabled => false,
        D3d12ExecStripCutValue::Cut0xFFFF => matches!(ib_dxgi_format, Some(57)),
        D3d12ExecStripCutValue::Cut0xFFFFFFFF => matches!(ib_dxgi_format, Some(42)),
    }
}

/// Legalizes `OpBitFieldInsert`, `OpBitFieldSExtract`, and `OpBitFieldUExtract` instructions
/// whose `Offset` or `Count` operands have vector type.
///
/// The Khronos SPIR-V specification requires `Offset` and `Count` on these three opcodes to be
/// scalar integers, while some shader frontends emit vector `Offset`/`Count` for HLSL vector
/// `bfi`/`ibfe`/`ubfe` calls. Software drivers may tolerate this, whereas hardware GPU compilers
/// can fault during pipeline creation. When any such instruction is detected, it is scalarized
/// per lane via `OpCompositeExtract` + scalar bitfield op + `OpCompositeConstruct`.
///
/// Returns `Cow::Borrowed(words)` with zero allocations when no legalization is needed.
pub(super) fn legalize_spirv_vector_bitfield_ops(words: &[u32]) -> std::borrow::Cow<'_, [u32]> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return std::borrow::Cow::Borrowed(words);
    }
    const OP_TYPE_VECTOR: u16 = 23;
    const OP_FUNCTION: u16 = 54;
    const OP_FUNCTION_END: u16 = 56;
    const OP_COMPOSITE_CONSTRUCT: u16 = 80;
    const OP_COMPOSITE_EXTRACT: u16 = 81;
    const OP_BIT_FIELD_INSERT: u16 = 201;
    const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
    const OP_BIT_FIELD_U_EXTRACT: u16 = 203;

    let mut vec_types: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut vec_vals: BTreeMap<u32, u32> = BTreeMap::new();
    let mut in_func = false;
    let mut needs_patch = false;

    let mut idx = 5usize;
    while idx < words.len() {
        let word0 = words[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || wc > words.len() - idx {
            return std::borrow::Cow::Borrowed(words);
        }
        match op {
            OP_TYPE_VECTOR if wc >= 4 => {
                vec_types.insert(words[idx + 1], (words[idx + 2], words[idx + 3]));
            }
            OP_FUNCTION => {
                in_func = true;
            }
            OP_FUNCTION_END => {
                in_func = false;
            }
            41..=52 if wc >= 3 => {
                let res_ty = words[idx + 1];
                if vec_types.contains_key(&res_ty) {
                    vec_vals.insert(words[idx + 2], res_ty);
                }
            }
            _ if in_func && wc >= 3 => {
                let is_void_or_ctrl = matches!(
                    op,
                    8 | 62
                        | 63
                        | 64
                        | 71..=76
                        | 99
                        | 218
                        | 219
                        | 224
                        | 225
                        | 246..=257
                        | 317
                        | 4445
                        | 4446
                        | 4448
                        | 4449
                        | 5294
                        | 5295
                );
                if !is_void_or_ctrl {
                    let res_ty = words[idx + 1];
                    let res_id = words[idx + 2];
                    if vec_types.contains_key(&res_ty) {
                        vec_vals.insert(res_id, res_ty);
                        if (op == OP_BIT_FIELD_INSERT
                            && wc == 7
                            && (vec_vals.contains_key(&words[idx + 5])
                                || vec_vals.contains_key(&words[idx + 6])))
                            || (matches!(op, OP_BIT_FIELD_S_EXTRACT | OP_BIT_FIELD_U_EXTRACT)
                                && wc == 6
                                && (vec_vals.contains_key(&words[idx + 4])
                                    || vec_vals.contains_key(&words[idx + 5])))
                        {
                            needs_patch = true;
                        }
                    }
                }
            }
            _ => {}
        }
        idx += wc;
    }

    if !needs_patch {
        return std::borrow::Cow::Borrowed(words);
    }

    let mut out = Vec::with_capacity(words.len() + 64);
    out.extend_from_slice(&words[..5]);
    let mut next_id = words[3];
    let mut alloc_id = || {
        let id = next_id;
        next_id = next_id.wrapping_add(1);
        id
    };
    let push_inst = |dst: &mut Vec<u32>, op: u16, ops: &[u32]| {
        dst.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        dst.extend_from_slice(ops);
    };

    idx = 5;
    while idx < words.len() {
        let word0 = words[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        let is_vec_insert = op == OP_BIT_FIELD_INSERT
            && wc == 7
            && vec_types.contains_key(&words[idx + 1])
            && (vec_vals.contains_key(&words[idx + 5]) || vec_vals.contains_key(&words[idx + 6]));
        let is_vec_extract = matches!(op, OP_BIT_FIELD_S_EXTRACT | OP_BIT_FIELD_U_EXTRACT)
            && wc == 6
            && vec_types.contains_key(&words[idx + 1])
            && (vec_vals.contains_key(&words[idx + 4]) || vec_vals.contains_key(&words[idx + 5]));
        if is_vec_insert || is_vec_extract {
            let res_ty = words[idx + 1];
            let res_id = words[idx + 2];
            let (elem_ty, count) = vec_types[&res_ty];
            let base = words[idx + 3];
            let (insert_opt, off, cnt) = if is_vec_insert {
                (Some(words[idx + 4]), words[idx + 5], words[idx + 6])
            } else {
                (None, words[idx + 4], words[idx + 5])
            };
            let off_vec_elem = vec_vals
                .get(&off)
                .and_then(|vt| vec_types.get(vt))
                .map(|&(et, _)| et);
            let cnt_vec_elem = vec_vals
                .get(&cnt)
                .and_then(|vt| vec_types.get(vt))
                .map(|&(et, _)| et);

            let mut lane_results = Vec::with_capacity(count as usize);
            for lane in 0..count {
                let base_i = alloc_id();
                push_inst(
                    &mut out,
                    OP_COMPOSITE_EXTRACT,
                    &[elem_ty, base_i, base, lane],
                );
                let off_i = if let Some(et) = off_vec_elem {
                    let id = alloc_id();
                    push_inst(&mut out, OP_COMPOSITE_EXTRACT, &[et, id, off, lane]);
                    id
                } else {
                    off
                };
                let cnt_i = if let Some(et) = cnt_vec_elem {
                    let id = alloc_id();
                    push_inst(&mut out, OP_COMPOSITE_EXTRACT, &[et, id, cnt, lane]);
                    id
                } else {
                    cnt
                };
                let res_i = alloc_id();
                if let Some(ins) = insert_opt {
                    let ins_i = alloc_id();
                    push_inst(&mut out, OP_COMPOSITE_EXTRACT, &[elem_ty, ins_i, ins, lane]);
                    push_inst(
                        &mut out,
                        OP_BIT_FIELD_INSERT,
                        &[elem_ty, res_i, base_i, ins_i, off_i, cnt_i],
                    );
                } else {
                    push_inst(&mut out, op, &[elem_ty, res_i, base_i, off_i, cnt_i]);
                }
                lane_results.push(res_i);
            }
            let mut cc_ops = Vec::with_capacity(2 + lane_results.len());
            cc_ops.push(res_ty);
            cc_ops.push(res_id);
            cc_ops.extend_from_slice(&lane_results);
            push_inst(&mut out, OP_COMPOSITE_CONSTRUCT, &cc_ops);
        } else {
            out.extend_from_slice(&words[idx..idx + wc]);
        }
        idx += wc;
    }
    out[3] = next_id;
    std::borrow::Cow::Owned(out)
}

/// Rewrites two unindexed fragment color outputs at locations 0 and 1
/// without `Decoration::Index` into Vulkan dual-source blending outputs
/// `(Location 0, Index 0)` and `(Location 0, Index 1)`.
///
/// Returns `Cow::Borrowed(words)` unchanged if the module is not a fragment shader, already
/// carries `Decoration::Index` on a color output, or does not have exactly two color outputs
/// at locations 0 and 1.
pub(super) fn patch_spirv_dual_source_outputs(words: &[u32]) -> std::borrow::Cow<'_, [u32]> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return std::borrow::Cow::Borrowed(words);
    }
    let mut is_fragment = false;
    let mut output_vars: BTreeSet<u32> = BTreeSet::new();
    let mut builtin_vars: BTreeSet<u32> = BTreeSet::new();
    let mut loc_by_var: BTreeMap<u32, u32> = BTreeMap::new();
    let mut has_index_dec = false;

    let mut idx = 5usize;
    while idx < words.len() {
        let word0 = words[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || wc > words.len() - idx {
            return std::borrow::Cow::Borrowed(words);
        }
        match op {
            15 if wc >= 2 && words[idx + 1] == 4 => {
                // OpEntryPoint Fragment
                is_fragment = true;
            }
            59 if wc >= 4 && words[idx + 3] == 3 => {
                // OpVariable <ty> <id> Output
                output_vars.insert(words[idx + 2]);
            }
            _ => {}
        }
        idx += wc;
    }
    if !is_fragment || output_vars.len() < 2 {
        return std::borrow::Cow::Borrowed(words);
    }

    idx = 5;
    while idx < words.len() {
        let word0 = words[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if op == 71 && wc >= 3 {
            let target = words[idx + 1];
            let dec = words[idx + 2];
            if output_vars.contains(&target) {
                match dec {
                    11 => {
                        // BuiltIn
                        builtin_vars.insert(target);
                    }
                    32 => {
                        // Index
                        has_index_dec = true;
                    }
                    30 if wc >= 4 => {
                        // Location
                        loc_by_var.insert(target, words[idx + 3]);
                    }
                    _ => {}
                }
            }
        }
        idx += wc;
    }
    if has_index_dec {
        return std::borrow::Cow::Borrowed(words);
    }

    let mut loc0_id: Option<u32> = None;
    let mut loc1_id: Option<u32> = None;
    for (&var_id, &loc) in &loc_by_var {
        if builtin_vars.contains(&var_id) {
            continue;
        }
        match loc {
            0 if loc0_id.is_none() => loc0_id = Some(var_id),
            1 if loc1_id.is_none() => loc1_id = Some(var_id),
            _ => return std::borrow::Cow::Borrowed(words),
        }
    }
    let (Some(loc0), Some(loc1)) = (loc0_id, loc1_id) else {
        return std::borrow::Cow::Borrowed(words);
    };

    let mut out = Vec::with_capacity(words.len() + 8);
    out.extend_from_slice(&words[..5]);
    let mut added_idx0 = false;
    let mut added_idx1 = false;
    idx = 5;
    while idx < words.len() {
        let word0 = words[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if op == 71 && wc == 4 && words[idx + 2] == 30 {
            let target = words[idx + 1];
            let loc = words[idx + 3];
            if target == loc0 && loc == 0 && !added_idx0 {
                out.extend_from_slice(&words[idx..idx + wc]);
                out.extend_from_slice(&[(4u32 << 16) | 71, loc0, 32, 0]);
                added_idx0 = true;
                idx += wc;
                continue;
            }
            if target == loc1 && loc == 1 && !added_idx1 {
                out.extend_from_slice(&[word0, loc1, 30, 0]);
                out.extend_from_slice(&[(4u32 << 16) | 71, loc1, 32, 1]);
                added_idx1 = true;
                idx += wc;
                continue;
            }
        }
        out.extend_from_slice(&words[idx..idx + wc]);
        idx += wc;
    }
    std::borrow::Cow::Owned(out)
}

/// Rewrites vertex shaders that read `BuiltIn::InstanceIndex` (`43`) without
/// `BuiltIn::BaseInstance` (`4425`) so that loads produce `InstanceIndex - BaseInstance`.
///
/// D3D12 defines `SV_InstanceID` as zero-based relative to `StartInstanceLocation`, whereas
/// Vulkan's `InstanceIndex` includes `firstInstance`. When `shaderDrawParameters` is enabled,
/// subtracting `BaseInstance` aligns translated HLSL/DXBC/DXIL vertex shaders with D3D12
/// semantics.
///
/// Returns `Cow::Borrowed(words)` unchanged when the module is not a vertex shader, does not
/// use `BuiltIn::InstanceIndex`, or already references `BuiltIn::BaseInstance`.
pub(super) fn patch_spirv_vertex_instance_id_base_subtract(
    words: &[u32],
) -> std::borrow::Cow<'_, [u32]> {
    const SPV_MAGIC: u32 = 0x0723_0203;
    const OP_EXTENSION: u16 = 10;
    const OP_ENTRY_POINT: u16 = 15;
    const OP_CAPABILITY: u16 = 17;
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_VARIABLE: u16 = 59;
    const OP_LOAD: u16 = 61;
    const OP_DECORATE: u16 = 71;
    const OP_ISUB: u16 = 130;

    const EXEC_MODEL_VERTEX: u32 = 0;
    const STORAGE_CLASS_INPUT: u32 = 1;
    const DEC_BUILTIN: u32 = 11;
    const BUILTIN_INSTANCE_INDEX: u32 = 43;
    const BUILTIN_BASE_INSTANCE: u32 = 4425;
    const CAP_DRAW_PARAMETERS: u32 = 4427;
    const EXT_DRAW_PARAMS_NAME: &str = "SPV_KHR_shader_draw_parameters";

    if words.len() < 5 || words[0] != SPV_MAGIC {
        return std::borrow::Cow::Borrowed(words);
    }
    let spv_version = words[1];
    let mut next_id = words[3];

    let mut is_vertex = false;
    let mut has_draw_params_cap = false;
    let mut has_draw_params_ext = false;
    let mut has_base_instance = false;
    let mut last_cap_end: Option<usize> = None;
    let mut inst_index_var: Option<u32> = None;
    let mut inst_index_dec_end: Option<usize> = None;
    let mut int32_types: BTreeSet<u32> = BTreeSet::new();
    let mut input_ptr_pointee: BTreeMap<u32, u32> = BTreeMap::new();
    let mut input_var_ptr_ty: BTreeMap<u32, u32> = BTreeMap::new();
    let mut inst_load_count = 0usize;

    let mut idx = 5usize;
    while idx < words.len() {
        let word0 = words[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || wc > words.len() - idx {
            return std::borrow::Cow::Borrowed(words);
        }
        match op {
            OP_CAPABILITY if wc == 2 => {
                if words[idx + 1] == CAP_DRAW_PARAMETERS {
                    has_draw_params_cap = true;
                }
                last_cap_end = Some(idx + wc);
            }
            OP_EXTENSION if wc >= 2 => {
                let mut bytes = Vec::with_capacity((wc - 1) * 4);
                for &w in &words[idx + 1..idx + wc] {
                    let le = w.to_le_bytes();
                    let mut done = false;
                    for b in le {
                        if b == 0 {
                            done = true;
                            break;
                        }
                        bytes.push(b);
                    }
                    if done {
                        break;
                    }
                }
                if bytes.as_slice() == EXT_DRAW_PARAMS_NAME.as_bytes() {
                    has_draw_params_ext = true;
                }
            }
            OP_ENTRY_POINT if wc >= 2 && words[idx + 1] == EXEC_MODEL_VERTEX => {
                is_vertex = true;
            }
            OP_DECORATE if wc == 4 && words[idx + 2] == DEC_BUILTIN => {
                if words[idx + 3] == BUILTIN_INSTANCE_INDEX && inst_index_var.is_none() {
                    inst_index_var = Some(words[idx + 1]);
                    inst_index_dec_end = Some(idx + wc);
                } else if words[idx + 3] == BUILTIN_BASE_INSTANCE {
                    has_base_instance = true;
                }
            }
            OP_TYPE_INT if wc == 4 && words[idx + 2] == 32 => {
                int32_types.insert(words[idx + 1]);
            }
            OP_TYPE_POINTER if wc == 4 && words[idx + 2] == STORAGE_CLASS_INPUT => {
                input_ptr_pointee.insert(words[idx + 1], words[idx + 3]);
            }
            OP_VARIABLE if wc >= 4 && words[idx + 3] == STORAGE_CLASS_INPUT => {
                input_var_ptr_ty.insert(words[idx + 2], words[idx + 1]);
            }
            _ => {}
        }
        idx += wc;
    }

    if !is_vertex || has_base_instance {
        return std::borrow::Cow::Borrowed(words);
    }
    let Some(inst_var_id) = inst_index_var else {
        return std::borrow::Cow::Borrowed(words);
    };
    let Some(&inst_ptr_ty) = input_var_ptr_ty.get(&inst_var_id) else {
        return std::borrow::Cow::Borrowed(words);
    };
    let Some(&inst_scalar_ty) = input_ptr_pointee.get(&inst_ptr_ty) else {
        return std::borrow::Cow::Borrowed(words);
    };
    if !int32_types.contains(&inst_scalar_ty) {
        return std::borrow::Cow::Borrowed(words);
    }

    // Confirm at least one OpLoad reads the InstanceIndex variable.
    idx = 5;
    while idx < words.len() {
        let word0 = words[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if op == OP_LOAD
            && wc >= 4
            && words[idx + 1] == inst_scalar_ty
            && words[idx + 3] == inst_var_id
        {
            inst_load_count += 1;
        }
        idx += wc;
    }
    if inst_load_count == 0 {
        return std::borrow::Cow::Borrowed(words);
    }

    let need_ext = spv_version < 0x0001_0300 && !has_draw_params_ext;
    let ext_words: Vec<u32> = if need_ext {
        let mut bytes = EXT_DRAW_PARAMS_NAME.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        let mut ew = Vec::with_capacity(1 + bytes.len() / 4);
        ew.push((((1 + bytes.len() / 4) as u32) << 16) | u32::from(OP_EXTENSION));
        for chunk in bytes.chunks_exact(4) {
            ew.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        ew
    } else {
        Vec::new()
    };

    let base_var_id = next_id;
    next_id = match next_id.checked_add(1) {
        Some(n) => n,
        None => return std::borrow::Cow::Borrowed(words),
    };

    let mut out = Vec::with_capacity(words.len() + 16 + inst_load_count * 8);
    out.extend_from_slice(&words[..5]);

    let cap_insert_at = last_cap_end.unwrap_or(5);
    let dec_insert_at = inst_index_dec_end.unwrap_or(0);
    let mut inserted_cap = has_draw_params_cap && !need_ext;
    let mut inserted_dec = false;
    let mut inserted_var = false;

    if !inserted_cap && cap_insert_at == 5 {
        if !has_draw_params_cap {
            out.extend_from_slice(&[(2u32 << 16) | u32::from(OP_CAPABILITY), CAP_DRAW_PARAMETERS]);
        }
        if need_ext {
            out.extend_from_slice(&ext_words);
        }
        inserted_cap = true;
    }

    idx = 5;
    while idx < words.len() {
        let word0 = words[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        let end = idx + wc;

        if op == OP_ENTRY_POINT && wc >= 2 && words[idx + 1] == EXEC_MODEL_VERTEX {
            // Append %base_var_id to the vertex entry point interface list.
            let new_word0 = (((wc + 1) as u32) << 16) | u32::from(OP_ENTRY_POINT);
            out.push(new_word0);
            out.extend_from_slice(&words[idx + 1..end]);
            out.push(base_var_id);
        } else if op == OP_LOAD
            && wc >= 4
            && words[idx + 1] == inst_scalar_ty
            && words[idx + 3] == inst_var_id
        {
            let res_id = words[idx + 2];
            let raw_id = next_id;
            let Some(n1) = next_id.checked_add(1) else {
                return std::borrow::Cow::Borrowed(words);
            };
            let base_load_id = n1;
            let Some(n2) = n1.checked_add(1) else {
                return std::borrow::Cow::Borrowed(words);
            };
            next_id = n2;

            // %raw_id = OpLoad %inst_scalar_ty %inst_var_id [operands...]
            out.push(word0);
            out.push(inst_scalar_ty);
            out.push(raw_id);
            out.extend_from_slice(&words[idx + 3..end]);

            // %base_load_id = OpLoad %inst_scalar_ty %base_var_id
            out.extend_from_slice(&[
                (4u32 << 16) | u32::from(OP_LOAD),
                inst_scalar_ty,
                base_load_id,
                base_var_id,
            ]);

            // %res_id = OpISub %inst_scalar_ty %raw_id %base_load_id
            out.extend_from_slice(&[
                (5u32 << 16) | u32::from(OP_ISUB),
                inst_scalar_ty,
                res_id,
                raw_id,
                base_load_id,
            ]);
        } else {
            out.extend_from_slice(&words[idx..end]);
        }

        if !inserted_cap && end == cap_insert_at {
            if !has_draw_params_cap {
                out.extend_from_slice(&[
                    (2u32 << 16) | u32::from(OP_CAPABILITY),
                    CAP_DRAW_PARAMETERS,
                ]);
            }
            if need_ext {
                out.extend_from_slice(&ext_words);
            }
            inserted_cap = true;
        }
        if !inserted_dec && end == dec_insert_at {
            out.extend_from_slice(&[
                (4u32 << 16) | u32::from(OP_DECORATE),
                base_var_id,
                DEC_BUILTIN,
                BUILTIN_BASE_INSTANCE,
            ]);
            inserted_dec = true;
        }
        if !inserted_var
            && op == OP_VARIABLE
            && wc >= 4
            && words[idx + 2] == inst_var_id
            && words[idx + 3] == STORAGE_CLASS_INPUT
        {
            out.extend_from_slice(&[
                (4u32 << 16) | u32::from(OP_VARIABLE),
                inst_ptr_ty,
                base_var_id,
                STORAGE_CLASS_INPUT,
            ]);
            inserted_var = true;
        }

        idx = end;
    }

    if !inserted_cap || !inserted_dec || !inserted_var {
        return std::borrow::Cow::Borrowed(words);
    }
    out[3] = next_id;
    std::borrow::Cow::Owned(out)
}

/// SPIR-V `SpecId` used by `al-shader` for `RenderTargetGetSampleCount` and
/// `RenderTargetGetSamplePosition` (`OpSpecConstant` of 32-bit `u32`, default `1`).
pub(super) const MSAA_SAMPLE_COUNT_SPEC_ID: u32 = 0;

/// Normalizes a D3D12/Vulkan sample count to a supported `VkSampleCountFlagBits` value.
#[inline]
#[must_use]
pub(super) const fn normalize_raster_samples(sample_count: u32) -> u32 {
    match sample_count {
        2 | 4 | 8 | 16 => sample_count,
        _ => VK_SAMPLE_COUNT_1_BIT,
    }
}

/// Returns `true` when `words` is a well-formed SPIR-V module declaring a 32-bit integer
/// `OpSpecConstant` decorated with `SpecId == spec_id`.
#[must_use]
pub(super) fn spirv_declares_u32_spec_const(words: &[u32], spec_id: u32) -> bool {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return false;
    }
    let mut int32_types = BTreeSet::new();
    let mut spec_id_targets = BTreeSet::new();
    let mut spec_consts = Vec::new();
    let mut idx = 5usize;
    while idx < words.len() {
        let word0 = words[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || wc > words.len() - idx {
            break;
        }
        match op {
            21 if wc >= 4 => {
                // OpTypeInt: result_id, width, signedness
                if words[idx + 2] == 32 {
                    int32_types.insert(words[idx + 1]);
                }
            }
            71 if wc >= 4 => {
                // OpDecorate: target, decoration(SpecId=1), spec_id
                if words[idx + 2] == 1 && words[idx + 3] == spec_id {
                    spec_id_targets.insert(words[idx + 1]);
                }
            }
            50 if wc >= 4 => {
                // OpSpecConstant: result_type, result_id, value...
                spec_consts.push((words[idx + 1], words[idx + 2]));
            }
            _ => {}
        }
        idx += wc;
    }
    spec_consts
        .into_iter()
        .any(|(ty_id, res_id)| int32_types.contains(&ty_id) && spec_id_targets.contains(&res_id))
}

/// Stack-owned Vulkan specialization constant payload for `SpecId 0` (active MSAA sample count).
pub(super) struct MsaaSpecConstant {
    pub(super) entry: VkSpecializationMapEntry,
    pub(super) sample_count: u32,
}

impl MsaaSpecConstant {
    /// Builds a `SpecId 0` payload if and only if `ps_spirv` declares a 32-bit `OpSpecConstant`
    /// with `SpecId == 0`, leaving non-specialized shaders completely untouched.
    #[must_use]
    pub(super) fn for_shader(ps_spirv: Option<&[u32]>, sample_count: u32) -> Option<Self> {
        let words = ps_spirv?;
        if !spirv_declares_u32_spec_const(words, MSAA_SAMPLE_COUNT_SPEC_ID) {
            return None;
        }
        Some(Self {
            entry: VkSpecializationMapEntry {
                constant_id: MSAA_SAMPLE_COUNT_SPEC_ID,
                offset: 0,
                size: std::mem::size_of::<u32>(),
            },
            sample_count: normalize_raster_samples(sample_count),
        })
    }

    #[must_use]
    pub(super) fn as_vk_info(&self) -> VkSpecializationInfo {
        VkSpecializationInfo {
            map_entry_count: 1,
            p_map_entries: &self.entry,
            data_size: std::mem::size_of::<u32>(),
            p_data: (&self.sample_count as *const u32).cast::<c_void>(),
        }
    }
}

/// Constructs `VkPipelineShaderStageCreateInfo` entries for either Mesh (`[Task] + Mesh + [Frag]`)
/// or traditional (`Vert + [Hull + Domain] + [Geom] + [Frag]`) graphics pipelines.
/// Returns `(stages, is_mesh)`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(super) fn build_graphics_pipeline_stages(
    entry: &[u8],
    vs_mod: Option<VkShaderModule>,
    hs_mod: Option<VkShaderModule>,
    ds_mod: Option<VkShaderModule>,
    gs_mod: Option<VkShaderModule>,
    as_mod: Option<VkShaderModule>,
    ms_mod: Option<VkShaderModule>,
    ps_mod: Option<VkShaderModule>,
    ps_spec_info: *const c_void,
) -> (Vec<VkPipelineShaderStageCreateInfo>, bool) {
    let is_mesh = ms_mod.is_some();
    let mut stages = Vec::with_capacity(5);
    if let Some(ms) = ms_mod {
        mesh::append_mesh_shader_stages(&mut stages, entry, as_mod, ms);
    } else {
        if let Some(vs) = vs_mod {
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
        if let Some(hs) = hs_mod {
            stages.push(VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                module: hs,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            });
        }
        if let Some(ds) = ds_mod {
            stages.push(VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                module: ds,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            });
        }
        if let Some(gs) = gs_mod {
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
    if let Some(ps) = ps_mod {
        stages.push(VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_FRAGMENT_BIT,
            module: ps,
            p_name: entry.as_ptr(),
            p_specialization_info: ps_spec_info,
        });
    }
    (stages, is_mesh)
}

pub(super) fn gfx_pipeline_prewarm_key(
    key: &GfxPipelineKey,
    spec: &D3d12ExecGraphicsPsoSpec,
    ext: &D3d12ExecGraphicsPsoExt,
) -> PipelineKey {
    let mut data = Vec::with_capacity(64 + key.strides.len() * 8 + key.rt_formats.len() * 4);
    data.extend_from_slice(b"AL-GFX-PSO-PREWARM-V3");
    data.extend_from_slice(&key.pso_id.to_le_bytes());
    data.extend_from_slice(&(key.strides.len() as u32).to_le_bytes());
    for &(slot, stride) in key.strides.as_slice() {
        data.extend_from_slice(&slot.to_le_bytes());
        data.extend_from_slice(&stride.to_le_bytes());
    }
    data.extend_from_slice(&key.topology.to_le_bytes());
    data.extend_from_slice(&(key.rt_formats.len() as u32).to_le_bytes());
    for &f in key.rt_formats.as_slice() {
        data.extend_from_slice(&f.to_le_bytes());
    }
    data.extend_from_slice(&key.depth_format.to_le_bytes());
    data.extend_from_slice(&key.sample_count.to_le_bytes());
    data.extend_from_slice(&(spec.vs_spirv.len() as u32).to_le_bytes());
    for &w in &spec.vs_spirv {
        data.extend_from_slice(&w.to_le_bytes());
    }
    if let Some(hs) = &ext.hull_spirv {
        data.extend_from_slice(b"HS");
        data.extend_from_slice(&(hs.len() as u32).to_le_bytes());
        for &w in hs {
            data.extend_from_slice(&w.to_le_bytes());
        }
    }
    if let Some(ds) = &ext.domain_spirv {
        data.extend_from_slice(b"DS");
        data.extend_from_slice(&(ds.len() as u32).to_le_bytes());
        for &w in ds {
            data.extend_from_slice(&w.to_le_bytes());
        }
    }
    data.extend_from_slice(&ext.patch_control_points.to_le_bytes());
    data.extend_from_slice(&(ext.conservative_raster as u32).to_le_bytes());
    data.push(u8::from(ext.sample_shading_enable));
    data.extend_from_slice(&ext.min_sample_shading.to_bits().to_le_bytes());
    data.push(u8::from(ext.logic_op_enable));
    data.extend_from_slice(&(ext.logic_op as u32).to_le_bytes());
    data.extend_from_slice(&(ext.ib_strip_cut_value as u32).to_le_bytes());
    data.push(u8::from(key.primitive_restart_enable));
    data.extend_from_slice(&ext.view_mask.to_le_bytes());
    data.extend_from_slice(&ext.sample_mask.unwrap_or(u32::MAX).to_le_bytes());
    data.extend_from_slice(&ext.depth_bias_clamp.to_bits().to_le_bytes());
    if let Some(gs) = &spec.gs_spirv {
        data.extend_from_slice(b"GS");
        data.extend_from_slice(&(gs.len() as u32).to_le_bytes());
        for &w in gs {
            data.extend_from_slice(&w.to_le_bytes());
        }
    }
    if let Some(as_words) = &spec.as_spirv {
        data.extend_from_slice(b"AS");
        data.extend_from_slice(&(as_words.len() as u32).to_le_bytes());
        for &w in as_words {
            data.extend_from_slice(&w.to_le_bytes());
        }
    }
    if let Some(ms_words) = &spec.ms_spirv {
        data.extend_from_slice(b"MS");
        data.extend_from_slice(&(ms_words.len() as u32).to_le_bytes());
        for &w in ms_words {
            data.extend_from_slice(&w.to_le_bytes());
        }
    }
    if let Some(ps) = &spec.ps_spirv {
        data.extend_from_slice(&(ps.len() as u32).to_le_bytes());
        for &w in ps {
            data.extend_from_slice(&w.to_le_bytes());
        }
    }
    let digest = sha256(&data);
    let mut raw = [0u8; 16];
    raw.copy_from_slice(&digest[..16]);
    PipelineKey::from_le_bytes(raw)
}

#[allow(clippy::too_many_arguments)]
fn compile_graphics_pipeline_raw(
    vk_device: VkDevice,
    create_graphics_pipelines: FnCreateGraphicsPipelines,
    pipeline_cache: VkPipelineCache,
    depth_bounds_supported: bool,
    dual_src_blend_supported: bool,
    independent_blend_supported: bool,
    dynamic_viewport_count_supported: bool,
    fragment_shading_rate_supported: bool,
    fragment_shading_rate_attachment_supported: bool,
    max_tessellation_patch_size: u32,
    conservative_raster_supported: bool,
    depth_clamp_supported: bool,
    depth_bias_clamp_supported: bool,
    depth_clip_enable_supported: bool,
    fill_mode_non_solid_supported: bool,
    sample_rate_shading_supported: bool,
    logic_op_supported: bool,
    vertex_divisor_supported: bool,
    vertex_zero_divisor_supported: bool,
    spec: &D3d12ExecGraphicsPsoSpec,
    ext: &D3d12ExecGraphicsPsoExt,
    pipe_layout: VkPipelineLayout,
    vs_mod: Option<VkShaderModule>,
    hs_mod: Option<VkShaderModule>,
    ds_mod: Option<VkShaderModule>,
    gs_mod: Option<VkShaderModule>,
    as_mod: Option<VkShaderModule>,
    ms_mod: Option<VkShaderModule>,
    ps_mod: Option<VkShaderModule>,
    vb_strides: &BTreeMap<u32, u32>,
    d3d_topology: u32,
    rt_formats: &[u32],
    depth_format: u32,
    eff_samples: u32,
    primitive_restart_enable: bool,
) -> Result<VkPipeline, AlError> {
    let raster_samples = normalize_raster_samples(eff_samples);
    let msaa_spec = MsaaSpecConstant::for_shader(spec.ps_spirv.as_deref(), raster_samples);
    let ps_spec_info_val = msaa_spec.as_ref().map(MsaaSpecConstant::as_vk_info);
    let ps_spec_ptr = ps_spec_info_val.as_ref().map_or(ptr::null(), |info| {
        (info as *const VkSpecializationInfo).cast::<c_void>()
    });
    let entry = b"main\0";
    let (mut stages, is_mesh) = build_graphics_pipeline_stages(
        entry,
        vs_mod,
        hs_mod,
        ds_mod,
        gs_mod,
        as_mod,
        ms_mod,
        ps_mod,
        ps_spec_ptr,
    );
    // Direct HLSL->SPIR-V 1.5 stages (ms_6_x, as_6_x, etc.) keep their original HLSL entrypoint
    // name in OpEntryPoint rather than renaming to "main". Keep the CStrings alive across the
    // vkCreateGraphicsPipelines call.
    let stage_entry_names: Vec<std::ffi::CString> = stages
        .iter()
        .map(|s| match s.stage {
            VK_SHADER_STAGE_VERTEX_BIT => extract_spirv_entry_point_name(&spec.vs_spirv, Some(0)),
            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT => ext.hull_spirv.as_deref().map_or_else(
                || std::ffi::CString::from(c"main"),
                |w| extract_spirv_entry_point_name(w, Some(1)),
            ),
            VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT => ext.domain_spirv.as_deref().map_or_else(
                || std::ffi::CString::from(c"main"),
                |w| extract_spirv_entry_point_name(w, Some(2)),
            ),
            VK_SHADER_STAGE_GEOMETRY_BIT => spec.gs_spirv.as_deref().map_or_else(
                || std::ffi::CString::from(c"main"),
                |w| extract_spirv_entry_point_name(w, Some(3)),
            ),
            VK_SHADER_STAGE_FRAGMENT_BIT => spec.ps_spirv.as_deref().map_or_else(
                || std::ffi::CString::from(c"main"),
                |w| extract_spirv_entry_point_name(w, Some(4)),
            ),
            super::ffi::VK_SHADER_STAGE_TASK_BIT_EXT => spec.as_spirv.as_deref().map_or_else(
                || std::ffi::CString::from(c"main"),
                |w| extract_spirv_entry_point_name(w, Some(5364)),
            ),
            super::ffi::VK_SHADER_STAGE_MESH_BIT_EXT => spec.ms_spirv.as_deref().map_or_else(
                || std::ffi::CString::from(c"main"),
                |w| extract_spirv_entry_point_name(w, Some(5365)),
            ),
            _ => std::ffi::CString::from(c"main"),
        })
        .collect();
    for (stage, name) in stages.iter_mut().zip(stage_entry_names.iter()) {
        stage.p_name = name.as_ptr().cast();
    }
    let has_tess = !is_mesh && (hs_mod.is_some() || ds_mod.is_some());

    let (binding_descs, attr_descs, divisor_descs) = build_vertex_input_descs_with_divisors(
        &spec.input_elements,
        &spec.vs_inputs,
        vb_strides,
        vertex_zero_divisor_supported,
    );
    let divisor_ci = (vertex_divisor_supported && !divisor_descs.is_empty()).then_some(
        VkPipelineVertexInputDivisorStateCreateInfoEXT {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT,
            p_next: ptr::null(),
            vertex_binding_divisor_count: divisor_descs.len() as u32,
            p_vertex_binding_divisors: divisor_descs.as_ptr(),
        },
    );
    let vi_p_next = divisor_ci.as_ref().map_or(ptr::null(), |d| {
        (d as *const VkPipelineVertexInputDivisorStateCreateInfoEXT).cast::<c_void>()
    });

    let vi = VkPipelineVertexInputStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
        p_next: vi_p_next,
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
        topology: if has_tess {
            VK_PRIMITIVE_TOPOLOGY_PATCH_LIST
        } else {
            d3d12_topology_to_vk(d3d_topology)
        },
        primitive_restart_enable: u32::from(primitive_restart_enable && !has_tess),
    };
    let tess_ci = has_tess.then(|| VkPipelineTessellationStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        patch_control_points: resolve_tessellation_patch_control_points(
            ext.patch_control_points,
            d3d_topology,
            max_tessellation_patch_size,
        ),
    });
    let vp = VkPipelineViewportStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        viewport_count: u32::from(!dynamic_viewport_count_supported),
        p_viewports: ptr::null(),
        scissor_count: u32::from(!dynamic_viewport_count_supported),
        p_scissors: ptr::null(),
    };
    let cons_ci = (conservative_raster_supported
        && ext.conservative_raster == D3d12ExecConservativeRasterMode::On)
        .then_some(VkPipelineRasterizationConservativeStateCreateInfoEXT {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
            p_next: ptr::null(),
            flags: 0,
            conservative_rasterization_mode: VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT,
            extra_primitive_overestimation_size: 0.0,
        });
    let cons_p_next = cons_ci.as_ref().map_or(ptr::null(), |c| {
        (c as *const VkPipelineRasterizationConservativeStateCreateInfoEXT).cast::<c_void>()
    });
    // D3D12 DepthClipEnable = FALSE disables depth clipping and clamps z to [MinDepth, MaxDepth].
    // Chain VK_EXT_depth_clip_enable when supported alongside depthClampEnable (gated safely on
    // physical device support to satisfy VUID-VkPipelineRasterizationStateCreateInfo-depthClampEnable-00782).
    let depth_clip_ci = (depth_clip_enable_supported && spec.depth_clamp_enable).then_some(
        VkPipelineRasterizationDepthClipStateCreateInfoEXT {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT,
            p_next: cons_p_next,
            flags: 0,
            depth_clip_enable: 0,
        },
    );
    let rs_p_next = depth_clip_ci.as_ref().map_or(cons_p_next, |d| {
        (d as *const VkPipelineRasterizationDepthClipStateCreateInfoEXT).cast::<c_void>()
    });
    let rs = VkPipelineRasterizationStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
        p_next: rs_p_next,
        flags: 0,
        depth_clamp_enable: u32::from(depth_clamp_supported && spec.depth_clamp_enable),
        rasterizer_discard_enable: 0,
        polygon_mode: if spec.fill_mode == 2 && fill_mode_non_solid_supported {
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
        // Keep depthBiasEnable active so dynamic SetDepthBias works on every graphics PSO
        // (core Vulkan 1.0 VK_DYNAMIC_STATE_DEPTH_BIAS). A (0.0, 0.0, 0.0) tuple produces zero offset.
        depth_bias_enable: 1,
        depth_bias_constant_factor: spec.depth_bias as f32,
        depth_bias_clamp: if depth_bias_clamp_supported && ext.depth_bias_clamp.is_finite() {
            ext.depth_bias_clamp
        } else {
            0.0
        },
        depth_bias_slope_factor: spec.slope_scaled_depth_bias,
        line_width: 1.0,
    };
    let sample_mask_word = [ext.sample_mask.unwrap_or(u32::MAX)];
    let ms = VkPipelineMultisampleStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        rasterization_samples: raster_samples,
        sample_shading_enable: u32::from(
            sample_rate_shading_supported && raster_samples > 1 && ext.sample_shading_enable,
        ),
        min_sample_shading: if ext.sample_shading_enable {
            ext.min_sample_shading.clamp(0.0, 1.0)
        } else {
            1.0
        },
        p_sample_mask: if ext.sample_mask.is_some() {
            sample_mask_word.as_ptr()
        } else {
            ptr::null()
        },
        alpha_to_coverage_enable: u32::from(spec.alpha_to_coverage_enable),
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
            spec.depth_bounds_test_enable && depth_bounds_supported,
        ),
        stencil_test_enable: u32::from(spec.stencil_enable && has_stencil),
        front: to_vk_stencil(&spec.front_stencil),
        back: to_vk_stencil(&spec.back_stencil),
        min_depth_bounds: 0.0,
        max_depth_bounds: 1.0,
    };

    let eff_logic_op_enable = ext.logic_op_enable && logic_op_supported;
    let mut blend_atts = Vec::with_capacity(rt_formats.len());
    for (i, &rt_fmt) in rt_formats.iter().enumerate() {
        let slot = if independent_blend_supported {
            i.min(7)
        } else {
            0
        };
        let wm = u32::from(spec.write_mask[slot] & 0xF);
        blend_atts.push(VkPipelineColorBlendAttachmentState {
            // D3D12 forbids enabling both color blending and logic ops simultaneously, and
            // Vulkan forbids blendEnable on integer formats without COLOR_ATTACHMENT_BLEND_BIT.
            blend_enable: u32::from(
                !eff_logic_op_enable && spec.blend_enable[slot] && !vk_format_is_integer(rt_fmt),
            ),
            src_color_blend_factor: d3d12_blend_to_vk_checked(
                spec.src_blend[slot],
                dual_src_blend_supported,
            ),
            dst_color_blend_factor: d3d12_blend_to_vk_checked(
                spec.dst_blend[slot],
                dual_src_blend_supported,
            ),
            color_blend_op: d3d12_blend_op_to_vk(spec.blend_op[slot]),
            src_alpha_blend_factor: d3d12_blend_to_vk_checked(
                spec.src_blend_alpha[slot],
                dual_src_blend_supported,
            ),
            dst_alpha_blend_factor: d3d12_blend_to_vk_checked(
                spec.dst_blend_alpha[slot],
                dual_src_blend_supported,
            ),
            alpha_blend_op: d3d12_blend_op_to_vk(spec.blend_op_alpha[slot]),
            color_write_mask: wm,
        });
    }
    let cb = VkPipelineColorBlendStateCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
        p_next: ptr::null(),
        flags: 0,
        logic_op_enable: u32::from(eff_logic_op_enable),
        logic_op: if eff_logic_op_enable {
            d3d12_logic_op_to_vk(ext.logic_op as u32)
        } else {
            0
        },
        attachment_count: blend_atts.len() as u32,
        p_attachments: if blend_atts.is_empty() {
            ptr::null()
        } else {
            blend_atts.as_ptr()
        },
        blend_constants: [0.0; 4],
    };
    let mut dyn_states = Vec::with_capacity(8);
    if dynamic_viewport_count_supported {
        dyn_states.push(VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT);
        dyn_states.push(VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT);
    } else {
        dyn_states.push(VK_DYNAMIC_STATE_VIEWPORT);
        dyn_states.push(VK_DYNAMIC_STATE_SCISSOR);
    }
    dyn_states.push(VK_DYNAMIC_STATE_LINE_WIDTH);
    dyn_states.push(VK_DYNAMIC_STATE_DEPTH_BIAS);
    dyn_states.push(VK_DYNAMIC_STATE_BLEND_CONSTANTS);
    dyn_states.push(VK_DYNAMIC_STATE_STENCIL_REFERENCE);
    if fragment_shading_rate_supported {
        dyn_states.push(VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR);
    }
    if depth_bounds_supported && spec.depth_bounds_test_enable {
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
        view_mask: ext.view_mask,
        color_attachment_count: rt_formats.len() as u32,
        p_color_attachment_formats: if rt_formats.is_empty() {
            ptr::null()
        } else {
            rt_formats.as_ptr()
        },
        depth_attachment_format: depth_format,
        stencil_attachment_format: if has_stencil { depth_format } else { 0 },
    };
    let pipe_flags = if fragment_shading_rate_attachment_supported {
        crate::vulkan::VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR
    } else {
        0
    };
    let gp_ci = VkGraphicsPipelineCreateInfo {
        s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
        p_next: (&rendering_ci as *const VkPipelineRenderingCreateInfo).cast::<c_void>(),
        flags: pipe_flags,
        stage_count: stages.len() as u32,
        p_stages: stages.as_ptr(),
        p_vertex_input_state: if is_mesh { ptr::null() } else { &vi },
        p_input_assembly_state: if is_mesh { ptr::null() } else { &ia },
        p_tessellation_state: tess_ci.as_ref().map_or(ptr::null(), |t| {
            (t as *const VkPipelineTessellationStateCreateInfo).cast::<c_void>()
        }),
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
        (create_graphics_pipelines)(
            vk_device,
            pipeline_cache,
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
                "vkCreateGraphicsPipelines failed (res={vk_res}, pso={}, rts={rt_formats:?}, ds={depth_format}, cull={}, inputs={:?}, attrs={}, binds={})",
                spec.id,
                spec.cull_mode,
                spec.vs_inputs,
                attr_descs.len(),
                binding_descs.len()
            ),
        ));
    }
    Ok(pipeline)
}

/// Builds Vulkan vertex binding, attribute, and per-instance divisor descriptions from D3D12
/// input elements, preserving `PER_INSTANCE_DATA` vs `PER_VERTEX_DATA` input rates and
/// `instance_data_step_rate` divisors per slot.
pub(super) fn build_vertex_input_descs_with_divisors(
    input_elements: &[D3d12ExecInputElement],
    vs_inputs: &[(String, u32, u32)],
    vb_strides: &BTreeMap<u32, u32>,
    zero_divisor_supported: bool,
) -> (
    Vec<VkVertexInputBindingDescription>,
    Vec<VkVertexInputAttributeDescription>,
    Vec<VkVertexInputBindingDivisorDescriptionEXT>,
) {
    let mut running_offsets: BTreeMap<u32, u32> = BTreeMap::new();
    let mut attr_descs = Vec::new();
    let mut used_slots = BTreeSet::new();
    let mut slot_per_instance: BTreeMap<u32, bool> = BTreeMap::new();
    let mut slot_step_rate: BTreeMap<u32, u32> = BTreeMap::new();
    for elem in input_elements {
        let offset = if elem.aligned_byte_offset == u32::MAX {
            *running_offsets.get(&elem.input_slot).unwrap_or(&0)
        } else {
            elem.aligned_byte_offset
        };
        let fmt_bytes = dxgi_format_byte_size(elem.dxgi_format).max(4);
        running_offsets.insert(elem.input_slot, offset.saturating_add(fmt_bytes));
        used_slots.insert(elem.input_slot);
        if elem.input_slot_class == 1 {
            slot_per_instance.insert(elem.input_slot, true);
            slot_step_rate
                .entry(elem.input_slot)
                .or_insert(elem.instance_data_step_rate);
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
    let mut divisor_descs = Vec::new();
    for &slot in &used_slots {
        let stride = vb_strides
            .get(&slot)
            .copied()
            .unwrap_or_else(|| running_offsets.get(&slot).copied().unwrap_or(16));
        let is_instance = slot_per_instance.get(&slot).copied().unwrap_or(false);
        let input_rate = if is_instance {
            let step_rate = slot_step_rate.get(&slot).copied().unwrap_or(1);
            if step_rate > 1 || (step_rate == 0 && zero_divisor_supported) {
                divisor_descs.push(VkVertexInputBindingDivisorDescriptionEXT {
                    binding: slot,
                    divisor: step_rate,
                });
            }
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
    (binding_descs, attr_descs, divisor_descs)
}

#[cfg(test)]
pub(super) fn build_vertex_input_descs(
    input_elements: &[D3d12ExecInputElement],
    vs_inputs: &[(String, u32, u32)],
    vb_strides: &BTreeMap<u32, u32>,
) -> (
    Vec<VkVertexInputBindingDescription>,
    Vec<VkVertexInputAttributeDescription>,
) {
    let (bindings, attrs, _) =
        build_vertex_input_descs_with_divisors(input_elements, vs_inputs, vb_strides, false);
    (bindings, attrs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ShaderModuleCacheKey {
    hash: u64,
    hash_alt: u64,
    byte_len: usize,
}

/// Computes a content-hash key (two independent 64-bit word mixes + byte length) for a
/// SPIR-V word stream so identical modules reuse a single `VkShaderModule` across PSOs.
#[inline]
#[must_use]
pub(super) fn shader_module_cache_key(words: &[u32]) -> ShaderModuleCacheKey {
    const FNV_OFFSET_A: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME_A: u64 = 0x0000_0100_0000_01b3;
    const FNV_OFFSET_B: u64 = 0x9e37_79b9_7f4a_7c15;
    const FNV_PRIME_B: u64 = 0xbf58_476d_1ce4_e5b9;
    let mut h1 = FNV_OFFSET_A;
    let mut h2 = FNV_OFFSET_B;
    for &w in words {
        let x = u64::from(w);
        h1 = (h1 ^ x).wrapping_mul(FNV_PRIME_A);
        h2 = (h2 ^ x.wrapping_add(0x517c_c1b7_2722_0a95))
            .rotate_left(17)
            .wrapping_mul(FNV_PRIME_B);
    }
    ShaderModuleCacheKey {
        hash: h1,
        hash_alt: h2,
        byte_len: std::mem::size_of_val(words),
    }
}

impl D3d12VkExecutor {
    pub(super) fn create_shader_module(
        &mut self,
        words: &[u32],
    ) -> Result<VkShaderModule, AlError> {
        let key = shader_module_cache_key(words);
        if let Some(&cached) = self.shader_module_cache.get(&key) {
            self.shader_module_cache_hits += 1;
            return Ok(cached);
        }
        let legal = legalize_spirv_vector_bitfield_ops(words);
        let ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: std::mem::size_of_val(legal.as_ref()),
            p_code: legal.as_ptr(),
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
        self.shader_module_cache_misses += 1;
        self.shader_module_cache.insert(key, sm);
        Ok(sm)
    }

    pub(super) fn ensure_compute_pso(
        &mut self,
        spec: &D3d12ExecComputePsoSpec,
    ) -> Result<(), AlError> {
        if self.cmp_pipelines.contains_key(&spec.id) {
            return Ok(());
        }
        let mut array_counts: BTreeMap<u32, DescriptorArrayLen> = BTreeMap::new();
        let mut texel_bindings: BTreeMap<u32, bool> = BTreeMap::new();
        let mut storage_kinds: BTreeMap<u32, StorageImageScalarKind> = BTreeMap::new();
        scan_spirv_descriptor_meta(
            "cs",
            spec.id,
            &spec.cs_spirv,
            &spec.bindings,
            &mut array_counts,
            &mut texel_bindings,
            &mut storage_kinds,
        )?;
        let mut layout = self.build_layout_for_bindings_with_arrays(
            &spec.bindings,
            VK_SHADER_STAGE_COMPUTE_BIT,
            true,
            &array_counts,
            &texel_bindings,
        )?;
        layout.storage_image_kinds = Arc::new(storage_kinds);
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
        let entry = extract_spirv_entry_point_name(&spec.cs_spirv, Some(5));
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
                p_name: entry.as_ptr().cast(),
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
        self.lock_cache_stats().pipelines_compiled += 1;
        self.cmp_pipelines
            .insert(spec.id, CachedComputePipe { layout, pipeline });
        Ok(())
    }

    pub(super) fn ensure_graphics_pso_data(
        &mut self,
        spec: &D3d12ExecGraphicsPsoSpec,
    ) -> Result<(), AlError> {
        if self.gfx_pso_data.contains_key(&spec.id) {
            return Ok(());
        }
        let ext = self.gfx_pso_ext.get(&spec.id).cloned().unwrap_or_default();
        if spec.as_spirv.is_some() && spec.ms_spirv.is_none() {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "PSO {} provides an amplification/task shader without a mesh shader stage",
                    spec.id
                ),
            ));
        }
        let has_hs = ext.hull_spirv.is_some();
        let has_ds = ext.domain_spirv.is_some();
        if has_hs != has_ds {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "PSO {} must provide both hull (TCS) and domain (TES) shaders for tessellation",
                    spec.id
                ),
            ));
        }
        if (has_hs || has_ds) && spec.ms_spirv.is_some() {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "PSO {} cannot combine tessellation shaders with mesh shaders",
                    spec.id
                ),
            ));
        }
        if (has_hs || has_ds) && !self.vk_dev.supports_tessellation_shader() {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12_vk_exec",
                format!(
                    "PSO {} requires tessellationShader, which is unavailable on this Vulkan device",
                    spec.id
                ),
            ));
        }
        if spec.gs_spirv.is_some() && !self.vk_dev.supports_geometry_shader() {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12_vk_exec",
                format!(
                    "PSO {} requires geometryShader, which is unavailable on this Vulkan device",
                    spec.id
                ),
            ));
        }
        if ext.view_mask != 0 {
            if !self.vk_dev.supports_multiview() {
                return Err(AlError::new(
                    ErrorKind::Unsupported,
                    "rhi::d3d12_vk_exec",
                    format!(
                        "PSO {} requests multiview (view_mask=0x{:x}), which is unavailable on this Vulkan device",
                        spec.id, ext.view_mask
                    ),
                ));
            }
            if spec.gs_spirv.is_some() && !self.vk_dev.supports_multiview_geometry_shader() {
                return Err(AlError::new(
                    ErrorKind::Unsupported,
                    "rhi::d3d12_vk_exec",
                    format!(
                        "PSO {} combines multiview with geometryShader, which is unavailable on this Vulkan device",
                        spec.id
                    ),
                ));
            }
            if (has_hs || has_ds) && !self.vk_dev.supports_multiview_tessellation_shader() {
                return Err(AlError::new(
                    ErrorKind::Unsupported,
                    "rhi::d3d12_vk_exec",
                    format!(
                        "PSO {} combines multiview with tessellationShader, which is unavailable on this Vulkan device",
                        spec.id
                    ),
                ));
            }
            if spec.ms_spirv.is_some() && !self.vk_dev.supports_multiview_mesh_shader() {
                return Err(AlError::new(
                    ErrorKind::Unsupported,
                    "rhi::d3d12_vk_exec",
                    format!(
                        "PSO {} combines multiview with meshShader, which is unavailable on this Vulkan device",
                        spec.id
                    ),
                ));
            }
        }
        let mut array_counts: BTreeMap<u32, DescriptorArrayLen> = BTreeMap::new();
        let mut texel_bindings: BTreeMap<u32, bool> = BTreeMap::new();
        let mut storage_kinds: BTreeMap<u32, StorageImageScalarKind> = BTreeMap::new();
        if let Some(ms_words) = &spec.ms_spirv {
            scan_spirv_descriptor_meta(
                "ms",
                spec.id,
                ms_words,
                &spec.bindings,
                &mut array_counts,
                &mut texel_bindings,
                &mut storage_kinds,
            )?;
        } else {
            scan_spirv_descriptor_meta(
                "vs",
                spec.id,
                &spec.vs_spirv,
                &spec.bindings,
                &mut array_counts,
                &mut texel_bindings,
                &mut storage_kinds,
            )?;
        }
        if let Some(hs_words) = &ext.hull_spirv {
            scan_spirv_descriptor_meta(
                "hs",
                spec.id,
                hs_words,
                &spec.bindings,
                &mut array_counts,
                &mut texel_bindings,
                &mut storage_kinds,
            )?;
        }
        if let Some(ds_words) = &ext.domain_spirv {
            scan_spirv_descriptor_meta(
                "ds",
                spec.id,
                ds_words,
                &spec.bindings,
                &mut array_counts,
                &mut texel_bindings,
                &mut storage_kinds,
            )?;
        }
        if let Some(as_words) = &spec.as_spirv {
            scan_spirv_descriptor_meta(
                "as",
                spec.id,
                as_words,
                &spec.bindings,
                &mut array_counts,
                &mut texel_bindings,
                &mut storage_kinds,
            )?;
        }
        if let Some(gs_words) = &spec.gs_spirv {
            scan_spirv_descriptor_meta(
                "gs",
                spec.id,
                gs_words,
                &spec.bindings,
                &mut array_counts,
                &mut texel_bindings,
                &mut storage_kinds,
            )?;
        }
        if let Some(ps_words) = &spec.ps_spirv {
            scan_spirv_descriptor_meta(
                "ps",
                spec.id,
                ps_words,
                &spec.bindings,
                &mut array_counts,
                &mut texel_bindings,
                &mut storage_kinds,
            )?;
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
        let mut layout = self.build_layout_for_bindings_with_arrays(
            &spec.bindings,
            stage_flags,
            true,
            &array_counts,
            &texel_bindings,
        )?;
        layout.storage_image_kinds = Arc::new(storage_kinds);
        let (vs_mod, hs_mod, ds_mod, gs_mod, as_mod, ms_mod) =
            if let Some(ms_words) = &spec.ms_spirv {
                match mesh::create_mesh_modules(self, spec, ms_words, &layout) {
                    Ok((as_m, ms_m)) => (None, None, None, None, as_m, Some(ms_m)),
                    Err(err) => {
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
                        return Err(err);
                    }
                }
            } else {
                let cleanup_fail = |this: &Self, lay: &CompiledPsoSetLayout| unsafe {
                    let dfns = this.vk_dev.device_fns();
                    let dev = this.vk_dev.vk_device();
                    (dfns.destroy_pipeline_layout)(dev, lay.pipe_layout, ptr::null());
                    (this.fns.destroy_descriptor_set_layout)(dev, lay.set_layout, ptr::null());
                };
                let vs_remapped = layout.remap_spirv(&spec.vs_spirv);
                let vs_words = if self.vk_dev.supports_shader_draw_parameters() {
                    patch_spirv_vertex_instance_id_base_subtract(&vs_remapped)
                } else {
                    std::borrow::Cow::Borrowed(vs_remapped.as_ref())
                };
                let vs = match self.create_shader_module(&vs_words) {
                    Ok(m) => m,
                    Err(err) => {
                        cleanup_fail(self, &layout);
                        return Err(err);
                    }
                };
                let hs = match &ext.hull_spirv {
                    Some(words) => {
                        let hs_words = layout.remap_spirv(words);
                        match self.create_shader_module(&hs_words) {
                            Ok(m) => Some(m),
                            Err(err) => {
                                cleanup_fail(self, &layout);
                                return Err(err);
                            }
                        }
                    }
                    None => None,
                };
                let ds = match &ext.domain_spirv {
                    Some(words) => {
                        let ds_words = layout.remap_spirv(words);
                        match self.create_shader_module(&ds_words) {
                            Ok(m) => Some(m),
                            Err(err) => {
                                cleanup_fail(self, &layout);
                                return Err(err);
                            }
                        }
                    }
                    None => None,
                };
                let gs = match &spec.gs_spirv {
                    Some(words) => {
                        let gs_words = layout.remap_spirv(words);
                        match self.create_shader_module(&gs_words) {
                            Ok(m) => Some(m),
                            Err(err) => {
                                cleanup_fail(self, &layout);
                                return Err(err);
                            }
                        }
                    }
                    None => None,
                };
                (Some(vs), hs, ds, gs, None, None)
            };
        let ps_mod = match &spec.ps_spirv {
            Some(words) => {
                let dual_src_patched = if self.vk_dev.supports_dual_src_blend()
                    && spec.num_rts == 1
                    && spec_uses_dual_src_blend(spec)
                {
                    patch_spirv_dual_source_outputs(words)
                } else {
                    std::borrow::Cow::Borrowed(words.as_slice())
                };
                let ps_words = layout.remap_spirv(&dual_src_patched);
                match self.create_shader_module(&ps_words) {
                    Ok(m) => Some(m),
                    Err(err) => {
                        unsafe {
                            let dfns = self.vk_dev.device_fns();
                            let dev = self.vk_dev.vk_device();
                            (dfns.destroy_pipeline_layout)(dev, layout.pipe_layout, ptr::null());
                            (self.fns.destroy_descriptor_set_layout)(
                                dev,
                                layout.set_layout,
                                ptr::null(),
                            );
                        }
                        return Err(err);
                    }
                }
            }
            None => None,
        };
        let pso_data = CachedGraphicsPsoData {
            spec: spec.clone(),
            ext: ext.clone(),
            layout,
            vs_mod,
            hs_mod,
            ds_mod,
            gs_mod,
            as_mod,
            ms_mod,
            ps_mod,
        };
        let num_rts = (spec.num_rts as usize).min(spec.rtv_formats.len()).min(8);
        let rt_formats: Vec<u32> = spec.rtv_formats[..num_rts]
            .iter()
            .map(|&f| dxgi_to_vk_image_format(f, false))
            .collect();
        let raw_depth = if spec.dsv_format != 0 {
            dxgi_to_vk_image_format(spec.dsv_format, true)
        } else {
            0
        };
        let depth_format =
            if raw_depth == 129 && (self.vk_dev.optimal_tiling_features(129) & 0x0000_0200) == 0 {
                130
            } else {
                raw_depth
            };
        if spec.input_elements.is_empty()
            && ((!rt_formats.is_empty() && !rt_formats.contains(&0)) || depth_format != 0)
        {
            let eff_samples = match spec.sample_count {
                2 | 4 | 8 | 16 => spec.sample_count,
                _ => 1,
            };
            let gkey = GfxPipelineKey {
                pso_id: spec.id,
                strides: InlineKeyList::from_slice(&[]),
                topology: if spec.ms_spirv.is_some() {
                    0
                } else if pso_data.hs_mod.is_some() || pso_data.ds_mod.is_some() {
                    32 + resolve_tessellation_patch_control_points(
                        ext.patch_control_points,
                        0,
                        self.vk_dev.max_tessellation_patch_size(),
                    )
                } else {
                    4
                },
                rt_formats: InlineKeyList::from_slice(&rt_formats),
                depth_format,
                sample_count: eff_samples,
                primitive_restart_enable: false,
            };
            let pkey = gfx_pipeline_prewarm_key(&gkey, spec, &ext);
            if !self.prewarm_submitted.contains(&pkey) {
                let desc = ExecGfxPrewarmDesc {
                    spec: spec.clone(),
                    ext: ext.clone(),
                    pipe_layout: pso_data.layout.pipe_layout,
                    vs_mod: pso_data.vs_mod,
                    hs_mod: pso_data.hs_mod,
                    ds_mod: pso_data.ds_mod,
                    gs_mod: pso_data.gs_mod,
                    as_mod: pso_data.as_mod,
                    ms_mod: pso_data.ms_mod,
                    ps_mod: pso_data.ps_mod,
                    vb_strides: BTreeMap::new(),
                    d3d_topology: gkey.topology,
                    rt_formats,
                    depth_format,
                    eff_samples,
                    primitive_restart_enable: false,
                };
                let priority = if self.prewarm_manifest_keys.contains(&pkey) {
                    PrewarmPriority::Normal
                } else {
                    PrewarmPriority::Background
                };
                let outcome = self.prewarmer.submit(pkey, desc, priority);
                if outcome.status != PrewarmSubmitStatus::RejectedShutdown {
                    self.prewarm_submitted.insert(pkey);
                    self.prewarm_pso_keys.entry(spec.id).or_default().push(pkey);
                }
                if outcome.status == PrewarmSubmitStatus::Enqueued {
                    self.lock_cache_stats().pso_prewarm_submitted += 1;
                }
            }
        }
        self.gfx_pso_data.insert(spec.id, pso_data);
        Ok(())
    }

    /// Submits a concrete graphics pipeline variant for background compilation on the
    /// multi-threaded `PsoPrewarmer` (`ALPW` manifest tracked). Returns `true` if queued.
    pub fn prewarm_graphics_pipeline(
        &mut self,
        pso_id: u64,
        vb_strides: &BTreeMap<u32, u32>,
        d3d_topology: u32,
        rt_formats: &[u32],
        depth_format: u32,
        sample_count: u32,
    ) -> Result<bool, AlError> {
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
            strides: InlineKeyList::from_slice(&strides_vec),
            topology: if is_mesh { 0 } else { d3d_topology },
            rt_formats: InlineKeyList::from_slice(rt_formats),
            depth_format,
            sample_count: eff_samples,
            primitive_restart_enable: false,
        };
        if self.gfx_pipelines.contains_key(&key) {
            return Ok(false);
        }
        let pkey = gfx_pipeline_prewarm_key(&key, &pso_data.spec, &pso_data.ext);
        if self.prewarm_submitted.contains(&pkey) {
            return Ok(false);
        }
        let desc = ExecGfxPrewarmDesc {
            spec: pso_data.spec.clone(),
            ext: pso_data.ext.clone(),
            pipe_layout: pso_data.layout.pipe_layout,
            vs_mod: pso_data.vs_mod,
            hs_mod: pso_data.hs_mod,
            ds_mod: pso_data.ds_mod,
            gs_mod: pso_data.gs_mod,
            as_mod: pso_data.as_mod,
            ms_mod: pso_data.ms_mod,
            ps_mod: pso_data.ps_mod,
            vb_strides: vb_strides.clone(),
            d3d_topology: key.topology,
            rt_formats: rt_formats.to_vec(),
            depth_format,
            eff_samples,
            primitive_restart_enable: false,
        };
        let priority = if self.prewarm_manifest_keys.contains(&pkey) {
            PrewarmPriority::Normal
        } else {
            PrewarmPriority::Background
        };
        let outcome = self.prewarmer.submit(pkey, desc, priority);
        if outcome.status != PrewarmSubmitStatus::RejectedShutdown {
            self.prewarm_submitted.insert(pkey);
            self.prewarm_pso_keys.entry(pso_id).or_default().push(pkey);
        }
        if outcome.status == PrewarmSubmitStatus::Enqueued {
            self.lock_cache_stats().pso_prewarm_submitted += 1;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn get_or_create_graphics_pipeline_sorted(
        &mut self,
        pso_id: u64,
        sorted_strides: &[(u32, u32)],
        d3d_topology: u32,
        rt_formats: &[u32],
        depth_format: u32,
        sample_count: u32,
        ib_dxgi_format: Option<u32>,
    ) -> Result<ResolvedGfxPipeline, AlError> {
        if let Some(hit) = &self.last_gfx_pipe_hit {
            if hit.pso_id == pso_id
                && hit.d3d_topology == d3d_topology
                && hit.depth_format == depth_format
                && hit.sample_count == sample_count
                && hit.ib_dxgi_format == ib_dxgi_format
                && hit.strides.as_slice() == sorted_strides
                && hit.rt_formats.as_slice() == rt_formats
            {
                return Ok((
                    hit.resolved.0,
                    hit.resolved.1,
                    hit.resolved.2,
                    Arc::clone(&hit.resolved.3),
                    hit.resolved.4,
                    hit.resolved.5,
                ));
            }
        }
        let pso_data = self.gfx_pso_data.get(&pso_id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("missing graphics PSO {pso_id}"),
            )
        })?;
        let is_mesh = pso_data.ms_mod.is_some();
        let is_tess = !is_mesh && (pso_data.hs_mod.is_some() || pso_data.ds_mod.is_some());
        let eff_samples = match sample_count {
            2 | 4 | 8 | 16 => sample_count,
            _ => match pso_data.spec.sample_count {
                2 | 4 | 8 | 16 => pso_data.spec.sample_count,
                _ => 1,
            },
        };
        let eff_topo = if is_mesh { 0 } else { d3d_topology };
        let eff_strides: &[(u32, u32)] = if is_mesh { &[] } else { sorted_strides };
        let primitive_restart_enable = if is_mesh {
            false
        } else {
            resolve_primitive_restart_enable(
                pso_data.ext.ib_strip_cut_value,
                eff_topo,
                ib_dxgi_format,
                is_tess,
            )
        };
        let key = GfxPipelineKey {
            pso_id,
            strides: InlineKeyList::from_slice(eff_strides),
            topology: eff_topo,
            rt_formats: InlineKeyList::from_slice(rt_formats),
            depth_format,
            sample_count: eff_samples,
            primitive_restart_enable,
        };
        let pipe_layout = pso_data.layout.pipe_layout;
        let set_layout = pso_data.layout.set_layout;
        let binding_defs = Arc::clone(&pso_data.layout.binding_defs);
        let uses_push_descriptor = pso_data.layout.uses_push_descriptor;
        let pso_meta = GfxPipelineMeta {
            depth_bias: pso_data.spec.depth_bias as f32,
            depth_bias_clamp: pso_data.ext.depth_bias_clamp,
            slope_scaled_depth_bias: pso_data.spec.slope_scaled_depth_bias,
            depth_bounds_test_enable: pso_data.spec.depth_bounds_test_enable,
            has_storage_image_kinds: !pso_data.layout.storage_image_kinds.is_empty(),
            has_binding_counts: !pso_data.layout.binding_counts.is_empty(),
        };
        if let Some(&pipe) = self.gfx_pipelines.get(&key) {
            let resolved = (
                pipe,
                pipe_layout,
                set_layout,
                Arc::clone(&binding_defs),
                uses_push_descriptor,
                pso_meta,
            );
            self.last_gfx_pipe_hit = Some(LastGfxPipeHit {
                pso_id,
                d3d_topology,
                depth_format,
                sample_count,
                ib_dxgi_format,
                strides: InlineKeyList::from_slice(sorted_strides),
                rt_formats: InlineKeyList::from_slice(rt_formats),
                resolved,
            });
            return Ok((
                pipe,
                pipe_layout,
                set_layout,
                binding_defs,
                uses_push_descriptor,
                pso_meta,
            ));
        }
        let mut vb_strides = BTreeMap::new();
        for &(slot, stride) in eff_strides {
            vb_strides.insert(slot, stride);
        }

        let pkey = gfx_pipeline_prewarm_key(&key, &pso_data.spec, &pso_data.ext);
        let pipeline = if self.prewarm_submitted.contains(&pkey) {
            let (was_ready, prewarm_res) = match self.prewarmer.try_get(pkey) {
                Some(res) => (true, res),
                None => (false, self.prewarmer.wait_urgent(pkey)),
            };
            match prewarm_res {
                Ok(pipe) => {
                    self.prewarm_consumed.insert(pkey);
                    if was_ready {
                        self.lock_cache_stats().pso_prewarm_hits += 1;
                    }
                    pipe
                }
                Err(_) => compile_graphics_pipeline_raw(
                    self.vk_dev.vk_device(),
                    self.vk_dev.device_fns().create_graphics_pipelines,
                    self.pipeline_cache,
                    self.vk_dev.supports_depth_bounds(),
                    self.vk_dev.supports_dual_src_blend(),
                    self.vk_dev.supports_independent_blend(),
                    self.fns.cmd_set_viewport_with_count.is_some()
                        && self.fns.cmd_set_scissor_with_count.is_some(),
                    self.vk_dev.supports_fragment_shading_rate(),
                    self.vk_dev.supports_fragment_shading_rate_attachment(),
                    self.vk_dev.max_tessellation_patch_size(),
                    self.vk_dev.supports_conservative_rasterization(),
                    self.vk_dev.supports_depth_clamp(),
                    self.vk_dev.supports_depth_bias_clamp(),
                    self.vk_dev.supports_depth_clip_enable(),
                    self.vk_dev.supports_fill_mode_non_solid(),
                    self.vk_dev.supports_sample_rate_shading(),
                    self.vk_dev.supports_logic_op(),
                    self.vk_dev.supports_vertex_attribute_divisor(),
                    self.vk_dev.supports_vertex_attribute_zero_divisor(),
                    &pso_data.spec,
                    &pso_data.ext,
                    pipe_layout,
                    pso_data.vs_mod,
                    pso_data.hs_mod,
                    pso_data.ds_mod,
                    pso_data.gs_mod,
                    pso_data.as_mod,
                    pso_data.ms_mod,
                    pso_data.ps_mod,
                    &vb_strides,
                    eff_topo,
                    rt_formats,
                    depth_format,
                    eff_samples,
                    primitive_restart_enable,
                )?,
            }
        } else {
            compile_graphics_pipeline_raw(
                self.vk_dev.vk_device(),
                self.vk_dev.device_fns().create_graphics_pipelines,
                self.pipeline_cache,
                self.vk_dev.supports_depth_bounds(),
                self.vk_dev.supports_dual_src_blend(),
                self.vk_dev.supports_independent_blend(),
                self.fns.cmd_set_viewport_with_count.is_some()
                    && self.fns.cmd_set_scissor_with_count.is_some(),
                self.vk_dev.supports_fragment_shading_rate(),
                self.vk_dev.supports_fragment_shading_rate_attachment(),
                self.vk_dev.max_tessellation_patch_size(),
                self.vk_dev.supports_conservative_rasterization(),
                self.vk_dev.supports_depth_clamp(),
                self.vk_dev.supports_depth_bias_clamp(),
                self.vk_dev.supports_depth_clip_enable(),
                self.vk_dev.supports_fill_mode_non_solid(),
                self.vk_dev.supports_sample_rate_shading(),
                self.vk_dev.supports_logic_op(),
                self.vk_dev.supports_vertex_attribute_divisor(),
                self.vk_dev.supports_vertex_attribute_zero_divisor(),
                &pso_data.spec,
                &pso_data.ext,
                pipe_layout,
                pso_data.vs_mod,
                pso_data.hs_mod,
                pso_data.ds_mod,
                pso_data.gs_mod,
                pso_data.as_mod,
                pso_data.ms_mod,
                pso_data.ps_mod,
                &vb_strides,
                eff_topo,
                rt_formats,
                depth_format,
                eff_samples,
                primitive_restart_enable,
            )?
        };
        self.pipelines_compiled_since_flush += 1;
        self.lock_cache_stats().pipelines_compiled += 1;
        self.gfx_pipelines.insert(key, pipeline);
        let resolved = (
            pipeline,
            pipe_layout,
            set_layout,
            Arc::clone(&binding_defs),
            uses_push_descriptor,
            pso_meta,
        );
        self.last_gfx_pipe_hit = Some(LastGfxPipeHit {
            pso_id,
            d3d_topology,
            depth_format,
            sample_count,
            ib_dxgi_format,
            strides: InlineKeyList::from_slice(sorted_strides),
            rt_formats: InlineKeyList::from_slice(rt_formats),
            resolved,
        });
        Ok((
            pipeline,
            pipe_layout,
            set_layout,
            binding_defs,
            uses_push_descriptor,
            pso_meta,
        ))
    }

    #[cfg(test)]
    pub(super) fn get_or_create_graphics_pipeline(
        &mut self,
        pso_id: u64,
        vb_strides: &BTreeMap<u32, u32>,
        d3d_topology: u32,
        rt_formats: &[u32],
        depth_format: u32,
        sample_count: u32,
    ) -> Result<ResolvedGfxPipeline, AlError> {
        let mut strides_vec: Vec<(u32, u32)> = vb_strides.iter().map(|(&k, &v)| (k, v)).collect();
        strides_vec.sort_by_key(|x| x.0);
        self.get_or_create_graphics_pipeline_sorted(
            pso_id,
            &strides_vec,
            d3d_topology,
            rt_formats,
            depth_format,
            sample_count,
            None,
        )
    }
}

#[cfg(test)]
mod instance_id_patch_tests {
    use super::patch_spirv_vertex_instance_id_base_subtract;
    use al_shader::{compile_hlsl_to_spirv, validate_spirv, HlslCompileOptions};
    use std::borrow::Cow;

    #[test]
    fn patches_vertex_instance_id_to_subtract_base_instance_and_is_idempotent() {
        // 1. Fresh SM5->SPIR-V output already subtracts BaseInstance natively (Entry #873),
        //    so the post-hoc patcher must leave it untouched (no double subtraction).
        let vs_hlsl = r#"
            float4 main(uint iid : SV_InstanceID) : SV_Position {
                return float4(float(iid), 0.0, 0.5, 1.0);
            }
        "#;
        let compiled = compile_hlsl_to_spirv(
            vs_hlsl,
            &HlslCompileOptions {
                source_name: "iid_patch_test.hlsl",
                entry_point: "main",
                target: "vs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("compile vs_5_0");
        validate_spirv(&compiled.spirv.words).expect("pre-patch valid");
        let already_clean = patch_spirv_vertex_instance_id_base_subtract(&compiled.spirv.words);
        assert!(
            matches!(already_clean, Cow::Borrowed(_)),
            "expected native SM5 VS with BaseInstance subtraction to be left untouched"
        );

        // 2. Minimal legacy/external SPIR-V vertex shader using InstanceIndex without
        //    BaseInstance must be patched once and remain idempotent on a second pass.
        #[rustfmt::skip]
        let unpatched_spv: Vec<u32> = vec![
            0x0723_0203, 0x0001_0300, 0, 12, 0, // Header (SPIR-V 1.3, bound=12)
            (2 << 16) | 17, 1,                  // OpCapability Shader
            (3 << 16) | 14, 0, 1,               // OpMemoryModel Logical GLSL450
            (6 << 16) | 15, 0, 4, 0x6E69_616D, 0, 7, // OpEntryPoint Vertex %4 "main" %7
            (4 << 16) | 71, 7, 11, 43,          // OpDecorate %7 BuiltIn InstanceIndex
            (2 << 16) | 19, 1,                  // OpTypeVoid %1
            (3 << 16) | 33, 2, 1,               // OpTypeFunction %2 %1
            (4 << 16) | 21, 5, 32, 0,           // OpTypeInt %5 32 0 (u32)
            (4 << 16) | 32, 6, 1, 5,            // OpTypePointer %6 Input %5
            (4 << 16) | 59, 6, 7, 1,            // OpVariable %6 %7 Input
            (5 << 16) | 54, 1, 4, 0, 2,         // OpFunction %1 %4 None %2
            (2 << 16) | 248, 8,                 // OpLabel %8
            (4 << 16) | 61, 5, 9, 7,            // OpLoad %5 %9 %7
            (1 << 16) | 253,                    // OpReturn
            (1 << 16) | 56,                     // OpFunctionEnd
        ];
        validate_spirv(&unpatched_spv).expect("synthetic unpatched valid");

        let patched = patch_spirv_vertex_instance_id_base_subtract(&unpatched_spv);
        assert!(
            matches!(patched, Cow::Owned(_)),
            "expected unpatched VS with InstanceIndex to be patched"
        );
        validate_spirv(&patched).expect("post-patch valid");

        let second = patch_spirv_vertex_instance_id_base_subtract(&patched);
        assert!(
            matches!(second, Cow::Borrowed(_)),
            "expected second patch pass to be a no-op"
        );
    }

    #[test]
    fn entry945_vertex_input_offset_near_u32_max_does_not_overflow() {
        use super::{build_vertex_input_descs_with_divisors, D3d12ExecInputElement};
        use std::collections::BTreeMap;
        let elems = vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: 6, // R32G32B32_FLOAT (12 bytes)
                input_slot: 0,
                aligned_byte_offset: u32::MAX - 2,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                dxgi_format: 16, // R32G32_FLOAT (8 bytes)
                input_slot: 0,
                aligned_byte_offset: u32::MAX, // D3D12_APPEND_ALIGNED_ELEMENT
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ];
        let vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("TEXCOORD".to_owned(), 0, 1)];
        let vb_strides = BTreeMap::new();
        let (bindings, attrs, divisors) =
            build_vertex_input_descs_with_divisors(&elems, &vs_inputs, &vb_strides, false);
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].stride, u32::MAX);
        assert_eq!(attrs.len(), 2);
        assert_eq!(attrs[0].offset, u32::MAX - 2);
        assert_eq!(attrs[1].offset, u32::MAX);
        assert!(divisors.is_empty());
    }
}
