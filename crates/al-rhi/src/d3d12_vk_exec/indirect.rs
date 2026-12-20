//! Indirect draw & compute dispatch command recording helpers (`ExecuteIndirect`).

use super::descriptors::BatchDescPoolState;
use super::ffi::{
    VkComputePipelineCreateInfo, VkDescriptorBufferInfo, VkDescriptorSet, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkWriteDescriptorSet,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_INDEX_TYPE_UINT16,
    VK_INDEX_TYPE_UINT32, VK_PIPELINE_BIND_POINT_COMPUTE, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use super::D3d12VkExecutor;
use crate::enhanced_barriers::{
    VkAccessFlags2, VkBufferMemoryBarrier2, VkDependencyInfo, VkPipelineStageFlags2,
    VK_QUEUE_FAMILY_IGNORED, VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
};
use crate::vulkan::{
    VkBuffer, VkCommandBuffer, VkPipeline, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VkPipelineShaderStageCreateInfo, VkShaderModule, VK_NULL_HANDLE,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL, VK_SUCCESS,
};
use al_core::{AlError, ErrorKind};
use std::ptr;

pub(super) struct DispatchCountPreclampPipe {
    pub set_layout: VkDescriptorSetLayout,
    pub pipe_layout: VkPipelineLayout,
    pub shader: VkShaderModule,
    pub pipeline: VkPipeline,
}

/// Emits a small SPIR-V 1.3 compute shader that clamps GPU-driven `DispatchIndirect`
/// arguments against `min(count_buf[count_word], max_count)` and zeroes out-of-range
/// slots `(0, 0, 0)` so `vkCmdDispatchIndirect` runs strictly `count` active dispatches.
pub(super) fn build_dispatch_count_preclamp_spirv() -> Vec<u32> {
    let mut w = Vec::with_capacity(192);
    fn push_op(w: &mut Vec<u32>, op: u16, ops: &[u32]) {
        w.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        w.extend_from_slice(ops);
    }

    // Header (patched bound below)
    w.extend_from_slice(&[0x0723_0203, 0x0001_0300, 0, 0, 0]);

    // Fixed IDs
    const ID_MAIN: u32 = 1;
    const ID_VOID: u32 = 2;
    const ID_FN_TY: u32 = 3;
    const ID_BOOL: u32 = 4;
    const ID_U32: u32 = 5;
    const ID_V3U: u32 = 6;
    const ID_PTR_IN_V3U: u32 = 7;
    const ID_PTR_IN_U32: u32 = 8;
    const ID_U32_ARR: u32 = 9;
    const ID_SSBO_STRUCT: u32 = 10;
    const ID_PTR_SSBO_STRUCT: u32 = 11;
    const ID_PTR_SSBO_U32: u32 = 12;
    const ID_UBO_STRUCT: u32 = 13;
    const ID_PTR_UBO_STRUCT: u32 = 14;
    const ID_PTR_UBO_U32: u32 = 15;
    const ID_C0: u32 = 16;
    const ID_C1: u32 = 17;
    const ID_C2: u32 = 18;
    const ID_C3: u32 = 19;
    const ID_GID: u32 = 20;
    const ID_RAW_ARGS: u32 = 21;
    const ID_CNT_BUF: u32 = 22;
    const ID_OUT_ARGS: u32 = 23;
    const ID_PARAMS: u32 = 24;
    let mut next_id: u32 = 25;
    let mut alloc_id = || -> u32 {
        let id = next_id;
        next_id += 1;
        id
    };

    // Capability Shader, MemoryModel Logical GLSL450
    push_op(&mut w, 17, &[1]);
    push_op(&mut w, 14, &[0, 1]);
    // OpEntryPoint GLCompute %main "main" %gid
    push_op(
        &mut w,
        15,
        &[5, ID_MAIN, u32::from_le_bytes(*b"main"), 0, ID_GID],
    );
    // OpExecutionMode %main LocalSize 64 1 1
    push_op(&mut w, 16, &[ID_MAIN, 17, 64, 1, 1]);

    // Decorations
    push_op(&mut w, 71, &[ID_GID, 11, 28]); // BuiltIn GlobalInvocationId
    push_op(&mut w, 71, &[ID_U32_ARR, 6, 4]); // ArrayStride 4
    push_op(&mut w, 72, &[ID_SSBO_STRUCT, 0, 35, 0]); // Offset 0
    push_op(&mut w, 71, &[ID_SSBO_STRUCT, 2]); // Block
    push_op(&mut w, 71, &[ID_RAW_ARGS, 34, 0]); // DescriptorSet 0
    push_op(&mut w, 71, &[ID_RAW_ARGS, 33, 0]); // Binding 0
    push_op(&mut w, 71, &[ID_RAW_ARGS, 24]); // NonWritable
    push_op(&mut w, 71, &[ID_CNT_BUF, 34, 0]); // DescriptorSet 0
    push_op(&mut w, 71, &[ID_CNT_BUF, 33, 1]); // Binding 1
    push_op(&mut w, 71, &[ID_CNT_BUF, 24]); // NonWritable
    push_op(&mut w, 71, &[ID_OUT_ARGS, 34, 0]); // DescriptorSet 0
    push_op(&mut w, 71, &[ID_OUT_ARGS, 33, 2]); // Binding 2
    push_op(&mut w, 71, &[ID_OUT_ARGS, 25]); // NonReadable
    push_op(&mut w, 72, &[ID_UBO_STRUCT, 0, 35, 0]);
    push_op(&mut w, 72, &[ID_UBO_STRUCT, 1, 35, 4]);
    push_op(&mut w, 72, &[ID_UBO_STRUCT, 2, 35, 8]);
    push_op(&mut w, 72, &[ID_UBO_STRUCT, 3, 35, 12]);
    push_op(&mut w, 71, &[ID_UBO_STRUCT, 2]); // Block
    push_op(&mut w, 71, &[ID_PARAMS, 34, 0]); // DescriptorSet 0
    push_op(&mut w, 71, &[ID_PARAMS, 33, 3]); // Binding 3

    // Types
    push_op(&mut w, 19, &[ID_VOID]);
    push_op(&mut w, 33, &[ID_FN_TY, ID_VOID]);
    push_op(&mut w, 20, &[ID_BOOL]);
    push_op(&mut w, 21, &[ID_U32, 32, 0]);
    push_op(&mut w, 23, &[ID_V3U, ID_U32, 3]);
    push_op(&mut w, 32, &[ID_PTR_IN_V3U, 1, ID_V3U]); // Input
    push_op(&mut w, 32, &[ID_PTR_IN_U32, 1, ID_U32]); // Input
    push_op(&mut w, 29, &[ID_U32_ARR, ID_U32]);
    push_op(&mut w, 30, &[ID_SSBO_STRUCT, ID_U32_ARR]);
    push_op(&mut w, 32, &[ID_PTR_SSBO_STRUCT, 12, ID_SSBO_STRUCT]); // StorageBuffer
    push_op(&mut w, 32, &[ID_PTR_SSBO_U32, 12, ID_U32]); // StorageBuffer
    push_op(&mut w, 30, &[ID_UBO_STRUCT, ID_U32, ID_U32, ID_U32, ID_U32]);
    push_op(&mut w, 32, &[ID_PTR_UBO_STRUCT, 2, ID_UBO_STRUCT]); // Uniform
    push_op(&mut w, 32, &[ID_PTR_UBO_U32, 2, ID_U32]); // Uniform

    // Constants
    push_op(&mut w, 43, &[ID_U32, ID_C0, 0]);
    push_op(&mut w, 43, &[ID_U32, ID_C1, 1]);
    push_op(&mut w, 43, &[ID_U32, ID_C2, 2]);
    push_op(&mut w, 43, &[ID_U32, ID_C3, 3]);

    // Global variables
    push_op(&mut w, 59, &[ID_PTR_IN_V3U, ID_GID, 1]);
    push_op(&mut w, 59, &[ID_PTR_SSBO_STRUCT, ID_RAW_ARGS, 12]);
    push_op(&mut w, 59, &[ID_PTR_SSBO_STRUCT, ID_CNT_BUF, 12]);
    push_op(&mut w, 59, &[ID_PTR_SSBO_STRUCT, ID_OUT_ARGS, 12]);
    push_op(&mut w, 59, &[ID_PTR_UBO_STRUCT, ID_PARAMS, 2]);

    let lbl_entry = alloc_id();
    let lbl_body = alloc_id();
    let lbl_copy = alloc_id();
    let lbl_zero = alloc_id();
    let lbl_after = alloc_id();
    let lbl_merge = alloc_id();

    push_op(&mut w, 54, &[ID_VOID, ID_MAIN, 0, ID_FN_TY]);
    push_op(&mut w, 248, &[lbl_entry]);

    let p_idx = alloc_id();
    let idx = alloc_id();
    let p_max = alloc_id();
    let max_cnt = alloc_id();
    let oob = alloc_id();
    push_op(&mut w, 65, &[ID_PTR_IN_U32, p_idx, ID_GID, ID_C0]);
    push_op(&mut w, 61, &[ID_U32, idx, p_idx]);
    push_op(&mut w, 65, &[ID_PTR_UBO_U32, p_max, ID_PARAMS, ID_C2]);
    push_op(&mut w, 61, &[ID_U32, max_cnt, p_max]);
    push_op(&mut w, 172, &[ID_BOOL, oob, idx, max_cnt]); // OpUGreaterThanEqual
    push_op(&mut w, 247, &[lbl_merge, 0]);
    push_op(&mut w, 250, &[oob, lbl_merge, lbl_body]);

    push_op(&mut w, 248, &[lbl_body]);
    let p_cnt_word = alloc_id();
    let cnt_word = alloc_id();
    let p_raw_cnt = alloc_id();
    let raw_cnt = alloc_id();
    let cnt_lt = alloc_id();
    let clamped = alloc_id();
    let active = alloc_id();
    let out_base = alloc_id();
    push_op(&mut w, 65, &[ID_PTR_UBO_U32, p_cnt_word, ID_PARAMS, ID_C1]);
    push_op(&mut w, 61, &[ID_U32, cnt_word, p_cnt_word]);
    push_op(
        &mut w,
        65,
        &[ID_PTR_SSBO_U32, p_raw_cnt, ID_CNT_BUF, ID_C0, cnt_word],
    );
    push_op(&mut w, 61, &[ID_U32, raw_cnt, p_raw_cnt]);
    push_op(&mut w, 176, &[ID_BOOL, cnt_lt, raw_cnt, max_cnt]); // OpULessThan
    push_op(&mut w, 169, &[ID_U32, clamped, cnt_lt, raw_cnt, max_cnt]); // OpSelect
    push_op(&mut w, 176, &[ID_BOOL, active, idx, clamped]); // OpULessThan
    push_op(&mut w, 132, &[ID_U32, out_base, idx, ID_C3]); // OpIMul
    push_op(&mut w, 247, &[lbl_after, 0]);
    push_op(&mut w, 250, &[active, lbl_copy, lbl_zero]);

    push_op(&mut w, 248, &[lbl_copy]);
    let p_arg_base = alloc_id();
    let arg_base = alloc_id();
    let p_stride_w = alloc_id();
    let stride_w = alloc_id();
    let off_mul = alloc_id();
    let in_base = alloc_id();
    push_op(&mut w, 65, &[ID_PTR_UBO_U32, p_arg_base, ID_PARAMS, ID_C0]);
    push_op(&mut w, 61, &[ID_U32, arg_base, p_arg_base]);
    push_op(&mut w, 65, &[ID_PTR_UBO_U32, p_stride_w, ID_PARAMS, ID_C3]);
    push_op(&mut w, 61, &[ID_U32, stride_w, p_stride_w]);
    push_op(&mut w, 132, &[ID_U32, off_mul, idx, stride_w]);
    push_op(&mut w, 128, &[ID_U32, in_base, arg_base, off_mul]);
    for k in [ID_C0, ID_C1, ID_C2] {
        let in_i = if k == ID_C0 {
            in_base
        } else {
            let id = alloc_id();
            push_op(&mut w, 128, &[ID_U32, id, in_base, k]);
            id
        };
        let out_i = if k == ID_C0 {
            out_base
        } else {
            let id = alloc_id();
            push_op(&mut w, 128, &[ID_U32, id, out_base, k]);
            id
        };
        let p_src = alloc_id();
        let val = alloc_id();
        let p_dst = alloc_id();
        push_op(
            &mut w,
            65,
            &[ID_PTR_SSBO_U32, p_src, ID_RAW_ARGS, ID_C0, in_i],
        );
        push_op(&mut w, 61, &[ID_U32, val, p_src]);
        push_op(
            &mut w,
            65,
            &[ID_PTR_SSBO_U32, p_dst, ID_OUT_ARGS, ID_C0, out_i],
        );
        push_op(&mut w, 62, &[p_dst, val]);
    }
    push_op(&mut w, 249, &[lbl_after]);

    push_op(&mut w, 248, &[lbl_zero]);
    for k in [ID_C0, ID_C1, ID_C2] {
        let out_i = if k == ID_C0 {
            out_base
        } else {
            let id = alloc_id();
            push_op(&mut w, 128, &[ID_U32, id, out_base, k]);
            id
        };
        let p_dst = alloc_id();
        push_op(
            &mut w,
            65,
            &[ID_PTR_SSBO_U32, p_dst, ID_OUT_ARGS, ID_C0, out_i],
        );
        push_op(&mut w, 62, &[p_dst, ID_C0]);
    }
    push_op(&mut w, 249, &[lbl_after]);

    push_op(&mut w, 248, &[lbl_after]);
    push_op(&mut w, 249, &[lbl_merge]);

    push_op(&mut w, 248, &[lbl_merge]);
    push_op(&mut w, 253, &[]);
    push_op(&mut w, 56, &[]);

    w[3] = next_id;
    w
}

impl D3d12VkExecutor {
    fn resolve_indirect_stride(stride: u32, min_stride: u32) -> Option<u32> {
        let eff = if stride == 0 { min_stride } else { stride };
        if eff < min_stride || (eff & 3) != 0 {
            return None;
        }
        Some(eff)
    }

    fn ensure_dispatch_count_preclamp_pipe(
        &mut self,
    ) -> Result<(VkDescriptorSetLayout, VkPipelineLayout, VkPipeline), AlError> {
        if let Some(pc) = &self.dispatch_count_preclamp {
            return Ok((pc.set_layout, pc.pipe_layout, pc.pipeline));
        }
        let dev = self.vk_dev.vk_device();
        let bindings = [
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
        let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
        let res = unsafe {
            (self.fns.create_descriptor_set_layout)(dev, &dsl_ci, ptr::null(), &mut set_layout)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkCreateDescriptorSetLayout(dispatch_count_preclamp) failed: {res}"),
            ));
        }
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        let mut pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
        let res = unsafe {
            (self.vk_dev.device_fns().create_pipeline_layout)(
                dev,
                &pl_ci,
                ptr::null(),
                &mut pipe_layout,
            )
        };
        if res != VK_SUCCESS {
            unsafe { (self.fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkCreatePipelineLayout(dispatch_count_preclamp) failed: {res}"),
            ));
        }
        let spv = build_dispatch_count_preclamp_spirv();
        let shader = match self.create_shader_module(&spv) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    (self.vk_dev.device_fns().destroy_pipeline_layout)(
                        dev,
                        pipe_layout,
                        ptr::null(),
                    );
                    (self.fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
                }
                return Err(e);
            }
        };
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
                p_name: c"main".as_ptr().cast(),
                p_specialization_info: ptr::null(),
            },
            layout: pipe_layout,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = VK_NULL_HANDLE;
        let res = unsafe {
            (self.fns.create_compute_pipelines)(
                dev,
                self.pipeline_cache,
                1,
                &ci,
                ptr::null(),
                &mut pipeline,
            )
        };
        if res != VK_SUCCESS {
            unsafe {
                (self.vk_dev.device_fns().destroy_shader_module)(dev, shader, ptr::null());
                (self.vk_dev.device_fns().destroy_pipeline_layout)(dev, pipe_layout, ptr::null());
                (self.fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkCreateComputePipelines(dispatch_count_preclamp) failed: {res}"),
            ));
        }
        self.dispatch_count_preclamp = Some(DispatchCountPreclampPipe {
            set_layout,
            pipe_layout,
            shader,
            pipeline,
        });
        Ok((set_layout, pipe_layout, pipeline))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_dispatch_indirect_counted(
        &mut self,
        vk_cmd: VkCommandBuffer,
        batch_pool: &mut BatchDescPoolState,
        arg_buf_id: u64,
        arg_offset: u64,
        count_buf_id: Option<u64>,
        count_offset: u64,
        max_count: u32,
        stride: u32,
        vk_barriers: &mut usize,
    ) -> Result<Option<(VkBuffer, u64, u32, u32)>, AlError> {
        if max_count == 0 || (arg_offset & 3) != 0 {
            return Ok(None);
        }
        let Some(eff_stride) = Self::resolve_indirect_stride(stride, 12) else {
            return Ok(None);
        };
        let Some(needed_bytes) = u64::from(max_count - 1)
            .checked_mul(u64::from(eff_stride))
            .and_then(|n| n.checked_add(12))
        else {
            return Ok(None);
        };
        let Some((arg_vk, arg_size)) = self
            .buffers
            .get(&arg_buf_id)
            .map(|b| (b.buffer, b.size_bytes))
        else {
            return Ok(None);
        };
        if !arg_offset
            .checked_add(needed_bytes)
            .is_some_and(|end| end <= arg_size)
        {
            return Ok(None);
        }
        let Some(cnt_id) = count_buf_id.filter(|&id| id != 0) else {
            return Ok(Some((arg_vk, arg_offset, max_count, eff_stride)));
        };
        if (count_offset & 3) != 0 {
            return Ok(None);
        }
        let Some((cnt_vk, cnt_size)) = self.buffers.get(&cnt_id).map(|b| (b.buffer, b.size_bytes))
        else {
            return Ok(None);
        };
        if !count_offset
            .checked_add(4)
            .is_some_and(|end| end <= cnt_size)
        {
            return Ok(None);
        }
        let Some(scratch_needed) = u64::from(max_count).checked_mul(12) else {
            return Ok(None);
        };

        // Align SSBO base offsets down to 256 bytes (Vulkan spec max minStorageBufferOffsetAlignment).
        const SSBO_ALIGN_MASK: u64 = 255;
        let arg_aligned = arg_offset & !SSBO_ALIGN_MASK;
        let cnt_aligned = count_offset & !SSBO_ALIGN_MASK;
        let Ok(arg_base_word) = u32::try_from((arg_offset - arg_aligned) / 4) else {
            return Ok(None);
        };
        let Ok(cnt_base_word) = u32::try_from((count_offset - cnt_aligned) / 4) else {
            return Ok(None);
        };

        let (set_layout, pipe_layout, pipeline) = self.ensure_dispatch_count_preclamp_pipe()?;
        let (scratch_vk, scratch_size) =
            self.alloc_transient_indirect_storage_buffer(scratch_needed)?;
        let (param_vk, param_off, param_range) = self.alloc_inline_ubo_slice(&[
            arg_base_word,
            cnt_base_word,
            max_count,
            eff_stride / 4,
        ])?;

        let dset: VkDescriptorSet = self.alloc_single_descriptor_set(batch_pool, set_layout)?;
        let buf_infos = [
            VkDescriptorBufferInfo {
                buffer: arg_vk,
                offset: arg_aligned,
                range: arg_size - arg_aligned,
            },
            VkDescriptorBufferInfo {
                buffer: cnt_vk,
                offset: cnt_aligned,
                range: cnt_size - cnt_aligned,
            },
            VkDescriptorBufferInfo {
                buffer: scratch_vk,
                offset: 0,
                range: scratch_size,
            },
            VkDescriptorBufferInfo {
                buffer: param_vk,
                offset: param_off,
                range: param_range.min(16),
            },
        ];
        let writes = [
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: dset,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_infos[0],
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: dset,
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_infos[1],
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: dset,
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_infos[2],
                p_texel_buffer_view: ptr::null(),
            },
            VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: dset,
                dst_binding: 3,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_infos[3],
                p_texel_buffer_view: ptr::null(),
            },
        ];
        unsafe {
            (self.fns.update_descriptor_sets)(
                self.vk_dev.vk_device(),
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
        }

        // Ensure prior writes to arg_buf and count_buf are visible to the pre-clamp compute pass.
        if let Some(cmd_pb2) = self.vk_dev.device_fns().cmd_pipeline_barrier2 {
            let mut bms = Vec::with_capacity(2);
            let same_buf = cnt_id == arg_buf_id || cnt_vk == arg_vk;
            bms.push(VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VkPipelineStageFlags2::TRANSFER_BIT
                    | VkPipelineStageFlags2::COMPUTE_SHADER_BIT
                    | VkPipelineStageFlags2::ALL_GRAPHICS_BIT,
                src_access_mask: VkAccessFlags2::TRANSFER_WRITE_BIT
                    | VkAccessFlags2::SHADER_WRITE_BIT,
                dst_stage_mask: VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
                dst_access_mask: VkAccessFlags2::SHADER_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: arg_vk,
                offset: if same_buf { 0 } else { arg_offset },
                size: if same_buf { arg_size } else { needed_bytes },
            });
            if !same_buf {
                bms.push(VkBufferMemoryBarrier2 {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                    p_next: ptr::null(),
                    src_stage_mask: VkPipelineStageFlags2::TRANSFER_BIT
                        | VkPipelineStageFlags2::COMPUTE_SHADER_BIT
                        | VkPipelineStageFlags2::ALL_GRAPHICS_BIT,
                    src_access_mask: VkAccessFlags2::TRANSFER_WRITE_BIT
                        | VkAccessFlags2::SHADER_WRITE_BIT,
                    dst_stage_mask: VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
                    dst_access_mask: VkAccessFlags2::SHADER_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: cnt_vk,
                    offset: count_offset,
                    size: 4,
                });
            }
            let dep = VkDependencyInfo {
                s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                p_next: ptr::null(),
                dependency_flags: 0,
                memory_barrier_count: 0,
                p_memory_barriers: ptr::null(),
                buffer_memory_barrier_count: bms.len() as u32,
                p_buffer_memory_barriers: bms.as_ptr(),
                image_memory_barrier_count: 0,
                p_image_memory_barriers: ptr::null(),
            };
            unsafe { cmd_pb2(vk_cmd, &dep) };
            *vk_barriers += 1;
        }

        unsafe {
            (self.vk_dev.device_fns().cmd_bind_pipeline)(
                vk_cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipeline,
            );
            (self.fns.cmd_bind_descriptor_sets)(
                vk_cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe_layout,
                0,
                1,
                &dset,
                0,
                ptr::null(),
            );
            (self.fns.cmd_dispatch)(vk_cmd, max_count.div_ceil(64), 1, 1);
        }

        // Make sanitized indirect args visible to vkCmdDispatchIndirect.
        if let Some(cmd_pb2) = self.vk_dev.device_fns().cmd_pipeline_barrier2 {
            let bm = VkBufferMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VkPipelineStageFlags2::COMPUTE_SHADER_BIT,
                src_access_mask: VkAccessFlags2::SHADER_WRITE_BIT,
                dst_stage_mask: VkPipelineStageFlags2::DRAW_INDIRECT_BIT,
                dst_access_mask: VkAccessFlags2::INDIRECT_COMMAND_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: scratch_vk,
                offset: 0,
                size: scratch_needed,
            };
            let dep = VkDependencyInfo {
                s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                p_next: ptr::null(),
                dependency_flags: 0,
                memory_barrier_count: 0,
                p_memory_barriers: ptr::null(),
                buffer_memory_barrier_count: 1,
                p_buffer_memory_barriers: &bm,
                image_memory_barrier_count: 0,
                p_image_memory_barriers: ptr::null(),
            };
            unsafe { cmd_pb2(vk_cmd, &dep) };
            *vk_barriers += 1;
        }

        Ok(Some((scratch_vk, 0, max_count, 12)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_draw_indirect(
        &self,
        vk_cmd: VkCommandBuffer,
        arg_buf_id: u64,
        arg_offset: u64,
        count_buf_id: Option<u64>,
        count_offset: u64,
        max_count: u32,
        stride: u32,
    ) {
        if max_count == 0 || (arg_offset & 3) != 0 {
            return;
        }
        let Some(arg_b) = self.buffers.get(&arg_buf_id) else {
            return;
        };
        let Some(eff_stride) = Self::resolve_indirect_stride(stride, 16) else {
            return;
        };
        let Some(needed_bytes) = u64::from(max_count - 1)
            .checked_mul(u64::from(eff_stride))
            .and_then(|n| n.checked_add(16))
        else {
            return;
        };
        if !arg_offset
            .checked_add(needed_bytes)
            .is_some_and(|end| end <= arg_b.size_bytes)
        {
            return;
        }
        if let Some(cnt_id) = count_buf_id.filter(|&id| id != 0) {
            let (Some(count_fn), Some(cnt_b)) =
                (self.fns.cmd_draw_indirect_count, self.buffers.get(&cnt_id))
            else {
                return;
            };
            if (count_offset & 3) == 0
                && count_offset
                    .checked_add(4)
                    .is_some_and(|end| end <= cnt_b.size_bytes)
            {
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
            }
            return;
        }
        unsafe {
            (self.fns.cmd_draw_indirect)(vk_cmd, arg_b.buffer, arg_offset, max_count, eff_stride);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_draw_indexed_indirect(
        &self,
        vk_cmd: VkCommandBuffer,
        cur_ib: Option<(u64, u64, u32)>,
        last_bound_ib: &mut Option<(crate::vulkan::VkBuffer, u64, u32)>,
        arg_buf_id: u64,
        arg_offset: u64,
        count_buf_id: Option<u64>,
        count_offset: u64,
        max_count: u32,
        stride: u32,
    ) {
        if max_count == 0 || (arg_offset & 3) != 0 {
            return;
        }
        let (Some((ib_id, ib_off, ib_fmt)), Some(arg_b)) = (cur_ib, self.buffers.get(&arg_buf_id))
        else {
            return;
        };
        let Some(ib) = self.buffers.get(&ib_id) else {
            return;
        };
        let Some(eff_stride) = Self::resolve_indirect_stride(stride, 20) else {
            return;
        };
        let Some(needed_bytes) = u64::from(max_count - 1)
            .checked_mul(u64::from(eff_stride))
            .and_then(|n| n.checked_add(20))
        else {
            return;
        };
        if !arg_offset
            .checked_add(needed_bytes)
            .is_some_and(|end| end <= arg_b.size_bytes)
        {
            return;
        }
        if let Some(cnt_id) = count_buf_id.filter(|&id| id != 0) {
            let (Some(count_fn), Some(cnt_b)) = (
                self.fns.cmd_draw_indexed_indirect_count,
                self.buffers.get(&cnt_id),
            ) else {
                return;
            };
            if (count_offset & 3) != 0
                || !count_offset
                    .checked_add(4)
                    .is_some_and(|end| end <= cnt_b.size_bytes)
            {
                return;
            }
            let idx_ty = if ib_fmt == 42 {
                VK_INDEX_TYPE_UINT32
            } else {
                VK_INDEX_TYPE_UINT16
            };
            let ib_key = (ib.buffer, ib_off, idx_ty);
            if *last_bound_ib != Some(ib_key) {
                unsafe {
                    (self.vk_dev.device_fns().cmd_bind_index_buffer)(
                        vk_cmd, ib.buffer, ib_off, idx_ty,
                    );
                }
                *last_bound_ib = Some(ib_key);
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
            return;
        }
        let idx_ty = if ib_fmt == 42 {
            VK_INDEX_TYPE_UINT32
        } else {
            VK_INDEX_TYPE_UINT16
        };
        let ib_key = (ib.buffer, ib_off, idx_ty);
        if *last_bound_ib != Some(ib_key) {
            unsafe {
                (self.vk_dev.device_fns().cmd_bind_index_buffer)(vk_cmd, ib.buffer, ib_off, idx_ty);
            }
            *last_bound_ib = Some(ib_key);
        }
        unsafe {
            (self.fns.cmd_draw_indexed_indirect)(
                vk_cmd,
                arg_b.buffer,
                arg_offset,
                max_count,
                eff_stride,
            );
        }
    }

    pub(super) fn record_dispatch_indirect(
        &self,
        vk_cmd: VkCommandBuffer,
        arg_buf_id: u64,
        arg_offset: u64,
    ) {
        if (arg_offset & 3) != 0 {
            return;
        }
        if let Some(arg_b) = self.buffers.get(&arg_buf_id) {
            if arg_offset
                .checked_add(12)
                .is_some_and(|end| end <= arg_b.size_bytes)
            {
                unsafe {
                    (self.fns.cmd_dispatch_indirect)(vk_cmd, arg_b.buffer, arg_offset);
                }
            }
        }
    }
}
