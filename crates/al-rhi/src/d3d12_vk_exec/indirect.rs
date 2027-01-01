//! Indirect draw & compute dispatch command recording helpers (`ExecuteIndirect`).

use super::descriptors::{
    BatchDescPoolState, BatchDsetCache, DescriptorWriteScratch, StorageImageScalarKind,
};
use super::ffi::{
    VkComputePipelineCreateInfo, VkDescriptorBufferInfo, VkDescriptorSet, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkWriteDescriptorSet,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_INDEX_TYPE_UINT16,
    VK_INDEX_TYPE_UINT32, VK_PIPELINE_BIND_POINT_COMPUTE, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use super::types::{D3d12ExecBoundSlot, D3d12ExecIndirectArg, D3d12ExecResolvedBinding};
use super::D3d12VkExecutor;
use crate::enhanced_barriers::{
    VkAccessFlags2, VkBufferMemoryBarrier2, VkDependencyInfo, VkPipelineStageFlags2,
    VK_QUEUE_FAMILY_IGNORED, VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
    VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
};
use crate::vulkan::{
    VkBuffer, VkCommandBuffer, VkPipeline, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VkPipelineShaderStageCreateInfo, VK_NULL_HANDLE, VK_PIPELINE_BIND_POINT_GRAPHICS,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL, VK_SUCCESS,
};
use al_core::{AlError, ErrorKind};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;

pub(super) struct DispatchCountPreclampPipe {
    pub set_layout: VkDescriptorSetLayout,
    pub pipe_layout: VkPipelineLayout,
    pub pipeline: VkPipeline,
}

pub(super) struct PredicatedCopyBufferPipe {
    pub set_layout: VkDescriptorSetLayout,
    pub pipe_layout: VkPipelineLayout,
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
    push_op(&mut w, 174, &[ID_BOOL, oob, idx, max_cnt]); // OpUGreaterThanEqual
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

/// Emits a small SPIR-V 1.3 compute shader that copies `[src_byte_off, src_byte_off + num_bytes)`
/// into `[dst_byte_off, dst_byte_off + num_bytes)` word-by-word so `CopyBufferRegion` can be
/// gated by `VK_EXT_conditional_rendering` (Vulkan excludes `vkCmdCopyBuffer` from predication).
/// Each thread owns one destination 32-bit word and preserves out-of-range head/tail bytes with
/// zero atomics and zero races.
pub(super) fn build_predicated_copy_buffer_spirv() -> Vec<u32> {
    let mut w = Vec::with_capacity(320);
    fn push_op(w: &mut Vec<u32>, op: u16, ops: &[u32]) {
        w.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        w.extend_from_slice(ops);
    }

    // Header (patched bound below)
    w.extend_from_slice(&[0x0723_0203, 0x0001_0300, 0, 0, 0]);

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
    const ID_C4: u32 = 20;
    const ID_CFF: u32 = 21;
    const ID_GID: u32 = 22;
    const ID_SRC: u32 = 23;
    const ID_DST: u32 = 24;
    const ID_PARAMS: u32 = 25;
    const ID_C8: u32 = 26;
    const ID_C16: u32 = 27;
    const ID_C24: u32 = 28;
    let mut next_id: u32 = 29;
    let mut alloc_id = || -> u32 {
        let id = next_id;
        next_id += 1;
        id
    };

    // Capability Shader, MemoryModel Logical GLSL450
    push_op(&mut w, 17, &[1]);
    push_op(&mut w, 14, &[0, 1]);
    push_op(
        &mut w,
        15,
        &[5, ID_MAIN, u32::from_le_bytes(*b"main"), 0, ID_GID],
    );
    push_op(&mut w, 16, &[ID_MAIN, 17, 64, 1, 1]);

    // Decorations
    push_op(&mut w, 71, &[ID_GID, 11, 28]); // BuiltIn GlobalInvocationId
    push_op(&mut w, 71, &[ID_U32_ARR, 6, 4]); // ArrayStride 4
    push_op(&mut w, 72, &[ID_SSBO_STRUCT, 0, 35, 0]); // Offset 0
    push_op(&mut w, 71, &[ID_SSBO_STRUCT, 2]); // Block
    push_op(&mut w, 71, &[ID_SRC, 34, 0]);
    push_op(&mut w, 71, &[ID_SRC, 33, 0]);
    push_op(&mut w, 71, &[ID_SRC, 24]); // NonWritable
    push_op(&mut w, 71, &[ID_DST, 34, 0]);
    push_op(&mut w, 71, &[ID_DST, 33, 1]);
    push_op(&mut w, 72, &[ID_UBO_STRUCT, 0, 35, 0]);
    push_op(&mut w, 72, &[ID_UBO_STRUCT, 1, 35, 4]);
    push_op(&mut w, 72, &[ID_UBO_STRUCT, 2, 35, 8]);
    push_op(&mut w, 72, &[ID_UBO_STRUCT, 3, 35, 12]);
    push_op(&mut w, 71, &[ID_UBO_STRUCT, 2]); // Block
    push_op(&mut w, 71, &[ID_PARAMS, 34, 0]);
    push_op(&mut w, 71, &[ID_PARAMS, 33, 2]);

    // Types
    push_op(&mut w, 19, &[ID_VOID]);
    push_op(&mut w, 33, &[ID_FN_TY, ID_VOID]);
    push_op(&mut w, 20, &[ID_BOOL]);
    push_op(&mut w, 21, &[ID_U32, 32, 0]);
    push_op(&mut w, 23, &[ID_V3U, ID_U32, 3]);
    push_op(&mut w, 32, &[ID_PTR_IN_V3U, 1, ID_V3U]);
    push_op(&mut w, 32, &[ID_PTR_IN_U32, 1, ID_U32]);
    push_op(&mut w, 29, &[ID_U32_ARR, ID_U32]);
    push_op(&mut w, 30, &[ID_SSBO_STRUCT, ID_U32_ARR]);
    push_op(&mut w, 32, &[ID_PTR_SSBO_STRUCT, 12, ID_SSBO_STRUCT]);
    push_op(&mut w, 32, &[ID_PTR_SSBO_U32, 12, ID_U32]);
    push_op(&mut w, 30, &[ID_UBO_STRUCT, ID_U32, ID_U32, ID_U32, ID_U32]);
    push_op(&mut w, 32, &[ID_PTR_UBO_STRUCT, 2, ID_UBO_STRUCT]);
    push_op(&mut w, 32, &[ID_PTR_UBO_U32, 2, ID_U32]);

    // Constants
    push_op(&mut w, 43, &[ID_U32, ID_C0, 0]);
    push_op(&mut w, 43, &[ID_U32, ID_C1, 1]);
    push_op(&mut w, 43, &[ID_U32, ID_C2, 2]);
    push_op(&mut w, 43, &[ID_U32, ID_C3, 3]);
    push_op(&mut w, 43, &[ID_U32, ID_C4, 4]);
    push_op(&mut w, 43, &[ID_U32, ID_CFF, 0xFF]);
    push_op(&mut w, 43, &[ID_U32, ID_C8, 8]);
    push_op(&mut w, 43, &[ID_U32, ID_C16, 16]);
    push_op(&mut w, 43, &[ID_U32, ID_C24, 24]);

    // Global variables
    push_op(&mut w, 59, &[ID_PTR_IN_V3U, ID_GID, 1]);
    push_op(&mut w, 59, &[ID_PTR_SSBO_STRUCT, ID_SRC, 12]);
    push_op(&mut w, 59, &[ID_PTR_SSBO_STRUCT, ID_DST, 12]);
    push_op(&mut w, 59, &[ID_PTR_UBO_STRUCT, ID_PARAMS, 2]);

    let lbl_entry = alloc_id();
    let lbl_body = alloc_id();
    let lbl_aligned = alloc_id();
    let lbl_bytes = alloc_id();
    let lbl_after = alloc_id();
    let lbl_merge = alloc_id();

    push_op(&mut w, 54, &[ID_VOID, ID_MAIN, 0, ID_FN_TY]);
    push_op(&mut w, 248, &[lbl_entry]);

    let p_tid = alloc_id();
    let tid = alloc_id();
    let p_wc = alloc_id();
    let wc = alloc_id();
    let oob = alloc_id();
    push_op(&mut w, 65, &[ID_PTR_IN_U32, p_tid, ID_GID, ID_C0]);
    push_op(&mut w, 61, &[ID_U32, tid, p_tid]);
    push_op(&mut w, 65, &[ID_PTR_UBO_U32, p_wc, ID_PARAMS, ID_C3]);
    push_op(&mut w, 61, &[ID_U32, wc, p_wc]);
    push_op(&mut w, 174, &[ID_BOOL, oob, tid, wc]); // OpUGreaterThanEqual
    push_op(&mut w, 247, &[lbl_merge, 0]);
    push_op(&mut w, 250, &[oob, lbl_merge, lbl_body]);

    push_op(&mut w, 248, &[lbl_body]);
    let p_src_off = alloc_id();
    let src_off = alloc_id();
    let p_dst_off = alloc_id();
    let dst_off = alloc_id();
    let p_num_bytes = alloc_id();
    let num_bytes = alloc_id();
    let first_word = alloc_id();
    let out_word_idx = alloc_id();
    let or_sd = alloc_id();
    let or_all = alloc_id();
    let rem_mask = alloc_id();
    let is_aligned = alloc_id();

    push_op(&mut w, 65, &[ID_PTR_UBO_U32, p_src_off, ID_PARAMS, ID_C0]);
    push_op(&mut w, 61, &[ID_U32, src_off, p_src_off]);
    push_op(&mut w, 65, &[ID_PTR_UBO_U32, p_dst_off, ID_PARAMS, ID_C1]);
    push_op(&mut w, 61, &[ID_U32, dst_off, p_dst_off]);
    push_op(&mut w, 65, &[ID_PTR_UBO_U32, p_num_bytes, ID_PARAMS, ID_C2]);
    push_op(&mut w, 61, &[ID_U32, num_bytes, p_num_bytes]);
    push_op(&mut w, 194, &[ID_U32, first_word, dst_off, ID_C2]);
    push_op(&mut w, 128, &[ID_U32, out_word_idx, first_word, tid]);

    // Fast path when src_off, dst_off, and num_bytes are all 4-byte aligned.
    push_op(&mut w, 197, &[ID_U32, or_sd, src_off, dst_off]);
    push_op(&mut w, 197, &[ID_U32, or_all, or_sd, num_bytes]);
    push_op(&mut w, 199, &[ID_U32, rem_mask, or_all, ID_C3]);
    push_op(&mut w, 170, &[ID_BOOL, is_aligned, rem_mask, ID_C0]); // OpIEqual
    push_op(&mut w, 247, &[lbl_after, 0]);
    push_op(&mut w, 250, &[is_aligned, lbl_aligned, lbl_bytes]);

    // Aligned 32-bit word copy
    push_op(&mut w, 248, &[lbl_aligned]);
    let src_first_word = alloc_id();
    let in_word_idx = alloc_id();
    let p_in = alloc_id();
    let in_val = alloc_id();
    let p_out_a = alloc_id();
    push_op(&mut w, 194, &[ID_U32, src_first_word, src_off, ID_C2]);
    push_op(&mut w, 128, &[ID_U32, in_word_idx, src_first_word, tid]);
    push_op(
        &mut w,
        65,
        &[ID_PTR_SSBO_U32, p_in, ID_SRC, ID_C0, in_word_idx],
    );
    push_op(&mut w, 61, &[ID_U32, in_val, p_in]);
    push_op(
        &mut w,
        65,
        &[ID_PTR_SSBO_U32, p_out_a, ID_DST, ID_C0, out_word_idx],
    );
    push_op(&mut w, 62, &[p_out_a, in_val]);
    push_op(&mut w, 249, &[lbl_after]);

    // Exact byte-granular copy (preserves unmodified head/tail bytes in dst[out_word_idx]).
    push_op(&mut w, 248, &[lbl_bytes]);
    let word_byte_base = alloc_id();
    let dst_end = alloc_id();
    let p_old_dst = alloc_id();
    let old_dst = alloc_id();
    push_op(&mut w, 196, &[ID_U32, word_byte_base, out_word_idx, ID_C2]);
    push_op(&mut w, 128, &[ID_U32, dst_end, dst_off, num_bytes]);
    push_op(
        &mut w,
        65,
        &[ID_PTR_SSBO_U32, p_old_dst, ID_DST, ID_C0, out_word_idx],
    );
    push_op(&mut w, 61, &[ID_U32, old_dst, p_old_dst]);

    let mut acc = ID_C0;
    for (byte_c, shift_c) in [
        (ID_C0, ID_C0),
        (ID_C1, ID_C8),
        (ID_C2, ID_C16),
        (ID_C3, ID_C24),
    ] {
        let bp = alloc_id();
        let in_lo = alloc_id();
        let in_hi = alloc_id();
        let in_rng = alloc_id();
        let rel_b = alloc_id();
        let sb = alloc_id();
        let safe_sb = alloc_id();
        let sb_word = alloc_id();
        let sb_lane = alloc_id();
        let sb_shift = alloc_id();
        let p_sw = alloc_id();
        let sw = alloc_id();
        let sw_shr = alloc_id();
        let src_byte = alloc_id();
        let dst_shr = alloc_id();
        let dst_byte = alloc_id();
        let picked = alloc_id();
        let placed = alloc_id();

        push_op(&mut w, 128, &[ID_U32, bp, word_byte_base, byte_c]);
        push_op(&mut w, 174, &[ID_BOOL, in_lo, bp, dst_off]); // bp >= dst_off
        push_op(&mut w, 176, &[ID_BOOL, in_hi, bp, dst_end]); // bp < dst_end
        push_op(&mut w, 167, &[ID_BOOL, in_rng, in_lo, in_hi]);
        push_op(&mut w, 130, &[ID_U32, rel_b, bp, dst_off]);
        push_op(&mut w, 128, &[ID_U32, sb, src_off, rel_b]);
        push_op(&mut w, 169, &[ID_U32, safe_sb, in_rng, sb, src_off]);
        push_op(&mut w, 194, &[ID_U32, sb_word, safe_sb, ID_C2]);
        push_op(&mut w, 199, &[ID_U32, sb_lane, safe_sb, ID_C3]);
        push_op(&mut w, 196, &[ID_U32, sb_shift, sb_lane, ID_C3]); // * 8
        push_op(&mut w, 65, &[ID_PTR_SSBO_U32, p_sw, ID_SRC, ID_C0, sb_word]);
        push_op(&mut w, 61, &[ID_U32, sw, p_sw]);
        push_op(&mut w, 194, &[ID_U32, sw_shr, sw, sb_shift]);
        push_op(&mut w, 199, &[ID_U32, src_byte, sw_shr, ID_CFF]);
        push_op(&mut w, 194, &[ID_U32, dst_shr, old_dst, shift_c]);
        push_op(&mut w, 199, &[ID_U32, dst_byte, dst_shr, ID_CFF]);
        push_op(&mut w, 169, &[ID_U32, picked, in_rng, src_byte, dst_byte]);
        push_op(&mut w, 196, &[ID_U32, placed, picked, shift_c]);
        acc = if acc == ID_C0 {
            placed
        } else {
            let next_acc = alloc_id();
            push_op(&mut w, 197, &[ID_U32, next_acc, acc, placed]);
            next_acc
        };
    }
    push_op(&mut w, 62, &[p_old_dst, acc]);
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
            pipeline,
        });
        Ok((set_layout, pipe_layout, pipeline))
    }

    fn ensure_predicated_copy_buffer_pipe(
        &mut self,
    ) -> Result<(VkDescriptorSetLayout, VkPipelineLayout, VkPipeline), AlError> {
        if let Some(cp) = &self.predicated_copy_buffer {
            return Ok((cp.set_layout, cp.pipe_layout, cp.pipeline));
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
                format!("vkCreateDescriptorSetLayout(predicated_copy_buffer) failed: {res}"),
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
                format!("vkCreatePipelineLayout(predicated_copy_buffer) failed: {res}"),
            ));
        }
        let spv = build_predicated_copy_buffer_spirv();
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
                (self.vk_dev.device_fns().destroy_pipeline_layout)(dev, pipe_layout, ptr::null());
                (self.fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkCreateComputePipelines(predicated_copy_buffer) failed: {res}"),
            ));
        }
        self.predicated_copy_buffer = Some(PredicatedCopyBufferPipe {
            set_layout,
            pipe_layout,
            pipeline,
        });
        Ok((set_layout, pipe_layout, pipeline))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_predicated_copy_buffer(
        &mut self,
        vk_cmd: VkCommandBuffer,
        batch_pool: &mut BatchDescPoolState,
        cur_predication: Option<(u64, u64, u32)>,
        src_vk: VkBuffer,
        src_size: u64,
        src_offset: u64,
        dst_vk: VkBuffer,
        dst_size: u64,
        dst_offset: u64,
        copy_sz: u64,
    ) -> Result<(), AlError> {
        if copy_sz == 0 {
            return Ok(());
        }
        const SSBO_ALIGN_MASK: u64 = 255;
        const MAX_WORDS_PER_DISPATCH: u64 = 65_535 * 64;

        let Some(src_end) = src_offset.checked_add(copy_sz) else {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                "predicated CopyBufferRegion src range overflow",
            ));
        };
        let Some(dst_end) = dst_offset.checked_add(copy_sz) else {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                "predicated CopyBufferRegion dst range overflow",
            ));
        };
        if src_end > src_size || dst_end > dst_size {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                "predicated CopyBufferRegion range exceeds buffer bounds",
            ));
        }

        let (set_layout, pipe_layout, pipeline) = self.ensure_predicated_copy_buffer_pipe()?;
        let first_word = dst_offset >> 2;
        let last_word = (dst_end - 1) >> 2;
        let total_words = last_word - first_word + 1;

        unsafe {
            (self.vk_dev.device_fns().cmd_bind_pipeline)(
                vk_cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipeline,
            );
        }

        let pred_active = self.begin_conditional_rendering_if_active(vk_cmd, cur_predication);
        let mut word_cursor = first_word;
        let mut remaining_words = total_words;
        let mut rec_err: Option<AlError> = None;
        while remaining_words > 0 {
            let chunk_words = remaining_words.min(MAX_WORDS_PER_DISPATCH);
            let chunk_word_end = word_cursor + chunk_words;
            let chunk_dst_start = dst_offset.max(word_cursor << 2);
            let chunk_dst_end = dst_end.min(chunk_word_end << 2);
            let chunk_len = chunk_dst_end - chunk_dst_start;
            let chunk_src_start = src_offset + (chunk_dst_start - dst_offset);

            let src_aligned = chunk_src_start & !SSBO_ALIGN_MASK;
            let dst_aligned = chunk_dst_start & !SSBO_ALIGN_MASK;
            let src_rel = (chunk_src_start - src_aligned) as u32;
            let dst_rel = (chunk_dst_start - dst_aligned) as u32;
            let chunk_len_u32 = chunk_len as u32;
            let chunk_words_u32 = chunk_words as u32;

            let param_res =
                self.alloc_inline_ubo_slice(&[src_rel, dst_rel, chunk_len_u32, chunk_words_u32]);
            let (param_vk, param_off, param_range) = match param_res {
                Ok(v) => v,
                Err(e) => {
                    rec_err = Some(e);
                    break;
                }
            };
            let dset = match self.alloc_single_descriptor_set(batch_pool, set_layout) {
                Ok(d) => d,
                Err(e) => {
                    rec_err = Some(e);
                    break;
                }
            };
            let buf_infos = [
                VkDescriptorBufferInfo {
                    buffer: src_vk,
                    offset: src_aligned,
                    range: src_size.saturating_sub(src_aligned),
                },
                VkDescriptorBufferInfo {
                    buffer: dst_vk,
                    offset: dst_aligned,
                    range: dst_size.saturating_sub(dst_aligned),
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
                    descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    p_image_info: ptr::null(),
                    p_buffer_info: &buf_infos[2],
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
                (self.fns.cmd_dispatch)(vk_cmd, chunk_words_u32.div_ceil(64), 1, 1);
            }

            word_cursor = chunk_word_end;
            remaining_words -= chunk_words;
        }
        if let Some(end_cr) = pred_active {
            unsafe { end_cr(vk_cmd) };
        }
        if let Some(e) = rec_err {
            return Err(e);
        }
        Ok(())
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

    fn read_host_visible_buffer_bytes(
        &self,
        res_id: u64,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, AlError> {
        let b = self.buffers.get(&res_id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("ExecuteIndirect references missing buffer {res_id}"),
            )
        })?;
        if !b.host_visible {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::d3d12_vk_exec",
                format!("ExecuteIndirect multi-arg requires host-visible buffer {res_id}"),
            ));
        }
        let end = offset.checked_add(len as u64).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                "ExecuteIndirect buffer range overflow",
            )
        })?;
        if end > b.size_bytes {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!(
                    "ExecuteIndirect buffer {res_id} range [{offset}..{end}) exceeds size {}",
                    b.size_bytes
                ),
            ));
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0u8; len];
        if b.mapped_addr != 0 {
            unsafe {
                let src = (b.mapped_addr as *const u8).add(offset as usize);
                ptr::copy_nonoverlapping(src, out.as_mut_ptr(), len);
            }
            return Ok(out);
        }
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let map_off = b.memory_offset.checked_add(offset).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                "ExecuteIndirect buffer memory offset overflow",
            )
        })?;
        let mut mapped: *mut c_void = ptr::null_mut();
        let res = unsafe { (dfns.map_memory)(dev, b.memory, map_off, len as u64, 0, &mut mapped) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkMapMemory(ExecuteIndirect buffer {res_id}) failed: {res}"),
            ));
        }
        unsafe {
            ptr::copy_nonoverlapping(mapped.cast::<u8>(), out.as_mut_ptr(), len);
            (dfns.unmap_memory)(dev, b.memory);
        }
        Ok(out)
    }

    fn apply_indirect_root_constants(
        slots: &mut Vec<D3d12ExecBoundSlot>,
        spirv_binding: u32,
        dest_offset_words: u32,
        src_words: &[u32],
    ) {
        const MAX_INDIRECT_ROOT_CONSTANT_WORDS: usize = 4_096;
        let start = dest_offset_words as usize;
        let Some(needed_len) = start.checked_add(src_words.len()) else {
            return;
        };
        if needed_len > MAX_INDIRECT_ROOT_CONSTANT_WORDS {
            return;
        }
        if let Some(slot) = slots.iter_mut().find(|s| s.spirv_binding == spirv_binding) {
            if let D3d12ExecResolvedBinding::InlineConstants { words } = &mut slot.payload {
                if words.len() < needed_len {
                    words.resize(needed_len, 0);
                }
                words[start..start + src_words.len()].copy_from_slice(src_words);
            } else {
                let mut words = vec![0u32; needed_len];
                words[start..start + src_words.len()].copy_from_slice(src_words);
                slot.kind = 0;
                slot.payload = D3d12ExecResolvedBinding::InlineConstants { words };
            }
        } else {
            let mut words = vec![0u32; needed_len];
            words[start..start + src_words.len()].copy_from_slice(src_words);
            slots.push(D3d12ExecBoundSlot {
                spirv_binding,
                kind: 0,
                stages: 0x3F,
                payload: D3d12ExecResolvedBinding::InlineConstants { words },
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_execute_indirect_multi_arg(
        &mut self,
        vk_cmd: VkCommandBuffer,
        batch_pool: &mut BatchDescPoolState,
        pipe_layout: VkPipelineLayout,
        set_layout: VkDescriptorSetLayout,
        binding_defs: &[(u32, u32, u32)],
        gfx_storage_kinds: Option<&BTreeMap<u32, StorageImageScalarKind>>,
        gfx_binding_counts: Option<&BTreeMap<u32, u32>>,
        uses_push_descriptor: bool,
        base_bindings: &[D3d12ExecBoundSlot],
        args: &[D3d12ExecIndirectArg],
        cur_ib: Option<(u64, u64, u32)>,
        last_bound_ib: &mut Option<(VkBuffer, u64, u32)>,
        arg_buf_id: u64,
        arg_offset: u64,
        count_buf_id: Option<u64>,
        count_offset: u64,
        max_count: u32,
        stride: u32,
        desc_scratch: &mut DescriptorWriteScratch,
        dset_cache: &mut BatchDsetCache,
        last_bound_dset: &mut (VkPipelineLayout, VkDescriptorSet),
    ) -> Result<usize, AlError> {
        if max_count == 0 || args.is_empty() {
            return Ok(0);
        }
        if (arg_offset & 3) != 0 {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("ExecuteIndirect arg_offset {arg_offset} is not 4-byte aligned"),
            ));
        }
        let min_stride = args
            .iter()
            .try_fold(0u32, |acc, a| {
                a.checked_byte_size().and_then(|sz| acc.checked_add(sz))
            })
            .ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    "ExecuteIndirect command signature stride overflow",
                )
            })?;
        if min_stride == 0 {
            return Ok(0);
        }
        let eff_stride = Self::resolve_indirect_stride(stride, min_stride).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("ExecuteIndirect invalid stride {stride} (min={min_stride})"),
            )
        })?;
        let needed_bytes = u64::from(max_count - 1)
            .checked_mul(u64::from(eff_stride))
            .and_then(|n| n.checked_add(u64::from(min_stride)))
            .ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    "ExecuteIndirect argument buffer size overflow",
                )
            })?;

        let needed_len = usize::try_from(needed_bytes).map_err(|_| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                "ExecuteIndirect argument buffer size exceeds usize",
            )
        })?;
        let arg_bytes = self.read_host_visible_buffer_bytes(arg_buf_id, arg_offset, needed_len)?;

        let effective_count = if let Some(cid) = count_buf_id.filter(|&id| id != 0) {
            if (count_offset & 3) != 0 {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("ExecuteIndirect count_offset {count_offset} is not 4-byte aligned"),
                ));
            }
            let cb = self.read_host_visible_buffer_bytes(cid, count_offset, 4)?;
            u32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]).min(max_count)
        } else {
            max_count
        };

        let ib_info = cur_ib.and_then(|(ib_id, ib_off, ib_fmt)| {
            self.buffers.get(&ib_id).map(|buf| {
                let idx_ty = if ib_fmt == 42 {
                    VK_INDEX_TYPE_UINT32
                } else {
                    VK_INDEX_TYPE_UINT16
                };
                (buf.buffer, ib_off, idx_ty)
            })
        });

        let mut cur_bindings = base_bindings.to_vec();
        let mut word_scratch = Vec::<u32>::new();
        let mut draws_emitted = 0usize;

        for cmd_i in 0..effective_count as usize {
            let mut cursor = cmd_i * eff_stride as usize;
            for &arg in args {
                match arg {
                    D3d12ExecIndirectArg::SetRootConstants {
                        spirv_binding,
                        dest_offset_in_32bit_values,
                        num_32bit_values,
                    } => {
                        let byte_len = num_32bit_values as usize * 4;
                        word_scratch.clear();
                        word_scratch.reserve(num_32bit_values as usize);
                        for w in 0..num_32bit_values as usize {
                            let off = cursor + w * 4;
                            word_scratch.push(u32::from_le_bytes([
                                arg_bytes[off],
                                arg_bytes[off + 1],
                                arg_bytes[off + 2],
                                arg_bytes[off + 3],
                            ]));
                        }
                        Self::apply_indirect_root_constants(
                            &mut cur_bindings,
                            spirv_binding,
                            dest_offset_in_32bit_values,
                            &word_scratch,
                        );
                        cursor += byte_len;
                    }
                    D3d12ExecIndirectArg::DrawIndexedInstanced => {
                        let index_count = u32::from_le_bytes([
                            arg_bytes[cursor],
                            arg_bytes[cursor + 1],
                            arg_bytes[cursor + 2],
                            arg_bytes[cursor + 3],
                        ]);
                        let instance_count = u32::from_le_bytes([
                            arg_bytes[cursor + 4],
                            arg_bytes[cursor + 5],
                            arg_bytes[cursor + 6],
                            arg_bytes[cursor + 7],
                        ]);
                        let first_index = u32::from_le_bytes([
                            arg_bytes[cursor + 8],
                            arg_bytes[cursor + 9],
                            arg_bytes[cursor + 10],
                            arg_bytes[cursor + 11],
                        ]);
                        let vertex_offset = i32::from_le_bytes([
                            arg_bytes[cursor + 12],
                            arg_bytes[cursor + 13],
                            arg_bytes[cursor + 14],
                            arg_bytes[cursor + 15],
                        ]);
                        let first_instance = u32::from_le_bytes([
                            arg_bytes[cursor + 16],
                            arg_bytes[cursor + 17],
                            arg_bytes[cursor + 18],
                            arg_bytes[cursor + 19],
                        ]);
                        cursor += 20;

                        if index_count == 0 {
                            continue;
                        }
                        let Some((ib_vk, ib_off, idx_ty)) = ib_info else {
                            continue;
                        };
                        let mut local_desc_key = None;
                        self.bind_or_push_descriptors(
                            vk_cmd,
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            batch_pool,
                            pipe_layout,
                            set_layout,
                            binding_defs,
                            gfx_storage_kinds,
                            gfx_binding_counts,
                            uses_push_descriptor,
                            &cur_bindings,
                            desc_scratch,
                            dset_cache,
                            &mut local_desc_key,
                            last_bound_dset,
                        )?;
                        unsafe {
                            let d = self.vk_dev.device_fns();
                            let ib_key = (ib_vk, ib_off, idx_ty);
                            if *last_bound_ib != Some(ib_key) {
                                *last_bound_ib = Some(ib_key);
                                (d.cmd_bind_index_buffer)(vk_cmd, ib_vk, ib_off, idx_ty);
                            }
                            (d.cmd_draw_indexed)(
                                vk_cmd,
                                index_count,
                                instance_count.max(1),
                                first_index,
                                vertex_offset,
                                first_instance,
                            );
                        }
                        draws_emitted += 1;
                    }
                    D3d12ExecIndirectArg::Dispatch => {
                        return Err(AlError::invalid_input(
                            "rhi::d3d12_vk_exec",
                            "ExecuteIndirect Dispatch argument is not valid inside a graphics render pass",
                        ));
                    }
                }
            }
        }
        Ok(draws_emitted)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_execute_indirect_compute(
        &mut self,
        vk_cmd: VkCommandBuffer,
        batch_pool: &mut BatchDescPoolState,
        pso_id: u64,
        base_bindings: &[D3d12ExecBoundSlot],
        args: &[D3d12ExecIndirectArg],
        arg_buf_id: u64,
        arg_offset: u64,
        count_buf_id: Option<u64>,
        count_offset: u64,
        max_count: u32,
        stride: u32,
        desc_scratch: &mut DescriptorWriteScratch,
        dset_cache: &mut BatchDsetCache,
        last_cmp_pipe: &mut VkPipeline,
        last_cmp_dset: &mut (VkPipelineLayout, VkDescriptorSet),
    ) -> Result<usize, AlError> {
        if max_count == 0 || args.is_empty() {
            return Ok(0);
        }
        if (arg_offset & 3) != 0 {
            return Err(AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("ExecuteIndirect arg_offset {arg_offset} is not 4-byte aligned"),
            ));
        }
        let min_stride = args
            .iter()
            .try_fold(0u32, |acc, a| {
                a.checked_byte_size().and_then(|sz| acc.checked_add(sz))
            })
            .ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    "ExecuteIndirect command signature stride overflow",
                )
            })?;
        if min_stride == 0 {
            return Ok(0);
        }
        let eff_stride = Self::resolve_indirect_stride(stride, min_stride).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("ExecuteIndirect invalid stride {stride} (min={min_stride})"),
            )
        })?;
        let needed_bytes = u64::from(max_count - 1)
            .checked_mul(u64::from(eff_stride))
            .and_then(|n| n.checked_add(u64::from(min_stride)))
            .ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    "ExecuteIndirect argument buffer size overflow",
                )
            })?;

        let needed_len = usize::try_from(needed_bytes).map_err(|_| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                "ExecuteIndirect argument buffer size exceeds usize",
            )
        })?;
        let arg_bytes = self.read_host_visible_buffer_bytes(arg_buf_id, arg_offset, needed_len)?;

        let effective_count = if let Some(cid) = count_buf_id.filter(|&id| id != 0) {
            if (count_offset & 3) != 0 {
                return Err(AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("ExecuteIndirect count_offset {count_offset} is not 4-byte aligned"),
                ));
            }
            let cb = self.read_host_visible_buffer_bytes(cid, count_offset, 4)?;
            u32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]).min(max_count)
        } else {
            max_count
        };

        let (
            pipe,
            pipe_layout,
            set_layout,
            binding_defs,
            storage_image_kinds,
            binding_counts,
            uses_push_descriptor,
        ) = {
            let cp = self.cmp_pipelines.get(&pso_id).ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    format!("unknown compute PSO {pso_id}"),
                )
            })?;
            let kinds = if !cp.layout.binding_defs.is_empty()
                && !cp.layout.storage_image_kinds.is_empty()
            {
                Some(std::sync::Arc::clone(&cp.layout.storage_image_kinds))
            } else {
                None
            };
            let counts =
                if !cp.layout.binding_defs.is_empty() && !cp.layout.binding_counts.is_empty() {
                    Some(std::sync::Arc::clone(&cp.layout.binding_counts))
                } else {
                    None
                };
            (
                cp.pipeline,
                cp.layout.pipe_layout,
                cp.layout.set_layout,
                cp.layout.binding_defs.clone(),
                kinds,
                counts,
                cp.layout.uses_push_descriptor,
            )
        };

        unsafe {
            if *last_cmp_pipe != pipe {
                *last_cmp_pipe = pipe;
                (self.vk_dev.device_fns().cmd_bind_pipeline)(
                    vk_cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe,
                );
            }
        }

        let mut cur_bindings = base_bindings.to_vec();
        let mut word_scratch = Vec::<u32>::new();
        let mut dispatches_emitted = 0usize;

        for cmd_i in 0..effective_count as usize {
            let mut cursor = cmd_i * eff_stride as usize;
            for &arg in args {
                match arg {
                    D3d12ExecIndirectArg::SetRootConstants {
                        spirv_binding,
                        dest_offset_in_32bit_values,
                        num_32bit_values,
                    } => {
                        let byte_len = num_32bit_values as usize * 4;
                        word_scratch.clear();
                        word_scratch.reserve(num_32bit_values as usize);
                        for w in 0..num_32bit_values as usize {
                            let off = cursor + w * 4;
                            word_scratch.push(u32::from_le_bytes([
                                arg_bytes[off],
                                arg_bytes[off + 1],
                                arg_bytes[off + 2],
                                arg_bytes[off + 3],
                            ]));
                        }
                        Self::apply_indirect_root_constants(
                            &mut cur_bindings,
                            spirv_binding,
                            dest_offset_in_32bit_values,
                            &word_scratch,
                        );
                        cursor += byte_len;
                    }
                    D3d12ExecIndirectArg::Dispatch => {
                        let gx = u32::from_le_bytes([
                            arg_bytes[cursor],
                            arg_bytes[cursor + 1],
                            arg_bytes[cursor + 2],
                            arg_bytes[cursor + 3],
                        ]);
                        let gy = u32::from_le_bytes([
                            arg_bytes[cursor + 4],
                            arg_bytes[cursor + 5],
                            arg_bytes[cursor + 6],
                            arg_bytes[cursor + 7],
                        ]);
                        let gz = u32::from_le_bytes([
                            arg_bytes[cursor + 8],
                            arg_bytes[cursor + 9],
                            arg_bytes[cursor + 10],
                            arg_bytes[cursor + 11],
                        ]);
                        cursor += 12;

                        if gx == 0 || gy == 0 || gz == 0 {
                            continue;
                        }
                        let mut local_desc_key = None;
                        self.bind_or_push_descriptors(
                            vk_cmd,
                            VK_PIPELINE_BIND_POINT_COMPUTE,
                            batch_pool,
                            pipe_layout,
                            set_layout,
                            &binding_defs,
                            storage_image_kinds.as_deref(),
                            binding_counts.as_deref(),
                            uses_push_descriptor,
                            &cur_bindings,
                            desc_scratch,
                            dset_cache,
                            &mut local_desc_key,
                            last_cmp_dset,
                        )?;
                        unsafe {
                            (self.fns.cmd_dispatch)(vk_cmd, gx, gy, gz);
                        }
                        dispatches_emitted += 1;
                    }
                    D3d12ExecIndirectArg::DrawIndexedInstanced => {
                        return Err(AlError::invalid_input(
                            "rhi::d3d12_vk_exec",
                            "ExecuteIndirect DrawIndexedInstanced argument is not valid inside a compute dispatch",
                        ));
                    }
                }
            }
        }
        Ok(dispatches_emitted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_indirect_root_constants_patches_and_extends_inline_words() {
        let mut slots = vec![D3d12ExecBoundSlot {
            spirv_binding: 0,
            kind: 0,
            stages: 0x01,
            payload: D3d12ExecResolvedBinding::InlineConstants {
                words: vec![1, 2, 3, 4],
            },
        }];
        D3d12VkExecutor::apply_indirect_root_constants(&mut slots, 0, 2, &[30, 40, 50, 60]);
        match &slots[0].payload {
            D3d12ExecResolvedBinding::InlineConstants { words } => {
                assert_eq!(words, &[1, 2, 30, 40, 50, 60]);
            }
            other => panic!("unexpected payload: {other:?}"),
        }
        D3d12VkExecutor::apply_indirect_root_constants(&mut slots, 1, 1, &[99]);
        assert_eq!(slots.len(), 2);
        match &slots[1].payload {
            D3d12ExecResolvedBinding::InlineConstants { words } => {
                assert_eq!(words, &[0, 99]);
            }
            other => panic!("unexpected payload: {other:?}"),
        }
    }
}
