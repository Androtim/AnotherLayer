//! Real Vulkan `VkQueryPool` (`VK_QUERY_TYPE_TIMESTAMP`) implementation backing
//! D3D12 `CreateQueryHeap`, `EndQuery`, `ResolveQueryData`, and `GetTimestampFrequency`.

use super::descriptors::BatchDescPoolState;
use super::ffi::{
    VkComputePipelineCreateInfo, VkDescriptorBufferInfo, VkDescriptorSetLayout,
    VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkMemoryBarrierRaw, VkQueryPool,
    VkQueryPoolCreateInfo, VkWriteDescriptorSet, D3D12_PIPELINE_STATS_VK_MASK,
    VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_SHADER_WRITE_BIT, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT,
    VK_QUERY_CONTROL_PRECISE_BIT, VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT,
    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT,
    VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT,
    VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT,
    VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT,
    VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT,
    VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT,
    VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT,
    VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT,
    VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT,
    VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT, VK_QUERY_RESULT_64_BIT,
    VK_QUERY_RESULT_WAIT_BIT, VK_QUERY_TYPE_OCCLUSION, VK_QUERY_TYPE_PIPELINE_STATISTICS,
    VK_QUERY_TYPE_TIMESTAMP, VK_SHADER_STAGE_COMPUTE_BIT,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
};
use super::types::{D3d12ExecCommand, D3d12ExecQueueKind, D3d12ExecResolvedQuery};
use super::D3d12VkExecutor;
use crate::enhanced_barriers::{
    VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
};
use crate::vulkan::{
    VkCommandBuffer, VkPipeline, VkPipelineLayout, VkPipelineLayoutCreateInfo,
    VkPipelineShaderStageCreateInfo, VK_ACCESS_HOST_READ_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT,
    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_NULL_HANDLE,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL, VK_SUCCESS,
};
use al_core::{AlError, ErrorKind};
use std::ffi::c_void;
use std::ptr;

/// D3D12 `D3D12_QUERY_HEAP_TYPE_OCCLUSION`.
pub const D3D12_QUERY_HEAP_TYPE_OCCLUSION: u32 = 0;
/// D3D12 `D3D12_QUERY_HEAP_TYPE_TIMESTAMP`.
pub const D3D12_QUERY_HEAP_TYPE_TIMESTAMP: u32 = 1;
/// D3D12 `D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS`.
pub const D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS: u32 = 2;
/// D3D12 `D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP`.
pub const D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP: u32 = 5;

/// D3D12 `D3D12_QUERY_TYPE_OCCLUSION`.
pub const D3D12_QUERY_TYPE_OCCLUSION: u32 = 0;
/// D3D12 `D3D12_QUERY_TYPE_BINARY_OCCLUSION`.
pub const D3D12_QUERY_TYPE_BINARY_OCCLUSION: u32 = 1;
/// D3D12 `D3D12_QUERY_TYPE_TIMESTAMP`.
pub const D3D12_QUERY_TYPE_TIMESTAMP: u32 = 2;
/// D3D12 `D3D12_QUERY_TYPE_PIPELINE_STATISTICS`.
pub const D3D12_QUERY_TYPE_PIPELINE_STATISTICS: u32 = 3;

/// Number of `u64` counters in D3D12 `D3D12_QUERY_DATA_PIPELINE_STATISTICS`.
pub const D3D12_PIPELINE_STATISTICS_FIELD_COUNT: usize = 11;
/// Byte stride of one resolved `D3D12_QUERY_DATA_PIPELINE_STATISTICS` record (`11 * 8 = 88` bytes).
pub const D3D12_PIPELINE_STATISTICS_STRIDE_BYTES: u64 =
    (D3D12_PIPELINE_STATISTICS_FIELD_COUNT * std::mem::size_of::<u64>()) as u64;

pub(super) struct BinaryOcclusionNormalizePipe {
    pub set_layout: VkDescriptorSetLayout,
    pub pipe_layout: VkPipelineLayout,
    pub pipeline: VkPipeline,
}

/// Emits a small SPIR-V 1.3 compute shader that converts resolved 64-bit Vulkan
/// `VK_QUERY_TYPE_OCCLUSION` sample counts in place into exact D3D12
/// `D3D12_QUERY_TYPE_BINARY_OCCLUSION` values (`0` if zero samples passed, `1` otherwise).
pub(super) fn build_binary_occlusion_normalize_spirv() -> Vec<u32> {
    let mut w = Vec::with_capacity(144);
    fn push_op(w: &mut Vec<u32>, op: u16, ops: &[u32]) {
        w.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        w.extend_from_slice(ops);
    }

    // Header (bound patched below).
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
    const ID_GID: u32 = 19;
    const ID_BUF: u32 = 20;
    const ID_PARAMS: u32 = 21;
    let mut next_id: u32 = 22;
    let mut alloc_id = || -> u32 {
        let id = next_id;
        next_id += 1;
        id
    };

    // Capability Shader, MemoryModel Logical GLSL450.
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

    // Decorations.
    push_op(&mut w, 71, &[ID_GID, 11, 28]); // BuiltIn GlobalInvocationId
    push_op(&mut w, 71, &[ID_U32_ARR, 6, 4]); // ArrayStride 4
    push_op(&mut w, 72, &[ID_SSBO_STRUCT, 0, 35, 0]); // Offset 0
    push_op(&mut w, 71, &[ID_SSBO_STRUCT, 2]); // Block
    push_op(&mut w, 71, &[ID_BUF, 34, 0]); // DescriptorSet 0
    push_op(&mut w, 71, &[ID_BUF, 33, 0]); // Binding 0
    push_op(&mut w, 72, &[ID_UBO_STRUCT, 0, 35, 0]);
    push_op(&mut w, 72, &[ID_UBO_STRUCT, 1, 35, 4]);
    push_op(&mut w, 72, &[ID_UBO_STRUCT, 2, 35, 8]);
    push_op(&mut w, 72, &[ID_UBO_STRUCT, 3, 35, 12]);
    push_op(&mut w, 71, &[ID_UBO_STRUCT, 2]); // Block
    push_op(&mut w, 71, &[ID_PARAMS, 34, 0]); // DescriptorSet 0
    push_op(&mut w, 71, &[ID_PARAMS, 33, 1]); // Binding 1

    // Types.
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

    // Constants and module variables.
    push_op(&mut w, 43, &[ID_U32, ID_C0, 0]);
    push_op(&mut w, 43, &[ID_U32, ID_C1, 1]);
    push_op(&mut w, 43, &[ID_U32, ID_C2, 2]);
    push_op(&mut w, 59, &[ID_PTR_IN_V3U, ID_GID, 1]);
    push_op(&mut w, 59, &[ID_PTR_SSBO_STRUCT, ID_BUF, 12]);
    push_op(&mut w, 59, &[ID_PTR_UBO_STRUCT, ID_PARAMS, 2]);

    // Function body.
    let entry_lbl = alloc_id();
    let then_lbl = alloc_id();
    let merge_lbl = alloc_id();
    let gid_ptr = alloc_id();
    let idx = alloc_id();
    let count_ptr = alloc_id();
    let count = alloc_id();
    let in_bounds = alloc_id();
    let start_ptr = alloc_id();
    let start_q = alloc_id();
    let q_idx = alloc_id();
    let w0 = alloc_id();
    let w1 = alloc_id();
    let p0 = alloc_id();
    let p1 = alloc_id();
    let lo = alloc_id();
    let hi = alloc_id();
    let any_bits = alloc_id();
    let nonzero = alloc_id();
    let norm = alloc_id();

    push_op(&mut w, 54, &[ID_VOID, ID_MAIN, 0, ID_FN_TY]);
    push_op(&mut w, 248, &[entry_lbl]);
    push_op(&mut w, 65, &[ID_PTR_IN_U32, gid_ptr, ID_GID, ID_C0]);
    push_op(&mut w, 61, &[ID_U32, idx, gid_ptr]);
    push_op(&mut w, 65, &[ID_PTR_UBO_U32, count_ptr, ID_PARAMS, ID_C1]);
    push_op(&mut w, 61, &[ID_U32, count, count_ptr]);
    push_op(&mut w, 176, &[ID_BOOL, in_bounds, idx, count]); // OpULessThan
    push_op(&mut w, 247, &[merge_lbl, 0]); // OpSelectionMerge
    push_op(&mut w, 250, &[in_bounds, then_lbl, merge_lbl]);

    push_op(&mut w, 248, &[then_lbl]);
    push_op(&mut w, 65, &[ID_PTR_UBO_U32, start_ptr, ID_PARAMS, ID_C0]);
    push_op(&mut w, 61, &[ID_U32, start_q, start_ptr]);
    push_op(&mut w, 128, &[ID_U32, q_idx, start_q, idx]); // OpIAdd
    push_op(&mut w, 132, &[ID_U32, w0, q_idx, ID_C2]); // OpIMul
    push_op(&mut w, 128, &[ID_U32, w1, w0, ID_C1]); // OpIAdd
    push_op(&mut w, 65, &[ID_PTR_SSBO_U32, p0, ID_BUF, ID_C0, w0]);
    push_op(&mut w, 65, &[ID_PTR_SSBO_U32, p1, ID_BUF, ID_C0, w1]);
    push_op(&mut w, 61, &[ID_U32, lo, p0]);
    push_op(&mut w, 61, &[ID_U32, hi, p1]);
    push_op(&mut w, 197, &[ID_U32, any_bits, lo, hi]); // OpBitwiseOr
    push_op(&mut w, 171, &[ID_BOOL, nonzero, any_bits, ID_C0]); // OpINotEqual
    push_op(&mut w, 169, &[ID_U32, norm, nonzero, ID_C1, ID_C0]); // OpSelect
    push_op(&mut w, 62, &[p0, norm]);
    push_op(&mut w, 62, &[p1, ID_C0]);
    push_op(&mut w, 249, &[merge_lbl]);

    push_op(&mut w, 248, &[merge_lbl]);
    push_op(&mut w, 253, &[]);
    push_op(&mut w, 56, &[]);

    w[3] = next_id;
    w
}

pub(super) struct GpuQueryHeapRes {
    pub pool: VkQueryPool,
    pub heap_type: u32,
    pub pipeline_stats_mask: u32,
    pub count: u32,
    pub written: Vec<bool>,
    pub fallback_ns: Vec<u64>,
}

pub(super) struct PendingQueryResolve {
    pub query_heap_id: u64,
    pub query_type: u32,
    pub start_index: u32,
    pub num_queries: u32,
    pub dst_res_id: u64,
    pub aligned_dst_offset: u64,
    pub valid_bits: u32,
}

/// Reusable scratch state for [`D3d12VkExecutor::reset_batch_queries_before_pass`] so
/// steady-state batches with timestamp/occlusion/stats queries allocate zero heap containers.
#[derive(Default)]
pub(super) struct ResetQueryScratch {
    per_heap_indices: Vec<(u64, Vec<u32>)>,
    pub(super) reset_slots: super::FxHashSet<(u64, u32)>,
}

impl ResetQueryScratch {
    pub(super) fn clear(&mut self) {
        for (_, indices) in &mut self.per_heap_indices {
            indices.clear();
        }
        self.reset_slots.clear();
    }
}

/// Returns the bitmask covering `valid_bits` of a Vulkan GPU timestamp counter.
#[must_use]
pub const fn valid_timestamp_mask(valid_bits: u32) -> u64 {
    if valid_bits == 0 {
        0
    } else if valid_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    }
}

/// Computes the D3D12 `ID3D12CommandQueue::GetTimestampFrequency` tick rate (Hz)
/// matching raw Vulkan ticks (`round(1e9 / timestampPeriod)`), or `1_000_000_000` Hz
/// when timestamps are unavailable (`valid_bits == 0` or invalid `timestamp_period_ns`).
#[must_use]
pub fn timestamp_frequency_hz(timestamp_period_ns: f32, valid_bits: u32) -> u64 {
    if valid_bits == 0 || !timestamp_period_ns.is_finite() || timestamp_period_ns <= 0.0 {
        return 1_000_000_000;
    }
    let hz = (1_000_000_000.0_f64 / f64::from(timestamp_period_ns)).round();
    if !hz.is_finite() || hz < 1.0 {
        1
    } else {
        hz as u64
    }
}

/// Computes wrap-safe masked tick delta `(t1 - t0) & mask`.
#[must_use]
pub const fn timestamp_delta_ticks(t0: u64, t1: u64, valid_bits: u32) -> u64 {
    t1.wrapping_sub(t0) & valid_timestamp_mask(valid_bits)
}

/// Converts a pair of raw timestamps `(t0, t1)` into elapsed GPU seconds given `frequency_hz`.
#[must_use]
pub fn ticks_to_seconds(t0: u64, t1: u64, frequency_hz: u64, valid_bits: u32) -> f64 {
    if frequency_hz == 0 || valid_bits == 0 {
        return 0.0;
    }
    (timestamp_delta_ticks(t0, t1, valid_bits) as f64) / (frequency_hz as f64)
}

/// Converts a pair of raw timestamps `(t0, t1)` into elapsed GPU nanoseconds using `timestamp_period_ns`.
#[must_use]
pub fn ticks_to_ns(t0: u64, t1: u64, timestamp_period_ns: f32, valid_bits: u32) -> f64 {
    if valid_bits == 0 || !timestamp_period_ns.is_finite() || timestamp_period_ns <= 0.0 {
        return 0.0;
    }
    (timestamp_delta_ticks(t0, t1, valid_bits) as f64) * f64::from(timestamp_period_ns)
}

/// Converts a pair of raw timestamps `(t0, t1)` into elapsed GPU milliseconds.
#[must_use]
pub fn ticks_to_ms(t0: u64, t1: u64, frequency_hz: u64, valid_bits: u32) -> f64 {
    ticks_to_seconds(t0, t1, frequency_hz, valid_bits) * 1000.0
}

fn is_timestamp_heap_type(heap_type: u32) -> bool {
    matches!(
        heap_type,
        D3D12_QUERY_HEAP_TYPE_TIMESTAMP | D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP
    )
}

fn is_occlusion_heap_type(heap_type: u32) -> bool {
    heap_type == D3D12_QUERY_HEAP_TYPE_OCCLUSION
}

fn is_pipeline_statistics_heap_type(heap_type: u32) -> bool {
    heap_type == D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS
}

fn is_occlusion_query_type(query_type: u32) -> bool {
    matches!(
        query_type,
        D3D12_QUERY_TYPE_OCCLUSION | D3D12_QUERY_TYPE_BINARY_OCCLUSION
    )
}

fn is_pipeline_statistics_query_type(query_type: u32) -> bool {
    query_type == D3D12_QUERY_TYPE_PIPELINE_STATISTICS
}

fn is_scoped_query_type(query_type: u32) -> bool {
    is_occlusion_query_type(query_type) || is_pipeline_statistics_query_type(query_type)
}

fn pipeline_statistics_mask_for_device(has_gs: bool, has_ts: bool) -> u32 {
    let mut mask = VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT
        | VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT
        | VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT
        | VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT
        | VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT
        | VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT
        | VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
    if has_gs {
        mask |= VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT
            | VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT;
    }
    if has_ts {
        mask |= VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT
            | VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT;
    }
    mask
}

fn query_heap_type_for_query_type(query_type: u32) -> u32 {
    if is_occlusion_query_type(query_type) {
        D3D12_QUERY_HEAP_TYPE_OCCLUSION
    } else if is_pipeline_statistics_query_type(query_type) {
        D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS
    } else {
        D3D12_QUERY_HEAP_TYPE_TIMESTAMP
    }
}

fn scatter_pipeline_stats_to_d3d12(raw: &[u64], mask: u32, dst: &mut [u64; 11]) {
    *dst = [0u64; 11];
    let mut src_idx = 0usize;
    for (bit, slot) in dst.iter_mut().enumerate() {
        if (mask & (1u32 << bit)) != 0 {
            if let Some(&val) = raw.get(src_idx) {
                *slot = val;
            }
            src_idx += 1;
        }
    }
}

fn timestamp_stage_vk1(after_work: bool) -> u32 {
    if after_work {
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
    } else {
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
    }
}

fn timestamp_stage_vk2(after_work: bool) -> u64 {
    if after_work {
        VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT.0
    } else {
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT.0
    }
}

impl D3d12VkExecutor {
    /// Returns whether `vkCmdWriteTimestamp2` (Vulkan 1.3 `synchronization2`) is active.
    #[must_use]
    pub const fn has_cmd_write_timestamp2(&self) -> bool {
        self.fns.cmd_write_timestamp2.is_some()
    }

    pub(super) fn write_timestamp(
        &self,
        vk_cmd: VkCommandBuffer,
        after_work: bool,
        pool: VkQueryPool,
        index: u32,
    ) {
        if let Some(cmd_wt2) = self.fns.cmd_write_timestamp2 {
            unsafe {
                cmd_wt2(vk_cmd, timestamp_stage_vk2(after_work), pool, index);
            }
        } else {
            unsafe {
                (self.fns.cmd_write_timestamp)(
                    vk_cmd,
                    timestamp_stage_vk1(after_work),
                    pool,
                    index,
                );
            }
        }
    }

    /// Returns the number of valid GPU timestamp bits for `queue_kind` (`0` if unsupported).
    #[must_use]
    pub fn queue_timestamp_valid_bits(&self, queue_kind: D3d12ExecQueueKind) -> u32 {
        let info = self.vk_dev.adapter_info();
        if !info.timestamp_period_ns().is_finite() || info.timestamp_period_ns() <= 0.0 {
            return 0;
        }
        match queue_kind {
            D3d12ExecQueueKind::Direct => info.graphics_timestamp_valid_bits,
            D3d12ExecQueueKind::Compute => info.compute_timestamp_valid_bits,
            D3d12ExecQueueKind::Copy => {
                if !self.vk_dev.async_transfer_queue().is_null() {
                    info.transfer_timestamp_valid_bits
                } else {
                    info.graphics_timestamp_valid_bits
                }
            }
        }
    }

    /// Returns the GPU timestamp tick frequency (Hz) matching `ResolveQueryData` on `queue_kind`.
    #[must_use]
    pub fn timestamp_frequency(&self, queue_kind: D3d12ExecQueueKind) -> u64 {
        let info = self.vk_dev.adapter_info();
        let valid_bits = self.queue_timestamp_valid_bits(queue_kind);
        timestamp_frequency_hz(info.timestamp_period_ns(), valid_bits)
    }

    /// Creates a Vulkan timestamp `VkQueryPool` backing `ID3D12Device::CreateQueryHeap`.
    pub fn create_query_heap(
        &mut self,
        heap_id: u64,
        heap_type: u32,
        count: u32,
    ) -> Result<(), AlError> {
        let eff_count = count.max(1);
        if let Some(existing) = self.query_heaps.get(&heap_id) {
            if existing.count >= eff_count {
                return Ok(());
            }
        }
        self.ensure_query_heap_capacity(heap_id, heap_type, eff_count)
    }

    /// Destroys a Vulkan `VkQueryPool` backing a released `ID3D12QueryHeap`.
    pub fn destroy_query_heap(&mut self, heap_id: u64) {
        let _ = self.wait_all_pending_submissions();
        if let Some(qh) = self.query_heaps.remove(&heap_id) {
            if qh.pool != VK_NULL_HANDLE {
                unsafe {
                    (self.fns.destroy_query_pool)(self.vk_dev.vk_device(), qh.pool, ptr::null());
                }
            }
        }
    }

    pub(super) fn ensure_query_heap_capacity(
        &mut self,
        heap_id: u64,
        heap_type: u32,
        min_count: u32,
    ) -> Result<(), AlError> {
        let needed = min_count.max(1);
        if let Some(existing) = self.query_heaps.get(&heap_id) {
            if existing.count >= needed {
                return Ok(());
            }
        }
        let _ = self.wait_all_pending_submissions();
        if let Some(old) = self.query_heaps.remove(&heap_id) {
            if old.pool != VK_NULL_HANDLE {
                unsafe {
                    (self.fns.destroy_query_pool)(self.vk_dev.vk_device(), old.pool, ptr::null());
                }
            }
        }

        let info = self.vk_dev.adapter_info();
        let ts_period = info.timestamp_period_ns();
        let ts_bits_ok = if heap_type == D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP {
            info.transfer_timestamp_valid_bits > 0 || info.graphics_timestamp_valid_bits > 0
        } else {
            info.graphics_timestamp_valid_bits > 0 || info.compute_timestamp_valid_bits > 0
        };
        let is_occ = is_occlusion_heap_type(heap_type);
        let is_stats = is_pipeline_statistics_heap_type(heap_type);
        let is_ts = is_timestamp_heap_type(heap_type);
        let pipeline_stats_mask = if is_stats {
            pipeline_statistics_mask_for_device(
                self.vk_dev.supports_geometry_shader(),
                self.vk_dev.supports_tessellation_shader(),
            )
        } else {
            0
        };
        let vk_query_type = if is_occ {
            VK_QUERY_TYPE_OCCLUSION
        } else if is_stats {
            VK_QUERY_TYPE_PIPELINE_STATISTICS
        } else {
            VK_QUERY_TYPE_TIMESTAMP
        };
        let can_create_vk_pool = is_occ
            || (is_stats && self.vk_dev.supports_pipeline_statistics_query())
            || (is_ts && ts_bits_ok && ts_period.is_finite() && ts_period > 0.0);

        let pool = if can_create_vk_pool {
            let ci = VkQueryPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                query_type: vk_query_type,
                query_count: needed,
                pipeline_statistics: pipeline_stats_mask,
            };
            let mut handle: VkQueryPool = VK_NULL_HANDLE;
            let res = unsafe {
                (self.fns.create_query_pool)(self.vk_dev.vk_device(), &ci, ptr::null(), &mut handle)
            };
            if res != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12_vk_exec::timestamps",
                    format!("vkCreateQueryPool failed: {res}"),
                ));
            }
            handle
        } else {
            VK_NULL_HANDLE
        };

        self.query_heaps.insert(
            heap_id,
            GpuQueryHeapRes {
                pool,
                heap_type,
                pipeline_stats_mask,
                count: needed,
                written: vec![false; needed as usize],
                fallback_ns: vec![0; needed as usize],
            },
        );
        Ok(())
    }

    pub(super) fn reset_batch_queries_before_pass(
        &mut self,
        vk_cmd: VkCommandBuffer,
        command_lists: &[&[D3d12ExecCommand]],
        valid_bits: u32,
        scratch: &mut ResetQueryScratch,
    ) -> Result<(), AlError> {
        scratch.clear();
        let mut any_heap = false;
        for &commands in command_lists {
            for cmd in commands {
                match cmd {
                    D3d12ExecCommand::BeginQuery {
                        query_heap_id,
                        query_type,
                        index,
                    }
                    | D3d12ExecCommand::EndQuery {
                        query_heap_id,
                        query_type,
                        index,
                    } if *query_type == D3D12_QUERY_TYPE_TIMESTAMP
                        || is_scoped_query_type(*query_type) =>
                    {
                        if !self.query_heaps.contains_key(query_heap_id) {
                            let ht = query_heap_type_for_query_type(*query_type);
                            self.ensure_query_heap_capacity(
                                *query_heap_id,
                                ht,
                                index.saturating_add(1),
                            )?;
                        }
                        any_heap = true;
                        if let Some((_, indices)) = scratch
                            .per_heap_indices
                            .iter_mut()
                            .find(|(hid, _)| *hid == *query_heap_id)
                        {
                            indices.push(*index);
                        } else {
                            scratch
                                .per_heap_indices
                                .push((*query_heap_id, vec![*index]));
                        }
                    }
                    D3d12ExecCommand::ResolveQueryData {
                        query_heap_id,
                        query_type,
                        start_index,
                        num_queries,
                        ..
                    } if (*query_type == D3D12_QUERY_TYPE_TIMESTAMP
                        || is_scoped_query_type(*query_type))
                        && *num_queries > 0 =>
                    {
                        let end = start_index.saturating_add(*num_queries);
                        if !self.query_heaps.contains_key(query_heap_id) {
                            let ht = query_heap_type_for_query_type(*query_type);
                            self.ensure_query_heap_capacity(*query_heap_id, ht, end)?;
                        }
                    }
                    _ => {}
                }
            }
        }

        if !any_heap {
            return Ok(());
        }

        let per_heap_len = scratch.per_heap_indices.len();
        for hi in 0..per_heap_len {
            let (heap_id, indices) = &mut scratch.per_heap_indices[hi];
            if indices.is_empty() {
                continue;
            }
            let heap_id = *heap_id;
            indices.sort_unstable();
            indices.dedup();
            let max_plus_one = indices.last().copied().unwrap_or(0).saturating_add(1);
            let heap_type = self
                .query_heaps
                .get(&heap_id)
                .map_or(D3D12_QUERY_HEAP_TYPE_TIMESTAMP, |h| h.heap_type);
            self.ensure_query_heap_capacity(heap_id, heap_type, max_plus_one)?;
            let pool = self
                .query_heaps
                .get(&heap_id)
                .map_or(VK_NULL_HANDLE, |h| h.pool);
            let can_reset = pool != VK_NULL_HANDLE
                && (is_occlusion_heap_type(heap_type)
                    || is_pipeline_statistics_heap_type(heap_type)
                    || valid_bits > 0);
            if can_reset {
                // Coalesce contiguous indices into minimal vkCmdResetQueryPool calls outside any render pass.
                let mut run_start = indices[0];
                let mut run_len = 1u32;
                for &idx in &indices[1..] {
                    if idx == run_start.saturating_add(run_len) {
                        run_len += 1;
                    } else {
                        unsafe {
                            (self.fns.cmd_reset_query_pool)(vk_cmd, pool, run_start, run_len);
                        }
                        run_start = idx;
                        run_len = 1;
                    }
                }
                unsafe {
                    (self.fns.cmd_reset_query_pool)(vk_cmd, pool, run_start, run_len);
                }
                for &idx in indices.iter() {
                    scratch.reset_slots.insert((heap_id, idx));
                }
            }
        }
        Ok(())
    }

    pub(super) fn end_render_pass_with_queries(
        &mut self,
        vk_cmd: VkCommandBuffer,
        in_render_pass: &mut bool,
        active_occlusion_queries: &mut Vec<(u64, u32, u32)>,
    ) {
        if !*in_render_pass {
            return;
        }
        for (hid, _qt, idx) in active_occlusion_queries.drain(..) {
            if let Some(qh) = self.query_heaps.get_mut(&hid) {
                let slot = idx as usize;
                if qh.pool != VK_NULL_HANDLE && slot < qh.count as usize {
                    unsafe { (self.fns.cmd_end_query)(vk_cmd, qh.pool, idx) };
                    qh.written[slot] = true;
                }
            }
        }
        unsafe { (self.vk_dev.device_fns().cmd_end_rendering)(vk_cmd) };
        *in_render_pass = false;
    }

    pub(super) fn query_heap_supports_direct_stats_copy(&self, heap_id: u64) -> bool {
        self.query_heaps.get(&heap_id).is_some_and(|qh| {
            qh.pool != VK_NULL_HANDLE
                && is_pipeline_statistics_heap_type(qh.heap_type)
                && qh.pipeline_stats_mask == D3D12_PIPELINE_STATS_VK_MASK
        })
    }

    pub(super) fn flush_deferred_pipeline_stats_for_dispatch(
        &mut self,
        vk_cmd: VkCommandBuffer,
        pre_reset_unused: &mut super::FxHashSet<(u64, u32)>,
        deferred: &mut Vec<(u64, u32, u32)>,
        active: &mut Vec<(u64, u32, u32)>,
    ) {
        let mut keep = Vec::new();
        for (hid, qtype, idx) in deferred.drain(..) {
            if !is_pipeline_statistics_query_type(qtype) {
                keep.push((hid, qtype, idx));
                continue;
            }
            if let Some(qh) = self.query_heaps.get(&hid) {
                let slot = idx as usize;
                if qh.pool != VK_NULL_HANDLE && slot < qh.count as usize {
                    pre_reset_unused.remove(&(hid, idx));
                    unsafe { (self.fns.cmd_begin_query)(vk_cmd, qh.pool, idx, 0) };
                    active.push((hid, qtype, idx));
                }
            }
        }
        *deferred = keep;
    }

    pub(super) fn end_active_outside_pass_queries(
        &mut self,
        vk_cmd: VkCommandBuffer,
        in_render_pass: bool,
        active: &mut Vec<(u64, u32, u32)>,
    ) {
        if in_render_pass || active.is_empty() {
            return;
        }
        for (hid, _qt, idx) in active.drain(..) {
            if let Some(qh) = self.query_heaps.get_mut(&hid) {
                let slot = idx as usize;
                if qh.pool != VK_NULL_HANDLE && slot < qh.count as usize {
                    unsafe { (self.fns.cmd_end_query)(vk_cmd, qh.pool, idx) };
                    qh.written[slot] = true;
                }
            }
        }
    }

    pub(super) fn flush_deferred_occlusion_queries_in_pass(
        &mut self,
        vk_cmd: VkCommandBuffer,
        pre_reset_unused: &mut super::FxHashSet<(u64, u32)>,
        deferred: &mut Vec<(u64, u32, u32)>,
        active: &mut Vec<(u64, u32, u32)>,
    ) {
        for (hid, qtype, idx) in deferred.drain(..) {
            if let Some(qh) = self.query_heaps.get(&hid) {
                let slot = idx as usize;
                if qh.pool != VK_NULL_HANDLE && slot < qh.count as usize {
                    pre_reset_unused.remove(&(hid, idx));
                    let flags = if qtype == D3D12_QUERY_TYPE_OCCLUSION
                        && self.vk_dev.supports_occlusion_query_precise()
                    {
                        VK_QUERY_CONTROL_PRECISE_BIT
                    } else {
                        0
                    };
                    unsafe { (self.fns.cmd_begin_query)(vk_cmd, qh.pool, idx, flags) };
                    active.push((hid, qtype, idx));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_begin_query(
        &mut self,
        vk_cmd: VkCommandBuffer,
        in_render_pass: &mut bool,
        pre_reset_unused: &mut super::FxHashSet<(u64, u32)>,
        deferred: &mut Vec<(u64, u32, u32)>,
        active: &mut Vec<(u64, u32, u32)>,
        query_heap_id: u64,
        query_type: u32,
        index: u32,
    ) {
        if !is_scoped_query_type(query_type) {
            return;
        }
        let Some(qh) = self.query_heaps.get(&query_heap_id) else {
            return;
        };
        let slot = index as usize;
        if qh.pool == VK_NULL_HANDLE || slot >= qh.count as usize {
            return;
        }
        if *in_render_pass {
            // Pipeline-statistics queries may bracket either graphics draws or a compute
            // Dispatch immediately following an open render pass. Deferring begin until the
            // next draw or dispatch prevents closing the render pass for Dispatch from
            // prematurely ending the query before vkCmdDispatch executes.
            if is_pipeline_statistics_query_type(query_type) {
                if !pre_reset_unused.contains(&(query_heap_id, index)) {
                    self.end_render_pass_with_queries(vk_cmd, in_render_pass, active);
                    if let Some(qh) = self.query_heaps.get(&query_heap_id) {
                        unsafe { (self.fns.cmd_reset_query_pool)(vk_cmd, qh.pool, index, 1) };
                    }
                }
                deferred.push((query_heap_id, query_type, index));
                return;
            }
            if !pre_reset_unused.remove(&(query_heap_id, index)) {
                self.end_render_pass_with_queries(vk_cmd, in_render_pass, active);
                if let Some(qh) = self.query_heaps.get(&query_heap_id) {
                    unsafe { (self.fns.cmd_reset_query_pool)(vk_cmd, qh.pool, index, 1) };
                }
                deferred.push((query_heap_id, query_type, index));
                return;
            }
            let flags = if query_type == D3D12_QUERY_TYPE_OCCLUSION
                && self.vk_dev.supports_occlusion_query_precise()
            {
                VK_QUERY_CONTROL_PRECISE_BIT
            } else {
                0
            };
            unsafe { (self.fns.cmd_begin_query)(vk_cmd, qh.pool, index, flags) };
            active.push((query_heap_id, query_type, index));
        } else {
            if !pre_reset_unused.remove(&(query_heap_id, index)) {
                unsafe { (self.fns.cmd_reset_query_pool)(vk_cmd, qh.pool, index, 1) };
            }
            deferred.push((query_heap_id, query_type, index));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_end_query(
        &mut self,
        vk_cmd: VkCommandBuffer,
        in_render_pass: &mut bool,
        wrote_gpu_work: bool,
        pre_reset_unused: &mut super::FxHashSet<(u64, u32)>,
        deferred: &mut Vec<(u64, u32, u32)>,
        active: &mut Vec<(u64, u32, u32)>,
        query_heap_id: u64,
        query_type: u32,
        index: u32,
        valid_bits: u32,
    ) {
        if is_scoped_query_type(query_type) {
            let slot = index as usize;
            if let Some(pos) = deferred
                .iter()
                .rposition(|&(h, _, i)| h == query_heap_id && i == index)
            {
                let (_, qt, _) = deferred.remove(pos);
                pre_reset_unused.remove(&(query_heap_id, index));
                if let Some(qh) = self.query_heaps.get_mut(&query_heap_id) {
                    if qh.pool != VK_NULL_HANDLE && slot < qh.count as usize {
                        let flags = if qt == D3D12_QUERY_TYPE_OCCLUSION
                            && self.vk_dev.supports_occlusion_query_precise()
                        {
                            VK_QUERY_CONTROL_PRECISE_BIT
                        } else {
                            0
                        };
                        unsafe {
                            (self.fns.cmd_begin_query)(vk_cmd, qh.pool, index, flags);
                            (self.fns.cmd_end_query)(vk_cmd, qh.pool, index);
                        }
                        qh.written[slot] = true;
                    }
                }
                return;
            }
            if let Some(pos) = active
                .iter()
                .rposition(|&(h, _, i)| h == query_heap_id && i == index)
            {
                active.remove(pos);
                if let Some(qh) = self.query_heaps.get_mut(&query_heap_id) {
                    if qh.pool != VK_NULL_HANDLE && slot < qh.count as usize {
                        unsafe { (self.fns.cmd_end_query)(vk_cmd, qh.pool, index) };
                        qh.written[slot] = true;
                    }
                }
            }
            return;
        }
        if query_type != D3D12_QUERY_TYPE_TIMESTAMP {
            return;
        }
        let slot = index as usize;
        let should_fallback = {
            let Some(qh) = self.query_heaps.get_mut(&query_heap_id) else {
                return;
            };
            if slot >= qh.count as usize {
                return;
            }
            if valid_bits == 0 || qh.pool == VK_NULL_HANDLE {
                let fallback_ns = self.start_instant.elapsed().as_nanos().max(1) as u64;
                qh.fallback_ns[slot] = fallback_ns;
                qh.written[slot] = true;
                true
            } else {
                false
            }
        };
        if should_fallback {
            return;
        }
        self.end_render_pass_with_queries(vk_cmd, in_render_pass, active);
        let Some(qh) = self.query_heaps.get_mut(&query_heap_id) else {
            return;
        };
        // If the same query index is reused multiple times within one batch, reset it outside
        // any render pass before writing the next timestamp.
        if !pre_reset_unused.remove(&(query_heap_id, index)) {
            unsafe {
                (self.fns.cmd_reset_query_pool)(vk_cmd, qh.pool, index, 1);
            }
        }
        let pool = qh.pool;
        qh.written[slot] = true;
        self.write_timestamp(vk_cmd, wrote_gpu_work, pool, index);
    }

    pub(super) fn can_resolve_queries_on_gpu(
        &self,
        query_heap_id: u64,
        start_index: u32,
        num_queries: u32,
        dst_res_id: u64,
        device_local_only: bool,
        valid_bits: u32,
    ) -> bool {
        if num_queries == 0 || valid_bits == 0 {
            return false;
        }
        let Some(qh) = self.query_heaps.get(&query_heap_id) else {
            return false;
        };
        if qh.pool == VK_NULL_HANDLE {
            return false;
        }
        let Some(dst_buf) = self.buffers.get(&dst_res_id) else {
            return false;
        };
        if device_local_only && dst_buf.host_visible {
            return false;
        }
        let end = (start_index as usize).saturating_add(num_queries as usize);
        end <= qh.count as usize && qh.written[start_index as usize..end].iter().all(|&w| w)
    }

    pub(super) fn record_resolve_queries_to_buffer(
        &self,
        vk_cmd: VkCommandBuffer,
        query_heap_id: u64,
        (start_index, num_queries): (u32, u32),
        dst_res_id: u64,
        aligned_dst_offset: u64,
        vk_barriers: &mut usize,
    ) {
        if num_queries == 0 {
            return;
        }
        let Some(qh) = self.query_heaps.get(&query_heap_id) else {
            return;
        };
        if qh.pool == VK_NULL_HANDLE {
            return;
        }
        let Some(dst_buf) = self.buffers.get(&dst_res_id) else {
            return;
        };
        let end = (start_index as usize).saturating_add(num_queries as usize);
        if end > qh.count as usize {
            return;
        }
        let Some(written_slice) = qh.written.get(start_index as usize..end) else {
            return;
        };
        if !written_slice.iter().all(|&w| w) {
            return;
        }
        let stride = if is_pipeline_statistics_heap_type(qh.heap_type) {
            D3D12_PIPELINE_STATISTICS_STRIDE_BYTES
        } else {
            std::mem::size_of::<u64>() as u64
        };
        // Spec: VUID-vkCmdCopyQueryPoolResults-dstOffset-00819 requires 8-byte alignment
        // for 64-bit results and the destination range must fit within the target buffer.
        if (aligned_dst_offset & 7) != 0 {
            return;
        }
        let Some(dst_end) = u64::from(num_queries)
            .checked_mul(stride)
            .and_then(|bytes| aligned_dst_offset.checked_add(bytes))
        else {
            return;
        };
        if dst_end > dst_buf.size_bytes {
            return;
        }
        unsafe {
            (self.fns.cmd_copy_query_pool_results)(
                vk_cmd,
                qh.pool,
                start_index,
                num_queries,
                dst_buf.buffer,
                aligned_dst_offset,
                stride,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            );
        }
        let mut dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT
            | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT
            | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT
            | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
            | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
            | VK_PIPELINE_STAGE_HOST_BIT;
        let mut dst_access = VK_ACCESS_TRANSFER_READ_BIT
            | VK_ACCESS_INDIRECT_COMMAND_READ_BIT
            | VK_ACCESS_SHADER_READ_BIT
            | VK_ACCESS_HOST_READ_BIT;
        if self.vk_dev.supports_conditional_rendering() {
            dst_stage |= VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT;
            dst_access |= VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT;
        }
        let mb = VkMemoryBarrierRaw {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access: VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access,
        };
        unsafe {
            (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                vk_cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                dst_stage,
                0,
                1,
                (&raw const mb).cast(),
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        *vk_barriers += 1;
    }

    fn ensure_binary_occlusion_normalize_pipe(
        &mut self,
    ) -> Result<(VkDescriptorSetLayout, VkPipelineLayout, VkPipeline), AlError> {
        if let Some(np) = &self.binary_occlusion_normalize {
            return Ok((np.set_layout, np.pipe_layout, np.pipeline));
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
                "rhi::d3d12_vk_exec::timestamps",
                format!("vkCreateDescriptorSetLayout(binary_occlusion_normalize) failed: {res}"),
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
                "rhi::d3d12_vk_exec::timestamps",
                format!("vkCreatePipelineLayout(binary_occlusion_normalize) failed: {res}"),
            ));
        }
        let spv = build_binary_occlusion_normalize_spirv();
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
                "rhi::d3d12_vk_exec::timestamps",
                format!("vkCreateComputePipelines(binary_occlusion_normalize) failed: {res}"),
            ));
        }
        self.binary_occlusion_normalize = Some(BinaryOcclusionNormalizePipe {
            set_layout,
            pipe_layout,
            pipeline,
        });
        Ok((set_layout, pipe_layout, pipeline))
    }

    /// Normalizes raw 64-bit Vulkan occlusion sample counts written by
    /// `record_resolve_queries_to_buffer` into strict D3D12 binary occlusion values (`0` or `1`)
    /// directly on the GPU without stalling the CPU.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_normalize_binary_occlusion(
        &mut self,
        vk_cmd: VkCommandBuffer,
        batch_pool: &mut BatchDescPoolState,
        query_heap_id: u64,
        (start_index, num_queries): (u32, u32),
        dst_res_id: u64,
        aligned_dst_offset: u64,
        vk_barriers: &mut usize,
    ) -> Result<(), AlError> {
        if num_queries == 0 || aligned_dst_offset % 8 != 0 {
            return Ok(());
        }
        let Ok(start_u64_index) = u32::try_from(aligned_dst_offset / 8) else {
            return Ok(());
        };
        let (dst_vk, dst_size) = {
            let Some(qh) = self.query_heaps.get(&query_heap_id) else {
                return Ok(());
            };
            if qh.pool == VK_NULL_HANDLE {
                return Ok(());
            }
            let end = (start_index as usize).saturating_add(num_queries as usize);
            if end > qh.count as usize || !qh.written[start_index as usize..end].iter().all(|&w| w)
            {
                return Ok(());
            }
            let Some(dst_buf) = self.buffers.get(&dst_res_id) else {
                return Ok(());
            };
            (dst_buf.buffer, dst_buf.size_bytes)
        };
        let byte_end = aligned_dst_offset.saturating_add(u64::from(num_queries) * 8);
        if byte_end > dst_size {
            return Ok(());
        }

        let (set_layout, pipe_layout, pipeline) = self.ensure_binary_occlusion_normalize_pipe()?;
        let (param_vk, param_off, param_range) =
            self.alloc_inline_ubo_slice(&[start_u64_index, num_queries, 0, 0])?;
        let dset = self.alloc_single_descriptor_set(batch_pool, set_layout)?;

        // Wait for vkCmdCopyQueryPoolResults writes before in-place read-modify-write.
        let pre_mb = VkMemoryBarrierRaw {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access: VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        let buf_infos = [
            VkDescriptorBufferInfo {
                buffer: dst_vk,
                offset: 0,
                range: dst_size,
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
                descriptor_type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: &buf_infos[1],
                p_texel_buffer_view: ptr::null(),
            },
        ];

        let mut dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT
            | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT
            | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT
            | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
            | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
            | VK_PIPELINE_STAGE_HOST_BIT;
        let mut dst_access = VK_ACCESS_TRANSFER_READ_BIT
            | VK_ACCESS_INDIRECT_COMMAND_READ_BIT
            | VK_ACCESS_SHADER_READ_BIT
            | VK_ACCESS_HOST_READ_BIT;
        if self.vk_dev.supports_conditional_rendering() {
            dst_stage |= VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT;
            dst_access |= VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT;
        }
        let post_mb = VkMemoryBarrierRaw {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access,
        };

        unsafe {
            (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                vk_cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                (&raw const pre_mb).cast(),
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
            (self.fns.update_descriptor_sets)(
                self.vk_dev.vk_device(),
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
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
            (self.fns.cmd_dispatch)(vk_cmd, num_queries.div_ceil(64), 1, 1);
            (self.vk_dev.device_fns().cmd_pipeline_barrier)(
                vk_cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                dst_stage,
                0,
                1,
                (&raw const post_mb).cast(),
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        *vk_barriers += 2;
        Ok(())
    }

    pub(super) fn resolve_pending_queries(
        &self,
        pending: &[PendingQueryResolve],
    ) -> Result<Vec<D3d12ExecResolvedQuery>, AlError> {
        let mut out = Vec::with_capacity(pending.len());
        let dev = self.vk_dev.vk_device();
        for req in pending {
            let count = req.num_queries as usize;
            let mut timestamps = vec![0u64; count];
            if req.query_type == D3D12_QUERY_TYPE_PIPELINE_STATISTICS && count > 0 {
                let total_stats_bytes = count
                    .checked_mul(D3D12_PIPELINE_STATISTICS_STRIDE_BYTES as usize)
                    .ok_or_else(|| {
                        AlError::invalid_input(
                            "rhi::d3d12_vk_exec",
                            "pipeline statistics resolve byte count overflow",
                        )
                    })?;
                let mut bytes = Vec::with_capacity(total_stats_bytes);
                if let Some(qh) = self.query_heaps.get(&req.query_heap_id) {
                    let mask = qh.pipeline_stats_mask;
                    let raw_per_query = mask.count_ones() as usize;
                    for i in 0..count {
                        let q_idx = (req.start_index as usize).saturating_add(i);
                        let mut d3d12_stats = [0u64; D3D12_PIPELINE_STATISTICS_FIELD_COUNT];
                        let written = qh.written.get(q_idx).copied().unwrap_or(false);
                        if written && qh.pool != VK_NULL_HANDLE && raw_per_query > 0 {
                            let mut raw = vec![0u64; raw_per_query];
                            let res = unsafe {
                                (self.fns.get_query_pool_results)(
                                    dev,
                                    qh.pool,
                                    q_idx as u32,
                                    1,
                                    std::mem::size_of_val(raw.as_slice()),
                                    raw.as_mut_ptr().cast::<c_void>(),
                                    (raw_per_query * std::mem::size_of::<u64>()) as u64,
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
                                )
                            };
                            if res == VK_SUCCESS {
                                scatter_pipeline_stats_to_d3d12(&raw, mask, &mut d3d12_stats);
                            }
                        }
                        for &val in &d3d12_stats {
                            bytes.extend_from_slice(&val.to_le_bytes());
                        }
                    }
                } else {
                    bytes.resize(total_stats_bytes, 0);
                }
                if !bytes.is_empty() {
                    self.write_bytes_to_buffer(req.dst_res_id, req.aligned_dst_offset, &bytes)?;
                }
                out.push(D3d12ExecResolvedQuery {
                    dst_res_id: req.dst_res_id,
                    aligned_dst_offset: req.aligned_dst_offset,
                    timestamps,
                });
                continue;
            }
            if req.query_type == D3D12_QUERY_TYPE_TIMESTAMP && count > 0 {
                if let Some(qh) = self.query_heaps.get(&req.query_heap_id) {
                    let mask = valid_timestamp_mask(req.valid_bits);
                    if req.valid_bits > 0 && qh.pool != VK_NULL_HANDLE {
                        // Read only contiguous sub-ranges that have actually been written with
                        // vkCmdWriteTimestamp so VK_QUERY_RESULT_WAIT_BIT can never hang on an
                        // unwritten query slot.
                        let mut offset = 0usize;
                        while offset < count {
                            let q_idx = (req.start_index as usize).saturating_add(offset);
                            let written = qh.written.get(q_idx).copied().unwrap_or(false);
                            if !written {
                                offset += 1;
                                continue;
                            }
                            let run_start_off = offset;
                            while offset < count {
                                let qi = (req.start_index as usize).saturating_add(offset);
                                if qh.written.get(qi).copied().unwrap_or(false) {
                                    offset += 1;
                                } else {
                                    break;
                                }
                            }
                            let run_len = offset - run_start_off;
                            let Some(first_query) = u32::try_from(run_start_off)
                                .ok()
                                .and_then(|o| req.start_index.checked_add(o))
                            else {
                                break;
                            };
                            let dst_slice = &mut timestamps[run_start_off..offset];
                            let res = unsafe {
                                (self.fns.get_query_pool_results)(
                                    dev,
                                    qh.pool,
                                    first_query,
                                    run_len as u32,
                                    std::mem::size_of_val(dst_slice),
                                    dst_slice.as_mut_ptr().cast::<c_void>(),
                                    std::mem::size_of::<u64>() as u64,
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
                                )
                            };
                            if res == VK_SUCCESS {
                                for ts in dst_slice.iter_mut() {
                                    *ts &= mask;
                                }
                            }
                        }
                    } else {
                        for (i, ts) in timestamps.iter_mut().enumerate() {
                            let qi = (req.start_index as usize).saturating_add(i);
                            *ts = qh.fallback_ns.get(qi).copied().unwrap_or(0);
                        }
                    }
                }
            }

            let mut bytes = Vec::with_capacity(timestamps.len() * 8);
            for &ts in &timestamps {
                bytes.extend_from_slice(&ts.to_le_bytes());
            }
            if !bytes.is_empty() {
                self.write_bytes_to_buffer(req.dst_res_id, req.aligned_dst_offset, &bytes)?;
            }
            out.push(D3d12ExecResolvedQuery {
                dst_res_id: req.dst_res_id,
                aligned_dst_offset: req.aligned_dst_offset,
                timestamps,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d12_vk_exec::types::{
        D3d12ExecBoundSlot, D3d12ExecComputePsoSpec, D3d12ExecResolvedBinding,
        D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecShaderBindingSpec,
    };
    use crate::vulkan::VulkanDevice;
    use al_shader::{build_m8_dxil_compute_dxbc, compile_dxbc_to_spirv, WaveTarget};

    #[test]
    fn binary_occlusion_normalize_spirv_validates() {
        let spv = build_binary_occlusion_normalize_spirv();
        al_shader::validate_spirv(&spv).expect("binary occlusion normalize SPIR-V must be valid");
    }

    #[test]
    fn pipeline_stats_mask_scatter_and_dual_src_blend_fallback_are_exact() {
        let full = pipeline_statistics_mask_for_device(true, true);
        assert_eq!(full, D3D12_PIPELINE_STATS_VK_MASK);
        assert_eq!(
            full.count_ones() as usize,
            D3D12_PIPELINE_STATISTICS_FIELD_COUNT
        );

        // Device lacking geometryShader and tessellationShader skips bits 3, 4, 8, 9 (7 fields left)
        let minimal = pipeline_statistics_mask_for_device(false, false);
        assert_eq!(minimal.count_ones(), 7);
        let raw = [10u64, 5, 10, 4, 4, 256, 0];
        let mut dst = [99u64; 11];
        scatter_pipeline_stats_to_d3d12(&raw, minimal, &mut dst);
        assert_eq!(dst, [10, 5, 10, 0, 0, 4, 4, 256, 0, 0, 0]);

        // Dual-source blend factor mapping with and without dualSrcBlend feature
        use super::super::ffi::d3d12_blend_to_vk_checked;
        assert_eq!(d3d12_blend_to_vk_checked(16, true), 15);
        assert_eq!(d3d12_blend_to_vk_checked(17, true), 16);
        assert_eq!(d3d12_blend_to_vk_checked(18, true), 17);
        assert_eq!(d3d12_blend_to_vk_checked(19, true), 18);
        assert_eq!(d3d12_blend_to_vk_checked(16, false), 2);
        assert_eq!(d3d12_blend_to_vk_checked(17, false), 3);
        assert_eq!(d3d12_blend_to_vk_checked(18, false), 6);
        assert_eq!(d3d12_blend_to_vk_checked(19, false), 7);
    }

    #[test]
    fn timestamp_math_and_frequency_conversion_are_exact() {
        // NVIDIA-style 1.0 ns period -> 1 GHz frequency
        assert_eq!(timestamp_frequency_hz(1.0, 64), 1_000_000_000);
        let sec = ticks_to_seconds(1_000_000, 3_500_000, 1_000_000_000, 64);
        assert!((sec - 0.0025).abs() < 1e-12);
        assert!((ticks_to_ms(1_000_000, 3_500_000, 1_000_000_000, 64) - 2.5).abs() < 1e-9);

        // AMD-style 10.0 ns period -> 100 MHz frequency
        let freq_amd = timestamp_frequency_hz(10.0, 64);
        assert_eq!(freq_amd, 100_000_000);
        let sec_amd = ticks_to_seconds(50_000, 200_000, freq_amd, 64);
        assert!((sec_amd - 0.0015).abs() < 1e-12);
        assert!((ticks_to_ns(50_000, 200_000, 10.0, 64) - 1_500_000.0).abs() < 1e-6);

        // Intel-style 83.333336 ns period -> 12 MHz frequency & 36-bit wraparound mask
        let freq_intel = timestamp_frequency_hz(83.333_336, 36);
        assert_eq!(freq_intel, 12_000_000);
        let mask36 = valid_timestamp_mask(36);
        assert_eq!(mask36, (1u64 << 36) - 1);
        let t0 = mask36 - 99;
        let t1 = 200;
        assert_eq!(timestamp_delta_ticks(t0, t1, 36), 300);
        assert!((ticks_to_seconds(t0, t1, freq_intel, 36) - 0.000_025).abs() < 1e-12);

        // Unsupported / headless fallback (`valid_bits == 0` or NaN/zero period) must never panic or divide by zero
        assert_eq!(timestamp_frequency_hz(1.0, 0), 1_000_000_000);
        assert_eq!(timestamp_frequency_hz(0.0, 64), 1_000_000_000);
        assert_eq!(timestamp_frequency_hz(f32::NAN, 64), 1_000_000_000);
        assert_eq!(ticks_to_seconds(10, 20, 0, 64), 0.0);
        assert_eq!(ticks_to_seconds(10, 20, 1_000_000_000, 0), 0.0);
        assert_eq!(ticks_to_ns(10, 20, 0.0, 64), 0.0);
    }

    #[test]
    fn timestamp_write_stage_flags_match_vk1_and_vk2_spec() {
        assert_eq!(
            timestamp_stage_vk1(false),
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
        );
        assert_eq!(
            timestamp_stage_vk1(true),
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
        );
        assert_eq!(
            timestamp_stage_vk2(false),
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT.0
        );
        assert_eq!(
            timestamp_stage_vk2(true),
            VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT.0
        );
        assert_eq!(timestamp_stage_vk2(false), 0x0000_0001);
        assert_eq!(timestamp_stage_vk2(true), 0x0000_2000);
    }

    #[test]
    fn live_vulkan_gpu_timestamps_measure_real_non_synthetic_gpu_work() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
        let freq = exec.timestamp_frequency(D3d12ExecQueueKind::Direct);
        let valid_bits = exec.queue_timestamp_valid_bits(D3d12ExecQueueKind::Direct);
        assert!(freq > 0);
        if valid_bits == 0 {
            // Headless device without hardware timestamps must still execute cleanly without panicking.
            return;
        }

        let (cs, _) = compile_dxbc_to_spirv(
            &build_m8_dxil_compute_dxbc(),
            "ts_live_cs",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile compute");
        let cmp_bindings: Vec<D3d12ExecShaderBindingSpec> = cs
            .bindings
            .iter()
            .map(|b| D3d12ExecShaderBindingSpec {
                kind: super::super::types::binding_kind_to_exec_code(b.kind),
                register: b.register,
                space: b.space,
                spirv_binding: b.spirv_binding,
            })
            .collect();

        let mut cmp_cbv = Vec::new();
        for f in [2.0f32, 0.0, 0.0, 0.0] {
            cmp_cbv.extend_from_slice(&f.to_le_bytes());
        }
        let elem_count = 16_384usize;
        let buf_bytes = (elem_count * 4) as u64;
        let mut cmp_in = Vec::with_capacity(elem_count * 4);
        for i in 0..elem_count {
            cmp_in.extend_from_slice(&(i as f32).to_le_bytes());
        }

        let resources = vec![
            D3d12ExecResourceSpec {
                id: 10,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: buf_bytes,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 11,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: buf_bytes,
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 13,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 99,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];
        let cmp_pso = D3d12ExecComputePsoSpec {
            id: 500,
            cs_spirv: cs.spirv.words,
            bindings: cmp_bindings,
        };

        exec.create_query_heap(77, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 4)
            .expect("create query heap");

        let dispatch_slot_bindings = vec![
            D3d12ExecBoundSlot {
                spirv_binding: 0,
                kind: 0,
                stages: super::super::ffi::VK_SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 13,
                    offset: 0,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 16,
                kind: 2,
                stages: super::super::ffi::VK_SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 10,
                    offset: 0,
                    size: buf_bytes,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 64,
                kind: 4,
                stages: super::super::ffi::VK_SHADER_STAGE_COMPUTE_BIT,
                payload: D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: 11,
                    offset: 0,
                    size: buf_bytes,
                },
            },
        ];

        // Submit substantial GPU compute work bracketed by real timestamp queries!
        let mut cmds = Vec::new();
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: 77,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 0,
        });
        for _ in 0..32 {
            cmds.push(D3d12ExecCommand::Dispatch {
                pso_id: 500,
                bindings: dispatch_slot_bindings.clone(),
                x: (elem_count as u32) / 8,
                y: 1,
                z: 1,
            });
        }
        cmds.push(D3d12ExecCommand::EndQuery {
            query_heap_id: 77,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            index: 1,
        });
        cmds.push(D3d12ExecCommand::ResolveQueryData {
            query_heap_id: 77,
            query_type: D3D12_QUERY_TYPE_TIMESTAMP,
            start_index: 0,
            num_queries: 2,
            dst_res_id: 99,
            aligned_dst_offset: 0,
        });

        let out = exec
            .execute_batch(
                &resources,
                &[(10, &cmp_in), (13, &cmp_cbv)],
                &[(99, 16)],
                &[],
                &[cmp_pso],
                &cmds,
                None,
            )
            .expect("live timestamp batch");
        // Entry #511 resolves 64-bit hardware timestamps directly on the GPU via
        // vkCmdCopyQueryPoolResults into host-visible READBACK buffers; devices with
        // fewer than 64 valid bits use the CPU masked fallback path in resolved_queries.
        let rb = &out.readback_buffers[0].1;
        let rb_t0 = u64::from_le_bytes(rb[0..8].try_into().unwrap());
        let rb_t1 = u64::from_le_bytes(rb[8..16].try_into().unwrap());
        if valid_bits >= 64 {
            assert!(
                out.resolved_queries.is_empty(),
                "expected GPU-side direct resolve for timestampValidBits={valid_bits}, got {:?}",
                out.resolved_queries
            );
            assert!(
                rb_t1 > rb_t0,
                "expected GPU-resolved rb_t1 > rb_t0, got ({rb_t0}, {rb_t1})"
            );
        } else {
            assert_eq!(out.resolved_queries.len(), 1);
            let stamps = &out.resolved_queries[0].timestamps;
            assert_eq!(stamps.len(), 2);
            assert!(stamps[1] > stamps[0], "expected t1 > t0, got {stamps:?}");
            assert_eq!((rb_t0, rb_t1), (stamps[0], stamps[1]));
        }

        let gpu_ms = ticks_to_ms(rb_t0, rb_t1, freq, valid_bits);
        assert!(
            gpu_ms > 0.001,
            "expected realistic non-zero GPU timing > 0.001 ms, got {gpu_ms:.6} ms"
        );
        assert!(
            (gpu_ms - 0.12).abs() > 1e-6 && (gpu_ms - 0.125).abs() > 1e-6,
            "GPU timing must not be stuck at synthetic 0.12/0.125 ms, got {gpu_ms:.6} ms"
        );

        // Also explicitly verify the masked CPU fallback path (e.g. 36-bit valid timestamp
        // counter) against the live written query pool and destination readback buffer bytes.
        let mask36 = valid_timestamp_mask(36);
        let masked_out = exec
            .resolve_pending_queries(&[PendingQueryResolve {
                query_heap_id: 77,
                query_type: D3D12_QUERY_TYPE_TIMESTAMP,
                start_index: 0,
                num_queries: 2,
                dst_res_id: 99,
                aligned_dst_offset: 16,
                valid_bits: 36,
            }])
            .expect("masked fallback resolve");
        assert_eq!(masked_out.len(), 1);
        let masked_stamps = &masked_out[0].timestamps;
        assert_eq!(masked_stamps.len(), 2);
        assert_eq!(masked_stamps[0] & !mask36, 0);
        assert_eq!(masked_stamps[1] & !mask36, 0);
        assert_eq!(masked_stamps[0], rb_t0 & mask36);
        assert_eq!(masked_stamps[1], rb_t1 & mask36);
        let masked_rb = exec
            .readback_buffer_slice_nowait(99, 16, 16)
            .expect("readback masked fallback bytes");
        assert_eq!(
            u64::from_le_bytes(masked_rb[0..8].try_into().unwrap()),
            masked_stamps[0]
        );
        assert_eq!(
            u64::from_le_bytes(masked_rb[8..16].try_into().unwrap()),
            masked_stamps[1]
        );

        exec.destroy_query_heap(77);
    }
}
