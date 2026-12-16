//! Indirect draw & compute dispatch command recording helpers (`ExecuteIndirect`).

use super::ffi::{VK_INDEX_TYPE_UINT16, VK_INDEX_TYPE_UINT32};
use super::D3d12VkExecutor;
use crate::vulkan::VkCommandBuffer;

impl D3d12VkExecutor {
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
        let Some(arg_b) = self.buffers.get(&arg_buf_id) else {
            return;
        };
        let eff_stride = stride.max(16);
        if let (Some(cnt_id), Some(count_fn)) = (count_buf_id, self.fns.cmd_draw_indirect_count) {
            if let Some(cnt_b) = self.buffers.get(&cnt_id) {
                unsafe {
                    count_fn(
                        vk_cmd,
                        arg_b.buffer,
                        arg_offset,
                        cnt_b.buffer,
                        count_offset,
                        max_count.max(1),
                        eff_stride,
                    );
                }
                return;
            }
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
        arg_buf_id: u64,
        arg_offset: u64,
        count_buf_id: Option<u64>,
        count_offset: u64,
        max_count: u32,
        stride: u32,
    ) {
        let (Some((ib_id, ib_off, ib_fmt)), Some(arg_b)) = (cur_ib, self.buffers.get(&arg_buf_id))
        else {
            return;
        };
        let Some(ib) = self.buffers.get(&ib_id) else {
            return;
        };
        let idx_ty = if ib_fmt == 42 {
            VK_INDEX_TYPE_UINT32
        } else {
            VK_INDEX_TYPE_UINT16
        };
        let eff_stride = stride.max(20);
        unsafe {
            (self.vk_dev.device_fns().cmd_bind_index_buffer)(vk_cmd, ib.buffer, ib_off, idx_ty);
        }
        if let (Some(cnt_id), Some(count_fn)) =
            (count_buf_id, self.fns.cmd_draw_indexed_indirect_count)
        {
            if let Some(cnt_b) = self.buffers.get(&cnt_id) {
                unsafe {
                    count_fn(
                        vk_cmd,
                        arg_b.buffer,
                        arg_offset,
                        cnt_b.buffer,
                        count_offset,
                        max_count.max(1),
                        eff_stride,
                    );
                }
                return;
            }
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
        if let Some(arg_b) = self.buffers.get(&arg_buf_id) {
            unsafe {
                (self.fns.cmd_dispatch_indirect)(vk_cmd, arg_b.buffer, arg_offset);
            }
        }
    }
}
