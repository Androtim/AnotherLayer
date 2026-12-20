//! Indirect draw & compute dispatch command recording helpers (`ExecuteIndirect`).

use super::ffi::{VK_INDEX_TYPE_UINT16, VK_INDEX_TYPE_UINT32};
use super::D3d12VkExecutor;
use crate::vulkan::VkCommandBuffer;

impl D3d12VkExecutor {
    fn resolve_indirect_stride(stride: u32, min_stride: u32) -> Option<u32> {
        let eff = if stride == 0 { min_stride } else { stride };
        if eff < min_stride || (eff & 3) != 0 {
            return None;
        }
        Some(eff)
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
