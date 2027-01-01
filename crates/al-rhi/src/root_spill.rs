//! 128 B Push-Constant + Buffer Device Address (BDA) Root-Argument Spilling (`M5` Stage 6).
//!
//! Vulkan guarantees a minimum of `128 B` (`32` dwords) of inline push constants
//! (`VULKAN_MIN_PUSH_CONSTANT_BYTES`). When guest SH user-data root arguments fit
//! within `128 B`, they stay inline on the fast path (`spill_bda_addr == 0`).
//! When guest root arguments exceed `128 B` (for example `256 B` / `64` dwords),
//! the first `112 B` (`28` dwords) remain inline in `vkCmdPushConstants`, the
//! final `16 B` hold `(u64 spill_bda_addr, u32 spill_dword_count, u32 flags)`,
//! and overflow dwords are staged into a bounded 16-byte-aligned
//! `VK_KHR_buffer_device_address` ring buffer.

use crate::vulkan::{
    device_proc, VkBuffer, VkBufferCreateInfo, VkDevice, VkDeviceMemory, VkFlags,
    VkMemoryAllocateInfo, VkMemoryRequirements, VulkanDevice, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_SHARING_MODE_EXCLUSIVE,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_SUCCESS,
};
use al_core::{AlError, ErrorKind};
use std::ffi::c_void;
use std::mem::zeroed;
use std::ptr;

/// Guaranteed Vulkan push-constant budget in bytes (`128 B` = `32` dwords).
pub const PUSH_CONSTANT_BUDGET_BYTES: usize = 128;
/// Maximum dwords that fit in the inline-only fast path (`128 B / 4`).
pub const PUSH_CONSTANT_BUDGET_DWORDS: usize = 32;
/// Hot inline prefix preserved when spilling (`112 B` = `28` dwords).
pub const INLINE_SPILL_PREFIX_BYTES: usize = 112;
/// Hot inline dword count preserved when spilling (`28` dwords).
pub const INLINE_SPILL_PREFIX_DWORDS: usize = 28;
/// Reserved push-constant spill descriptor trailer (`u64 + u32 + u32 = 16 B`).
pub const SPILL_TRAILER_BYTES: usize = 16;
/// Required alignment of every spilled root-argument slot in the BDA ring (`16 B`).
pub const ROOT_SPILL_ALIGN_BYTES: u64 = 16;
/// Flag bit indicating active BDA spilling in the push-constant trailer.
pub const ROOT_SPILL_FLAG_ACTIVE: u32 = 1;
/// Default bounded BDA staging ring capacity (`64 KiB`).
pub const DEFAULT_ROOT_SPILL_RING_BYTES: u64 = 64 * 1024;
/// Upper safety cap for a single BDA staging ring allocation (`64 MiB`).
pub const MAX_ROOT_SPILL_RING_BYTES: u64 = 64 * 1024 * 1024;

const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkFlags = 0x0002_0000;
const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkFlags = 0x0000_0002;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1_000_060_000;
const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1_000_244_001;

#[repr(C)]
struct VkMemoryAllocateFlagsInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    device_mask: u32,
}

#[repr(C)]
struct VkBufferDeviceAddressInfo {
    s_type: u32,
    p_next: *const c_void,
    buffer: VkBuffer,
}

type FnGetBufferDeviceAddress =
    unsafe extern "system" fn(VkDevice, *const VkBufferDeviceAddressInfo) -> u64;

#[inline]
const fn align_up_u64(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

/// Result of staging a guest root-argument block into `128 B` push constants +
/// optional BDA ring overflow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootArgumentAllocation {
    /// Full `128 B` push-constant payload ready for `vkCmdPushConstants`.
    pub push_constant_bytes: [u8; PUSH_CONSTANT_BUDGET_BYTES],
    /// Number of valid inline bytes placed at the start of `push_constant_bytes`.
    pub inline_bytes: usize,
    /// `true` when guest root arguments exceeded `128 B` and overflow spilled to BDA.
    pub is_spilled: bool,
    /// `64`-bit GPU device address of overflow dwords (`0` when `is_spilled == false`).
    pub spill_bda_addr: u64,
    /// Number of overflow dwords stored at `spill_bda_addr` (`0` when inline-only).
    pub spill_dword_count: u32,
    /// Trailer flags (`ROOT_SPILL_FLAG_ACTIVE` when spilled, `0` when inline-only).
    pub flags: u32,
    /// Byte offset inside the bounded staging ring (`None` when inline-only).
    pub ring_offset: Option<u64>,
    /// Aligned byte reservation inside the bounded staging ring (`0` when inline-only).
    pub ring_reserved_bytes: u64,
}

/// Bounded 16-byte-aligned staging ring for root arguments exceeding `128 B`.
#[derive(Debug, Clone)]
pub struct RootSpillRing {
    base_bda: u64,
    capacity_bytes: u64,
    write_cursor: u64,
    total_allocations: u64,
    inline_fast_path_count: u64,
    spill_count: u64,
    total_spilled_bytes: u64,
    wraparounds: u64,
    shadow_bytes: Vec<u8>,
}

impl RootSpillRing {
    /// Creates a bounded staging ring anchored at `base_bda` with `capacity_bytes`.
    pub fn new(base_bda: u64, capacity_bytes: u64) -> Result<Self, AlError> {
        if base_bda == 0 || (base_bda % ROOT_SPILL_ALIGN_BYTES) != 0 {
            return Err(AlError::invalid_input(
                "rhi::root_spill",
                format!(
                    "BDA ring base address 0x{base_bda:016x} must be non-zero and {ROOT_SPILL_ALIGN_BYTES}-byte aligned"
                ),
            ));
        }
        if !(256..=MAX_ROOT_SPILL_RING_BYTES).contains(&capacity_bytes)
            || (capacity_bytes % ROOT_SPILL_ALIGN_BYTES) != 0
        {
            return Err(AlError::invalid_input(
                "rhi::root_spill",
                format!(
                    "BDA ring capacity {capacity_bytes} must be in [256, {MAX_ROOT_SPILL_RING_BYTES}] and a multiple of {ROOT_SPILL_ALIGN_BYTES}"
                ),
            ));
        }
        if base_bda.checked_add(capacity_bytes).is_none() {
            return Err(AlError::invalid_input(
                "rhi::root_spill",
                format!(
                    "BDA ring range [0x{base_bda:016x}..+{capacity_bytes}] overflows u64 address space"
                ),
            ));
        }
        Ok(Self {
            base_bda,
            capacity_bytes,
            write_cursor: 0,
            total_allocations: 0,
            inline_fast_path_count: 0,
            spill_count: 0,
            total_spilled_bytes: 0,
            wraparounds: 0,
            shadow_bytes: vec![0u8; capacity_bytes as usize],
        })
    }

    #[must_use]
    pub const fn base_bda(&self) -> u64 {
        self.base_bda
    }

    #[must_use]
    pub const fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    #[must_use]
    pub const fn write_cursor(&self) -> u64 {
        self.write_cursor
    }

    #[must_use]
    pub const fn total_allocations(&self) -> u64 {
        self.total_allocations
    }

    #[must_use]
    pub const fn inline_fast_path_count(&self) -> u64 {
        self.inline_fast_path_count
    }

    #[must_use]
    pub const fn spill_count(&self) -> u64 {
        self.spill_count
    }

    #[must_use]
    pub const fn total_spilled_bytes(&self) -> u64 {
        self.total_spilled_bytes
    }

    #[must_use]
    pub const fn wraparounds(&self) -> u64 {
        self.wraparounds
    }

    #[must_use]
    pub fn shadow_bytes(&self) -> &[u8] {
        &self.shadow_bytes
    }

    /// Allocates push-constant inline space and spills overflow dwords (`> 128 B`)
    /// into the bounded 16-byte-aligned BDA staging ring.
    pub fn allocate_and_stage(
        &mut self,
        guest_dwords: &[u32],
    ) -> Result<RootArgumentAllocation, AlError> {
        let mut push_constant_bytes = [0u8; PUSH_CONSTANT_BUDGET_BYTES];

        if guest_dwords.len() <= PUSH_CONSTANT_BUDGET_DWORDS {
            for (idx, &dw) in guest_dwords.iter().enumerate() {
                let off = idx * 4;
                push_constant_bytes[off..off + 4].copy_from_slice(&dw.to_le_bytes());
            }
            self.total_allocations = self.total_allocations.saturating_add(1);
            self.inline_fast_path_count = self.inline_fast_path_count.saturating_add(1);
            return Ok(RootArgumentAllocation {
                push_constant_bytes,
                inline_bytes: guest_dwords.len() * 4,
                is_spilled: false,
                spill_bda_addr: 0,
                spill_dword_count: 0,
                flags: 0,
                ring_offset: None,
                ring_reserved_bytes: 0,
            });
        }

        // Spill path: keep first 112 B (28 dwords) inline, reserve last 16 B for BDA trailer.
        for (idx, &dw) in guest_dwords[..INLINE_SPILL_PREFIX_DWORDS]
            .iter()
            .enumerate()
        {
            let off = idx * 4;
            push_constant_bytes[off..off + 4].copy_from_slice(&dw.to_le_bytes());
        }

        let overflow = &guest_dwords[INLINE_SPILL_PREFIX_DWORDS..];
        let spill_dword_count = u32::try_from(overflow.len()).map_err(|_| {
            AlError::invalid_input("rhi::root_spill", "spill dword count exceeds u32")
        })?;
        let raw_spill_bytes = (overflow.len() as u64) * 4;
        let aligned_bytes = align_up_u64(raw_spill_bytes, ROOT_SPILL_ALIGN_BYTES);
        if aligned_bytes > self.capacity_bytes {
            return Err(AlError::invalid_input(
                "rhi::root_spill",
                format!(
                    "spill payload {aligned_bytes} B exceeds ring capacity {} B",
                    self.capacity_bytes
                ),
            ));
        }

        if self
            .write_cursor
            .checked_add(aligned_bytes)
            .map_or(true, |end| end > self.capacity_bytes)
        {
            self.write_cursor = 0;
            self.wraparounds = self.wraparounds.saturating_add(1);
        }
        let ring_offset = self.write_cursor;
        debug_assert_eq!(ring_offset % ROOT_SPILL_ALIGN_BYTES, 0);
        self.write_cursor += aligned_bytes;

        let start = ring_offset as usize;
        for (idx, &dw) in overflow.iter().enumerate() {
            let off = start + idx * 4;
            self.shadow_bytes[off..off + 4].copy_from_slice(&dw.to_le_bytes());
        }
        // Zero any trailing alignment padding inside the ring slot.
        let end_raw = start + raw_spill_bytes as usize;
        let end_aligned = start + aligned_bytes as usize;
        self.shadow_bytes[end_raw..end_aligned].fill(0);

        let spill_bda_addr = self.base_bda + ring_offset;
        push_constant_bytes[112..120].copy_from_slice(&spill_bda_addr.to_le_bytes());
        push_constant_bytes[120..124].copy_from_slice(&spill_dword_count.to_le_bytes());
        push_constant_bytes[124..128].copy_from_slice(&ROOT_SPILL_FLAG_ACTIVE.to_le_bytes());

        self.total_allocations = self.total_allocations.saturating_add(1);
        self.spill_count = self.spill_count.saturating_add(1);
        self.total_spilled_bytes = self.total_spilled_bytes.saturating_add(raw_spill_bytes);

        Ok(RootArgumentAllocation {
            push_constant_bytes,
            inline_bytes: INLINE_SPILL_PREFIX_BYTES,
            is_spilled: true,
            spill_bda_addr,
            spill_dword_count,
            flags: ROOT_SPILL_FLAG_ACTIVE,
            ring_offset: Some(ring_offset),
            ring_reserved_bytes: aligned_bytes,
        })
    }
}

/// Live Vulkan 1.4 `VK_KHR_buffer_device_address` root-argument spill staging ring.
pub struct VulkanRootSpillRing<'a> {
    vk_dev: &'a VulkanDevice,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    mapped_ptr: *mut u8,
    ring: RootSpillRing,
}

impl<'a> VulkanRootSpillRing<'a> {
    /// Creates a persistently mapped `HOST_VISIBLE | HOST_COHERENT` GPU staging ring
    /// backed by a real `VkBuffer` with `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`.
    pub fn new(vk_dev: &'a VulkanDevice, capacity_bytes: u64) -> Result<Self, AlError> {
        if !vk_dev.adapter_info().capabilities.buffer_device_address {
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::root_spill",
                "VK_KHR_buffer_device_address is not enabled on selected Vulkan device",
            ));
        }

        let aligned_cap = align_up_u64(capacity_bytes.max(256), ROOT_SPILL_ALIGN_BYTES);
        let dfns = vk_dev.device_fns();
        let dev = vk_dev.vk_device();
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;

        let get_bda: FnGetBufferDeviceAddress = unsafe {
            device_proc(gdpa, dev, b"vkGetBufferDeviceAddress\0")
                .or_else(|_| device_proc(gdpa, dev, b"vkGetBufferDeviceAddressKHR\0"))?
        };

        let buf_info = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: aligned_cap,
            usage: VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = VK_NULL_HANDLE;
        let res = unsafe { (dfns.create_buffer)(dev, &buf_info, ptr::null(), &mut buffer) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::root_spill",
                format!("vkCreateBuffer(BDA spill ring) failed: {res}"),
            ));
        }

        let mut req: VkMemoryRequirements = unsafe { zeroed() };
        unsafe { (dfns.get_buffer_memory_requirements)(dev, buffer, &mut req) };
        let mem_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let Some(mem_type) = vk_dev.find_memory_type(req.memory_type_bits, mem_flags, mem_flags)
        else {
            unsafe { (dfns.destroy_buffer)(dev, buffer, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::root_spill",
                "no HOST_VISIBLE | HOST_COHERENT memory type for BDA spill ring",
            ));
        };

        let flags_info = VkMemoryAllocateFlagsInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: ptr::null(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };
        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: (&raw const flags_info).cast(),
            allocation_size: req.size,
            memory_type_index: mem_type,
        };
        let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
        let res = unsafe { (dfns.allocate_memory)(dev, &alloc_info, ptr::null(), &mut memory) };
        if res != VK_SUCCESS {
            unsafe { (dfns.destroy_buffer)(dev, buffer, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::root_spill",
                format!("vkAllocateMemory(BDA spill ring) failed: {res}"),
            ));
        }

        let res = unsafe { (dfns.bind_buffer_memory)(dev, buffer, memory, 0) };
        if res != VK_SUCCESS {
            unsafe {
                (dfns.free_memory)(dev, memory, ptr::null());
                (dfns.destroy_buffer)(dev, buffer, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::root_spill",
                format!("vkBindBufferMemory(BDA spill ring) failed: {res}"),
            ));
        }

        let mut raw_ptr: *mut c_void = ptr::null_mut();
        let res = unsafe { (dfns.map_memory)(dev, memory, 0, aligned_cap, 0, &mut raw_ptr) };
        if res != VK_SUCCESS || raw_ptr.is_null() {
            unsafe {
                (dfns.free_memory)(dev, memory, ptr::null());
                (dfns.destroy_buffer)(dev, buffer, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::root_spill",
                format!("vkMapMemory(BDA spill ring) failed: {res}"),
            ));
        }

        let addr_info = VkBufferDeviceAddressInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            p_next: ptr::null(),
            buffer,
        };
        let base_bda = unsafe { get_bda(dev, &addr_info) };
        let ring = match RootSpillRing::new(base_bda, aligned_cap) {
            Ok(r) => r,
            Err(err) => {
                unsafe {
                    (dfns.unmap_memory)(dev, memory);
                    (dfns.free_memory)(dev, memory, ptr::null());
                    (dfns.destroy_buffer)(dev, buffer, ptr::null());
                }
                return Err(err);
            }
        };

        Ok(Self {
            vk_dev,
            buffer,
            memory,
            mapped_ptr: raw_ptr.cast(),
            ring,
        })
    }

    #[must_use]
    pub const fn ring(&self) -> &RootSpillRing {
        &self.ring
    }

    #[must_use]
    pub const fn device_address(&self) -> u64 {
        self.ring.base_bda()
    }

    /// Stages `guest_dwords` into `128 B` push constants and, when `> 128 B`,
    /// writes overflow dwords directly into the persistently mapped GPU BDA ring.
    pub fn stage(&mut self, guest_dwords: &[u32]) -> Result<RootArgumentAllocation, AlError> {
        let alloc = self.ring.allocate_and_stage(guest_dwords)?;
        if let Some(off) = alloc.ring_offset {
            let len = alloc.ring_reserved_bytes as usize;
            let src = &self.ring.shadow_bytes()[off as usize..off as usize + len];
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), self.mapped_ptr.add(off as usize), len);
            }
        }
        Ok(alloc)
    }
}

impl Drop for VulkanRootSpillRing<'_> {
    fn drop(&mut self) {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        unsafe {
            (dfns.unmap_memory)(dev, self.memory);
            (dfns.destroy_buffer)(dev, self.buffer, ptr::null());
            (dfns.free_memory)(dev, self.memory, ptr::null());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_only_fast_path_keeps_spill_bda_zero() {
        let mut ring = RootSpillRing::new(0x0000_0008_0000_0000, 4096).unwrap();

        // 20 dwords = 80 B <= 128 B -> inline only, spill_bda_addr == 0.
        let small: Vec<u32> = (0..20u32).map(|i| 0x1100_0000 | i).collect();
        let alloc_small = ring.allocate_and_stage(&small).unwrap();
        assert!(!alloc_small.is_spilled);
        assert_eq!(alloc_small.spill_bda_addr, 0);
        assert_eq!(alloc_small.spill_dword_count, 0);
        assert_eq!(alloc_small.flags, 0);
        assert_eq!(alloc_small.inline_bytes, 80);
        assert_eq!(alloc_small.ring_offset, None);

        // Exact 32 dwords = 128 B boundary -> still inline fast path!
        let exact_128: Vec<u32> = (0..32u32).map(|i| 0x2200_0000 | i).collect();
        let alloc_128 = ring.allocate_and_stage(&exact_128).unwrap();
        assert!(!alloc_128.is_spilled);
        assert_eq!(alloc_128.spill_bda_addr, 0);
        assert_eq!(alloc_128.spill_dword_count, 0);
        assert_eq!(alloc_128.flags, 0);
        assert_eq!(alloc_128.inline_bytes, 128);
        assert_eq!(ring.spill_count(), 0);
        assert_eq!(ring.inline_fast_path_count(), 2);
    }

    #[test]
    fn spill_path_256b_keeps_112b_inline_and_spills_144b_aligned_bda() {
        let base = 0x0000_0010_4000_0000u64;
        let mut ring = RootSpillRing::new(base, 4096).unwrap();

        let dwords: Vec<u32> = (0..64u32).map(|i| 0xDEAD_0000 | i).collect();
        let alloc = ring.allocate_and_stage(&dwords).unwrap();

        assert!(alloc.is_spilled);
        assert_eq!(alloc.inline_bytes, 112);
        assert_eq!(alloc.spill_bda_addr, base);
        assert_eq!(alloc.spill_bda_addr % 16, 0);
        assert_eq!(alloc.spill_dword_count, 36);
        assert_eq!(alloc.flags, ROOT_SPILL_FLAG_ACTIVE);
        assert_eq!(alloc.ring_offset, Some(0));
        // 36 dwords = 144 B, which is 16-byte aligned.
        assert_eq!(alloc.ring_reserved_bytes, 144);

        // Verify exact first 28 dwords inline in bytes 0..112.
        for (i, &expected) in dwords[..28].iter().enumerate() {
            let got = u32::from_le_bytes(
                alloc.push_constant_bytes[i * 4..i * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(got, expected);
        }

        // Verify trailer in bytes 112..128.
        let trailer_bda =
            u64::from_le_bytes(alloc.push_constant_bytes[112..120].try_into().unwrap());
        let trailer_cnt =
            u32::from_le_bytes(alloc.push_constant_bytes[120..124].try_into().unwrap());
        let trailer_flg =
            u32::from_le_bytes(alloc.push_constant_bytes[124..128].try_into().unwrap());
        assert_eq!(trailer_bda, base);
        assert_eq!(trailer_cnt, 36);
        assert_eq!(trailer_flg, ROOT_SPILL_FLAG_ACTIVE);

        // Verify overflow dwords in ring shadow bytes.
        for (i, &expected) in dwords[28..].iter().enumerate() {
            let got = u32::from_le_bytes(ring.shadow_bytes()[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(got, expected);
        }

        // Odd spill count (e.g., 33 dwords -> 5 overflow dwords = 20 B -> 32 B aligned).
        let odd: Vec<u32> = (0..33u32).map(|i| 0xBEEF_0000 | i).collect();
        let alloc2 = ring.allocate_and_stage(&odd).unwrap();
        assert_eq!(alloc2.ring_offset, Some(144));
        assert_eq!(alloc2.spill_bda_addr, base + 144);
        assert_eq!(alloc2.spill_bda_addr % 16, 0);
        assert_eq!(alloc2.spill_dword_count, 5);
        assert_eq!(alloc2.ring_reserved_bytes, 32);
    }

    #[test]
    fn ring_wraparound_stays_bounded_with_zero_leaks() {
        let base = 0x0000_0020_0000_0000u64;
        let mut ring = RootSpillRing::new(base, 512).unwrap();
        let payload: Vec<u32> = (0..64u32).map(|i| 0x5500_0000 | i).collect();

        // Each 64-dword spill reserves 144 B: 3 fit in 512 B (432 B), 4th wraps to 0!
        for iter in 0..20u64 {
            let alloc = ring.allocate_and_stage(&payload).unwrap();
            assert!(alloc.is_spilled);
            assert!(alloc.spill_bda_addr >= base);
            assert!(alloc.spill_bda_addr + 144 <= base + 512);
            assert_eq!(alloc.spill_bda_addr % 16, 0);
            let off = alloc.ring_offset.unwrap() as usize;
            let first_spilled =
                u32::from_le_bytes(ring.shadow_bytes()[off..off + 4].try_into().unwrap());
            assert_eq!(first_spilled, payload[28], "iter {iter}");
        }
        assert!(ring.wraparounds() >= 5);
        assert_eq!(ring.shadow_bytes().len(), 512);
        assert_eq!(ring.spill_count(), 20);
    }

    #[test]
    fn live_vulkan_bda_ring_allocates_or_skips_cleanly_on_headless_ci() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(dev) = VulkanDevice::new_best_hardware(None) else {
            return;
        };
        let mut bda_ring = VulkanRootSpillRing::new(&dev, 4096).unwrap();
        assert_ne!(bda_ring.device_address(), 0);
        assert_eq!(bda_ring.device_address() % 16, 0);

        let dwords: Vec<u32> = (0..64u32).map(|i| 0x7700_0000 | i).collect();
        let alloc = bda_ring.stage(&dwords).unwrap();
        assert!(alloc.is_spilled);
        assert_eq!(alloc.spill_bda_addr, bda_ring.device_address());
        assert_eq!(alloc.spill_dword_count, 36);
    }
}
