//! Live Vulkan 1.3/1.4 Async Transfer Queue Streaming, Bounded Placed Reuse,
//! 4 KiB Small-Texture Sub-Allocator with Vendor Alignment Guard, and
//! 4 MiB Per-Frame `HOST_CACHED` Readback Cap.
//!
//! - Uses zero external crates (built on `vulkan.rs` FFI).
//! - Gracefully compiles and passes unit tests on headless CI runners without a GPU.

// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_timeline_semaphore.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/vkCmdCopyBufferToImage.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_EXT_memory_budget.html

use crate::allocator::{
    DEFAULT_PER_FRAME_READBACK_CAP_BYTES, DEFAULT_REUSE_CACHE_CEILING_BYTES, SMALL_TEX_BLOCK_BYTES,
    STANDARD_TEXTURE_PLACEMENT_BYTES,
};
use crate::vulkan::{
    create_instance_and_fns, inspect_physical_device, DeviceFns, InstanceFns, VkBuffer,
    VkBufferCreateInfo, VkBufferImageCopy, VkBufferMemoryBarrier, VkCommandBuffer,
    VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo, VkCommandPool, VkCommandPoolCreateInfo,
    VkDevice, VkDeviceCreateInfo, VkDeviceMemory, VkDeviceQueueCreateInfo, VkFlags, VkImage,
    VkImageCreateInfo, VkImageMemoryBarrier, VkImageSubresourceLayers, VkImageSubresourceRange,
    VkInstance, VkMemoryAllocateInfo, VkMemoryRequirements, VkPhysicalDevice,
    VkPhysicalDeviceVulkan12Features, VkPhysicalDeviceVulkan13Features, VkSemaphore,
    VkSemaphoreCreateInfo, VkSemaphoreTypeCreateInfo, VkSemaphoreWaitInfo, VkSubmitInfo,
    VkTimelineSemaphoreSubmitInfo, VulkanDevice, VulkanLoader, VK_ACCESS_HOST_READ_BIT,
    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_FORMAT_R8G8B8A8_UNORM,
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL,
    VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_PIPELINE_STAGE_HOST_BIT,
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_QUEUE_FAMILY_IGNORED,
    VK_SAMPLE_COUNT_1_BIT, VK_SEMAPHORE_TYPE_TIMELINE, VK_SHARING_MODE_CONCURRENT,
    VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
    VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, VK_SUCCESS,
    VK_TRUE, VK_WHOLE_SIZE,
};
use crate::{BudgetActuators, MemoryBudgetSnapshot};
use al_core::{
    AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::mem::zeroed;
use std::ptr;

/// Upper safety cap on the Vulkan streaming staging ring (`1 GiB`).
pub const MAX_STREAMING_RING_BYTES: u64 = 1024 * 1024 * 1024;
/// Upper safety cap on a single small-texture device slab (`64 MiB`).
pub const MAX_SMALL_TEX_SLAB_BYTES: u64 = 64 * 1024 * 1024;
/// Upper safety cap on the per-frame `HOST_CACHED` readback buffer (`256 MiB`).
pub const MAX_READBACK_CAP_BYTES: u64 = 256 * 1024 * 1024;

/// Configuration for `VulkanStreamingEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VulkanStreamingConfig {
    pub staging_ring_bytes: u64,
    pub reuse_pool_base_cap_bytes: u64,
    pub small_tex_slab_bytes: u64,
    pub per_frame_readback_cap_bytes: u64,
}

impl VulkanStreamingConfig {
    /// Validates streaming ring, small-texture slab, and readback cap bounds before GPU allocation.
    pub fn validate(&self) -> Result<(), AlError> {
        if self.staging_ring_bytes == 0 || self.staging_ring_bytes > MAX_STREAMING_RING_BYTES {
            return Err(AlError::invalid_input(
                "rhi::vulkan_streaming",
                format!(
                    "staging_ring_bytes {} must be in 1..={MAX_STREAMING_RING_BYTES}",
                    self.staging_ring_bytes
                ),
            ));
        }
        if self.small_tex_slab_bytes < SMALL_TEX_BLOCK_BYTES
            || self.small_tex_slab_bytes > MAX_SMALL_TEX_SLAB_BYTES
        {
            return Err(AlError::invalid_input(
                "rhi::vulkan_streaming",
                format!(
                    "small_tex_slab_bytes {} must be in {SMALL_TEX_BLOCK_BYTES}..={MAX_SMALL_TEX_SLAB_BYTES}",
                    self.small_tex_slab_bytes
                ),
            ));
        }
        if self.per_frame_readback_cap_bytes == 0
            || self.per_frame_readback_cap_bytes > MAX_READBACK_CAP_BYTES
        {
            return Err(AlError::invalid_input(
                "rhi::vulkan_streaming",
                format!(
                    "per_frame_readback_cap_bytes {} must be in 1..={MAX_READBACK_CAP_BYTES}",
                    self.per_frame_readback_cap_bytes
                ),
            ));
        }
        Ok(())
    }
}

impl Default for VulkanStreamingConfig {
    fn default() -> Self {
        Self {
            staging_ring_bytes: 16 * 1024 * 1024,
            reuse_pool_base_cap_bytes: DEFAULT_REUSE_CACHE_CEILING_BYTES,
            small_tex_slab_bytes: 2 * 1024 * 1024,
            per_frame_readback_cap_bytes: DEFAULT_PER_FRAME_READBACK_CAP_BYTES,
        }
    }
}

/// Real `vkGetImageMemoryRequirements` observation from the active GPU driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VendorImageAlignmentInfo {
    pub observed_alignment_bytes: u64,
    pub effective_alignment_bytes: u64,
    pub sample_image_size_bytes: u64,
    pub sub_64kib_packing_supported: bool,
}

/// Real placed `DEVICE_LOCAL` buffer + `VkDeviceMemory` slab managed by the 32 MiB reuse pool.
#[derive(Debug)]
pub struct VulkanPlacedBlock {
    pub id: u64,
    pub buffer: VkBuffer,
    pub memory: VkDeviceMemory,
    pub size_bytes: u64,
    pub retired_fence: u64,
    pub reused: bool,
    lru_seq: u64,
}

/// Real `VkImage` sub-allocated inside a `2 MiB` `DEVICE_LOCAL` slab with vendor alignment guard.
#[derive(Debug, Clone, Copy)]
pub struct VulkanSmallTextureHandle {
    pub id: u64,
    pub image: VkImage,
    pub slab_id: u64,
    pub offset_in_slab: u64,
    pub aligned_bytes: u64,
    pub saved_alignment_bytes: u64,
    pub width: u32,
    pub height: u32,
}

/// Real `VkImage` backed by its own `64 KiB`-aligned individual `VkDeviceMemory` allocation
/// (used as baseline `A` in paired ABBA comparison against `VulkanSmallTextureHandle`).
#[derive(Debug, Clone, Copy)]
pub struct VulkanUnpooledTextureHandle {
    pub image: VkImage,
    pub memory: VkDeviceMemory,
    pub allocated_bytes: u64,
    pub width: u32,
    pub height: u32,
}

/// Snapshot of `VulkanStreamingEngine` runtime counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VulkanStreamingStats {
    pub timeline_fence_submitted: u64,
    pub timeline_fence_completed: u64,
    pub has_distinct_async_transfer_queue: bool,
    pub upload_ring_rebar: bool,
    pub readback_is_host_cached: bool,
    pub async_upload_ops: u64,
    pub async_upload_bytes: u64,
    pub small_tex_count: u64,
    pub small_tex_slabs_active: usize,
    pub small_tex_saved_alignment_bytes: u64,
    pub observed_vendor_alignment_bytes: u64,
    pub effective_small_tex_alignment_bytes: u64,
    pub reuse_pool_cap_bytes: u64,
    pub reuse_pool_cached_bytes: u64,
    pub reuse_pool_cached_blocks: usize,
    pub reuse_pool_hits: u64,
    pub reuse_pool_misses: u64,
    pub reuse_pool_evictions: u64,
    pub readback_bytes_total: u64,
    pub readback_cap_hits: u64,
}

struct SmallTexDeviceSlab {
    slab_id: u64,
    memory: VkDeviceMemory,
    size_bytes: u64,
    /// Allocation bitmap at `4 KiB` granularity (512 bits for a 2 MiB slab).
    occupied: Vec<bool>,
    used_blocks: usize,
}

impl SmallTexDeviceSlab {
    fn new(slab_id: u64, memory: VkDeviceMemory, size_bytes: u64) -> Self {
        let block_count = (size_bytes / SMALL_TEX_BLOCK_BYTES).max(1) as usize;
        Self {
            slab_id,
            memory,
            size_bytes,
            occupied: vec![false; block_count],
            used_blocks: 0,
        }
    }

    fn free_blocks_count(&self) -> usize {
        self.occupied.len().saturating_sub(self.used_blocks)
    }

    /// Finds the aligned `(start_block, run_len)` inside the tightest contiguous free run.
    fn find_best_aligned_run(
        &self,
        aligned_bytes: u64,
        align_bytes: u64,
    ) -> Option<(usize, usize)> {
        let align_blocks =
            (align_bytes.max(SMALL_TEX_BLOCK_BYTES) / SMALL_TEX_BLOCK_BYTES).max(1) as usize;
        let blocks_needed =
            (aligned_bytes.max(SMALL_TEX_BLOCK_BYTES) / SMALL_TEX_BLOCK_BYTES) as usize;
        if blocks_needed == 0 || blocks_needed > self.free_blocks_count() {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        let mut idx = 0usize;
        let total = self.occupied.len();
        while idx < total {
            if self.occupied[idx] {
                idx += 1;
                continue;
            }
            let run_start = idx;
            while idx < total && !self.occupied[idx] {
                idx += 1;
            }
            let run_end = idx;
            let run_len = run_end - run_start;
            if run_len < blocks_needed {
                continue;
            }
            let rem = run_start % align_blocks;
            let Some(aligned_start) = (if rem == 0 {
                Some(run_start)
            } else {
                run_start.checked_add(align_blocks - rem)
            }) else {
                continue;
            };
            if aligned_start
                .checked_add(blocks_needed)
                .is_some_and(|end| end <= run_end)
                && best.map_or(true, |(_, best_len)| run_len < best_len)
            {
                best = Some((aligned_start, run_len));
                if run_len == blocks_needed {
                    break;
                }
            }
        }
        best
    }

    fn alloc_blocks_at(&mut self, start_block: usize, aligned_bytes: u64) -> u64 {
        let blocks_needed =
            (aligned_bytes.max(SMALL_TEX_BLOCK_BYTES) / SMALL_TEX_BLOCK_BYTES) as usize;
        for slot in &mut self.occupied[start_block..start_block + blocks_needed] {
            *slot = true;
        }
        self.used_blocks = self.used_blocks.saturating_add(blocks_needed);
        (start_block as u64) * SMALL_TEX_BLOCK_BYTES
    }

    fn try_alloc_aligned(&mut self, aligned_bytes: u64, align_bytes: u64) -> Option<u64> {
        let (start, _) = self.find_best_aligned_run(aligned_bytes, align_bytes)?;
        Some(self.alloc_blocks_at(start, aligned_bytes))
    }

    fn free_range(&mut self, offset: u64, aligned_bytes: u64) {
        let start = (offset / SMALL_TEX_BLOCK_BYTES) as usize;
        if start >= self.occupied.len() {
            return;
        }
        let count = (aligned_bytes / SMALL_TEX_BLOCK_BYTES).max(1) as usize;
        let end = start.saturating_add(count).min(self.occupied.len());
        for slot in &mut self.occupied[start..end] {
            if *slot {
                *slot = false;
                self.used_blocks = self.used_blocks.saturating_sub(1);
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.used_blocks == 0
    }
}

struct LiveSmallTexture {
    handle: VulkanSmallTextureHandle,
    upload_fence: u64,
}

struct StagingInFlightSpan {
    start: u64,
    end: u64,
    fence: u64,
}

struct CmdSlot {
    cmd: VkCommandBuffer,
    fence: u64,
}

/// Live Vulkan 1.3/1.4 async transfer queue streaming & directional GPU pool engine.
pub struct VulkanStreamingEngine<'dev> {
    device: &'dev VulkanDevice,
    config: VulkanStreamingConfig,
    transfer_pool: VkCommandPool,
    timeline_sem: VkSemaphore,
    next_fence_val: u64,
    cmd_slots: Vec<CmdSlot>,

    // Directional Upload staging ring (CPU write-only, WC/ReBAR)
    upload_buf: VkBuffer,
    upload_mem: VkDeviceMemory,
    upload_ptr: *mut u8,
    upload_ring_cursor: u64,
    upload_ring_rebar: bool,
    upload_in_flight: VecDeque<StagingInFlightSpan>,
    async_upload_ops: u64,
    async_upload_bytes: u64,

    // Directional Readback buffer (HOST_VISIBLE | HOST_COHERENT | HOST_CACHED, never WC ReBAR)
    readback_buf: VkBuffer,
    readback_mem: VkDeviceMemory,
    readback_ptr: *mut u8,
    readback_is_host_cached: bool,
    frame_readback_bytes: u64,
    readback_bytes_total: u64,
    readback_cap_hits: u64,

    // 32 MiB bounded placed-resource reuse pool (real VkDeviceMemory slabs)
    next_block_id: u64,
    next_lru_seq: u64,
    effective_reuse_cap_bytes: u64,
    cached_reuse_bytes: u64,
    reuse_pool: VecDeque<VulkanPlacedBlock>,
    reuse_hits: u64,
    reuse_misses: u64,
    reuse_evictions: u64,

    // 4 KiB small-texture sub-allocator with vendor alignment guard
    vendor_align: VendorImageAlignmentInfo,
    next_small_tex_id: u64,
    next_slab_id: u64,
    small_slabs: Vec<SmallTexDeviceSlab>,
    live_small_textures: BTreeMap<u64, LiveSmallTexture>,
    small_tex_count: u64,
    small_tex_saved_alignment_bytes: u64,
}

impl<'dev> VulkanStreamingEngine<'dev> {
    /// Initializes async transfer command pool, `VK_SEMAPHORE_TYPE_TIMELINE` semaphore,
    /// directional Upload staging ring, `4 MiB` `HOST_CACHED` readback buffer, and
    /// probes real GPU `vkGetImageMemoryRequirements` vendor alignment.
    pub fn new(
        device: &'dev VulkanDevice,
        config: VulkanStreamingConfig,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Self, AlError> {
        config.validate()?;
        let vk_dev = device.vk_device();
        let fns = device.device_fns();

        // 1. Dedicated transfer queue command pool
        let pool_info = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: device.transfer_queue_family(),
        };
        let mut transfer_pool: VkCommandPool = VK_NULL_HANDLE;
        let res = unsafe {
            (fns.create_command_pool)(vk_dev, &pool_info, ptr::null(), &mut transfer_pool)
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkCreateCommandPool(transfer) failed: {res}"),
            ));
        }

        // 2. Timeline semaphore (VK_SEMAPHORE_TYPE_TIMELINE)
        let type_info = VkSemaphoreTypeCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            p_next: ptr::null(),
            semaphore_type: VK_SEMAPHORE_TYPE_TIMELINE,
            initial_value: 0,
        };
        let sem_info = VkSemaphoreCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            p_next: (&raw const type_info).cast(),
            flags: 0,
        };
        let mut timeline_sem: VkSemaphore = VK_NULL_HANDLE;
        let res =
            unsafe { (fns.create_semaphore)(vk_dev, &sem_info, ptr::null(), &mut timeline_sem) };
        if res != VK_SUCCESS {
            unsafe { (fns.destroy_command_pool)(vk_dev, transfer_pool, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkCreateSemaphore(timeline) failed: {res}"),
            ));
        }

        // 3. Directional Upload staging ring (prefer ReBAR DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT)
        let (upload_buf, upload_mem, upload_flags) = match create_buffer_with_memory_flags(
            device,
            config.staging_ring_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        ) {
            Ok(v) => v,
            Err(err) => {
                unsafe {
                    (fns.destroy_semaphore)(vk_dev, timeline_sem, ptr::null());
                    (fns.destroy_command_pool)(vk_dev, transfer_pool, ptr::null());
                }
                return Err(err);
            }
        };
        let upload_ring_rebar = (upload_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;

        let mut upload_ptr_void: *mut c_void = ptr::null_mut();
        let res = unsafe {
            (fns.map_memory)(
                vk_dev,
                upload_mem,
                0,
                config.staging_ring_bytes,
                0,
                &mut upload_ptr_void,
            )
        };
        if res != VK_SUCCESS || upload_ptr_void.is_null() {
            unsafe {
                (fns.destroy_buffer)(vk_dev, upload_buf, ptr::null());
                (fns.free_memory)(vk_dev, upload_mem, ptr::null());
                (fns.destroy_semaphore)(vk_dev, timeline_sem, ptr::null());
                (fns.destroy_command_pool)(vk_dev, transfer_pool, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkMapMemory(upload_ring) failed: {res}"),
            ));
        }

        // 4. Directional Readback buffer (HOST_VISIBLE | HOST_COHERENT | HOST_CACHED, never WC ReBAR)
        let (readback_buf, readback_mem, readback_flags) = match create_buffer_with_memory_flags(
            device,
            config.per_frame_readback_cap_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        ) {
            Ok(v) => v,
            Err(err) => {
                unsafe {
                    (fns.unmap_memory)(vk_dev, upload_mem);
                    (fns.destroy_buffer)(vk_dev, upload_buf, ptr::null());
                    (fns.free_memory)(vk_dev, upload_mem, ptr::null());
                    (fns.destroy_semaphore)(vk_dev, timeline_sem, ptr::null());
                    (fns.destroy_command_pool)(vk_dev, transfer_pool, ptr::null());
                }
                return Err(err);
            }
        };
        let readback_is_host_cached = (readback_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;

        let mut readback_ptr_void: *mut c_void = ptr::null_mut();
        let res = unsafe {
            (fns.map_memory)(
                vk_dev,
                readback_mem,
                0,
                config.per_frame_readback_cap_bytes,
                0,
                &mut readback_ptr_void,
            )
        };
        if res != VK_SUCCESS || readback_ptr_void.is_null() {
            unsafe {
                (fns.destroy_buffer)(vk_dev, readback_buf, ptr::null());
                (fns.free_memory)(vk_dev, readback_mem, ptr::null());
                (fns.unmap_memory)(vk_dev, upload_mem);
                (fns.destroy_buffer)(vk_dev, upload_buf, ptr::null());
                (fns.free_memory)(vk_dev, upload_mem, ptr::null());
                (fns.destroy_semaphore)(vk_dev, timeline_sem, ptr::null());
                (fns.destroy_command_pool)(vk_dev, transfer_pool, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkMapMemory(readback) failed: {res}"),
            ));
        }

        // 5. Probe real physical GPU image memory alignment requirements (vendor guard)
        let vendor_align = probe_vendor_image_alignment(device)?;

        if let Some(rec) = recorder {
            rec.record_memory_alloc(TelemetryMemoryClass::Upload, config.staging_ring_bytes);
            rec.record_memory_alloc(
                TelemetryMemoryClass::Readback,
                config.per_frame_readback_cap_bytes,
            );
            let mut fields = BTreeMap::new();
            fields.insert(
                "distinct_async_transfer_queue".to_owned(),
                TelemetryValue::Bool(device.has_distinct_async_transfer_queue()),
            );
            fields.insert(
                "upload_ring_rebar".to_owned(),
                TelemetryValue::Bool(upload_ring_rebar),
            );
            fields.insert(
                "readback_host_cached".to_owned(),
                TelemetryValue::Bool(readback_is_host_cached),
            );
            fields.insert(
                "observed_vendor_alignment_bytes".to_owned(),
                TelemetryValue::U64(vendor_align.observed_alignment_bytes),
            );
            fields.insert(
                "effective_small_tex_alignment_bytes".to_owned(),
                TelemetryValue::U64(vendor_align.effective_alignment_bytes),
            );
            fields.insert(
                "sub_64kib_packing_supported".to_owned(),
                TelemetryValue::Bool(vendor_align.sub_64kib_packing_supported),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "vulkan.streaming_init",
                None,
                format!(
                    "Vulkan async transfer streaming ready (distinct_xfer={}, rebar={}, host_cached={}, vendor_img_align={} B, effective_align={} B)",
                    device.has_distinct_async_transfer_queue(),
                    upload_ring_rebar,
                    readback_is_host_cached,
                    vendor_align.observed_alignment_bytes,
                    vendor_align.effective_alignment_bytes
                ),
                fields,
            );
        }

        Ok(Self {
            device,
            config,
            transfer_pool,
            timeline_sem,
            next_fence_val: 0,
            cmd_slots: Vec::new(),
            upload_buf,
            upload_mem,
            upload_ptr: upload_ptr_void.cast::<u8>(),
            upload_ring_cursor: 0,
            upload_ring_rebar,
            upload_in_flight: VecDeque::new(),
            async_upload_ops: 0,
            async_upload_bytes: 0,
            readback_buf,
            readback_mem,
            readback_ptr: readback_ptr_void.cast::<u8>(),
            readback_is_host_cached,
            frame_readback_bytes: 0,
            readback_bytes_total: 0,
            readback_cap_hits: 0,
            next_block_id: 1,
            next_lru_seq: 1,
            effective_reuse_cap_bytes: config.reuse_pool_base_cap_bytes,
            cached_reuse_bytes: 0,
            reuse_pool: VecDeque::new(),
            reuse_hits: 0,
            reuse_misses: 0,
            reuse_evictions: 0,
            vendor_align,
            next_small_tex_id: 1,
            next_slab_id: 1,
            small_slabs: Vec::new(),
            live_small_textures: BTreeMap::new(),
            small_tex_count: 0,
            small_tex_saved_alignment_bytes: 0,
        })
    }

    #[must_use]
    pub const fn vendor_image_alignment(&self) -> VendorImageAlignmentInfo {
        self.vendor_align
    }

    #[must_use]
    pub const fn last_submitted_fence(&self) -> u64 {
        self.next_fence_val
    }

    /// Queries the live GPU timeline semaphore counter via `vkGetSemaphoreCounterValue`.
    pub fn completed_fence(&self) -> Result<u64, AlError> {
        let mut val = 0u64;
        let res = unsafe {
            (self.device.device_fns().get_semaphore_counter_value)(
                self.device.vk_device(),
                self.timeline_sem,
                &mut val,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkGetSemaphoreCounterValue failed: {res}"),
            ));
        }
        Ok(val)
    }

    /// Waits for the async transfer timeline semaphore to reach `target_val`.
    pub fn wait_fence(&self, target_val: u64) -> Result<(), AlError> {
        if target_val == 0 {
            return Ok(());
        }
        let wait_info = VkSemaphoreWaitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            p_next: ptr::null(),
            flags: 0,
            semaphore_count: 1,
            p_semaphores: &self.timeline_sem,
            p_values: &target_val,
        };
        let res = unsafe {
            (self.device.device_fns().wait_semaphores)(
                self.device.vk_device(),
                &wait_info,
                u64::MAX,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkWaitSemaphores({target_val}) failed: {res}"),
            ));
        }
        Ok(())
    }

    /// Resets per-frame `HOST_CACHED` readback accounting at the start of a frame/tick.
    pub fn begin_frame(&mut self) {
        self.frame_readback_bytes = 0;
    }

    /// Acquires a placed `DEVICE_LOCAL` buffer, reusing an idle `VkDeviceMemory` block ONLY if
    /// `vkGetSemaphoreCounterValue >= block.retired_fence`.
    pub fn acquire_placed_buffer(
        &mut self,
        size_bytes: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<VulkanPlacedBlock, AlError> {
        if size_bytes == 0 {
            return Err(AlError::invalid_input(
                "rhi::vulkan_streaming",
                "placed buffer size_bytes must be > 0",
            ));
        }
        let completed = self.completed_fence()?;
        let hit_pos = self
            .reuse_pool
            .iter()
            .enumerate()
            .filter(|(_, b)| b.size_bytes == size_bytes && completed >= b.retired_fence)
            .max_by_key(|(_, b)| b.lru_seq)
            .map(|(idx, _)| idx);

        if let Some(pos) = hit_pos {
            let mut block = self.reuse_pool.remove(pos).expect("valid reuse index");
            self.cached_reuse_bytes = self.cached_reuse_bytes.saturating_sub(block.size_bytes);
            self.reuse_hits = self.reuse_hits.saturating_add(1);
            block.reused = true;
            if let Some(rec) = recorder {
                rec.record_pool_reuse(0, 0, 1, 0);
            }
            return Ok(block);
        }

        let (buffer, memory, _) = create_buffer_with_memory_flags(
            self.device,
            size_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        let id = self.next_block_id;
        self.next_block_id += 1;
        self.reuse_misses = self.reuse_misses.saturating_add(1);
        if let Some(rec) = recorder {
            rec.record_memory_alloc(TelemetryMemoryClass::DeviceLocal, size_bytes);
            rec.record_pool_reuse(0, 0, 0, 1);
        }

        Ok(VulkanPlacedBlock {
            id,
            buffer,
            memory,
            size_bytes,
            retired_fence: 0,
            reused: false,
            lru_seq: 0,
        })
    }

    /// Retires a placed `DEVICE_LOCAL` block into the `32 MiB` bounded reuse pool gated by
    /// timeline `fence_val`, then trims any excess fence-completed blocks.
    pub fn retire_placed_buffer(
        &mut self,
        mut block: VulkanPlacedBlock,
        fence_val: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(), AlError> {
        let lru = self.next_lru_seq;
        self.next_lru_seq += 1;
        block.retired_fence = fence_val;
        block.lru_seq = lru;
        self.cached_reuse_bytes = self.cached_reuse_bytes.saturating_add(block.size_bytes);
        self.reuse_pool.push_back(block);
        self.trim_reuse_pool(recorder)?;
        Ok(())
    }

    /// Updates the effective reuse pool cap smoothly from `AdaptiveVramController` actuators
    /// and live `VK_EXT_memory_budget` headroom, freeing idle `VkDeviceMemory` slabs when
    /// pressure rises and recovering symmetrically to full `32 MiB` when pressure subsides.
    pub fn apply_adaptive_actuators(
        &mut self,
        actuators: &BudgetActuators,
        budget: &MemoryBudgetSnapshot,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, AlError> {
        let Some(new_cap) = compute_adaptive_reuse_cap_bytes(
            self.config.reuse_pool_base_cap_bytes,
            actuators,
            budget,
        ) else {
            // Spurious zero-budget snapshot: leave current reuse cap untouched.
            return Ok(0);
        };

        self.effective_reuse_cap_bytes = new_cap;

        self.trim_reuse_pool(recorder)
    }

    fn trim_reuse_pool(&mut self, recorder: Option<&FlightRecorder>) -> Result<u64, AlError> {
        if self.cached_reuse_bytes <= self.effective_reuse_cap_bytes {
            return Ok(0);
        }
        let completed = self.completed_fence()?;
        let mut evicted_blocks = 0u64;
        let mut evicted_bytes = 0u64;

        while self.cached_reuse_bytes > self.effective_reuse_cap_bytes {
            let candidate_pos = self
                .reuse_pool
                .iter()
                .enumerate()
                .filter(|(_, b)| completed >= b.retired_fence)
                .min_by_key(|(_, b)| b.lru_seq)
                .map(|(idx, _)| idx);

            let Some(pos) = candidate_pos else {
                break;
            };
            let removed = self.reuse_pool.remove(pos).expect("valid index");
            let removed_size = removed.size_bytes;
            self.cached_reuse_bytes = self.cached_reuse_bytes.saturating_sub(removed_size);
            self.reuse_evictions = self.reuse_evictions.saturating_add(1);
            evicted_blocks += 1;
            evicted_bytes = evicted_bytes.saturating_add(removed_size);
            self.destroy_placed_block(removed);
            if let Some(rec) = recorder {
                rec.record_memory_free(TelemetryMemoryClass::DeviceLocal, removed_size);
            }
        }

        if evicted_blocks > 0 {
            if let Some(rec) = recorder {
                let mut fields = BTreeMap::new();
                fields.insert(
                    "evicted_blocks".to_owned(),
                    TelemetryValue::U64(evicted_blocks),
                );
                fields.insert(
                    "evicted_bytes".to_owned(),
                    TelemetryValue::U64(evicted_bytes),
                );
                fields.insert(
                    "effective_cap_bytes".to_owned(),
                    TelemetryValue::U64(self.effective_reuse_cap_bytes),
                );
                rec.emit_event(
                    SubsystemDomain::Memory,
                    "vulkan.reuse_pool_trim",
                    None,
                    format!(
                        "Freed {evicted_blocks} idle VkDeviceMemory reuse slab(s) ({evicted_bytes} B) under pressure (cap={} B)",
                        self.effective_reuse_cap_bytes
                    ),
                    fields,
                );
            }
        }
        Ok(evicted_bytes)
    }

    fn destroy_placed_block(&self, block: VulkanPlacedBlock) {
        let vk_dev = self.device.vk_device();
        let fns = self.device.device_fns();
        unsafe {
            (fns.destroy_buffer)(vk_dev, block.buffer, ptr::null());
            (fns.free_memory)(vk_dev, block.memory, ptr::null());
        }
    }

    /// Destroys a live placed block directly (bypassing the reuse pool).
    pub fn destroy_placed_block_now(
        &self,
        block: VulkanPlacedBlock,
        recorder: Option<&FlightRecorder>,
    ) {
        let size = block.size_bytes;
        self.destroy_placed_block(block);
        if let Some(rec) = recorder {
            rec.record_memory_free(TelemetryMemoryClass::DeviceLocal, size);
        }
    }

    /// Uploads `data` asynchronously into `dst` via `vkCmdCopyBuffer` on the async transfer queue,
    /// returning the monotonic timeline semaphore fence value signaled on GPU completion.
    pub fn upload_buffer_async(
        &mut self,
        dst: &VulkanPlacedBlock,
        dst_offset: u64,
        data: &[u8],
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, AlError> {
        let byte_len = data.len() as u64;
        if byte_len == 0
            || dst_offset
                .checked_add(byte_len)
                .map_or(true, |end| end > dst.size_bytes)
        {
            return Err(AlError::invalid_input(
                "rhi::vulkan_streaming",
                "async buffer upload out of destination bounds",
            ));
        }

        let staging_offset = self.stage_upload_bytes(data)?;
        let cmd = self.alloc_transfer_cmd()?;
        let copy_region: [u64; 3] = [staging_offset, dst_offset, byte_len];
        unsafe {
            (self.device.device_fns().cmd_copy_buffer)(
                cmd,
                self.upload_buf,
                dst.buffer,
                1,
                &copy_region,
            );
        }
        let fence_val = self.submit_transfer_cmd(cmd)?;
        self.upload_in_flight.push_back(StagingInFlightSpan {
            start: staging_offset,
            end: staging_offset + align_up(byte_len, 256),
            fence: fence_val,
        });
        self.async_upload_ops = self.async_upload_ops.saturating_add(1);
        self.async_upload_bytes = self.async_upload_bytes.saturating_add(byte_len);
        if let Some(rec) = recorder {
            rec.record_dma_transfer(byte_len, 0, false);
        }
        Ok(fence_val)
    }

    /// Sub-allocates a small 2D texture (`<= 64 KiB` nominal) inside a `2 MiB` `DEVICE_LOCAL`
    /// slab, respecting `max(4096, vkGetImageMemoryRequirements.alignment)` automatically, and
    /// uploads its pixels via `vkCmdCopyBufferToImage` on the async transfer queue.
    pub fn alloc_and_upload_small_texture(
        &mut self,
        width: u32,
        height: u32,
        rgba_pixels: &[u8],
        recorder: Option<&FlightRecorder>,
    ) -> Result<(VulkanSmallTextureHandle, u64), AlError> {
        let Some(expected_bytes) = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(4))
        else {
            return Err(AlError::invalid_input(
                "rhi::vulkan_streaming",
                "small texture dimensions overflow RGBA8 byte size",
            ));
        };
        if width == 0 || height == 0 || rgba_pixels.len() as u64 != expected_bytes {
            return Err(AlError::invalid_input(
                "rhi::vulkan_streaming",
                "small texture pixel slice does not match width*height*4",
            ));
        }

        let vk_dev = self.device.vk_device();
        let fns = self.device.device_fns();
        let graphics_qf = self.device.adapter_info().graphics_queue_family;
        let transfer_qf = self.device.transfer_queue_family();
        let concurrent_qfs = [graphics_qf, transfer_qf];
        let use_concurrent = graphics_qf != transfer_qf;
        let img_info = VkImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image_type: VK_IMAGE_TYPE_2D,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            extent: [width, height, 1],
            mip_levels: 1,
            array_layers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT,
            sharing_mode: if use_concurrent {
                VK_SHARING_MODE_CONCURRENT
            } else {
                VK_SHARING_MODE_EXCLUSIVE
            },
            queue_family_index_count: if use_concurrent { 2 } else { 0 },
            p_queue_family_indices: if use_concurrent {
                concurrent_qfs.as_ptr()
            } else {
                ptr::null()
            },
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut image: VkImage = VK_NULL_HANDLE;
        let res = unsafe { (fns.create_image)(vk_dev, &img_info, ptr::null(), &mut image) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkCreateImage(small_tex) failed: {res}"),
            ));
        }

        let mut req: VkMemoryRequirements = unsafe { zeroed() };
        unsafe { (fns.get_image_memory_requirements)(vk_dev, image, &mut req) };

        // Vendor alignment guard: never under-align relative to hardware requirement.
        let effective_align = SMALL_TEX_BLOCK_BYTES.max(req.alignment);
        let aligned_bytes = align_up(req.size.max(SMALL_TEX_BLOCK_BYTES), effective_align);
        if aligned_bytes > self.config.small_tex_slab_bytes {
            unsafe { (fns.destroy_image)(vk_dev, image, ptr::null()) };
            return Err(AlError::invalid_input(
                "rhi::vulkan_streaming",
                format!(
                    "image footprint {aligned_bytes} B exceeds small-texture slab size {}",
                    self.config.small_tex_slab_bytes
                ),
            ));
        }

        let mut best_placement: Option<(usize, usize, u64, usize, usize)> = None;
        for (idx, slab) in self.small_slabs.iter().enumerate() {
            if let Some((start_block, run_len)) =
                slab.find_best_aligned_run(aligned_bytes, effective_align)
            {
                let cand = (
                    slab.free_blocks_count(),
                    run_len,
                    slab.slab_id,
                    idx,
                    start_block,
                );
                if best_placement.map_or(true, |b| (cand.0, cand.1, cand.2) < (b.0, b.1, b.2)) {
                    best_placement = Some(cand);
                }
            }
        }
        let placement = best_placement.map(|(_, _, _, idx, start_block)| {
            let offset = self.small_slabs[idx].alloc_blocks_at(start_block, aligned_bytes);
            (idx, offset)
        });
        let (slab_idx, offset_in_slab) = match placement {
            Some(hit) => hit,
            None => {
                let Some((mem_type, _)) = self.device.find_memory_type_with_flags(
                    req.memory_type_bits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                ) else {
                    unsafe { (fns.destroy_image)(vk_dev, image, ptr::null()) };
                    return Err(AlError::new(
                        ErrorKind::Unsupported,
                        "rhi::vulkan_streaming",
                        "no DEVICE_LOCAL memory type for small texture slab",
                    ));
                };
                let alloc_info = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    allocation_size: self.config.small_tex_slab_bytes,
                    memory_type_index: mem_type,
                };
                let mut slab_mem: VkDeviceMemory = VK_NULL_HANDLE;
                let alloc_res = unsafe {
                    (fns.allocate_memory)(vk_dev, &alloc_info, ptr::null(), &mut slab_mem)
                };
                if alloc_res != VK_SUCCESS {
                    unsafe { (fns.destroy_image)(vk_dev, image, ptr::null()) };
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::vulkan_streaming",
                        format!("vkAllocateMemory(small_tex_slab) failed: {alloc_res}"),
                    ));
                }
                let slab_id = self.next_slab_id;
                self.next_slab_id += 1;
                let mut slab =
                    SmallTexDeviceSlab::new(slab_id, slab_mem, self.config.small_tex_slab_bytes);
                let offset = slab
                    .try_alloc_aligned(aligned_bytes, effective_align)
                    .expect("fresh small-tex slab fits aligned image");
                self.small_slabs.push(slab);
                if let Some(rec) = recorder {
                    rec.record_memory_alloc(
                        TelemetryMemoryClass::DeviceLocal,
                        self.config.small_tex_slab_bytes,
                    );
                }
                (self.small_slabs.len() - 1, offset)
            }
        };

        let slab_id = self.small_slabs[slab_idx].slab_id;
        let slab_mem = self.small_slabs[slab_idx].memory;
        let bind_res = unsafe { (fns.bind_image_memory)(vk_dev, image, slab_mem, offset_in_slab) };
        if bind_res != VK_SUCCESS {
            self.small_slabs[slab_idx].free_range(offset_in_slab, aligned_bytes);
            unsafe { (fns.destroy_image)(vk_dev, image, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkBindImageMemory(small_tex) failed: {bind_res}"),
            ));
        }

        let staging_offset = self.stage_upload_bytes(rgba_pixels)?;
        let cmd = self.alloc_transfer_cmd()?;
        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_dst = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: 0,
            dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image,
            subresource_range: range,
        };
        unsafe {
            (fns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &to_dst,
            );
        }

        let region = VkBufferImageCopy {
            buffer_offset: staging_offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: VkImageSubresourceLayers {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: [0, 0, 0],
            image_extent: [width, height, 1],
        };
        unsafe {
            (fns.cmd_copy_buffer_to_image)(
                cmd,
                self.upload_buf,
                image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &region,
            );
        }

        let to_src = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
            old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image,
            subresource_range: range,
        };
        unsafe {
            (fns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &to_src,
            );
        }

        let fence_val = self.submit_transfer_cmd(cmd)?;
        self.upload_in_flight.push_back(StagingInFlightSpan {
            start: staging_offset,
            end: staging_offset + align_up(expected_bytes, 256),
            fence: fence_val,
        });
        self.async_upload_ops = self.async_upload_ops.saturating_add(1);
        self.async_upload_bytes = self.async_upload_bytes.saturating_add(expected_bytes);

        let saved = STANDARD_TEXTURE_PLACEMENT_BYTES.saturating_sub(aligned_bytes);
        let id = self.next_small_tex_id;
        self.next_small_tex_id += 1;
        let handle = VulkanSmallTextureHandle {
            id,
            image,
            slab_id,
            offset_in_slab,
            aligned_bytes,
            saved_alignment_bytes: saved,
            width,
            height,
        };
        self.live_small_textures.insert(
            id,
            LiveSmallTexture {
                handle,
                upload_fence: fence_val,
            },
        );
        self.small_tex_count = self.small_tex_count.saturating_add(1);
        self.small_tex_saved_alignment_bytes =
            self.small_tex_saved_alignment_bytes.saturating_add(saved);

        if let Some(rec) = recorder {
            rec.record_dma_transfer(expected_bytes, 0, false);
            rec.record_pool_reuse(1, saved, 0, 0);
        }

        Ok((handle, fence_val))
    }

    /// Frees a pooled small texture after its upload timeline fence completes and retires empty slabs.
    pub fn free_small_texture(
        &mut self,
        id: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(), AlError> {
        let entry = self.live_small_textures.remove(&id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::vulkan_streaming",
                format!("unknown small texture id {id}"),
            )
        })?;
        let completed = self.completed_fence()?;
        if completed < entry.upload_fence {
            self.wait_fence(entry.upload_fence)?;
        }

        let vk_dev = self.device.vk_device();
        let fns = self.device.device_fns();
        unsafe { (fns.destroy_image)(vk_dev, entry.handle.image, ptr::null()) };

        if let Some(pos) = self
            .small_slabs
            .iter()
            .position(|s| s.slab_id == entry.handle.slab_id)
        {
            self.small_slabs[pos]
                .free_range(entry.handle.offset_in_slab, entry.handle.aligned_bytes);
            if self.small_slabs[pos].is_empty() {
                let removed = self.small_slabs.remove(pos);
                unsafe { (fns.free_memory)(vk_dev, removed.memory, ptr::null()) };
                if let Some(rec) = recorder {
                    rec.record_memory_free(TelemetryMemoryClass::DeviceLocal, removed.size_bytes);
                }
            }
        }
        Ok(())
    }

    /// Allocates and uploads a small 2D texture using an individual `64 KiB`-aligned
    /// `VkDeviceMemory` allocation (unpooled baseline for paired ABBA comparison).
    pub fn alloc_and_upload_unpooled_texture(
        &mut self,
        width: u32,
        height: u32,
        rgba_pixels: &[u8],
    ) -> Result<(VulkanUnpooledTextureHandle, u64), AlError> {
        let Some(expected_bytes) = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(4))
        else {
            return Err(AlError::invalid_input(
                "rhi::vulkan_streaming",
                "unpooled texture dimensions overflow RGBA8 byte size",
            ));
        };
        if width == 0 || height == 0 || rgba_pixels.len() as u64 != expected_bytes {
            return Err(AlError::invalid_input(
                "rhi::vulkan_streaming",
                "unpooled texture pixel slice does not match width*height*4",
            ));
        }

        let vk_dev = self.device.vk_device();
        let fns = self.device.device_fns();
        let graphics_qf = self.device.adapter_info().graphics_queue_family;
        let transfer_qf = self.device.transfer_queue_family();
        let concurrent_qfs = [graphics_qf, transfer_qf];
        let use_concurrent = graphics_qf != transfer_qf;
        let img_info = VkImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image_type: VK_IMAGE_TYPE_2D,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            extent: [width, height, 1],
            mip_levels: 1,
            array_layers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT,
            sharing_mode: if use_concurrent {
                VK_SHARING_MODE_CONCURRENT
            } else {
                VK_SHARING_MODE_EXCLUSIVE
            },
            queue_family_index_count: if use_concurrent { 2 } else { 0 },
            p_queue_family_indices: if use_concurrent {
                concurrent_qfs.as_ptr()
            } else {
                ptr::null()
            },
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut image: VkImage = VK_NULL_HANDLE;
        let res = unsafe { (fns.create_image)(vk_dev, &img_info, ptr::null(), &mut image) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkCreateImage(unpooled) failed: {res}"),
            ));
        }

        let mut req: VkMemoryRequirements = unsafe { zeroed() };
        unsafe { (fns.get_image_memory_requirements)(vk_dev, image, &mut req) };
        let allocated_bytes = align_up(
            req.size.max(STANDARD_TEXTURE_PLACEMENT_BYTES),
            STANDARD_TEXTURE_PLACEMENT_BYTES,
        );
        let Some((mem_type, _)) = self.device.find_memory_type_with_flags(
            req.memory_type_bits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        ) else {
            unsafe { (fns.destroy_image)(vk_dev, image, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan_streaming",
                "no DEVICE_LOCAL memory type for unpooled texture",
            ));
        };

        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: allocated_bytes,
            memory_type_index: mem_type,
        };
        let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
        let alloc_res =
            unsafe { (fns.allocate_memory)(vk_dev, &alloc_info, ptr::null(), &mut memory) };
        if alloc_res != VK_SUCCESS {
            unsafe { (fns.destroy_image)(vk_dev, image, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkAllocateMemory(unpooled) failed: {alloc_res}"),
            ));
        }
        let bind_res = unsafe { (fns.bind_image_memory)(vk_dev, image, memory, 0) };
        if bind_res != VK_SUCCESS {
            unsafe {
                (fns.destroy_image)(vk_dev, image, ptr::null());
                (fns.free_memory)(vk_dev, memory, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkBindImageMemory(unpooled) failed: {bind_res}"),
            ));
        }

        let staging_offset = self.stage_upload_bytes(rgba_pixels)?;
        let cmd = self.alloc_transfer_cmd()?;
        let range = VkImageSubresourceRange {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_dst = VkImageMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: 0,
            dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            image,
            subresource_range: range,
        };
        unsafe {
            (fns.cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                1,
                &to_dst,
            );
        }
        let region = VkBufferImageCopy {
            buffer_offset: staging_offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: VkImageSubresourceLayers {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: [0, 0, 0],
            image_extent: [width, height, 1],
        };
        unsafe {
            (fns.cmd_copy_buffer_to_image)(
                cmd,
                self.upload_buf,
                image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                &region,
            );
        }
        let fence_val = self.submit_transfer_cmd(cmd)?;
        self.upload_in_flight.push_back(StagingInFlightSpan {
            start: staging_offset,
            end: staging_offset + align_up(expected_bytes, 256),
            fence: fence_val,
        });

        Ok((
            VulkanUnpooledTextureHandle {
                image,
                memory,
                allocated_bytes,
                width,
                height,
            },
            fence_val,
        ))
    }

    /// Frees an unpooled texture after waiting on its upload timeline fence.
    pub fn free_unpooled_texture(
        &self,
        handle: VulkanUnpooledTextureHandle,
        upload_fence: u64,
    ) -> Result<(), AlError> {
        let completed = self.completed_fence()?;
        if completed < upload_fence {
            self.wait_fence(upload_fence)?;
        }
        let vk_dev = self.device.vk_device();
        let fns = self.device.device_fns();
        unsafe {
            (fns.destroy_image)(vk_dev, handle.image, ptr::null());
            (fns.free_memory)(vk_dev, handle.memory, ptr::null());
        }
        Ok(())
    }

    /// Executes a `HOST_CACHED` readback strictly capped at `per_frame_readback_cap_bytes` (`4 MiB`).
    /// Requests exceeding the per-frame cap return `ErrorKind::BudgetExhausted` and increment
    /// `readback_cap_hits` without stalling the GPU.
    pub fn readback_buffer_capped(
        &mut self,
        src: &VulkanPlacedBlock,
        src_offset: u64,
        byte_len: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, AlError> {
        if byte_len == 0
            || src_offset
                .checked_add(byte_len)
                .map_or(true, |end| end > src.size_bytes)
        {
            return Err(AlError::invalid_input(
                "rhi::vulkan_streaming",
                "readback byte_len out of source buffer bounds",
            ));
        }

        let projected = self.frame_readback_bytes.checked_add(byte_len);
        if !matches!(projected, Some(p) if p <= self.config.per_frame_readback_cap_bytes) {
            let projected_disp = projected.unwrap_or(u64::MAX);
            self.readback_cap_hits = self.readback_cap_hits.saturating_add(1);
            if let Some(rec) = recorder {
                rec.record_dma_transfer(0, 0, true);
                let mut fields = BTreeMap::new();
                fields.insert("requested_bytes".to_owned(), TelemetryValue::U64(byte_len));
                fields.insert(
                    "frame_readback_bytes".to_owned(),
                    TelemetryValue::U64(self.frame_readback_bytes),
                );
                fields.insert(
                    "cap_bytes".to_owned(),
                    TelemetryValue::U64(self.config.per_frame_readback_cap_bytes),
                );
                rec.emit_event(
                    SubsystemDomain::Memory,
                    "dma.readback_capped",
                    None,
                    format!(
                        "Vulkan HOST_CACHED readback throttled: {byte_len} B exceeds 4 MiB per-frame cap ({}/{})",
                        self.frame_readback_bytes, self.config.per_frame_readback_cap_bytes
                    ),
                    fields,
                );
            }
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "rhi::vulkan_streaming",
                format!(
                    "per-frame HOST_CACHED readback cap exceeded ({projected_disp} > {})",
                    self.config.per_frame_readback_cap_bytes
                ),
            ));
        }
        let projected = projected.expect("checked_add succeeded");

        let cmd = self.alloc_transfer_cmd()?;
        let region: [u64; 3] = [src_offset, 0, byte_len];
        unsafe {
            (self.device.device_fns().cmd_copy_buffer)(
                cmd,
                src.buffer,
                self.readback_buf,
                1,
                &region,
            );
        }
        let to_host = VkBufferMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_HOST_READ_BIT,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            buffer: self.readback_buf,
            offset: 0,
            size: VK_WHOLE_SIZE,
        };
        unsafe {
            (self.device.device_fns().cmd_pipeline_barrier)(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                0,
                ptr::null(),
                1,
                &to_host,
                0,
                ptr::null(),
            );
        }

        let fence_val = self.submit_transfer_cmd(cmd)?;
        self.wait_fence(fence_val)?;

        self.frame_readback_bytes = projected;
        self.readback_bytes_total = self.readback_bytes_total.saturating_add(byte_len);
        if let Some(rec) = recorder {
            rec.record_dma_transfer(0, byte_len, false);
        }

        let bytes =
            unsafe { std::slice::from_raw_parts(self.readback_ptr, byte_len as usize) }.to_vec();
        Ok(bytes)
    }

    #[must_use]
    pub fn stats(&self) -> VulkanStreamingStats {
        VulkanStreamingStats {
            timeline_fence_submitted: self.next_fence_val,
            timeline_fence_completed: self.completed_fence().unwrap_or(0),
            has_distinct_async_transfer_queue: self.device.has_distinct_async_transfer_queue(),
            upload_ring_rebar: self.upload_ring_rebar,
            readback_is_host_cached: self.readback_is_host_cached,
            async_upload_ops: self.async_upload_ops,
            async_upload_bytes: self.async_upload_bytes,
            small_tex_count: self.small_tex_count,
            small_tex_slabs_active: self.small_slabs.len(),
            small_tex_saved_alignment_bytes: self.small_tex_saved_alignment_bytes,
            observed_vendor_alignment_bytes: self.vendor_align.observed_alignment_bytes,
            effective_small_tex_alignment_bytes: self.vendor_align.effective_alignment_bytes,
            reuse_pool_cap_bytes: self.effective_reuse_cap_bytes,
            reuse_pool_cached_bytes: self.cached_reuse_bytes,
            reuse_pool_cached_blocks: self.reuse_pool.len(),
            reuse_pool_hits: self.reuse_hits,
            reuse_pool_misses: self.reuse_misses,
            reuse_pool_evictions: self.reuse_evictions,
            readback_bytes_total: self.readback_bytes_total,
            readback_cap_hits: self.readback_cap_hits,
        }
    }

    fn stage_upload_bytes(&mut self, data: &[u8]) -> Result<u64, AlError> {
        let len = data.len() as u64;
        let aligned = align_up(len, 256);
        if aligned > self.config.staging_ring_bytes {
            return Err(AlError::invalid_input(
                "rhi::vulkan_streaming",
                "upload slice exceeds staging ring capacity",
            ));
        }

        if self.upload_ring_cursor.saturating_add(aligned) > self.config.staging_ring_bytes {
            self.upload_ring_cursor = 0;
        }
        let start = self.upload_ring_cursor;
        let end = start + aligned;
        self.upload_ring_cursor = end;

        // Reclaim completed staging spans; wait only if an in-flight GPU copy still overlaps [start, end).
        let mut completed = self.completed_fence()?;
        while let Some(front) = self.upload_in_flight.front() {
            if completed >= front.fence {
                self.upload_in_flight.pop_front();
            } else {
                break;
            }
        }
        let max_blocking_fence = self
            .upload_in_flight
            .iter()
            .filter(|s| s.start < end && start < s.end)
            .map(|s| s.fence)
            .max()
            .unwrap_or(0);
        if max_blocking_fence > completed {
            self.wait_fence(max_blocking_fence)?;
            completed = self.completed_fence()?;
            while let Some(front) = self.upload_in_flight.front() {
                if completed >= front.fence {
                    self.upload_in_flight.pop_front();
                } else {
                    break;
                }
            }
        }

        unsafe {
            ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.upload_ptr.add(start as usize),
                data.len(),
            );
        }
        Ok(start)
    }

    fn alloc_transfer_cmd(&mut self) -> Result<VkCommandBuffer, AlError> {
        let vk_dev = self.device.vk_device();
        let fns = self.device.device_fns();
        let completed = self.completed_fence()?;

        let cmd = if let Some(slot) = self.cmd_slots.iter_mut().find(|s| completed >= s.fence) {
            slot.fence = u64::MAX;
            slot.cmd
        } else {
            let alloc_info = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: ptr::null(),
                command_pool: self.transfer_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                command_buffer_count: 1,
            };
            let mut new_cmd: VkCommandBuffer = ptr::null_mut();
            let res = unsafe { (fns.allocate_command_buffers)(vk_dev, &alloc_info, &mut new_cmd) };
            if res != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::vulkan_streaming",
                    format!("vkAllocateCommandBuffers(transfer) failed: {res}"),
                ));
            }
            self.cmd_slots.push(CmdSlot {
                cmd: new_cmd,
                fence: u64::MAX,
            });
            new_cmd
        };

        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        let res = unsafe { (fns.begin_command_buffer)(cmd, &begin_info) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkBeginCommandBuffer(transfer) failed: {res}"),
            ));
        }
        Ok(cmd)
    }

    fn submit_transfer_cmd(&mut self, cmd: VkCommandBuffer) -> Result<u64, AlError> {
        let fns = self.device.device_fns();
        let res = unsafe { (fns.end_command_buffer)(cmd) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkEndCommandBuffer(transfer) failed: {res}"),
            ));
        }

        self.next_fence_val = self.next_fence_val.saturating_add(1);
        let signal_val = self.next_fence_val;

        let ts_info = VkTimelineSemaphoreSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_value_count: 0,
            p_wait_semaphore_values: ptr::null(),
            signal_semaphore_value_count: 1,
            p_signal_semaphore_values: &signal_val,
        };
        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: (&raw const ts_info).cast(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            signal_semaphore_count: 1,
            p_signal_semaphores: &self.timeline_sem,
        };

        let res = unsafe {
            (fns.queue_submit)(
                self.device.async_transfer_queue(),
                1,
                &submit,
                VK_NULL_HANDLE,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_streaming",
                format!("vkQueueSubmit(async_transfer) failed: {res}"),
            ));
        }

        if let Some(slot) = self.cmd_slots.iter_mut().find(|s| s.cmd == cmd) {
            slot.fence = signal_val;
        }
        Ok(signal_val)
    }
}

impl Drop for VulkanStreamingEngine<'_> {
    fn drop(&mut self) {
        if self.next_fence_val > 0 {
            let _ = self.wait_fence(self.next_fence_val);
        }
        let vk_dev = self.device.vk_device();
        let fns = self.device.device_fns();
        unsafe {
            for entry in self.live_small_textures.values() {
                (fns.destroy_image)(vk_dev, entry.handle.image, ptr::null());
            }
            for slab in &self.small_slabs {
                (fns.free_memory)(vk_dev, slab.memory, ptr::null());
            }
            while let Some(block) = self.reuse_pool.pop_front() {
                (fns.destroy_buffer)(vk_dev, block.buffer, ptr::null());
                (fns.free_memory)(vk_dev, block.memory, ptr::null());
            }
            (fns.unmap_memory)(vk_dev, self.readback_mem);
            (fns.destroy_buffer)(vk_dev, self.readback_buf, ptr::null());
            (fns.free_memory)(vk_dev, self.readback_mem, ptr::null());

            (fns.unmap_memory)(vk_dev, self.upload_mem);
            (fns.destroy_buffer)(vk_dev, self.upload_buf, ptr::null());
            (fns.free_memory)(vk_dev, self.upload_mem, ptr::null());

            (fns.destroy_semaphore)(vk_dev, self.timeline_sem, ptr::null());
            if self.transfer_pool != VK_NULL_HANDLE {
                (fns.destroy_command_pool)(vk_dev, self.transfer_pool, ptr::null());
            }
        }
    }
}

/// Independent secondary Vulkan `VkInstance` + `VkDevice` used during M3-G2 hardware
/// pressure verification to allocate real `DEVICE_LOCAL` VRAM chunks safely and cleanly.
pub struct ExternalVulkanPressure {
    instance: VkInstance,
    device: VkDevice,
    mem_type_index: u32,
    chunks: Vec<(VkDeviceMemory, u64)>,
    allocated_bytes: u64,
    instance_fns: InstanceFns,
    device_fns: DeviceFns,
    _loader: VulkanLoader,
}

impl ExternalVulkanPressure {
    /// Opens an independent secondary Vulkan device on the best hardware adapter.
    pub fn open_best_hardware() -> Result<Self, AlError> {
        let (loader, instance, instance_fns, _) = create_instance_and_fns()?;

        let mut count = 0u32;
        let res = unsafe {
            (instance_fns.enumerate_physical_devices)(instance, &mut count, ptr::null_mut())
        };
        if res != VK_SUCCESS || count == 0 {
            unsafe { (instance_fns.destroy_instance)(instance, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan_pressure",
                "no Vulkan physical devices available",
            ));
        }

        let mut phys_devs = vec![ptr::null_mut(); count as usize];
        let res = unsafe {
            (instance_fns.enumerate_physical_devices)(instance, &mut count, phys_devs.as_mut_ptr())
        };
        if res != VK_SUCCESS {
            unsafe { (instance_fns.destroy_instance)(instance, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_pressure",
                format!("vkEnumeratePhysicalDevices failed: {res}"),
            ));
        }

        let mut candidates = Vec::new();
        for (idx, &phys) in phys_devs[..count as usize].iter().enumerate() {
            if let Ok((info, dyn_ren, _)) = inspect_physical_device(&instance_fns, phys, idx) {
                candidates.push((phys, info, dyn_ren));
            }
        }
        let best_idx = candidates
            .iter()
            .enumerate()
            .max_by_key(|(_, (_, info, dyn_ren))| {
                (
                    u8::from(info.capabilities.meets_baseline() && *dyn_ren),
                    u8::from(info.is_discrete),
                    info.device_local_heap_bytes,
                )
            })
            .map(|(i, _)| i)
            .ok_or_else(|| {
                unsafe { (instance_fns.destroy_instance)(instance, ptr::null()) };
                AlError::new(
                    ErrorKind::Unsupported,
                    "rhi::vulkan_pressure",
                    "no compatible Vulkan device",
                )
            })?;
        let (physical_device, adapter_info, _) = candidates.swap_remove(best_idx);

        let priority = 1.0f32;
        let queue_info = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: adapter_info.graphics_queue_family,
            queue_count: 1,
            p_queue_priorities: &priority,
        };
        let mut vk13: VkPhysicalDeviceVulkan13Features = unsafe { zeroed() };
        vk13.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        let mut vk12: VkPhysicalDeviceVulkan12Features = unsafe { zeroed() };
        vk12.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vk12.p_next = (&raw mut vk13).cast();
        vk12.timeline_semaphore = VK_TRUE;

        let dev_info = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: (&raw const vk12).cast(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &queue_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: ptr::null(),
        };
        let mut device: VkDevice = ptr::null_mut();
        let res = unsafe {
            (instance_fns.create_device)(physical_device, &dev_info, ptr::null(), &mut device)
        };
        if res != VK_SUCCESS || device.is_null() {
            unsafe { (instance_fns.destroy_instance)(instance, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_pressure",
                format!("vkCreateDevice(secondary) failed: {res}"),
            ));
        }

        // SAFETY: this fresh secondary device is the only owned child, with default allocators.
        let device_fns = unsafe { DeviceFns::load(instance, &instance_fns, device) }?;

        // Probe a dummy DEVICE_LOCAL buffer to discover a valid DEVICE_LOCAL memory type index.
        let buf_info = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: 4096,
            usage: VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut dummy_buf: VkBuffer = VK_NULL_HANDLE;
        let res =
            unsafe { (device_fns.create_buffer)(device, &buf_info, ptr::null(), &mut dummy_buf) };
        if res != VK_SUCCESS {
            unsafe {
                (device_fns.destroy_device)(device, ptr::null());
                (instance_fns.destroy_instance)(instance, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan_pressure",
                format!("vkCreateBuffer(probe) failed: {res}"),
            ));
        }
        let mut req: VkMemoryRequirements = unsafe { zeroed() };
        unsafe { (device_fns.get_buffer_memory_requirements)(device, dummy_buf, &mut req) };
        unsafe { (device_fns.destroy_buffer)(device, dummy_buf, ptr::null()) };

        let Some(mem_type_index) =
            find_device_local_mem_type(&instance_fns, physical_device, req.memory_type_bits)
        else {
            unsafe {
                (device_fns.destroy_device)(device, ptr::null());
                (instance_fns.destroy_instance)(instance, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::Unsupported,
                "rhi::vulkan_pressure",
                "no DEVICE_LOCAL memory type for external pressure device",
            ));
        };

        Ok(Self {
            instance,
            device,
            mem_type_index,
            chunks: Vec::new(),
            allocated_bytes: 0,
            instance_fns,
            device_fns,
            _loader: loader,
        })
    }

    #[must_use]
    pub const fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    /// Steps allocated `DEVICE_LOCAL` VRAM toward `target_bytes`, strictly enforcing that
    /// live `VK_EXT_memory_budget` utilization stays below `max_total_util` (never > 0.90)
    /// and retains at least `min_headroom_bytes`.
    ///
    /// Scales the allocation step down to fit remaining safe headroom (16 MiB granularity)
    /// rather than stalling when a full `chunk_bytes` step would exceed the ceiling.
    pub fn step_toward_safe(
        &mut self,
        target_bytes: u64,
        chunk_bytes: u64,
        max_total_util: f64,
        min_headroom_bytes: u64,
        budget_probe: &dyn Fn() -> Result<MemoryBudgetSnapshot, AlError>,
    ) -> Result<u64, AlError> {
        let safe_max_util = if max_total_util.is_finite() {
            max_total_util.clamp(0.0, 0.89)
        } else {
            0.0
        };
        if safe_max_util <= 0.0 {
            return Ok(self.allocated_bytes);
        }
        if self.allocated_bytes < target_bytes {
            let snap = budget_probe()?;
            if snap.budget_bytes == 0 {
                return Ok(self.allocated_bytes);
            }
            let max_used_by_util = ((snap.budget_bytes as f64) * safe_max_util) as u64;
            let max_used_by_headroom = snap.budget_bytes.saturating_sub(min_headroom_bytes);
            let max_allowed_used = max_used_by_util.min(max_used_by_headroom);
            let available_step = max_allowed_used.saturating_sub(snap.used_bytes);
            let remaining_target = target_bytes.saturating_sub(self.allocated_bytes);
            let min_granularity = (16 * 1024 * 1024u64).min(chunk_bytes).max(1);
            let raw_step = chunk_bytes.min(remaining_target).min(available_step);
            let step = (raw_step / min_granularity) * min_granularity;
            if step >= min_granularity {
                let alloc_info = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    allocation_size: step,
                    memory_type_index: self.mem_type_index,
                };
                let mut mem: VkDeviceMemory = VK_NULL_HANDLE;
                let res = unsafe {
                    (self.device_fns.allocate_memory)(
                        self.device,
                        &alloc_info,
                        ptr::null(),
                        &mut mem,
                    )
                };
                if res == VK_SUCCESS {
                    self.chunks.push((mem, step));
                    self.allocated_bytes = self.allocated_bytes.saturating_add(step);
                }
            }
        }
        Ok(self.allocated_bytes)
    }

    /// Closed-loop pressure step driven directly by live `VK_EXT_memory_budget`
    /// utilization rather than a fixed byte target.
    ///
    /// Stops once live utilization reaches `target_util` and strictly enforces
    /// `max_total_util` (capped <= 0.89) and `min_headroom_ratio` against the live
    /// budget, so escalation works identically whether the driver accounts for
    /// secondary-device allocations by increasing `heapUsage` (WDDM) or decreasing
    /// `heapBudget` (separate-FD DRM/RADV).
    pub fn step_toward_utilization(
        &mut self,
        target_util: f64,
        chunk_bytes: u64,
        max_total_util: f64,
        min_headroom_ratio: f64,
        budget_probe: &dyn Fn() -> Result<MemoryBudgetSnapshot, AlError>,
    ) -> Result<u64, AlError> {
        let safe_max_util = if max_total_util.is_finite() {
            max_total_util.clamp(0.0, 0.89)
        } else {
            0.0
        };
        let safe_target_util = if target_util.is_finite() {
            target_util.clamp(0.0, safe_max_util)
        } else {
            0.0
        };
        if safe_target_util <= 0.0 {
            return Ok(self.allocated_bytes);
        }
        let snap = budget_probe()?;
        if !snap.is_valid() {
            return Ok(self.allocated_bytes);
        }
        let cur_util = f64::from(snap.utilization_ratio());
        if cur_util >= safe_target_util {
            return Ok(self.allocated_bytes);
        }
        let clamped_headroom_ratio = if min_headroom_ratio.is_finite() {
            min_headroom_ratio.clamp(0.05, 0.50)
        } else {
            0.10
        };
        let min_headroom_bytes = ((snap.budget_bytes as f64) * clamped_headroom_ratio) as u64;
        let max_used_by_util = ((snap.budget_bytes as f64) * safe_max_util) as u64;
        let max_used_by_headroom = snap.budget_bytes.saturating_sub(min_headroom_bytes);
        let max_allowed_used = max_used_by_util.min(max_used_by_headroom);
        let available_step = max_allowed_used.saturating_sub(snap.used_bytes);
        let min_granularity = (16 * 1024 * 1024u64).min(chunk_bytes).max(1);
        let raw_step = chunk_bytes.min(available_step);
        let step = (raw_step / min_granularity) * min_granularity;
        if step >= min_granularity {
            let alloc_info = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: ptr::null(),
                allocation_size: step,
                memory_type_index: self.mem_type_index,
            };
            let mut mem: VkDeviceMemory = VK_NULL_HANDLE;
            let res = unsafe {
                (self.device_fns.allocate_memory)(self.device, &alloc_info, ptr::null(), &mut mem)
            };
            if res == VK_SUCCESS {
                self.chunks.push((mem, step));
                self.allocated_bytes = self.allocated_bytes.saturating_add(step);
            }
        }
        Ok(self.allocated_bytes)
    }

    /// Releases all secondary `DEVICE_LOCAL` allocations back to the driver.
    pub fn release_all(&mut self) {
        unsafe {
            let _ = (self.device_fns.device_wait_idle)(self.device);
        }
        for (mem, _) in self.chunks.drain(..) {
            unsafe { (self.device_fns.free_memory)(self.device, mem, ptr::null()) };
        }
        unsafe {
            let _ = (self.device_fns.device_wait_idle)(self.device);
        }
        self.allocated_bytes = 0;
    }
}

impl Drop for ExternalVulkanPressure {
    fn drop(&mut self) {
        self.release_all();
        unsafe {
            let _ = (self.device_fns.device_wait_idle)(self.device);
            (self.device_fns.destroy_device)(self.device, ptr::null());
            (self.instance_fns.destroy_instance)(self.instance, ptr::null());
        }
    }
}

fn find_device_local_mem_type(
    instance_fns: &InstanceFns,
    phys: VkPhysicalDevice,
    type_filter: u32,
) -> Option<u32> {
    use crate::vulkan::{
        VkPhysicalDeviceMemoryProperties2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
    };
    let mut mem_props2: VkPhysicalDeviceMemoryProperties2 = unsafe { zeroed() };
    mem_props2.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    unsafe { (instance_fns.get_physical_device_memory_properties2)(phys, &mut mem_props2) };
    let count = (mem_props2.memory_properties.memory_type_count as usize).min(32);
    for (i, mt) in mem_props2.memory_properties.memory_types[..count]
        .iter()
        .enumerate()
    {
        if (type_filter & (1u32 << i)) != 0
            && (mt.property_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
        {
            return Some(i as u32);
        }
    }
    None
}

fn create_buffer_with_memory_flags(
    device: &VulkanDevice,
    size: u64,
    usage: VkFlags,
    preferred_mem: VkFlags,
    required_mem: VkFlags,
) -> Result<(VkBuffer, VkDeviceMemory, VkFlags), AlError> {
    let vk_dev = device.vk_device();
    let fns = device.device_fns();
    let buf_info = VkBufferCreateInfo {
        s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        size,
        usage,
        sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
        queue_family_index_count: 0,
        p_queue_family_indices: ptr::null(),
    };
    let mut buffer: VkBuffer = VK_NULL_HANDLE;
    let res = unsafe { (fns.create_buffer)(vk_dev, &buf_info, ptr::null(), &mut buffer) };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan_streaming",
            format!("vkCreateBuffer failed: {res}"),
        ));
    }

    let mut req: VkMemoryRequirements = unsafe { zeroed() };
    unsafe { (fns.get_buffer_memory_requirements)(vk_dev, buffer, &mut req) };
    let Some((mem_type, actual_flags)) =
        device.find_memory_type_with_flags(req.memory_type_bits, preferred_mem, required_mem)
    else {
        unsafe { (fns.destroy_buffer)(vk_dev, buffer, ptr::null()) };
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::vulkan_streaming",
            "no suitable Vulkan memory type for streaming buffer",
        ));
    };

    let alloc_info = VkMemoryAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        p_next: ptr::null(),
        allocation_size: req.size,
        memory_type_index: mem_type,
    };
    let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
    let res = unsafe { (fns.allocate_memory)(vk_dev, &alloc_info, ptr::null(), &mut memory) };
    if res != VK_SUCCESS {
        unsafe { (fns.destroy_buffer)(vk_dev, buffer, ptr::null()) };
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan_streaming",
            format!("vkAllocateMemory failed: {res}"),
        ));
    }

    let res = unsafe { (fns.bind_buffer_memory)(vk_dev, buffer, memory, 0) };
    if res != VK_SUCCESS {
        unsafe {
            (fns.free_memory)(vk_dev, memory, ptr::null());
            (fns.destroy_buffer)(vk_dev, buffer, ptr::null());
        }
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan_streaming",
            format!("vkBindBufferMemory failed: {res}"),
        ));
    }
    Ok((buffer, memory, actual_flags))
}

pub(crate) fn probe_vendor_image_alignment(
    device: &VulkanDevice,
) -> Result<VendorImageAlignmentInfo, AlError> {
    let vk_dev = device.vk_device();
    let fns = device.device_fns();
    let img_info = VkImageCreateInfo {
        s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        image_type: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: [32, 32, 1],
        mip_levels: 1,
        array_layers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_OPTIMAL,
        usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
        queue_family_index_count: 0,
        p_queue_family_indices: ptr::null(),
        initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut probe_img: VkImage = VK_NULL_HANDLE;
    let res = unsafe { (fns.create_image)(vk_dev, &img_info, ptr::null(), &mut probe_img) };
    if res != VK_SUCCESS {
        return Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan_streaming",
            format!("vkCreateImage(align_probe) failed: {res}"),
        ));
    }
    let mut req: VkMemoryRequirements = unsafe { zeroed() };
    unsafe { (fns.get_image_memory_requirements)(vk_dev, probe_img, &mut req) };
    unsafe { (fns.destroy_image)(vk_dev, probe_img, ptr::null()) };

    let effective_alignment_bytes = SMALL_TEX_BLOCK_BYTES.max(req.alignment);
    Ok(VendorImageAlignmentInfo {
        observed_alignment_bytes: req.alignment,
        effective_alignment_bytes,
        sample_image_size_bytes: req.size,
        sub_64kib_packing_supported: effective_alignment_bytes < STANDARD_TEXTURE_PLACEMENT_BYTES,
    })
}

#[inline]
const fn align_up(value: u64, align: u64) -> u64 {
    if align <= 1 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value.saturating_add(align - rem)
    }
}

/// Computes the bounded effective reuse-pool cap in bytes from `AdaptiveVramController`
/// actuators and a live `MemoryBudgetSnapshot`, returning `None` for invalid/zero budgets.
///
/// Guards against `NaN`/`Inf` actuator or headroom inputs so a single bad telemetry sample
/// cannot collapse the reuse pool to zero.
#[must_use]
pub fn compute_adaptive_reuse_cap_bytes(
    base_cap_bytes: u64,
    actuators: &BudgetActuators,
    budget: &MemoryBudgetSnapshot,
) -> Option<u64> {
    if !budget.is_valid() {
        return None;
    }
    let combined = if budget.is_oversubscribed() {
        0.0
    } else {
        let headroom_ratio = f64::from(budget.headroom_ratio());
        let headroom_scale = smoothstep(0.05, 0.25, headroom_ratio);
        let throttle = if actuators.throttle_factor.is_finite() {
            f64::from(actuators.throttle_factor).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let clamp_ratio = if actuators.reported_budget_clamp_ratio.is_finite() {
            f64::from(actuators.reported_budget_clamp_ratio).clamp(0.10, 1.0)
        } else {
            1.0
        };
        let pressure_scale = (1.0 - throttle * 0.85).clamp(0.10, 1.0);
        let product = headroom_scale * pressure_scale * clamp_ratio;
        if product.is_finite() {
            product.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let scaled = ((base_cap_bytes as f64) * combined).round();
    if scaled.is_finite() && scaled >= 0.0 {
        Some((scaled as u64).min(base_cap_bytes))
    } else {
        Some(0)
    }
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    if !x.is_finite() || !edge0.is_finite() || !edge1.is_finite() {
        return 0.0;
    }
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VulkanDevice;

    #[test]
    fn streaming_config_defaults_match_charter_invariants() {
        let cfg = VulkanStreamingConfig::default();
        assert_eq!(cfg.reuse_pool_base_cap_bytes, 32 * 1024 * 1024);
        assert_eq!(cfg.per_frame_readback_cap_bytes, 4 * 1024 * 1024);
        assert_eq!(cfg.small_tex_slab_bytes, 2 * 1024 * 1024);
        assert!(cfg.staging_ring_bytes >= 4 * 1024 * 1024);
    }

    #[test]
    fn small_tex_device_slab_respects_vendor_alignment_guard() {
        let mut slab = SmallTexDeviceSlab::new(1, 0, 2 * 1024 * 1024);
        // 4 KiB alignment packing
        let off1 = slab.try_alloc_aligned(4096, 4096).unwrap();
        let off2 = slab.try_alloc_aligned(8192, 4096).unwrap();
        assert_eq!(off1, 0);
        assert_eq!(off2, 4096);

        // Vendor requiring 16 KiB alignment automatically aligns offset to 16 KiB boundary
        let off3 = slab.try_alloc_aligned(16384, 16384).unwrap();
        assert_eq!(off3 % 16384, 0);
        assert!(off3 >= 12288);

        slab.free_range(off1, 4096);
        slab.free_range(off2, 8192);
        slab.free_range(off3, 16384);
        assert!(slab.is_empty());

        // Regression (Entry #889): out-of-bounds offset and extreme alignment must never panic.
        slab.free_range(u64::MAX, 4096);
        slab.free_range(4 * 1024 * 1024, 4096);
        let pin = slab.try_alloc_aligned(4096, 4096).unwrap();
        assert!(slab.try_alloc_aligned(4096, u64::MAX).is_none());
        assert!(slab.try_alloc_aligned(u64::MAX, 4096).is_none());
        slab.free_range(pin, 4096);
        assert!(slab.is_empty());
    }

    #[test]
    fn vulkan_streaming_engine_runs_or_skips_cleanly_on_headless_ci() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(dev) = VulkanDevice::new_best_hardware(None) else {
            // Headless CI runner without Vulkan ICD must skip cleanly without failing.
            return;
        };
        let mut engine = VulkanStreamingEngine::new(&dev, VulkanStreamingConfig::default(), None)
            .expect("streaming engine initializes on hardware GPU");

        // Async upload + fence-gated reuse check
        let b1 = engine.acquire_placed_buffer(64 * 1024, None).unwrap();
        let payload = vec![0xA5u8; 4096];
        let f1 = engine.upload_buffer_async(&b1, 0, &payload, None).unwrap();
        engine.wait_fence(f1).unwrap();

        let rb = engine.readback_buffer_capped(&b1, 0, 4096, None).unwrap();
        assert_eq!(rb, payload);

        // Exceeding 4 MiB per-frame readback cap must be rejected gracefully without stalling.
        let big = engine.acquire_placed_buffer(5 * 1024 * 1024, None).unwrap();
        let err = engine
            .readback_buffer_capped(&big, 0, 5 * 1024 * 1024, None)
            .expect_err("5 MiB readback must hit 4 MiB cap");
        assert_eq!(err.kind(), ErrorKind::BudgetExhausted);
        assert_eq!(engine.stats().readback_cap_hits, 1);

        engine.destroy_placed_block_now(big, None);

        // Retire at future fence (f1 + 10): must NOT be reused while completed_fence < f1 + 10.
        let b1_id = b1.id;
        engine.retire_placed_buffer(b1, f1 + 10, None).unwrap();
        let b_miss = engine.acquire_placed_buffer(64 * 1024, None).unwrap();
        assert!(!b_miss.reused);
        assert_ne!(b_miss.id, b1_id);

        // Now retire b_miss at completed fence f1 -> reusable immediately!
        engine.retire_placed_buffer(b_miss, f1, None).unwrap();
        let b2 = engine.acquire_placed_buffer(64 * 1024, None).unwrap();
        assert!(b2.reused, "completed fence must allow reuse");
        engine.destroy_placed_block_now(b2, None);

        // Small texture sub-allocator with vendor alignment guard + vkCmdCopyBufferToImage
        let pixels = vec![0x7Fu8; 32 * 32 * 4];
        let (tex, tex_fence) = engine
            .alloc_and_upload_small_texture(32, 32, &pixels, None)
            .unwrap();
        engine.wait_fence(tex_fence).unwrap();
        engine.free_small_texture(tex.id, None).unwrap();
    }
}
