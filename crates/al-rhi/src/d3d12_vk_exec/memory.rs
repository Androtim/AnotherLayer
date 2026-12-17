//! Persistent GPU resource, placed-heap, image-view, CPU upload/readback, and
//! inline constant buffer management for [`super::D3d12VkExecutor`].

use super::ffi::{
    dxgi_to_vk_image_format, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
};
use super::types::{D3d12ExecHeapSpec, D3d12ExecResourceKind, D3d12ExecResourceSpec};
use super::D3d12VkExecutor;
use crate::vulkan::{
    VkBuffer, VkBufferCreateInfo, VkDeviceMemory, VkImage, VkImageCreateInfo,
    VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo, VkMemoryAllocateInfo,
    VkMemoryRequirements, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL,
    VK_IMAGE_TYPE_2D, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_VIEW_TYPE_2D,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_SAMPLE_COUNT_1_BIT,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_SUCCESS,
};
use al_core::{AlError, ErrorKind};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;

pub(super) struct GpuBufferRes {
    pub buffer: VkBuffer,
    pub memory: VkDeviceMemory,
    pub memory_offset: u64,
    pub owns_memory: bool,
    pub size_bytes: u64,
    pub host_visible: bool,
}

pub(super) struct GpuImageRes {
    pub image: VkImage,
    pub memory: VkDeviceMemory,
    pub owns_memory: bool,
    pub vk_format: u32,
    pub dxgi_format: u32,
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub is_depth: bool,
    pub current_layout: u32,
    pub views: BTreeMap<(u32, u32), VkImageView>, // (base_mip, level_count) -> VkImageView
}

pub(super) struct GpuHeapRes {
    pub memory: VkDeviceMemory,
    pub size_bytes: u64,
    pub memory_type_index: u32,
    pub host_visible: bool,
}

impl D3d12VkExecutor {
    pub(super) fn alloc_raw_buffer(
        &self,
        size_bytes: u64,
    ) -> Result<(VkBuffer, VkMemoryRequirements), AlError> {
        let info = self.vk_dev.adapter_info();
        let mut usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
            | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
            | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        if info.capabilities.buffer_device_address {
            usage |= super::ffi::VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        }
        if info.ray_tracing_supported {
            usage |=
                super::ffi::VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                    | super::ffi::VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
        }
        if info.capabilities.ray_tracing_pipeline {
            usage |= super::ffi::VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR;
        }
        if self.vk_dev.supports_conditional_rendering() {
            usage |= super::ffi::VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
        }
        let (sharing_mode, qf_count, qf_ptr) = self.sharing_mode_params();
        let ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: size_bytes.max(256),
            usage,
            sharing_mode,
            queue_family_index_count: qf_count,
            p_queue_family_indices: qf_ptr,
        };
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut buf: VkBuffer = VK_NULL_HANDLE;
        let res = unsafe { (dfns.create_buffer)(dev, &ci, ptr::null(), &mut buf) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkCreateBuffer failed: {res}"),
            ));
        }
        let mut reqs = VkMemoryRequirements {
            size: 0,
            alignment: 1,
            memory_type_bits: 0,
        };
        unsafe {
            (dfns.get_buffer_memory_requirements)(dev, buf, &mut reqs);
        }
        Ok((buf, reqs))
    }

    pub(super) fn alloc_raw_image(
        &self,
        width: u32,
        height: u32,
        mip_levels: u32,
        dxgi_format: u32,
        is_depth: bool,
        is_rtv: bool,
    ) -> Result<(VkImage, u32, bool, VkMemoryRequirements), AlError> {
        let vk_format = dxgi_to_vk_image_format(dxgi_format, is_depth);
        let effective_depth = is_depth || vk_format == VK_FORMAT_D32_SFLOAT;
        let mut usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT
            | VK_IMAGE_USAGE_SAMPLED_BIT;
        if effective_depth {
            usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        } else {
            if is_rtv || matches!(vk_format, 37 | 43 | 44 | 50 | 64 | 97 | 100 | 109 | 122) {
                usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            }
            if matches!(vk_format, 37 | 97 | 98 | 100 | 109) {
                usage |= crate::vulkan::VK_IMAGE_USAGE_STORAGE_BIT;
            }
        }
        let (sharing_mode, qf_count, qf_ptr) = self.sharing_mode_params();
        let ci = VkImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image_type: VK_IMAGE_TYPE_2D,
            format: vk_format,
            extent: [width.max(1), height.max(1), 1],
            mip_levels: mip_levels.max(1),
            array_layers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage,
            sharing_mode,
            queue_family_index_count: qf_count,
            p_queue_family_indices: qf_ptr,
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut img: VkImage = VK_NULL_HANDLE;
        let res = unsafe { (dfns.create_image)(dev, &ci, ptr::null(), &mut img) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkCreateImage failed: {res}"),
            ));
        }
        let mut reqs = VkMemoryRequirements {
            size: 0,
            alignment: 1,
            memory_type_bits: 0,
        };
        unsafe {
            (dfns.get_image_memory_requirements)(dev, img, &mut reqs);
        }
        Ok((img, vk_format, effective_depth, reqs))
    }

    /// Queries real Vulkan memory requirements (`(size_bytes, alignment)`) for a resource descriptor.
    pub fn query_resource_allocation_info(
        &self,
        kind: &D3d12ExecResourceKind,
    ) -> Result<(u64, u64), AlError> {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        match kind {
            D3d12ExecResourceKind::Buffer { size_bytes, .. } => {
                let (buf, reqs) = self.alloc_raw_buffer(*size_bytes)?;
                unsafe {
                    (dfns.destroy_buffer)(dev, buf, ptr::null());
                }
                Ok((
                    reqs.size.max((*size_bytes).max(65_536)),
                    reqs.alignment.max(65_536),
                ))
            }
            D3d12ExecResourceKind::Texture2D {
                width,
                height,
                mip_levels,
                dxgi_format,
                is_depth,
                is_rtv,
            } => {
                let (img, _, _, reqs) = self.alloc_raw_image(
                    *width,
                    *height,
                    *mip_levels,
                    *dxgi_format,
                    *is_depth,
                    *is_rtv,
                )?;
                unsafe {
                    (dfns.destroy_image)(dev, img, ptr::null());
                }
                Ok((reqs.size.max(4096), reqs.alignment.max(4096)))
            }
        }
    }

    /// Creates a real Vulkan `VkDeviceMemory` heap backing `ID3D12Device::CreateHeap` + placed resources.
    pub fn create_heap(&mut self, spec: D3d12ExecHeapSpec) -> Result<(), AlError> {
        if self.heaps.contains_key(&spec.id) {
            return Ok(());
        }
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let (probe_buf, buf_reqs) = self.alloc_raw_buffer(4096)?;
        let (probe_img, _, _, img_reqs) = self.alloc_raw_image(64, 64, 1, 28, false, true)?;
        unsafe {
            (dfns.destroy_buffer)(dev, probe_buf, ptr::null());
            (dfns.destroy_image)(dev, probe_img, ptr::null());
        }
        let (type_mask, req_flags, pref_flags) = if spec.host_visible {
            let f = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            (buf_reqs.memory_type_bits, f, f)
        } else {
            let both = buf_reqs.memory_type_bits & img_reqs.memory_type_bits;
            let mask = if both != 0 {
                both
            } else {
                img_reqs.memory_type_bits | buf_reqs.memory_type_bits
            };
            (
                mask,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            )
        };
        let memory_type_index = self
            .vk_dev
            .find_memory_type(type_mask, pref_flags, req_flags)
            .ok_or_else(|| {
                AlError::new(
                    ErrorKind::Unsupported,
                    "rhi::d3d12_vk_exec",
                    "no compatible Vulkan memory type for D3D12 heap",
                )
            })?;
        let alloc_size = spec.size_bytes.max(65_536);
        let flags_info = super::rt::VkMemoryAllocateFlagsInfo {
            s_type: super::ffi::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: ptr::null(),
            flags: super::ffi::VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };
        let p_next = if self
            .vk_dev
            .adapter_info()
            .capabilities
            .buffer_device_address
        {
            (&raw const flags_info).cast()
        } else {
            ptr::null()
        };
        let ai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next,
            allocation_size: alloc_size,
            memory_type_index,
        };
        let mut memory: VkDeviceMemory = 0;
        let res = unsafe { (dfns.allocate_memory)(dev, &ai, ptr::null(), &mut memory) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkAllocateMemory(heap) failed: {res}"),
            ));
        }
        self.heaps.insert(
            spec.id,
            GpuHeapRes {
                memory,
                size_bytes: alloc_size,
                memory_type_index,
                host_visible: spec.host_visible,
            },
        );
        Ok(())
    }

    pub fn destroy_heap(&mut self, heap_id: u64) {
        let _ = self.wait_all_pending_submissions();
        if let Some(h) = self.heaps.remove(&heap_id) {
            // Spec: VUID-vkFreeMemory-memory-00677 — destroy any placed buffers/images still
            // bound to `h.memory` before freeing it so they cannot be mapped or used after free.
            let dev = self.vk_dev.vk_device();
            let dfns = self.vk_dev.device_fns();
            let bound_bufs: Vec<u64> = self
                .buffers
                .iter()
                .filter_map(|(&id, b)| (!b.owns_memory && b.memory == h.memory).then_some(id))
                .collect();
            for id in bound_bufs {
                if let Some(b) = self.buffers.remove(&id) {
                    unsafe { (dfns.destroy_buffer)(dev, b.buffer, ptr::null()) };
                }
            }
            let bound_imgs: Vec<u64> = self
                .images
                .iter()
                .filter_map(|(&id, img)| (!img.owns_memory && img.memory == h.memory).then_some(id))
                .collect();
            for id in bound_imgs {
                if let Some(img) = self.images.remove(&id) {
                    unsafe {
                        for v in img.views.into_values() {
                            (dfns.destroy_image_view)(dev, v, ptr::null());
                        }
                        (dfns.destroy_image)(dev, img.image, ptr::null());
                    }
                }
            }
            unsafe {
                (dfns.free_memory)(dev, h.memory, ptr::null());
            }
        }
    }

    /// Returns the resource and heap IDs currently backed by Vulkan device memory.
    #[must_use]
    pub fn materialized_ids(&self) -> (BTreeSet<u64>, BTreeSet<u64>) {
        let mut res_ids = BTreeSet::new();
        res_ids.extend(self.buffers.keys().copied());
        res_ids.extend(self.images.keys().copied());
        let heap_ids = self.heaps.keys().copied().collect();
        (res_ids, heap_ids)
    }

    /// Frees Vulkan handles owned by a destroyed D3D12 resource ID.
    pub fn destroy_resource(&mut self, res_id: u64) {
        let _ = self.wait_all_pending_submissions();
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let as_keys: Vec<(u64, u64)> = self
            .accel_structs
            .keys()
            .copied()
            .filter(|(rid, _)| *rid == res_id)
            .collect();
        if self.buffers.contains_key(&res_id)
            || self.images.contains_key(&res_id)
            || !as_keys.is_empty()
        {
            unsafe {
                (dfns.device_wait_idle)(dev);
            }
        }
        for key in as_keys {
            if let Some(as_res) = self.accel_structs.remove(&key) {
                if let Some(destroy_as) = self.rt_fns.destroy_as {
                    unsafe {
                        destroy_as(dev, as_res.handle, ptr::null());
                    }
                }
            }
        }
        if let Some(b) = self.buffers.remove(&res_id) {
            unsafe {
                (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                if b.owns_memory {
                    (dfns.free_memory)(dev, b.memory, ptr::null());
                }
            }
        }
        if let Some(img) = self.images.remove(&res_id) {
            unsafe {
                for &v in img.views.values() {
                    (dfns.destroy_image_view)(dev, v, ptr::null());
                }
                (dfns.destroy_image)(dev, img.image, ptr::null());
                if img.owns_memory {
                    (dfns.free_memory)(dev, img.memory, ptr::null());
                }
            }
        }
    }

    pub(super) fn ensure_resource(&mut self, spec: &D3d12ExecResourceSpec) -> Result<(), AlError> {
        match &spec.kind {
            D3d12ExecResourceKind::Buffer {
                size_bytes,
                is_upload,
                is_readback,
            } => {
                if self.buffers.contains_key(&spec.id) {
                    return Ok(());
                }
                let alloc_bytes = (*size_bytes).max(256);
                let mut host_visible = *is_upload || *is_readback;
                let dfns = self.vk_dev.device_fns();
                let dev = self.vk_dev.vk_device();
                if let Some((heap_id, heap_offset)) = spec.placed_heap {
                    if let Some(heap) = self.heaps.get(&heap_id) {
                        let (buf, reqs) = self.alloc_raw_buffer(alloc_bytes)?;
                        let compat = (reqs.memory_type_bits & (1u32 << heap.memory_type_index))
                            != 0
                            && (heap_offset % reqs.alignment.max(1) == 0)
                            && heap_offset.saturating_add(reqs.size) <= heap.size_bytes;
                        if compat
                            && unsafe {
                                (dfns.bind_buffer_memory)(dev, buf, heap.memory, heap_offset)
                            } == VK_SUCCESS
                        {
                            host_visible = heap.host_visible;
                            self.placed_bound_count += 1;
                            self.buffers.insert(
                                spec.id,
                                GpuBufferRes {
                                    buffer: buf,
                                    memory: heap.memory,
                                    memory_offset: heap_offset,
                                    owns_memory: false,
                                    size_bytes: alloc_bytes,
                                    host_visible,
                                },
                            );
                            return Ok(());
                        }
                        unsafe {
                            (dfns.destroy_buffer)(dev, buf, ptr::null());
                        }
                        self.placed_fallback_count += 1;
                    }
                }
                let (buf, reqs) = self.alloc_raw_buffer(alloc_bytes)?;
                let props = if host_visible {
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                } else {
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                };
                let mem_idx =
                    match self
                        .vk_dev
                        .find_memory_type(reqs.memory_type_bits, props, props)
                    {
                        Some(idx) => idx,
                        None => {
                            unsafe { (dfns.destroy_buffer)(dev, buf, ptr::null()) };
                            return Err(AlError::new(
                                ErrorKind::Unsupported,
                                "rhi::d3d12_vk_exec",
                                "no compatible Vulkan memory type for buffer",
                            ));
                        }
                    };
                let flags_info = super::rt::VkMemoryAllocateFlagsInfo {
                    s_type: super::ffi::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                    p_next: ptr::null(),
                    flags: super::ffi::VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
                    device_mask: 0,
                };
                let p_next = if self
                    .vk_dev
                    .adapter_info()
                    .capabilities
                    .buffer_device_address
                {
                    (&raw const flags_info).cast()
                } else {
                    ptr::null()
                };
                let ai = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next,
                    allocation_size: reqs.size.max(alloc_bytes),
                    memory_type_index: mem_idx,
                };
                let mut memory: VkDeviceMemory = 0;
                if unsafe { (dfns.allocate_memory)(dev, &ai, ptr::null(), &mut memory) }
                    != VK_SUCCESS
                {
                    unsafe { (dfns.destroy_buffer)(dev, buf, ptr::null()) };
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12_vk_exec",
                        "vkAllocateMemory(buffer) failed",
                    ));
                }
                if unsafe { (dfns.bind_buffer_memory)(dev, buf, memory, 0) } != VK_SUCCESS {
                    unsafe {
                        (dfns.destroy_buffer)(dev, buf, ptr::null());
                        (dfns.free_memory)(dev, memory, ptr::null());
                    }
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12_vk_exec",
                        "vkBindBufferMemory failed",
                    ));
                }
                self.buffers.insert(
                    spec.id,
                    GpuBufferRes {
                        buffer: buf,
                        memory,
                        memory_offset: 0,
                        owns_memory: true,
                        size_bytes: alloc_bytes,
                        host_visible,
                    },
                );
            }
            D3d12ExecResourceKind::Texture2D {
                width,
                height,
                mip_levels,
                dxgi_format,
                is_depth,
                is_rtv,
            } => {
                let w = (*width).max(1);
                let h = (*height).max(1);
                let mips = (*mip_levels).max(1);
                if let Some(existing) = self.images.get(&spec.id) {
                    if existing.width == w
                        && existing.height == h
                        && existing.dxgi_format == *dxgi_format
                    {
                        return Ok(());
                    }
                    self.destroy_resource(spec.id);
                }
                let dfns = self.vk_dev.device_fns();
                let dev = self.vk_dev.vk_device();
                if let Some((heap_id, heap_offset)) = spec.placed_heap {
                    if let Some(heap) = self.heaps.get(&heap_id) {
                        let (img, vk_format, eff_depth, reqs) =
                            self.alloc_raw_image(w, h, mips, *dxgi_format, *is_depth, *is_rtv)?;
                        let compat = (reqs.memory_type_bits & (1u32 << heap.memory_type_index))
                            != 0
                            && (heap_offset % reqs.alignment.max(1) == 0)
                            && heap_offset.saturating_add(reqs.size) <= heap.size_bytes;
                        if compat
                            && unsafe {
                                (dfns.bind_image_memory)(dev, img, heap.memory, heap_offset)
                            } == VK_SUCCESS
                        {
                            self.placed_bound_count += 1;
                            self.images.insert(
                                spec.id,
                                GpuImageRes {
                                    image: img,
                                    memory: heap.memory,
                                    owns_memory: false,
                                    vk_format,
                                    dxgi_format: *dxgi_format,
                                    width: w,
                                    height: h,
                                    mip_levels: mips,
                                    is_depth: eff_depth,
                                    current_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                                    views: BTreeMap::new(),
                                },
                            );
                            return Ok(());
                        }
                        unsafe {
                            (dfns.destroy_image)(dev, img, ptr::null());
                        }
                        self.placed_fallback_count += 1;
                    }
                }
                let (img, vk_format, eff_depth, reqs) =
                    self.alloc_raw_image(w, h, mips, *dxgi_format, *is_depth, *is_rtv)?;
                let mem_idx = match self.vk_dev.find_memory_type(
                    reqs.memory_type_bits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                ) {
                    Some(idx) => idx,
                    None => {
                        unsafe { (dfns.destroy_image)(dev, img, ptr::null()) };
                        return Err(AlError::new(
                            ErrorKind::Unsupported,
                            "rhi::d3d12_vk_exec",
                            "no compatible Vulkan memory type for image",
                        ));
                    }
                };
                let ai = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    allocation_size: reqs.size,
                    memory_type_index: mem_idx,
                };
                let mut memory: VkDeviceMemory = 0;
                if unsafe { (dfns.allocate_memory)(dev, &ai, ptr::null(), &mut memory) }
                    != VK_SUCCESS
                {
                    unsafe { (dfns.destroy_image)(dev, img, ptr::null()) };
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12_vk_exec",
                        "vkAllocateMemory(image) failed",
                    ));
                }
                if unsafe { (dfns.bind_image_memory)(dev, img, memory, 0) } != VK_SUCCESS {
                    unsafe {
                        (dfns.destroy_image)(dev, img, ptr::null());
                        (dfns.free_memory)(dev, memory, ptr::null());
                    }
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::d3d12_vk_exec",
                        "vkBindImageMemory failed",
                    ));
                }
                self.images.insert(
                    spec.id,
                    GpuImageRes {
                        image: img,
                        memory,
                        owns_memory: true,
                        vk_format,
                        dxgi_format: *dxgi_format,
                        width: w,
                        height: h,
                        mip_levels: mips,
                        is_depth: eff_depth,
                        current_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                        views: BTreeMap::new(),
                    },
                );
            }
        }
        Ok(())
    }

    pub(super) fn get_or_create_view(
        &self,
        img: &mut GpuImageRes,
        base_mip: u32,
        level_count: u32,
    ) -> Result<VkImageView, AlError> {
        let base = base_mip.min(img.mip_levels.saturating_sub(1));
        let max_avail = img.mip_levels.saturating_sub(base).max(1);
        let levels = if level_count == 0 || level_count == u32::MAX {
            max_avail
        } else {
            level_count.min(max_avail)
        };
        if let Some(&v) = img.views.get(&(base, levels)) {
            return Ok(v);
        }
        let aspect = if img.is_depth {
            VK_IMAGE_ASPECT_DEPTH_BIT
        } else {
            VK_IMAGE_ASPECT_COLOR_BIT
        };
        let ci = VkImageViewCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image: img.image,
            view_type: VK_IMAGE_VIEW_TYPE_2D,
            format: img.vk_format,
            components: [0, 0, 0, 0],
            subresource_range: VkImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: base,
                level_count: levels,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        let mut view: VkImageView = VK_NULL_HANDLE;
        if unsafe {
            (self.vk_dev.device_fns().create_image_view)(
                self.vk_dev.vk_device(),
                &ci,
                ptr::null(),
                &mut view,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateImageView failed",
            ));
        }
        img.views.insert((base, levels), view);
        Ok(view)
    }

    pub(super) fn get_or_create_view_for_id(
        &mut self,
        res_id: u64,
        base_mip: u32,
        level_count: u32,
    ) -> Result<VkImageView, AlError> {
        let img = self.images.get(&res_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("missing image {res_id}"))
        })?;
        let base = base_mip.min(img.mip_levels.saturating_sub(1));
        let max_avail = img.mip_levels.saturating_sub(base).max(1);
        let levels = if level_count == 0 || level_count == u32::MAX {
            max_avail
        } else {
            level_count.min(max_avail)
        };
        if let Some(&v) = img.views.get(&(base, levels)) {
            return Ok(v);
        }
        let ci = VkImageViewCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image: img.image,
            view_type: VK_IMAGE_VIEW_TYPE_2D,
            format: img.vk_format,
            components: [0, 0, 0, 0],
            subresource_range: VkImageSubresourceRange {
                aspect_mask: if img.is_depth {
                    VK_IMAGE_ASPECT_DEPTH_BIT
                } else {
                    VK_IMAGE_ASPECT_COLOR_BIT
                },
                base_mip_level: base,
                level_count: levels,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        let mut view: VkImageView = VK_NULL_HANDLE;
        if unsafe {
            (self.vk_dev.device_fns().create_image_view)(
                self.vk_dev.vk_device(),
                &ci,
                ptr::null(),
                &mut view,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateImageView failed",
            ));
        }
        self.images
            .get_mut(&res_id)
            .unwrap()
            .views
            .insert((base, levels), view);
        Ok(view)
    }

    pub(super) fn upload_bytes_to_buffer(&self, res_id: u64, data: &[u8]) -> Result<(), AlError> {
        self.write_bytes_to_buffer(res_id, 0, data)
    }

    pub(super) fn write_bytes_to_buffer(
        &self,
        res_id: u64,
        offset: u64,
        data: &[u8],
    ) -> Result<(), AlError> {
        let Some(buf) = self.buffers.get(&res_id) else {
            return Ok(());
        };
        if !buf.host_visible || data.is_empty() || offset >= buf.size_bytes {
            return Ok(());
        }
        let copy_len = data.len().min((buf.size_bytes - offset) as usize);
        if copy_len == 0 {
            return Ok(());
        }
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut mapped: *mut c_void = ptr::null_mut();
        if unsafe {
            (dfns.map_memory)(
                dev,
                buf.memory,
                buf.memory_offset + offset,
                copy_len as u64,
                0,
                &mut mapped,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkMapMemory(upload) failed",
            ));
        }
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), copy_len);
            (dfns.unmap_memory)(dev, buf.memory);
        }
        Ok(())
    }

    pub fn readback_buffer_bytes_wait(
        &mut self,
        res_id: u64,
        len: usize,
    ) -> Result<Vec<u8>, AlError> {
        self.readback_buffer_slice_wait(res_id, 0, len)
    }

    pub fn readback_buffer_slice_wait(
        &mut self,
        res_id: u64,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, AlError> {
        self.wait_all_pending_submissions()?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let Some(buf) = self.buffers.get(&res_id) else {
            return Ok(Vec::new());
        };
        let off = offset.min(buf.size_bytes);
        let read_len = len.min((buf.size_bytes - off) as usize);
        if read_len == 0 {
            return Ok(Vec::new());
        }
        if buf.host_visible {
            return self.map_and_read_memory(buf.memory, buf.memory_offset + off, read_len);
        }
        let src_buf = buf.buffer;
        let props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let (stg_buf, stg_mem) = self.vk_dev.create_buffer_with_memory(
            read_len as u64,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            props,
            props,
        )?;
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let cmd = match self.vk_dev.alloc_and_begin_cmd() {
            Ok(c) => c,
            Err(e) => {
                unsafe {
                    (dfns.destroy_buffer)(dev, stg_buf, ptr::null());
                    (dfns.free_memory)(dev, stg_mem, ptr::null());
                }
                return Err(e);
            }
        };
        let region = [off, 0u64, read_len as u64];
        unsafe {
            (dfns.cmd_copy_buffer)(cmd, src_buf, stg_buf, 1, &region);
        }
        let sub_res = self.vk_dev.submit_and_wait(cmd);
        self.vk_dev
            .free_cmd_in_pool(self.vk_dev.command_pool(), cmd);
        let out = match sub_res {
            Ok(()) => self.map_and_read_memory(stg_mem, 0, read_len),
            Err(e) => Err(e),
        };
        unsafe {
            (dfns.destroy_buffer)(dev, stg_buf, ptr::null());
            (dfns.free_memory)(dev, stg_mem, ptr::null());
        }
        out
    }

    fn map_and_read_memory(
        &self,
        memory: VkDeviceMemory,
        offset: u64,
        read_len: usize,
    ) -> Result<Vec<u8>, AlError> {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut mapped: *mut c_void = ptr::null_mut();
        if unsafe { (dfns.map_memory)(dev, memory, offset, read_len as u64, 0, &mut mapped) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkMapMemory(readback) failed",
            ));
        }
        let mut out = vec![0u8; read_len];
        unsafe {
            ptr::copy_nonoverlapping(mapped.cast::<u8>(), out.as_mut_ptr(), read_len);
            (dfns.unmap_memory)(dev, memory);
        }
        Ok(out)
    }

    pub(super) fn readback_buffer_bytes(
        &self,
        res_id: u64,
        len: usize,
    ) -> Result<Vec<u8>, AlError> {
        let Some(buf) = self.buffers.get(&res_id) else {
            return Ok(Vec::new());
        };
        if !buf.host_visible || len == 0 {
            return Ok(Vec::new());
        }
        let read_len = len.min(buf.size_bytes as usize);
        self.map_and_read_memory(buf.memory, buf.memory_offset, read_len)
    }

    pub(super) fn alloc_inline_ubo(&mut self, words: &[u32]) -> Result<VkBuffer, AlError> {
        let needed = (words.len() * 4).max(256) as u64;
        let usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let (buf, mem) = self
            .vk_dev
            .create_buffer_with_memory(needed, usage, props, props)?;
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut mapped: *mut c_void = ptr::null_mut();
        let map_res = unsafe { (dfns.map_memory)(dev, mem, 0, needed, 0, &mut mapped) };
        if map_res != VK_SUCCESS {
            unsafe {
                (dfns.destroy_buffer)(dev, buf, ptr::null());
                (dfns.free_memory)(dev, mem, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkMapMemory(inline_ubo) failed: {map_res}"),
            ));
        }
        unsafe {
            ptr::write_bytes(mapped.cast::<u8>(), 0, needed as usize);
            if !words.is_empty() {
                ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    mapped.cast::<u8>(),
                    words.len() * 4,
                );
            }
            (dfns.unmap_memory)(dev, mem);
        }
        self.inline_ubo_bufs.push(GpuBufferRes {
            buffer: buf,
            memory: mem,
            memory_offset: 0,
            owns_memory: true,
            size_bytes: needed,
            host_visible: true,
        });
        Ok(buf)
    }

    pub(super) fn clear_inline_ubos(&mut self) {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        for b in self.inline_ubo_bufs.drain(..) {
            unsafe {
                (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                if b.owns_memory {
                    (dfns.free_memory)(dev, b.memory, ptr::null());
                }
            }
        }
    }

    /// Ensures a resource exists in Vulkan and uploads updated CPU buffer contents when host-visible.
    pub fn sync_resource_buffer_bytes(
        &mut self,
        spec: &D3d12ExecResourceSpec,
        bytes: &[u8],
    ) -> Result<(), AlError> {
        self.ensure_resource(spec)?;
        self.upload_bytes_to_buffer(spec.id, bytes)
    }
}
