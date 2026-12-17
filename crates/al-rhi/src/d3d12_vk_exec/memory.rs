//! Persistent GPU resource, placed-heap, image-view, CPU upload/readback, and
//! inline constant buffer management for [`super::D3d12VkExecutor`].

use super::ffi::{
    bc_block_bytes, d3d12_srv_view_type, decode_d3d12_shader_4_component_mapping,
    dxgi_format_byte_size, dxgi_to_vk_image_format, VkBindSparseInfo, VkExtent3D,
    VkImageSubresource, VkOffset3D, VkSparseBufferMemoryBindInfo, VkSparseImageMemoryBind,
    VkSparseImageMemoryBindInfo, VkSparseImageMemoryRequirements,
    VkSparseImageOpaqueMemoryBindInfo, VkSparseMemoryBind, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_IMAGE_ASPECT_STENCIL_BIT,
    VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
    VK_IMAGE_CREATE_EXTENDED_USAGE_BIT, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, VK_IMAGE_VIEW_TYPE_1D,
    VK_IMAGE_VIEW_TYPE_1D_ARRAY, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_2D_VAL,
    VK_IMAGE_VIEW_TYPE_3D,
};
use super::types::{
    compute_resource_tiling, D3d12ExecHeapSpec, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecResourceTiling, D3d12ExecSubresourceTiling, D3d12ExecTextureParams,
    D3d12ExecTileCoordinate, D3d12ExecTileRange, D3d12ExecTileRangeFlag, D3d12ExecTileRegion,
    D3d12ExecTileShape, D3d12PackedMipInfo, D3D12_STANDARD_TILE_SIZE_BYTES,
};
use super::D3d12VkExecutor;
use crate::vulkan::{
    VkBuffer, VkBufferCreateInfo, VkDeviceMemory, VkFlags, VkImage, VkImageCreateInfo,
    VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo, VkMemoryAllocateInfo,
    VkMemoryRequirements, VkSemaphore, VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
    VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_CREATE_SPARSE_BINDING_BIT,
    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL,
    VK_IMAGE_TYPE_1D, VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_SAMPLE_COUNT_1_BIT,
    VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_SUCCESS,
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

/// Allocated raw Vulkan image and geometry/memory requirements before binding backing storage.
pub(super) struct RawTextureAlloc {
    pub image: VkImage,
    pub vk_format: u32,
    pub is_depth: bool,
    pub image_type: u32,
    pub depth: u32,
    pub array_layers: u32,
    pub reqs: VkMemoryRequirements,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ImageViewKey {
    pub view_type: u32,
    pub vk_format: u32,
    pub components: [u32; 4],
    pub aspect_mask: u32,
    pub base_mip: u32,
    pub level_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
}

pub(super) struct GpuImageRes {
    pub image: VkImage,
    pub memory: VkDeviceMemory,
    pub owns_memory: bool,
    pub image_type: u32,
    pub vk_format: u32,
    pub dxgi_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_layers: u32,
    pub mip_levels: u32,
    pub sample_count: u32,
    pub is_depth: bool,
    pub current_layout: u32,
    pub views: BTreeMap<ImageViewKey, VkImageView>,
}

pub(super) struct GpuHeapRes {
    pub memory: VkDeviceMemory,
    pub size_bytes: u64,
    pub memory_type_index: u32,
    pub host_visible: bool,
}

pub(super) struct ExecMemSlab {
    pub memory: VkDeviceMemory,
    pub memory_type_index: u32,
    pub bda: bool,
    pub free_ranges: Vec<(u64, u64)>,
    pub alloc_count: u32,
}

pub(super) struct SparseImageState {
    pub tiling: D3d12ExecResourceTiling,
    pub is_buffer: bool,
    pub memory_type_bits: u32,
    pub mip_tail_offset: u64,
    pub mip_tail_size: u64,
    pub mappings: Vec<Option<(u64, u32)>>,
}

const COMMITTED_SLAB_BYTES: u64 = 32 * 1024 * 1024;
const COMMITTED_SLAB_MAX_ALLOC_BYTES: u64 = 16 * 1024 * 1024;

/// Enumerates linear overall tile indices covered by a D3D12 tile coordinate + region size.
#[must_use]
pub fn enumerate_region_tile_indices(
    tiling: &D3d12ExecResourceTiling,
    coord: D3d12ExecTileCoordinate,
    region: D3d12ExecTileRegion,
) -> Vec<u32> {
    let total = tiling.num_tiles_for_entire_resource;
    if total == 0 {
        return Vec::new();
    }
    let packed_start = tiling.packed_mip_info.start_tile_index_in_overall_resource;
    let first_packed = u32::from(tiling.packed_mip_info.num_standard_mips);
    if coord.subresource >= first_packed && tiling.packed_mip_info.num_packed_mips > 0 {
        let count = region
            .num_tiles
            .max(1)
            .min(tiling.packed_mip_info.num_tiles_for_packed_mips);
        let base = packed_start.saturating_add(coord.x);
        return (0..count)
            .filter_map(|i| {
                let idx = base.saturating_add(i);
                (idx < total).then_some(idx)
            })
            .collect();
    }
    let Some(sub) = tiling.subresource_tilings.get(coord.subresource as usize) else {
        return Vec::new();
    };
    if region.use_box {
        let mut out = Vec::with_capacity(
            region.width as usize
                * usize::from(region.height.max(1))
                * usize::from(region.depth.max(1)),
        );
        let sw = sub.width_in_tiles.max(1);
        let sh = u32::from(sub.height_in_tiles.max(1));
        for dz in 0..u32::from(region.depth.max(1)) {
            for dy in 0..u32::from(region.height.max(1)) {
                for dx in 0..region.width.max(1) {
                    let tx = coord.x.saturating_add(dx);
                    let ty = coord.y.saturating_add(dy);
                    let tz = coord.z.saturating_add(dz);
                    let idx = sub
                        .start_tile_index_in_overall_resource
                        .saturating_add(tz * sw * sh + ty * sw + tx);
                    if idx < total {
                        out.push(idx);
                    }
                }
            }
        }
        out
    } else {
        let sw = sub.width_in_tiles.max(1);
        let sh = u32::from(sub.height_in_tiles.max(1));
        let start = sub
            .start_tile_index_in_overall_resource
            .saturating_add(coord.z * sw * sh + coord.y * sw + coord.x);
        let count = region.num_tiles.max(1).min(total.saturating_sub(start));
        (start..start + count).collect()
    }
}

fn tile_index_to_location(
    tiling: &D3d12ExecResourceTiling,
    overall_idx: u32,
) -> Option<TileIndexLoc> {
    if overall_idx >= tiling.num_tiles_for_entire_resource {
        return None;
    }
    if tiling.packed_mip_info.num_packed_mips > 0
        && overall_idx >= tiling.packed_mip_info.start_tile_index_in_overall_resource
    {
        return Some(TileIndexLoc::Packed(
            overall_idx - tiling.packed_mip_info.start_tile_index_in_overall_resource,
        ));
    }
    for (mip, sub) in tiling.subresource_tilings.iter().enumerate() {
        let sw = sub.width_in_tiles;
        let sh = u32::from(sub.height_in_tiles);
        let sd = u32::from(sub.depth_in_tiles);
        let sub_count = sw.saturating_mul(sh).saturating_mul(sd);
        if sub_count == 0 {
            continue;
        }
        let end = sub
            .start_tile_index_in_overall_resource
            .saturating_add(sub_count);
        if overall_idx >= sub.start_tile_index_in_overall_resource && overall_idx < end {
            let local = overall_idx - sub.start_tile_index_in_overall_resource;
            let z = local / (sw * sh).max(1);
            let rem = local % (sw * sh).max(1);
            let y = rem / sw.max(1);
            let x = rem % sw.max(1);
            return Some(TileIndexLoc::Standard {
                mip: mip as u32,
                x,
                y,
                z,
            });
        }
    }
    None
}

enum TileIndexLoc {
    Standard { mip: u32, x: u32, y: u32, z: u32 },
    Packed(u32),
}

impl D3d12VkExecutor {
    pub(super) fn alloc_raw_buffer(
        &self,
        size_bytes: u64,
    ) -> Result<(VkBuffer, VkMemoryRequirements), AlError> {
        self.alloc_raw_buffer_with_flags(size_bytes, 0)
    }

    pub(super) fn alloc_raw_buffer_with_flags(
        &self,
        size_bytes: u64,
        create_flags: VkFlags,
    ) -> Result<(VkBuffer, VkMemoryRequirements), AlError> {
        let info = self.vk_dev.adapter_info();
        let mut usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
            | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
            | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
            | super::ffi::VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
            | super::ffi::VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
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
            flags: create_flags,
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
        self.alloc_raw_image_with_samples_and_flags(
            width,
            height,
            mip_levels,
            1,
            dxgi_format,
            is_depth,
            is_rtv,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc_raw_image_with_flags(
        &self,
        width: u32,
        height: u32,
        mip_levels: u32,
        dxgi_format: u32,
        is_depth: bool,
        is_rtv: bool,
        create_flags: VkFlags,
    ) -> Result<(VkImage, u32, bool, VkMemoryRequirements), AlError> {
        self.alloc_raw_image_with_samples_and_flags(
            width,
            height,
            mip_levels,
            1,
            dxgi_format,
            is_depth,
            is_rtv,
            create_flags,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc_raw_image_with_samples_and_flags(
        &self,
        width: u32,
        height: u32,
        mip_levels: u32,
        sample_count: u32,
        dxgi_format: u32,
        is_depth: bool,
        is_rtv: bool,
        create_flags: VkFlags,
    ) -> Result<(VkImage, u32, bool, VkMemoryRequirements), AlError> {
        let alloc = self.alloc_raw_texture_with_flags(
            D3d12ExecTextureParams {
                dimension: 3,
                width,
                height,
                depth_or_array_size: 1,
                mip_levels,
                sample_count,
                dxgi_format,
                is_depth,
                is_rtv,
            },
            create_flags,
        )?;
        Ok((alloc.image, alloc.vk_format, alloc.is_depth, alloc.reqs))
    }

    pub(super) fn alloc_raw_texture_with_flags(
        &self,
        params: D3d12ExecTextureParams,
        create_flags: VkFlags,
    ) -> Result<RawTextureAlloc, AlError> {
        let D3d12ExecTextureParams {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            sample_count,
            dxgi_format,
            is_depth,
            is_rtv,
        } = params;
        let mut vk_format = dxgi_to_vk_image_format(dxgi_format, is_depth);
        if vk_format == 129
            && (self.vk_dev.optimal_tiling_features(129) & (0x0000_0001 | 0x0000_0200))
                != (0x0000_0001 | 0x0000_0200)
        {
            vk_format = 130; // Fall back from D24_UNORM_S8_UINT to D32_SFLOAT_S8_UINT when unsupported.
        }
        let effective_depth = matches!(vk_format, 124..=130);
        let is_sparse = (create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0;
        let image_type = match dimension {
            2 => VK_IMAGE_TYPE_1D,
            4 => VK_IMAGE_TYPE_3D,
            _ => VK_IMAGE_TYPE_2D,
        };
        let eff_w = width.max(1);
        let eff_h = if image_type == VK_IMAGE_TYPE_1D {
            1
        } else {
            height.max(1)
        };
        let eff_depth_dim = if image_type == VK_IMAGE_TYPE_3D {
            depth_or_array_size.max(1)
        } else {
            1
        };
        let eff_layers = if image_type == VK_IMAGE_TYPE_3D {
            1
        } else {
            depth_or_array_size.max(1)
        };
        let sc = sample_count.max(1);
        let is_msaa = sc > 1;
        let vk_samples = match sc {
            2 => 2,
            4 => 4,
            8 => 8,
            16 => 16,
            _ => VK_SAMPLE_COUNT_1_BIT,
        };
        let mut usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT
            | VK_IMAGE_USAGE_SAMPLED_BIT;
        if effective_depth {
            usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        } else {
            if is_rtv
                || is_msaa
                || (!is_sparse
                    && matches!(
                        vk_format,
                        9 | 16
                            | 37
                            | 43
                            | 44
                            | 50
                            | 64
                            | 70
                            | 76
                            | 77
                            | 83
                            | 97
                            | 100
                            | 103
                            | 109
                            | 122
                    ))
            {
                usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            }
            if !is_sparse
                && !is_msaa
                && matches!(
                    vk_format,
                    9 | 13
                        | 16
                        | 37
                        | 41
                        | 64
                        | 68
                        | 70
                        | 76
                        | 77
                        | 81
                        | 83
                        | 97
                        | 98
                        | 99
                        | 100
                        | 101
                        | 102
                        | 103
                        | 104
                        | 107
                        | 108
                        | 109
                        | 122
                )
            {
                usage |= crate::vulkan::VK_IMAGE_USAGE_STORAGE_BIT;
            }
        }
        let mut eff_create_flags = create_flags;
        if !is_sparse && !effective_depth {
            eff_create_flags |=
                VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            if image_type == VK_IMAGE_TYPE_3D {
                eff_create_flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
            }
        }
        if !is_sparse
            && image_type == VK_IMAGE_TYPE_2D
            && eff_layers >= 6
            && eff_w == eff_h
            && sc == 1
        {
            eff_create_flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        }
        let (sharing_mode, qf_count, qf_ptr) = self.sharing_mode_params();
        let ci = VkImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            p_next: ptr::null(),
            flags: eff_create_flags,
            image_type,
            format: vk_format,
            extent: [eff_w, eff_h, eff_depth_dim],
            mip_levels: mip_levels.max(1),
            array_layers: eff_layers,
            samples: vk_samples,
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
        Ok(RawTextureAlloc {
            image: img,
            vk_format,
            is_depth: effective_depth,
            image_type,
            depth: eff_depth_dim,
            array_layers: eff_layers,
            reqs,
        })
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
            _ => {
                if let Some(params) = kind.normalized_texture_params() {
                    let alloc = self.alloc_raw_texture_with_flags(params, 0)?;
                    unsafe {
                        (dfns.destroy_image)(dev, alloc.image, ptr::null());
                    }
                    Ok((alloc.reqs.size.max(4096), alloc.reqs.alignment.max(4096)))
                } else {
                    Ok((4096, 4096))
                }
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
        let sparse_bits = if !spec.host_visible && self.vk_dev.supports_sparse_residency_image_2d()
        {
            self.alloc_raw_image_with_flags(
                256,
                256,
                1,
                28,
                false,
                false,
                VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
            )
            .ok()
            .map(|(si, _, _, sr)| {
                unsafe { (dfns.destroy_image)(dev, si, ptr::null()) };
                sr.memory_type_bits
            })
        } else {
            None
        };
        unsafe {
            (dfns.destroy_buffer)(dev, probe_buf, ptr::null());
            (dfns.destroy_image)(dev, probe_img, ptr::null());
        }
        let (type_mask, req_flags, pref_flags) = if spec.host_visible {
            let f = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            (buf_reqs.memory_type_bits, f, f)
        } else {
            let mut both = buf_reqs.memory_type_bits & img_reqs.memory_type_bits;
            if let Some(sb) = sparse_bits {
                if (both & sb) != 0 {
                    both &= sb;
                }
            }
            let mask = if both != 0 {
                both
            } else if let Some(sb) = sparse_bits {
                if (img_reqs.memory_type_bits & sb) != 0 {
                    img_reqs.memory_type_bits & sb
                } else {
                    img_reqs.memory_type_bits | buf_reqs.memory_type_bits
                }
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
            let bound_bufs: Vec<u64> = self
                .buffers
                .iter()
                .filter_map(|(&id, b)| (!b.owns_memory && b.memory == h.memory).then_some(id))
                .collect();
            let destroy_buf_fn = self.vk_dev.device_fns().destroy_buffer;
            for id in bound_bufs {
                if let Some(b) = self.buffers.remove(&id) {
                    self.destroy_buffer_views_for_vk_buffer(b.buffer);
                    unsafe { destroy_buf_fn(dev, b.buffer, ptr::null()) };
                }
            }
            let dfns = self.vk_dev.device_fns();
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

    /// Returns total live device memory bytes sub-allocated or dedicatedly backed by executor.
    #[must_use]
    pub fn tracked_allocated_bytes(&self) -> u64 {
        self.res_allocated_bytes.values().copied().sum()
    }

    /// Marks resources as resident again so subsequent batches may re-materialize them cleanly.
    pub fn mark_resources_resident(&mut self, res_ids: &[u64]) {
        for &rid in res_ids {
            self.evicted_resources.remove(&rid);
        }
    }

    /// Evicts live Vulkan buffer/image allocations for non-resident resources, freeing empty slabs
    /// immediately while preserving host-side D3D12 metadata so later `MakeResident` works.
    pub fn evict_resources(&mut self, res_ids: &[u64]) -> u64 {
        let mut any_live = false;
        for &rid in res_ids {
            self.evicted_resources.insert(rid);
            if self.buffers.contains_key(&rid) || self.images.contains_key(&rid) {
                any_live = true;
            }
        }
        if !any_live {
            return 0;
        }
        let _ = self.wait_all_pending_submissions();
        let mut freed = 0u64;
        for &rid in res_ids {
            freed = freed.saturating_add(self.release_exec_resource_inner(rid, false));
        }
        freed
    }

    fn alloc_committed_memory_or_slab(
        &mut self,
        res_id: u64,
        reqs: VkMemoryRequirements,
        mem_idx: u32,
        bda: bool,
        p_next: *const c_void,
    ) -> Result<(VkDeviceMemory, u64, bool), AlError> {
        let align = reqs.alignment.max(1);
        let size = reqs.size.max(align);
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        if size <= COMMITTED_SLAB_MAX_ALLOC_BYTES {
            let mut chosen: Option<(u64, usize, u64)> = None;
            for (&slab_id, slab) in &self.mem_slabs {
                if slab.memory_type_index != mem_idx || slab.bda != bda {
                    continue;
                }
                for (r_idx, &(r_start, r_end)) in slab.free_ranges.iter().enumerate() {
                    let rem = r_start % align;
                    let aligned = if rem == 0 {
                        r_start
                    } else {
                        r_start.saturating_add(align - rem)
                    };
                    if aligned.saturating_add(size) <= r_end {
                        chosen = Some((slab_id, r_idx, aligned));
                        break;
                    }
                }
                if chosen.is_some() {
                    break;
                }
            }
            let (slab_id, r_idx, aligned) = if let Some(hit) = chosen {
                hit
            } else {
                let slab_size = COMMITTED_SLAB_BYTES.max(size);
                let ai = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next,
                    allocation_size: slab_size,
                    memory_type_index: mem_idx,
                };
                let mut slab_mem: VkDeviceMemory = 0;
                let alloc_res =
                    unsafe { (dfns.allocate_memory)(dev, &ai, ptr::null(), &mut slab_mem) };
                if alloc_res == VK_SUCCESS {
                    let sid = self.next_slab_id;
                    self.next_slab_id = self.next_slab_id.saturating_add(1);
                    self.mem_slabs.insert(
                        sid,
                        ExecMemSlab {
                            memory: slab_mem,
                            memory_type_index: mem_idx,
                            bda,
                            free_ranges: vec![(0, slab_size)],
                            alloc_count: 0,
                        },
                    );
                    (sid, 0, 0)
                } else {
                    return self.alloc_dedicated_memory(res_id, size, mem_idx, p_next);
                }
            };
            if let Some(slab) = self.mem_slabs.get_mut(&slab_id) {
                let (r_start, r_end) = slab.free_ranges.remove(r_idx);
                if aligned > r_start {
                    slab.free_ranges.push((r_start, aligned));
                }
                let end = aligned.saturating_add(size);
                if end < r_end {
                    slab.free_ranges.push((end, r_end));
                }
                slab.free_ranges.sort_unstable_by_key(|r| r.0);
                slab.alloc_count = slab.alloc_count.saturating_add(1);
                let mem = slab.memory;
                self.slab_allocs_by_res
                    .insert(res_id, (slab_id, aligned, size));
                self.res_allocated_bytes.insert(res_id, size);
                return Ok((mem, aligned, false));
            }
        }
        self.alloc_dedicated_memory(res_id, size, mem_idx, p_next)
    }

    fn alloc_dedicated_memory(
        &mut self,
        res_id: u64,
        size: u64,
        mem_idx: u32,
        p_next: *const c_void,
    ) -> Result<(VkDeviceMemory, u64, bool), AlError> {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let ai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next,
            allocation_size: size,
            memory_type_index: mem_idx,
        };
        let mut memory: VkDeviceMemory = 0;
        let res = unsafe { (dfns.allocate_memory)(dev, &ai, ptr::null(), &mut memory) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkAllocateMemory failed: {res}"),
            ));
        }
        self.res_allocated_bytes.insert(res_id, size);
        Ok((memory, 0, true))
    }

    fn release_exec_resource_inner(&mut self, res_id: u64, drop_sparse_meta: bool) -> u64 {
        let dev = self.vk_dev.vk_device();
        let mut freed = 0u64;
        if let Some(b) = self.buffers.remove(&res_id) {
            self.destroy_buffer_views_for_vk_buffer(b.buffer);
            let dfns = self.vk_dev.device_fns();
            unsafe {
                (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                if b.owns_memory {
                    (dfns.free_memory)(dev, b.memory, ptr::null());
                }
            }
        }
        let dfns = self.vk_dev.device_fns();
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
        if let Some(bytes) = self.res_allocated_bytes.remove(&res_id) {
            freed = freed.saturating_add(bytes);
        }
        if let Some((slab_id, off, len)) = self.slab_allocs_by_res.remove(&res_id) {
            let mut empty_slab_mem: Option<VkDeviceMemory> = None;
            if let Some(slab) = self.mem_slabs.get_mut(&slab_id) {
                slab.free_ranges.push((off, off.saturating_add(len)));
                slab.free_ranges.sort_unstable_by_key(|r| r.0);
                let mut merged: Vec<(u64, u64)> = Vec::with_capacity(slab.free_ranges.len());
                for (s, e) in slab.free_ranges.drain(..) {
                    if let Some(last) = merged.last_mut() {
                        if s <= last.1 {
                            last.1 = last.1.max(e);
                            continue;
                        }
                    }
                    merged.push((s, e));
                }
                slab.free_ranges = merged;
                slab.alloc_count = slab.alloc_count.saturating_sub(1);
                if slab.alloc_count == 0 {
                    empty_slab_mem = Some(slab.memory);
                }
            }
            if let Some(mem) = empty_slab_mem {
                self.mem_slabs.remove(&slab_id);
                unsafe { (dfns.free_memory)(dev, mem, ptr::null()) };
            }
        }
        if drop_sparse_meta {
            self.sparse_images.remove(&res_id);
        }
        freed
    }

    /// Creates a Vulkan sparse buffer (`VK_BUFFER_CREATE_SPARSE_BINDING_BIT`) or sparse-resident
    /// 2D image (`VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT`)
    /// for `ID3D12Device::CreateReservedResource`, falling back cleanly to CPU tiling metadata
    /// when optional hardware sparse binding is unavailable.
    pub fn create_reserved_resource(
        &mut self,
        res_id: u64,
        kind: &D3d12ExecResourceKind,
    ) -> Result<D3d12ExecResourceTiling, AlError> {
        match *kind {
            D3d12ExecResourceKind::Buffer { size_bytes, .. } => {
                self.create_reserved_buffer(res_id, size_bytes)
            }
            _ => {
                let params = kind
                    .normalized_texture_params()
                    .unwrap_or(D3d12ExecTextureParams {
                        dimension: 3,
                        width: 1,
                        height: 1,
                        depth_or_array_size: 1,
                        mip_levels: 1,
                        sample_count: 1,
                        dxgi_format: 28,
                        is_depth: false,
                        is_rtv: false,
                    });
                self.create_reserved_texture_2d_inner(
                    res_id,
                    params.width,
                    params.height,
                    params.mip_levels,
                    params.dxgi_format,
                    params.is_depth,
                    params.is_rtv,
                )
            }
        }
    }

    fn create_reserved_buffer(
        &mut self,
        res_id: u64,
        size_bytes: u64,
    ) -> Result<D3d12ExecResourceTiling, AlError> {
        let sz = size_bytes.max(D3D12_STANDARD_TILE_SIZE_BYTES);
        let tile_count = sz.div_ceil(D3D12_STANDARD_TILE_SIZE_BYTES) as u32;
        let tiling = D3d12ExecResourceTiling {
            num_tiles_for_entire_resource: tile_count,
            packed_mip_info: D3d12PackedMipInfo {
                num_standard_mips: 1,
                num_packed_mips: 0,
                num_tiles_for_packed_mips: 0,
                start_tile_index_in_overall_resource: 0,
            },
            tile_shape: D3d12ExecTileShape {
                width_in_texels: D3D12_STANDARD_TILE_SIZE_BYTES as u32,
                height_in_texels: 1,
                depth_in_texels: 1,
            },
            subresource_tilings: vec![D3d12ExecSubresourceTiling {
                width_in_tiles: tile_count,
                height_in_tiles: 1,
                depth_in_tiles: 1,
                start_tile_index_in_overall_resource: 0,
            }],
        };
        if !self.vk_dev.supports_sparse_binding() {
            self.sparse_images.insert(
                res_id,
                SparseImageState {
                    tiling: tiling.clone(),
                    is_buffer: true,
                    memory_type_bits: 0,
                    mip_tail_offset: 0,
                    mip_tail_size: 0,
                    mappings: vec![None; tile_count as usize],
                },
            );
            return Ok(tiling);
        }
        if self.buffers.contains_key(&res_id) {
            self.destroy_resource(res_id);
        }
        let mut flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
        if self.vk_dev.supports_sparse_residency_buffer() {
            flags |= VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
        }
        let (buf, reqs) = self.alloc_raw_buffer_with_flags(sz, flags)?;
        self.sparse_images.insert(
            res_id,
            SparseImageState {
                tiling: tiling.clone(),
                is_buffer: true,
                memory_type_bits: reqs.memory_type_bits,
                mip_tail_offset: 0,
                mip_tail_size: 0,
                mappings: vec![None; tile_count as usize],
            },
        );
        self.buffers.insert(
            res_id,
            GpuBufferRes {
                buffer: buf,
                memory: VK_NULL_HANDLE,
                memory_offset: 0,
                owns_memory: false,
                size_bytes: sz,
                host_visible: false,
            },
        );
        Ok(tiling)
    }

    #[allow(clippy::too_many_arguments)]
    fn create_reserved_texture_2d_inner(
        &mut self,
        res_id: u64,
        width: u32,
        height: u32,
        mip_levels: u32,
        dxgi_format: u32,
        is_depth: bool,
        is_rtv: bool,
    ) -> Result<D3d12ExecResourceTiling, AlError> {
        let w = width.max(1);
        let h = height.max(1);
        let mips = mip_levels.max(1);
        if !self.vk_dev.supports_sparse_residency_image_2d() {
            let tiling = compute_resource_tiling(w, h, mips, dxgi_format, None, None, None);
            let mapping_len = tiling.num_tiles_for_entire_resource as usize;
            self.sparse_images.insert(
                res_id,
                SparseImageState {
                    tiling: tiling.clone(),
                    is_buffer: false,
                    memory_type_bits: 0,
                    mip_tail_offset: 0,
                    mip_tail_size: u64::from(tiling.packed_mip_info.num_tiles_for_packed_mips)
                        * D3D12_STANDARD_TILE_SIZE_BYTES,
                    mappings: vec![None; mapping_len],
                },
            );
            return Ok(tiling);
        }
        if self.images.contains_key(&res_id) {
            self.destroy_resource(res_id);
        }
        let (img, vk_format, eff_depth, mem_reqs) = self.alloc_raw_image_with_flags(
            w,
            h,
            mips,
            dxgi_format,
            is_depth,
            is_rtv,
            VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
        )?;
        let mut vk_gran: Option<[u32; 3]> = None;
        let mut vk_tail_lod: Option<u32> = None;
        let mut vk_tail_size: Option<u64> = None;
        let mut tail_offset = 0u64;
        if let Some(get_sparse) = self.fns.get_image_sparse_memory_requirements {
            let dev = self.vk_dev.vk_device();
            let mut count = 0u32;
            unsafe { get_sparse(dev, img, &mut count, ptr::null_mut()) };
            if count > 0 {
                let mut reqs = vec![VkSparseImageMemoryRequirements::default(); count as usize];
                unsafe { get_sparse(dev, img, &mut count, reqs.as_mut_ptr()) };
                let chosen = reqs
                    .iter()
                    .find(|r| (r.format_properties.aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) != 0)
                    .or_else(|| reqs.first());
                if let Some(r) = chosen {
                    let g = r.format_properties.image_granularity;
                    vk_gran = Some([g.width, g.height, g.depth]);
                    vk_tail_lod = Some(r.image_mip_tail_first_lod);
                    vk_tail_size = Some(r.image_mip_tail_size);
                    tail_offset = r.image_mip_tail_offset;
                }
            }
        }
        let tiling =
            compute_resource_tiling(w, h, mips, dxgi_format, vk_gran, vk_tail_lod, vk_tail_size);
        let mapping_len = tiling.num_tiles_for_entire_resource as usize;
        self.sparse_images.insert(
            res_id,
            SparseImageState {
                tiling: tiling.clone(),
                is_buffer: false,
                memory_type_bits: mem_reqs.memory_type_bits,
                mip_tail_offset: tail_offset,
                mip_tail_size: vk_tail_size.unwrap_or(
                    u64::from(tiling.packed_mip_info.num_tiles_for_packed_mips)
                        * D3D12_STANDARD_TILE_SIZE_BYTES,
                ),
                mappings: vec![None; mapping_len],
            },
        );
        self.images.insert(
            res_id,
            GpuImageRes {
                image: img,
                memory: VK_NULL_HANDLE,
                owns_memory: false,
                image_type: VK_IMAGE_TYPE_2D,
                vk_format,
                dxgi_format,
                width: w,
                height: h,
                depth: 1,
                array_layers: 1,
                mip_levels: mips,
                sample_count: 1,
                is_depth: eff_depth,
                current_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                views: BTreeMap::new(),
            },
        );
        Ok(tiling)
    }

    /// Queries cached tiling metadata for a reserved resource, if registered.
    #[must_use]
    pub fn reserved_resource_tiling(&self, res_id: u64) -> Option<&D3d12ExecResourceTiling> {
        self.sparse_images.get(&res_id).map(|s| &s.tiling)
    }

    /// Executes `ID3D12CommandQueue::UpdateTileMappings` via real `vkQueueBindSparse` when supported.
    pub fn update_tile_mappings(
        &mut self,
        res_id: u64,
        regions: &[(D3d12ExecTileCoordinate, D3d12ExecTileRegion)],
        heap_id: Option<u64>,
        ranges: &[D3d12ExecTileRange],
    ) -> Result<(), AlError> {
        let Some(tiling) = self.sparse_images.get(&res_id).map(|s| s.tiling.clone()) else {
            return Ok(());
        };
        let mut tiles: Vec<u32> = Vec::new();
        for &(coord, region) in regions {
            tiles.extend(enumerate_region_tile_indices(&tiling, coord, region));
        }
        if tiles.is_empty() {
            return Ok(());
        }
        let mut updates: Vec<(u32, Option<(u64, u32)>)> = Vec::with_capacity(tiles.len());
        let mut cursor = 0usize;
        if ranges.is_empty() {
            for &tile_idx in &tiles {
                let target = heap_id.map(|hid| (hid, cursor as u32));
                updates.push((tile_idx, target));
                cursor += 1;
            }
        } else {
            for r in ranges {
                let count = r.tile_count as usize;
                for i in 0..count {
                    if cursor >= tiles.len() {
                        break;
                    }
                    let tile_idx = tiles[cursor];
                    cursor += 1;
                    match r.flag {
                        D3d12ExecTileRangeFlag::Skip => {}
                        D3d12ExecTileRangeFlag::Null => updates.push((tile_idx, None)),
                        D3d12ExecTileRangeFlag::ReuseSingleTile => {
                            updates.push((tile_idx, heap_id.map(|hid| (hid, r.heap_tile_offset))));
                        }
                        D3d12ExecTileRangeFlag::None => {
                            let ht = r.heap_tile_offset.saturating_add(i as u32);
                            updates.push((tile_idx, heap_id.map(|hid| (hid, ht))));
                        }
                    }
                }
            }
        }
        self.apply_tile_mapping_updates(res_id, &updates)
    }

    /// Executes `ID3D12CommandQueue::CopyTileMappings` across two reserved resources.
    pub fn copy_tile_mappings(
        &mut self,
        dst_res_id: u64,
        dst_coord: D3d12ExecTileCoordinate,
        src_res_id: u64,
        src_coord: D3d12ExecTileCoordinate,
        region: D3d12ExecTileRegion,
    ) -> Result<(), AlError> {
        let Some(src_state) = self.sparse_images.get(&src_res_id) else {
            return Ok(());
        };
        let Some(dst_state) = self.sparse_images.get(&dst_res_id) else {
            return Ok(());
        };
        let src_tiles = enumerate_region_tile_indices(&src_state.tiling, src_coord, region);
        let dst_tiles = enumerate_region_tile_indices(&dst_state.tiling, dst_coord, region);
        let n = src_tiles.len().min(dst_tiles.len());
        let mut updates = Vec::with_capacity(n);
        for i in 0..n {
            let mapping = src_state
                .mappings
                .get(src_tiles[i] as usize)
                .copied()
                .flatten();
            updates.push((dst_tiles[i], mapping));
        }
        self.apply_tile_mapping_updates(dst_res_id, &updates)
    }

    fn apply_tile_mapping_updates(
        &mut self,
        res_id: u64,
        updates: &[(u32, Option<(u64, u32)>)],
    ) -> Result<(), AlError> {
        if updates.is_empty() {
            return Ok(());
        }
        let _ = self.wait_all_pending_submissions();
        let (
            is_buffer,
            tiling,
            buffer_handle,
            buffer_size,
            image_handle,
            mem_type_bits,
            width,
            height,
            mip_tail_offset,
            mip_tail_size,
        ) = {
            let Some(sparse) = self.sparse_images.get_mut(&res_id) else {
                return Ok(());
            };
            for &(tile_idx, val) in updates {
                if let Some(slot) = sparse.mappings.get_mut(tile_idx as usize) {
                    *slot = val;
                }
            }
            if sparse.is_buffer {
                let Some(buf) = self.buffers.get(&res_id) else {
                    return Ok(());
                };
                (
                    true,
                    sparse.tiling.clone(),
                    buf.buffer,
                    buf.size_bytes,
                    VK_NULL_HANDLE,
                    sparse.memory_type_bits,
                    1,
                    1,
                    0,
                    0,
                )
            } else {
                let Some(img) = self.images.get(&res_id) else {
                    return Ok(());
                };
                (
                    false,
                    sparse.tiling.clone(),
                    VK_NULL_HANDLE,
                    0,
                    img.image,
                    sparse.memory_type_bits,
                    img.width,
                    img.height,
                    sparse.mip_tail_offset,
                    sparse.mip_tail_size,
                )
            }
        };
        let Some(bind_sparse) = self.fns.queue_bind_sparse else {
            return Ok(());
        };

        let mut buf_binds: Vec<VkSparseMemoryBind> = Vec::new();
        let mut img_binds: Vec<VkSparseImageMemoryBind> = Vec::new();
        let mut opaque_binds: Vec<VkSparseMemoryBind> = Vec::new();
        let tw = tiling.tile_shape.width_in_texels.max(1);
        let th = tiling.tile_shape.height_in_texels.max(1);
        let td = tiling.tile_shape.depth_in_texels.max(1);

        for &(tile_idx, target) in updates {
            let (mem, mem_off) = match target {
                Some((hid, heap_tile)) => {
                    let Some(heap) = self.heaps.get(&hid) else {
                        continue;
                    };
                    if mem_type_bits != 0 && (mem_type_bits & (1u32 << heap.memory_type_index)) == 0
                    {
                        continue;
                    }
                    let byte_off = u64::from(heap_tile) * D3D12_STANDARD_TILE_SIZE_BYTES;
                    if byte_off.saturating_add(D3D12_STANDARD_TILE_SIZE_BYTES) > heap.size_bytes {
                        continue;
                    }
                    (heap.memory, byte_off)
                }
                None => (VK_NULL_HANDLE, 0),
            };
            if is_buffer {
                let off = u64::from(tile_idx) * D3D12_STANDARD_TILE_SIZE_BYTES;
                if off < buffer_size {
                    let bind_size = D3D12_STANDARD_TILE_SIZE_BYTES.min(buffer_size - off);
                    buf_binds.push(VkSparseMemoryBind {
                        resource_offset: off,
                        size: bind_size,
                        memory: mem,
                        memory_offset: mem_off,
                        flags: 0,
                    });
                }
                continue;
            }
            match tile_index_to_location(&tiling, tile_idx) {
                Some(TileIndexLoc::Standard { mip, x, y, z }) => {
                    let mw = (width >> mip).max(1);
                    let mh = (height >> mip).max(1);
                    let ox = x * tw;
                    let oy = y * th;
                    let oz = z * td;
                    if ox >= mw || oy >= mh {
                        continue;
                    }
                    img_binds.push(VkSparseImageMemoryBind {
                        subresource: VkImageSubresource {
                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                            mip_level: mip,
                            array_layer: 0,
                        },
                        offset: VkOffset3D {
                            x: ox as i32,
                            y: oy as i32,
                            z: oz as i32,
                        },
                        extent: VkExtent3D {
                            width: tw.min(mw - ox),
                            height: th.min(mh - oy),
                            depth: 1,
                        },
                        memory: mem,
                        memory_offset: mem_off,
                        flags: 0,
                    });
                }
                Some(TileIndexLoc::Packed(packed_idx)) => {
                    let tile_byte_off = u64::from(packed_idx) * D3D12_STANDARD_TILE_SIZE_BYTES;
                    let bind_size = if mip_tail_size > tile_byte_off {
                        D3D12_STANDARD_TILE_SIZE_BYTES.min(mip_tail_size - tile_byte_off)
                    } else {
                        D3D12_STANDARD_TILE_SIZE_BYTES
                    };
                    opaque_binds.push(VkSparseMemoryBind {
                        resource_offset: mip_tail_offset.saturating_add(tile_byte_off),
                        size: bind_size,
                        memory: mem,
                        memory_offset: mem_off,
                        flags: 0,
                    });
                }
                None => {}
            }
        }

        if buf_binds.is_empty() && img_binds.is_empty() && opaque_binds.is_empty() {
            return Ok(());
        }
        let buf_bind_info = VkSparseBufferMemoryBindInfo {
            buffer: buffer_handle,
            bind_count: buf_binds.len() as u32,
            p_binds: buf_binds.as_ptr(),
        };
        let img_bind_info = VkSparseImageMemoryBindInfo {
            image: image_handle,
            bind_count: img_binds.len() as u32,
            p_binds: img_binds.as_ptr(),
        };
        let opaque_bind_info = VkSparseImageOpaqueMemoryBindInfo {
            image: image_handle,
            bind_count: opaque_binds.len() as u32,
            p_binds: opaque_binds.as_ptr(),
        };
        let bind_info = VkBindSparseInfo {
            s_type: VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null::<VkSemaphore>(),
            buffer_bind_count: u32::from(!buf_binds.is_empty()),
            p_buffer_binds: if buf_binds.is_empty() {
                ptr::null()
            } else {
                &buf_bind_info
            },
            image_opaque_bind_count: u32::from(!opaque_binds.is_empty()),
            p_image_opaque_binds: if opaque_binds.is_empty() {
                ptr::null()
            } else {
                &opaque_bind_info
            },
            image_bind_count: u32::from(!img_binds.is_empty()),
            p_image_binds: if img_binds.is_empty() {
                ptr::null()
            } else {
                &img_bind_info
            },
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        let q = self.vk_dev.graphics_queue();
        let res = unsafe { bind_sparse(q, 1, &bind_info, 0) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkQueueBindSparse failed: {res}"),
            ));
        }
        unsafe {
            (self.vk_dev.device_fns().queue_wait_idle)(q);
        }
        Ok(())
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
        let _ = self.release_exec_resource_inner(res_id, true);
    }

    pub(super) fn ensure_resource(&mut self, spec: &D3d12ExecResourceSpec) -> Result<(), AlError> {
        if self.evicted_resources.contains(&spec.id) {
            return Ok(());
        }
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
                let bda = self
                    .vk_dev
                    .adapter_info()
                    .capabilities
                    .buffer_device_address;
                let p_next = if bda {
                    (&raw const flags_info).cast()
                } else {
                    ptr::null()
                };
                let destroy_buffer_fn = self.vk_dev.device_fns().destroy_buffer;
                let bind_buffer_fn = self.vk_dev.device_fns().bind_buffer_memory;
                let (memory, memory_offset, owns_memory) = match if *is_upload || *is_readback {
                    self.alloc_dedicated_memory(
                        spec.id,
                        reqs.size.max(alloc_bytes),
                        mem_idx,
                        p_next,
                    )
                } else {
                    self.alloc_committed_memory_or_slab(
                        spec.id,
                        VkMemoryRequirements {
                            size: reqs.size.max(alloc_bytes),
                            alignment: reqs.alignment,
                            memory_type_bits: reqs.memory_type_bits,
                        },
                        mem_idx,
                        bda,
                        p_next,
                    )
                } {
                    Ok(v) => v,
                    Err(err) => {
                        unsafe { destroy_buffer_fn(dev, buf, ptr::null()) };
                        return Err(err);
                    }
                };
                if unsafe { bind_buffer_fn(dev, buf, memory, memory_offset) } != VK_SUCCESS {
                    unsafe { destroy_buffer_fn(dev, buf, ptr::null()) };
                    self.release_exec_resource_inner(spec.id, false);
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
                        memory_offset,
                        owns_memory,
                        size_bytes: alloc_bytes,
                        host_visible,
                    },
                );
            }
            _ => {
                let Some(mut params) = spec.kind.normalized_texture_params() else {
                    return Ok(());
                };
                let dim = params.dimension;
                let w = params.width.max(1);
                let h = if dim == 2 { 1 } else { params.height.max(1) };
                let d_eff = params.depth_or_array_size.max(1);
                let sc = params.sample_count.max(1);
                let mips = params.mip_levels.max(1);
                params.width = w;
                params.height = h;
                params.depth_or_array_size = d_eff;
                params.sample_count = sc;
                params.mip_levels = mips;
                let dxgi_format = params.dxgi_format;
                let expected_type = match dim {
                    2 => VK_IMAGE_TYPE_1D,
                    4 => VK_IMAGE_TYPE_3D,
                    _ => VK_IMAGE_TYPE_2D,
                };
                let expected_depth = if expected_type == VK_IMAGE_TYPE_3D {
                    d_eff
                } else {
                    1
                };
                let expected_layers = if expected_type == VK_IMAGE_TYPE_3D {
                    1
                } else {
                    d_eff
                };
                if let Some(existing) = self.images.get(&spec.id) {
                    if existing.image_type == expected_type
                        && existing.width == w
                        && existing.height == h
                        && existing.depth == expected_depth
                        && existing.array_layers == expected_layers
                        && existing.sample_count == sc
                        && existing.dxgi_format == dxgi_format
                    {
                        return Ok(());
                    }
                    self.destroy_resource(spec.id);
                }
                let dfns = self.vk_dev.device_fns();
                let dev = self.vk_dev.vk_device();
                if let Some((heap_id, heap_offset)) = spec.placed_heap {
                    if let Some(heap) = self.heaps.get(&heap_id) {
                        let alloc = self.alloc_raw_texture_with_flags(params, 0)?;
                        let compat =
                            (alloc.reqs.memory_type_bits & (1u32 << heap.memory_type_index)) != 0
                                && (heap_offset % alloc.reqs.alignment.max(1) == 0)
                                && heap_offset.saturating_add(alloc.reqs.size) <= heap.size_bytes;
                        if compat
                            && unsafe {
                                (dfns.bind_image_memory)(dev, alloc.image, heap.memory, heap_offset)
                            } == VK_SUCCESS
                        {
                            self.placed_bound_count += 1;
                            self.images.insert(
                                spec.id,
                                GpuImageRes {
                                    image: alloc.image,
                                    memory: heap.memory,
                                    owns_memory: false,
                                    image_type: alloc.image_type,
                                    vk_format: alloc.vk_format,
                                    dxgi_format,
                                    width: w,
                                    height: h,
                                    depth: alloc.depth,
                                    array_layers: alloc.array_layers,
                                    mip_levels: mips,
                                    sample_count: sc,
                                    is_depth: alloc.is_depth,
                                    current_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                                    views: BTreeMap::new(),
                                },
                            );
                            return Ok(());
                        }
                        unsafe {
                            (dfns.destroy_image)(dev, alloc.image, ptr::null());
                        }
                        self.placed_fallback_count += 1;
                    }
                }
                let alloc = self.alloc_raw_texture_with_flags(params, 0)?;
                let img = alloc.image;
                let vk_format = alloc.vk_format;
                let eff_depth = alloc.is_depth;
                let image_type = alloc.image_type;
                let eff_depth_dim = alloc.depth;
                let eff_layers = alloc.array_layers;
                let reqs = alloc.reqs;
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
                let destroy_image_fn = self.vk_dev.device_fns().destroy_image;
                let bind_image_fn = self.vk_dev.device_fns().bind_image_memory;
                let (memory, memory_offset, owns_memory) = match self
                    .alloc_committed_memory_or_slab(spec.id, reqs, mem_idx, false, ptr::null())
                {
                    Ok(v) => v,
                    Err(err) => {
                        unsafe { destroy_image_fn(dev, img, ptr::null()) };
                        return Err(err);
                    }
                };
                if unsafe { bind_image_fn(dev, img, memory, memory_offset) } != VK_SUCCESS {
                    unsafe { destroy_image_fn(dev, img, ptr::null()) };
                    self.release_exec_resource_inner(spec.id, false);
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
                        owns_memory,
                        image_type,
                        vk_format,
                        dxgi_format,
                        width: w,
                        height: h,
                        depth: eff_depth_dim,
                        array_layers: eff_layers,
                        mip_levels: mips,
                        sample_count: sc,
                        is_depth: eff_depth,
                        current_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                        views: BTreeMap::new(),
                    },
                );
            }
        }
        Ok(())
    }

    fn create_cached_image_view(
        &self,
        img: &mut GpuImageRes,
        key: ImageViewKey,
    ) -> Result<VkImageView, AlError> {
        if let Some(&v) = img.views.get(&key) {
            return Ok(v);
        }
        let ci = VkImageViewCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image: img.image,
            view_type: key.view_type,
            format: key.vk_format,
            components: key.components,
            subresource_range: VkImageSubresourceRange {
                aspect_mask: key.aspect_mask,
                base_mip_level: key.base_mip,
                level_count: key.level_count,
                base_array_layer: key.base_layer,
                layer_count: key.layer_count,
            },
        };
        let mut view: VkImageView = VK_NULL_HANDLE;
        let res = unsafe {
            (self.vk_dev.device_fns().create_image_view)(
                self.vk_dev.vk_device(),
                &ci,
                ptr::null(),
                &mut view,
            )
        };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!(
                    "vkCreateImageView failed ({res}): fmt={} img_fmt={} view_type={} swizzle={:?}",
                    key.vk_format, img.vk_format, key.view_type, key.components
                ),
            ));
        }
        img.views.insert(key, view);
        Ok(view)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn get_or_create_aspect_layered_view(
        &self,
        img: &mut GpuImageRes,
        base_mip: u32,
        level_count: u32,
        first_array_slice: u32,
        array_size: u32,
        is_array_view: bool,
        is_3d_view: bool,
        aspect_override: Option<VkFlags>,
    ) -> Result<VkImageView, AlError> {
        let base = base_mip.min(img.mip_levels.saturating_sub(1));
        let max_avail = img.mip_levels.saturating_sub(base).max(1);
        let levels = if level_count == 0 || level_count == u32::MAX {
            max_avail
        } else {
            level_count.min(max_avail)
        };
        let aspect = aspect_override.unwrap_or_else(|| {
            super::barriers::image_barrier_aspect_mask(img.is_depth, img.vk_format)
        });
        let (view_type, base_layer, layer_count) =
            if is_3d_view && img.image_type == VK_IMAGE_TYPE_3D {
                (VK_IMAGE_VIEW_TYPE_3D, 0, 1)
            } else {
                let max_layers = if img.image_type == VK_IMAGE_TYPE_3D {
                    (img.depth >> base).max(1)
                } else {
                    img.array_layers.max(1)
                };
                let bl = first_array_slice.min(max_layers - 1);
                let avail = max_layers - bl;
                let lc = if array_size == 0 || array_size == u32::MAX {
                    avail
                } else {
                    array_size.min(avail).max(1)
                };
                let vt = if img.image_type == VK_IMAGE_TYPE_1D {
                    if is_array_view || lc > 1 {
                        VK_IMAGE_VIEW_TYPE_1D_ARRAY
                    } else {
                        VK_IMAGE_VIEW_TYPE_1D
                    }
                } else if is_array_view || lc > 1 {
                    VK_IMAGE_VIEW_TYPE_2D_ARRAY
                } else {
                    VK_IMAGE_VIEW_TYPE_2D_VAL
                };
                (vt, bl, lc)
            };
        let key = ImageViewKey {
            view_type,
            vk_format: img.vk_format,
            components: [0, 0, 0, 0],
            aspect_mask: aspect,
            base_mip: base,
            level_count: levels,
            base_layer,
            layer_count,
        };
        self.create_cached_image_view(img, key)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn get_or_create_layered_view(
        &self,
        img: &mut GpuImageRes,
        base_mip: u32,
        level_count: u32,
        first_array_slice: u32,
        array_size: u32,
        is_array_view: bool,
        is_3d_view: bool,
    ) -> Result<VkImageView, AlError> {
        self.get_or_create_aspect_layered_view(
            img,
            base_mip,
            level_count,
            first_array_slice,
            array_size,
            is_array_view,
            is_3d_view,
            None,
        )
    }

    pub(super) fn get_or_create_view(
        &self,
        img: &mut GpuImageRes,
        base_mip: u32,
        level_count: u32,
    ) -> Result<VkImageView, AlError> {
        self.get_or_create_layered_view(img, base_mip, level_count, 0, 1, false, false)
    }

    pub(super) fn get_or_create_view_for_id(
        &mut self,
        res_id: u64,
        base_mip: u32,
        level_count: u32,
    ) -> Result<VkImageView, AlError> {
        self.get_or_create_layered_view_for_id(res_id, base_mip, level_count, 0, 1, false, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn get_or_create_aspect_layered_view_for_id(
        &mut self,
        res_id: u64,
        base_mip: u32,
        level_count: u32,
        first_array_slice: u32,
        array_size: u32,
        is_array_view: bool,
        is_3d_view: bool,
        aspect_override: Option<VkFlags>,
    ) -> Result<VkImageView, AlError> {
        let mut img = self.images.remove(&res_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("missing image {res_id}"))
        })?;
        let out = self.get_or_create_aspect_layered_view(
            &mut img,
            base_mip,
            level_count,
            first_array_slice,
            array_size,
            is_array_view,
            is_3d_view,
            aspect_override,
        );
        self.images.insert(res_id, img);
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn get_or_create_layered_view_for_id(
        &mut self,
        res_id: u64,
        base_mip: u32,
        level_count: u32,
        first_array_slice: u32,
        array_size: u32,
        is_array_view: bool,
        is_3d_view: bool,
    ) -> Result<VkImageView, AlError> {
        self.get_or_create_aspect_layered_view_for_id(
            res_id,
            base_mip,
            level_count,
            first_array_slice,
            array_size,
            is_array_view,
            is_3d_view,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn get_or_create_srv_view_for_id(
        &mut self,
        res_id: u64,
        srv_dxgi_format: u32,
        view_dimension: u32,
        shader_4_component_mapping: u32,
        most_detailed_mip: u32,
        mip_levels: u32,
        first_array_slice: u32,
        array_size: u32,
    ) -> Result<VkImageView, AlError> {
        let mut img = self.images.remove(&res_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("missing image {res_id}"))
        })?;
        let base = most_detailed_mip.min(img.mip_levels.saturating_sub(1));
        let max_avail = img.mip_levels.saturating_sub(base).max(1);
        let levels = if mip_levels == 0 || mip_levels == u32::MAX {
            max_avail
        } else {
            mip_levels.min(max_avail)
        };
        let eff_dxgi = if srv_dxgi_format == 0 {
            img.dxgi_format
        } else {
            srv_dxgi_format
        };
        let (vk_format, aspect_mask) = if img.is_depth {
            let aspect = if matches!(eff_dxgi, 22 | 47) && matches!(img.vk_format, 129 | 130) {
                VK_IMAGE_ASPECT_STENCIL_BIT
            } else {
                VK_IMAGE_ASPECT_DEPTH_BIT
            };
            (img.vk_format, aspect)
        } else {
            let same_class = eff_dxgi == img.dxgi_format
                || (bc_block_bytes(eff_dxgi) == bc_block_bytes(img.dxgi_format)
                    && (bc_block_bytes(eff_dxgi).is_some()
                        || dxgi_format_byte_size(eff_dxgi)
                            == dxgi_format_byte_size(img.dxgi_format)));
            let fmt = if same_class && eff_dxgi != 0 {
                dxgi_to_vk_image_format(eff_dxgi, false)
            } else {
                img.vk_format
            };
            (fmt, VK_IMAGE_ASPECT_COLOR_BIT)
        };
        let components =
            decode_d3d12_shader_4_component_mapping(shader_4_component_mapping, eff_dxgi);
        let view_type = d3d12_srv_view_type(
            view_dimension,
            img.array_layers,
            img.image_type == VK_IMAGE_TYPE_3D,
        );
        let (base_layer, layer_count) = if img.image_type == VK_IMAGE_TYPE_3D {
            (0, 1)
        } else {
            let max_layers = img.array_layers.max(1);
            let bl = first_array_slice.min(max_layers - 1);
            let avail = max_layers - bl;
            let lc = match view_type {
                super::ffi::VK_IMAGE_VIEW_TYPE_2D_VAL | super::ffi::VK_IMAGE_VIEW_TYPE_1D => 1,
                super::ffi::VK_IMAGE_VIEW_TYPE_CUBE => 6.min(avail),
                super::ffi::VK_IMAGE_VIEW_TYPE_CUBE_ARRAY => {
                    let req = if array_size == 0 || array_size == u32::MAX {
                        avail
                    } else {
                        array_size.min(avail)
                    };
                    let mult6 = (req / 6) * 6;
                    if mult6 >= 6 {
                        mult6
                    } else {
                        avail
                    }
                }
                _ => {
                    if array_size == 0 || array_size == u32::MAX {
                        avail
                    } else {
                        array_size.min(avail).max(1)
                    }
                }
            };
            (bl, lc)
        };
        let key = ImageViewKey {
            view_type,
            vk_format,
            components,
            aspect_mask,
            base_mip: base,
            level_count: levels,
            base_layer,
            layer_count,
        };
        let out = self.create_cached_image_view(&mut img, key);
        self.images.insert(res_id, img);
        out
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

    fn alloc_transient_host_buffer(
        &mut self,
        needed: u64,
        usage: VkFlags,
        label: &str,
        fill_fn: impl FnOnce(&mut [u8]),
    ) -> Result<VkBuffer, AlError> {
        let alloc_bytes = needed.max(256);
        let props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let (buf, mem) = self
            .vk_dev
            .create_buffer_with_memory(alloc_bytes, usage, props, props)?;
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mut mapped: *mut c_void = ptr::null_mut();
        let map_res = unsafe { (dfns.map_memory)(dev, mem, 0, alloc_bytes, 0, &mut mapped) };
        if map_res != VK_SUCCESS {
            unsafe {
                (dfns.destroy_buffer)(dev, buf, ptr::null());
                (dfns.free_memory)(dev, mem, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkMapMemory({label}) failed: {map_res}"),
            ));
        }
        unsafe {
            let slice = std::slice::from_raw_parts_mut(mapped.cast::<u8>(), alloc_bytes as usize);
            slice.fill(0);
            fill_fn(slice);
            (dfns.unmap_memory)(dev, mem);
        }
        self.inline_ubo_bufs.push(GpuBufferRes {
            buffer: buf,
            memory: mem,
            memory_offset: 0,
            owns_memory: true,
            size_bytes: alloc_bytes,
            host_visible: true,
        });
        Ok(buf)
    }

    pub(super) fn alloc_inline_ubo(&mut self, words: &[u32]) -> Result<VkBuffer, AlError> {
        let needed = (words.len() * 4).max(256) as u64;
        self.alloc_transient_host_buffer(
            needed,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            "inline_ubo",
            |dst| {
                if !words.is_empty() {
                    let src_bytes = unsafe {
                        std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4)
                    };
                    dst[..src_bytes.len()].copy_from_slice(src_bytes);
                }
            },
        )
    }

    pub(super) fn alloc_staging_fill_buffer(
        &mut self,
        total_bytes: u64,
        pattern: &[u8],
    ) -> Result<VkBuffer, AlError> {
        let len = total_bytes as usize;
        self.alloc_transient_host_buffer(
            total_bytes.max(4),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            "staging_fill",
            |dst| {
                if pattern.is_empty() || len == 0 {
                    return;
                }
                let p_len = pattern.len();
                let mut off = 0usize;
                while off < len {
                    let chunk = (len - off).min(p_len);
                    dst[off..off + chunk].copy_from_slice(&pattern[..chunk]);
                    off += chunk;
                }
            },
        )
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
