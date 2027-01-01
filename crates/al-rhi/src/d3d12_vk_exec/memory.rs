//! Persistent GPU resource, placed-heap, image-view, CPU upload/readback, and
//! inline constant buffer management for [`super::D3d12VkExecutor`].

use super::ffi::{
    bc_block_bytes, d3d12_srv_view_type, decode_d3d12_shader_4_component_mapping,
    dxgi_format_byte_size, dxgi_to_vk_image_format, VkBindSparseInfo, VkExtent3D,
    VkImageFormatListCreateInfo, VkImageSparseMemoryRequirementsInfo2, VkImageSubresource,
    VkOffset3D, VkSparseBufferMemoryBindInfo, VkSparseImageMemoryBind, VkSparseImageMemoryBindInfo,
    VkSparseImageMemoryRequirements, VkSparseImageMemoryRequirements2,
    VkSparseImageOpaqueMemoryBindInfo, VkSparseMemoryBind, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT,
    VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT,
    VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
    VK_IMAGE_CREATE_EXTENDED_USAGE_BIT, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, VK_IMAGE_VIEW_TYPE_1D,
    VK_IMAGE_VIEW_TYPE_1D_ARRAY, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_2D_VAL,
    VK_IMAGE_VIEW_TYPE_3D, VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_SPARSE_MEMORY_REQUIREMENTS_INFO_2,
};
#[cfg(test)]
use super::types::compute_resource_tiling;
use super::types::{
    compute_resource_tiling_for_dim, D3d12ExecHeapSpec, D3d12ExecResourceKind,
    D3d12ExecResourceSpec, D3d12ExecResourceTiling, D3d12ExecSubresourceTiling,
    D3d12ExecTextureParams, D3d12ExecTileCoordinate, D3d12ExecTileRange, D3d12ExecTileRangeFlag,
    D3d12ExecTileRegion, D3d12ExecTileShape, D3d12PackedMipInfo, D3D12_STANDARD_TILE_SIZE_BYTES,
};
use super::D3d12VkExecutor;
use crate::vulkan::{
    VkBuffer, VkBufferCreateInfo, VkDeviceMemory, VkFlags, VkImage, VkImageCreateInfo,
    VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView, VkImageViewCreateInfo,
    VkMemoryAllocateInfo, VkMemoryRequirements, VkSemaphore, VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
    VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_CREATE_SPARSE_BINDING_BIT,
    VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL,
    VK_IMAGE_TYPE_1D, VK_IMAGE_TYPE_2D, VK_IMAGE_TYPE_3D, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_SAMPLED_BIT,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_SAMPLE_COUNT_1_BIT,
    VK_SHARING_MODE_CONCURRENT, VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, VK_SUCCESS,
};
use al_core::{AlError, ErrorKind};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;

// Vulkan 1.1 core dedicated-allocation structure type (`VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO`).
const VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO: u32 = 1_000_127_001;
const VK_ERROR_OUT_OF_HOST_MEMORY: i32 = -1;
const VK_ERROR_OUT_OF_DEVICE_MEMORY: i32 = -2;

#[repr(C)]
struct VkMemoryDedicatedAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    image: VkImage,
    buffer: VkBuffer,
}

pub(super) struct GpuBufferRes {
    pub buffer: VkBuffer,
    pub memory: VkDeviceMemory,
    pub memory_offset: u64,
    pub memory_size: u64,
    pub owns_memory: bool,
    pub size_bytes: u64,
    pub host_visible: bool,
    pub mapped_addr: usize,
    pub pending_write_stage2: u64,
    pub pending_write_access2: u64,
    pub pending_read_stage2: u64,
    pub visible_read_stage2: u64,
    pub visible_read_access2: u64,
}

pub(super) struct InlineUboChunk {
    pub buffer: VkBuffer,
    pub memory: VkDeviceMemory,
    pub size_bytes: u64,
    pub mapped_addr: usize,
    pub used_bytes: u64,
}

/// Allocated raw Vulkan image and geometry/memory requirements before binding backing storage.
pub(super) struct RawTextureAlloc {
    pub image: VkImage,
    pub vk_format: u32,
    pub is_depth: bool,
    pub has_storage_usage: bool,
    pub has_fsr_attachment_usage: bool,
    pub is_mutable: bool,
    pub is_exclusive: bool,
    pub image_type: u32,
    pub depth: u32,
    pub array_layers: u32,
    pub reqs: VkMemoryRequirements,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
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
    pub memory_offset: u64,
    pub memory_size: u64,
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
    pub is_rtv: bool,
    pub has_storage_usage: bool,
    pub has_fsr_attachment_usage: bool,
    pub is_sparse: bool,
    pub is_mutable: bool,
    pub is_exclusive: bool,
    pub owner_queue_family: Option<u32>,
    pub pending_write_stage2: u64,
    pub pending_write_access2: u64,
    pub current_layout: u32,
    /// Per-subresource Vulkan image layouts when individual mips or array layers diverge
    /// from `current_layout`. Indexed as `layer * mip_levels + mip`.
    /// Empty on the fast path when all subresources share `current_layout`.
    pub subresource_layouts: Vec<u32>,
    pub views: super::FxHashMap<ImageViewKey, VkImageView>,
}

impl GpuImageRes {
    #[inline]
    #[must_use]
    pub(super) fn is_split(&self) -> bool {
        !self.subresource_layouts.is_empty()
    }

    #[inline]
    #[must_use]
    pub(super) fn is_uniform_layout(&self, layout: u32) -> bool {
        self.subresource_layouts.is_empty() && self.current_layout == layout
    }

    #[inline]
    #[must_use]
    pub(super) fn resolve_subrange_bounds(
        &self,
        base_mip_level: u32,
        level_count: u32,
        base_array_layer: u32,
        layer_count: u32,
    ) -> (u32, u32, u32, u32) {
        let mips = self.mip_levels.max(1);
        let layers = self.array_layers.max(1);
        let base_mip = base_mip_level.min(mips);
        let mip_end = if level_count == u32::MAX {
            mips
        } else {
            base_mip.saturating_add(level_count).min(mips)
        };
        let base_layer = base_array_layer.min(layers);
        let layer_end = if layer_count == u32::MAX {
            layers
        } else {
            base_layer.saturating_add(layer_count).min(layers)
        };
        (base_mip, mip_end, base_layer, layer_end)
    }

    #[inline]
    #[must_use]
    pub(super) fn subresource_layout(&self, mip: u32, layer: u32) -> u32 {
        if self.subresource_layouts.is_empty() {
            return self.current_layout;
        }
        let mips = self.mip_levels.max(1) as usize;
        let idx = (layer as usize)
            .saturating_mul(mips)
            .saturating_add(mip as usize);
        self.subresource_layouts
            .get(idx)
            .copied()
            .unwrap_or(self.current_layout)
    }

    /// Returns `Some(layout)` if every subresource in the clamped range shares `layout`,
    /// or `None` if the range is empty or contains mixed layouts.
    #[must_use]
    pub(super) fn uniform_layout_in_range(
        &self,
        base_mip_level: u32,
        level_count: u32,
        base_array_layer: u32,
        layer_count: u32,
    ) -> Option<u32> {
        let (base_mip, mip_end, base_layer, layer_end) = self.resolve_subrange_bounds(
            base_mip_level,
            level_count,
            base_array_layer,
            layer_count,
        );
        if base_mip >= mip_end || base_layer >= layer_end {
            return None;
        }
        if self.subresource_layouts.is_empty() {
            return Some(self.current_layout);
        }
        let first = self.subresource_layout(base_mip, base_layer);
        for layer in base_layer..layer_end {
            for mip in base_mip..mip_end {
                if self.subresource_layout(mip, layer) != first {
                    return None;
                }
            }
        }
        Some(first)
    }

    #[inline]
    pub(super) fn set_whole_layout(&mut self, layout: u32) {
        self.current_layout = layout;
        self.subresource_layouts.clear();
    }

    /// Updates the tracked layout for the specified subresource range.
    /// Splits `subresource_layouts` only when a partial range diverges from `current_layout`,
    /// and coalesces back to the uniform fast path when all subresources converge.
    pub(super) fn set_subresource_range_layout(
        &mut self,
        base_mip_level: u32,
        level_count: u32,
        base_array_layer: u32,
        layer_count: u32,
        new_layout: u32,
    ) {
        let mips = self.mip_levels.max(1);
        let layers = self.array_layers.max(1);
        let (base_mip, mip_end, base_layer, layer_end) = self.resolve_subrange_bounds(
            base_mip_level,
            level_count,
            base_array_layer,
            layer_count,
        );
        if base_mip >= mip_end || base_layer >= layer_end {
            return;
        }
        if base_mip == 0 && mip_end >= mips && base_layer == 0 && layer_end >= layers {
            self.set_whole_layout(new_layout);
            return;
        }
        let total = (mips as usize) * (layers as usize);
        if self.subresource_layouts.is_empty() {
            if self.current_layout == new_layout {
                return;
            }
            self.subresource_layouts.resize(total, self.current_layout);
        } else if self.subresource_layouts.len() != total {
            self.subresource_layouts.resize(total, self.current_layout);
        }
        let mips_usize = mips as usize;
        for layer in base_layer..layer_end {
            let row = (layer as usize) * mips_usize;
            for mip in base_mip..mip_end {
                self.subresource_layouts[row + mip as usize] = new_layout;
            }
        }
        if self.subresource_layouts.iter().all(|&l| l == new_layout) {
            self.set_whole_layout(new_layout);
        }
    }

    /// Collects contiguous `(base_mip, level_count, base_layer, layer_count, layout)` runs
    /// covering the clamped range. On the uniform fast path, emits exactly one run.
    /// Iterates contiguous `(base_mip, mip_count, base_layer, layer_count, layout)` runs across
    /// the resolved subresource range without allocating on the uniform-layout fast path.
    pub(super) fn for_each_layout_run(
        &self,
        base_mip_level: u32,
        level_count: u32,
        base_array_layer: u32,
        layer_count: u32,
        mut f: impl FnMut(u32, u32, u32, u32, u32),
    ) {
        let (base_mip, mip_end, base_layer, layer_end) = self.resolve_subrange_bounds(
            base_mip_level,
            level_count,
            base_array_layer,
            layer_count,
        );
        if base_mip >= mip_end || base_layer >= layer_end {
            return;
        }
        if self.subresource_layouts.is_empty() {
            f(
                base_mip,
                mip_end - base_mip,
                base_layer,
                layer_end - base_layer,
                self.current_layout,
            );
            return;
        }
        let mut runs: Vec<(u32, u32, u32, u32, u32)> = Vec::new();
        for layer in base_layer..layer_end {
            let mut cur_start = base_mip;
            let mut cur_layout = self.subresource_layout(base_mip, layer);
            let layer_runs_start = runs.len();
            for mip in (base_mip + 1)..mip_end {
                let l = self.subresource_layout(mip, layer);
                if l != cur_layout {
                    runs.push((cur_start, mip - cur_start, layer, 1, cur_layout));
                    cur_start = mip;
                    cur_layout = l;
                }
            }
            runs.push((cur_start, mip_end - cur_start, layer, 1, cur_layout));
            // Merge adjacent layers that have a single matching uniform run across the whole mip range.
            if runs.len() - layer_runs_start == 1 && layer_runs_start > 0 {
                let (rm, rc, rl, _rlc, rlay) = runs[layer_runs_start];
                let (pm, pc, pl, plc, play) = runs[layer_runs_start - 1];
                if pm == rm && pc == rc && play == rlay && pl + plc == rl {
                    runs[layer_runs_start - 1].3 += 1;
                    runs.pop();
                }
            }
        }
        for (bm, mc, bl, lc, lay) in runs {
            f(bm, mc, bl, lc, lay);
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(super) fn collect_layout_runs(
        &self,
        base_mip_level: u32,
        level_count: u32,
        base_array_layer: u32,
        layer_count: u32,
    ) -> Vec<(u32, u32, u32, u32, u32)> {
        let mut runs = Vec::new();
        self.for_each_layout_run(
            base_mip_level,
            level_count,
            base_array_layer,
            layer_count,
            |bm, mc, bl, lc, lay| runs.push((bm, mc, bl, lc, lay)),
        );
        runs
    }
}

/// Returns `true` when `dxgi_format` is a `*_TYPELESS` format that D3D12 allows casting across
/// compatible view formats.
#[must_use]
pub(super) const fn is_dxgi_typeless(dxgi_format: u32) -> bool {
    matches!(
        dxgi_format,
        1 | 5
            | 9
            | 15
            | 19
            | 21
            | 22
            | 23
            | 27
            | 33
            | 39
            | 44
            | 46
            | 47
            | 48
            | 53
            | 60
            | 70
            | 73
            | 76
            | 79
            | 82
            | 90
            | 92
            | 94
            | 97
    )
}

/// Returns the paired `[linear_vk_format, srgb_vk_format]` for DXGI formats that have an sRGB
/// view pair (allowing sRGB/linear view aliasing via `VkImageFormatListCreateInfo` without
/// disabling GPU Delta Color Compression).
#[must_use]
pub(super) const fn paired_srgb_linear_vk_formats(dxgi_format: u32) -> Option<[u32; 2]> {
    match dxgi_format {
        28 | 29 => Some([37, 43]),           // R8G8B8A8_UNORM / SRGB
        87 | 88 | 91 | 93 => Some([44, 50]), // B8G8R8A8_UNORM / SRGB
        71 | 72 => Some([133, 134]),         // BC1_RGBA_UNORM / SRGB
        74 | 75 => Some([135, 136]),         // BC2_UNORM / SRGB
        77 | 78 => Some([137, 138]),         // BC3_UNORM / SRGB
        98 | 99 => Some([145, 146]),         // BC7_UNORM / SRGB
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ImageCreateSpec {
    pub usage: VkFlags,
    pub create_flags: VkFlags,
    pub sharing_mode: u32,
    pub has_storage_usage: bool,
    pub is_mutable: bool,
    pub format_list: Option<[u32; 2]>,
}

/// Computes spec-accurate Vulkan image usage, create flags, sharing mode, and optional format list
/// for a D3D12 texture specification.
#[must_use]
pub(super) fn compute_image_create_spec(
    params: D3d12ExecTextureParams,
    base_create_flags: VkFlags,
    vk_format: u32,
    supports_storage_tiling: bool,
    queue_family_count: usize,
    has_ownership_transfers: bool,
) -> ImageCreateSpec {
    let effective_depth = matches!(vk_format, 124..=130);
    let is_sparse = (base_create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0;
    let image_type = match params.dimension {
        2 => VK_IMAGE_TYPE_1D,
        4 => VK_IMAGE_TYPE_3D,
        _ => VK_IMAGE_TYPE_2D,
    };
    let eff_w = params.width.max(1);
    let eff_h = if image_type == VK_IMAGE_TYPE_1D {
        1
    } else {
        params.height.max(1)
    };
    let eff_layers = if image_type == VK_IMAGE_TYPE_3D {
        1
    } else {
        params.depth_or_array_size.max(1)
    };
    let sc = params.sample_count.max(1);
    let is_msaa = sc > 1;

    let mut usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        | VK_IMAGE_USAGE_SAMPLED_BIT;
    let mut has_storage_usage = false;
    if effective_depth {
        usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    } else {
        if params.is_rtv || is_msaa {
            usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        }
        if params.is_uav && !is_sparse && !is_msaa && supports_storage_tiling {
            usage |= crate::vulkan::VK_IMAGE_USAGE_STORAGE_BIT;
            has_storage_usage = true;
        }
    }

    let is_typeless = is_dxgi_typeless(params.dxgi_format);
    let paired_formats = if is_typeless {
        None
    } else {
        paired_srgb_linear_vk_formats(params.dxgi_format)
    };
    let mut eff_create_flags = base_create_flags;
    let mut is_mutable = false;
    let mut format_list = None;
    if !is_sparse && !effective_depth {
        if is_typeless
            || (params.is_rtv && paired_formats.is_some())
            || (has_storage_usage && matches!(params.dxgi_format, 17 | 18))
        {
            eff_create_flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            is_mutable = true;
            if is_typeless || has_storage_usage {
                eff_create_flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            }
            if is_typeless && bc_block_bytes(params.dxgi_format).is_some() {
                eff_create_flags |= VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT;
            }
            if !is_typeless && !matches!(params.dxgi_format, 17 | 18) {
                format_list = paired_formats;
            }
        }
        if image_type == VK_IMAGE_TYPE_3D {
            eff_create_flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
        }
    }
    if !is_sparse && image_type == VK_IMAGE_TYPE_2D && eff_layers >= 6 && eff_w == eff_h && sc == 1
    {
        eff_create_flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    }

    let sharing_mode = if queue_family_count <= 1 {
        VK_SHARING_MODE_EXCLUSIVE
    } else if has_ownership_transfers {
        if params.allow_simultaneous_access {
            VK_SHARING_MODE_CONCURRENT
        } else {
            VK_SHARING_MODE_EXCLUSIVE
        }
    } else {
        VK_SHARING_MODE_CONCURRENT
    };

    ImageCreateSpec {
        usage,
        create_flags: eff_create_flags,
        sharing_mode,
        has_storage_usage,
        is_mutable,
        format_list,
    }
}

pub(super) struct GpuHeapRes {
    pub memory: VkDeviceMemory,
    pub size_bytes: u64,
    pub memory_type_index: u32,
    pub host_visible: bool,
    pub mapped_addr: usize,
}

pub(super) struct VkSlabBacking {
    pub memory: VkDeviceMemory,
    pub mapped_addr: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlabBlockKey {
    pub memory_type_index: u32,
    pub bda: bool,
    pub host_visible: bool,
}

#[derive(Debug, Clone)]
pub(super) struct SlabBlock<K, B> {
    pub key: K,
    pub backing: B,
    pub size_bytes: u64,
    pub free_ranges: Vec<(u64, u64)>,
    pub free_bytes: u64,
    pub alloc_count: u32,
    pub pending_retire_count: u32,
}

impl<K, B> SlabBlock<K, B> {
    fn new(key: K, backing: B, size_bytes: u64) -> Self {
        Self {
            key,
            backing,
            size_bytes,
            free_ranges: vec![(0, size_bytes)],
            free_bytes: size_bytes,
            alloc_count: 0,
            pending_retire_count: 0,
        }
    }

    /// Best-fit aligned range search within this slab: minimizes `(range_len, align_pad, r_idx)`.
    fn find_best_range(&self, size: u64, align: u64) -> Option<(usize, u64, u64, u64)> {
        let align = align.max(1);
        let mut best: Option<(u64, u64, usize, u64)> = None;
        for (r_idx, &(r_start, r_end)) in self.free_ranges.iter().enumerate() {
            let rem = r_start % align;
            let aligned = if rem == 0 {
                r_start
            } else {
                match r_start.checked_add(align - rem) {
                    Some(v) => v,
                    None => continue,
                }
            };
            if aligned.checked_add(size).is_some_and(|end| end <= r_end) {
                let range_len = r_end - r_start;
                let pad = aligned - r_start;
                let cand = (range_len, pad, r_idx, aligned);
                if best.map_or(true, |b| (cand.0, cand.1, cand.2) < (b.0, b.1, b.2)) {
                    best = Some(cand);
                }
            }
        }
        best.map(|(range_len, pad, r_idx, aligned)| (r_idx, aligned, range_len, pad))
    }

    fn alloc_at_range(&mut self, r_idx: usize, aligned: u64, size: u64) {
        let (r_start, r_end) = self.free_ranges.remove(r_idx);
        if aligned > r_start {
            self.free_ranges.push((r_start, aligned));
        }
        let end = aligned.saturating_add(size);
        if end < r_end {
            self.free_ranges.push((end, r_end));
        }
        self.free_ranges.sort_unstable_by_key(|r| r.0);
        self.free_bytes = self.free_bytes.saturating_sub(size);
        self.alloc_count = self.alloc_count.saturating_add(1);
    }

    fn free_and_coalesce(&mut self, off: u64, len: u64) {
        let end = off.saturating_add(len);
        self.free_ranges.push((off, end));
        self.free_ranges.sort_unstable_by_key(|r| r.0);
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(self.free_ranges.len());
        let mut coalesced_bytes = 0u64;
        for (s, e) in self.free_ranges.drain(..) {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    let prev_end = last.1;
                    last.1 = last.1.max(e);
                    coalesced_bytes = coalesced_bytes.saturating_add(last.1 - prev_end);
                    continue;
                }
            }
            coalesced_bytes = coalesced_bytes.saturating_add(e.saturating_sub(s));
            merged.push((s, e));
        }
        self.free_ranges = merged;
        self.free_bytes = coalesced_bytes;
    }

    fn is_reclaimable(&self) -> bool {
        self.alloc_count == 0 && self.pending_retire_count == 0
    }
}

#[derive(Debug, Clone, Copy)]
struct PendingSlabRetire {
    slab_id: u64,
    offset: u64,
    len: u64,
    retire_seqs: [u64; 3],
    blocked_by_deferred: bool,
}

struct RecycledSlab<K, B> {
    key: K,
    backing: B,
    size_bytes: u64,
}

/// General fullest-slab-first, best-fit, fence-gated slab suballocator with bounded
/// standby slab recycling to avoid repeated `vkAllocateMemory`/`vkFreeMemory` WDDM churn.
pub(super) struct SlabPool<K, B> {
    slab_bytes: u64,
    max_alloc_bytes: u64,
    slabs: BTreeMap<u64, SlabBlock<K, B>>,
    recycled_slabs: Vec<RecycledSlab<K, B>>,
    max_recycled_slabs: usize,
    recycled_slab_bytes: u64,
    allocs_by_res: BTreeMap<u64, (u64, u64, u64)>,
    pending_retires: Vec<PendingSlabRetire>,
    next_slab_id: u64,
    resident_slab_bytes: u64,
    live_alloc_bytes: u64,
}

impl<K: Eq + Copy, B> SlabPool<K, B> {
    #[cfg(test)]
    pub fn new(slab_bytes: u64, max_alloc_bytes: u64) -> Self {
        Self::with_recycle_cap(slab_bytes, max_alloc_bytes, 0)
    }

    pub fn with_recycle_cap(
        slab_bytes: u64,
        max_alloc_bytes: u64,
        max_recycled_slabs: usize,
    ) -> Self {
        Self {
            slab_bytes,
            max_alloc_bytes,
            slabs: BTreeMap::new(),
            recycled_slabs: Vec::new(),
            max_recycled_slabs,
            recycled_slab_bytes: 0,
            allocs_by_res: BTreeMap::new(),
            pending_retires: Vec::new(),
            next_slab_id: 1,
            resident_slab_bytes: 0,
            live_alloc_bytes: 0,
        }
    }

    pub fn recycled_slab_count(&self) -> usize {
        self.recycled_slabs.len()
    }

    pub const fn recycled_slab_bytes(&self) -> u64 {
        self.recycled_slab_bytes
    }

    pub fn take_recycled_slab(&mut self, key: K, min_size: u64) -> Option<(B, u64)> {
        let mut best_idx: Option<(usize, u64)> = None;
        for (idx, slab) in self.recycled_slabs.iter().enumerate().rev() {
            if slab.key == key
                && slab.size_bytes >= min_size
                && best_idx.map_or(true, |(_, best_sz)| slab.size_bytes < best_sz)
            {
                best_idx = Some((idx, slab.size_bytes));
                if slab.size_bytes == min_size {
                    break;
                }
            }
        }
        let (idx, _) = best_idx?;
        let recycled = self.recycled_slabs.remove(idx);
        self.recycled_slab_bytes = self.recycled_slab_bytes.saturating_sub(recycled.size_bytes);
        Some((recycled.backing, recycled.size_bytes))
    }

    fn park_or_return_empty_slab(
        &mut self,
        removed: SlabBlock<K, B>,
        allow_recycle: bool,
    ) -> Option<B> {
        if allow_recycle && self.max_recycled_slabs > 0 {
            if self.recycled_slabs.len() < self.max_recycled_slabs {
                self.recycled_slab_bytes =
                    self.recycled_slab_bytes.saturating_add(removed.size_bytes);
                self.recycled_slabs.push(RecycledSlab {
                    key: removed.key,
                    backing: removed.backing,
                    size_bytes: removed.size_bytes,
                });
                return None;
            }
            if !self.recycled_slabs.is_empty() {
                let evicted = self.recycled_slabs.remove(0);
                self.recycled_slab_bytes = self
                    .recycled_slab_bytes
                    .saturating_sub(evicted.size_bytes)
                    .saturating_add(removed.size_bytes);
                self.recycled_slabs.push(RecycledSlab {
                    key: removed.key,
                    backing: removed.backing,
                    size_bytes: removed.size_bytes,
                });
                return Some(evicted.backing);
            }
        }
        Some(removed.backing)
    }

    pub fn set_recycle_cap_and_trim(&mut self, new_cap: usize) -> Vec<B> {
        self.max_recycled_slabs = new_cap;
        if self.recycled_slabs.len() <= new_cap {
            return Vec::new();
        }
        let excess_count = self.recycled_slabs.len() - new_cap;
        let mut freed = Vec::with_capacity(excess_count);
        for removed in self.recycled_slabs.drain(0..excess_count) {
            self.recycled_slab_bytes = self.recycled_slab_bytes.saturating_sub(removed.size_bytes);
            freed.push(removed.backing);
        }
        freed
    }

    pub fn drain_recycled_backings(&mut self) -> Vec<B> {
        self.recycled_slab_bytes = 0;
        self.recycled_slabs.drain(..).map(|r| r.backing).collect()
    }

    pub const fn slab_bytes(&self) -> u64 {
        self.slab_bytes
    }

    pub const fn max_alloc_bytes(&self) -> u64 {
        self.max_alloc_bytes
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.slabs.is_empty()
    }

    #[cfg(test)]
    pub fn slabs_matching(&self, pred: impl Fn(&K) -> bool) -> usize {
        self.slabs.values().filter(|s| pred(&s.key)).count()
    }

    pub fn active_slab_count(&self) -> usize {
        self.slabs.len()
    }

    pub const fn resident_slab_bytes(&self) -> u64 {
        self.resident_slab_bytes
    }

    #[cfg(test)]
    pub const fn live_alloc_bytes(&self) -> u64 {
        self.live_alloc_bytes
    }

    pub fn pending_retire_count(&self) -> usize {
        self.pending_retires.len()
    }

    /// Selects the fullest compatible slab that can fit `(size, align)`, using best-fit
    /// within that slab so nearly-empty slabs drain and return memory promptly.
    pub fn find_best_placement(&self, key: K, size: u64, align: u64) -> Option<(u64, usize, u64)> {
        let mut best: Option<(u64, u64, u64, u64, usize, u64)> = None;
        for (&slab_id, slab) in &self.slabs {
            if slab.key != key || slab.free_bytes < size {
                continue;
            }
            if let Some((r_idx, aligned, range_len, pad)) = slab.find_best_range(size, align) {
                let cand = (slab.free_bytes, range_len, pad, slab_id, r_idx, aligned);
                if best.map_or(true, |b| {
                    (cand.0, cand.1, cand.2, cand.3) < (b.0, b.1, b.2, b.3)
                }) {
                    best = Some(cand);
                }
            }
        }
        best.map(|(_, _, _, slab_id, r_idx, aligned)| (slab_id, r_idx, aligned))
    }

    pub fn alloc_in_existing(
        &mut self,
        res_id: u64,
        slab_id: u64,
        r_idx: usize,
        aligned: u64,
        size: u64,
    ) -> Option<&B> {
        let slab = self.slabs.get_mut(&slab_id)?;
        slab.alloc_at_range(r_idx, aligned, size);
        self.allocs_by_res.insert(res_id, (slab_id, aligned, size));
        self.live_alloc_bytes = self.live_alloc_bytes.saturating_add(size);
        Some(&slab.backing)
    }

    pub fn insert_slab_and_alloc(
        &mut self,
        res_id: u64,
        key: K,
        backing: B,
        slab_size: u64,
        size: u64,
        align: u64,
    ) -> (u64, u64, &B) {
        let sid = self.next_slab_id;
        self.next_slab_id = self.next_slab_id.saturating_add(1);
        let mut slab = SlabBlock::new(key, backing, slab_size);
        let (r_idx, aligned, _, _) = slab
            .find_best_range(size, align)
            .expect("fresh slab fits committed allocation");
        slab.alloc_at_range(r_idx, aligned, size);
        self.resident_slab_bytes = self.resident_slab_bytes.saturating_add(slab_size);
        self.slabs.insert(sid, slab);
        self.allocs_by_res.insert(res_id, (sid, aligned, size));
        self.live_alloc_bytes = self.live_alloc_bytes.saturating_add(size);
        let backing_ref = &self.slabs.get(&sid).expect("inserted slab").backing;
        (sid, aligned, backing_ref)
    }

    #[cfg(test)]
    pub fn free_immediate(&mut self, res_id: u64) -> Option<B> {
        self.free_immediate_with_recycle(res_id, true)
    }

    pub fn free_immediate_with_recycle(&mut self, res_id: u64, allow_recycle: bool) -> Option<B> {
        let (slab_id, off, len) = self.allocs_by_res.remove(&res_id)?;
        self.live_alloc_bytes = self.live_alloc_bytes.saturating_sub(len);
        let mut empty_slab = false;
        if let Some(slab) = self.slabs.get_mut(&slab_id) {
            slab.free_and_coalesce(off, len);
            slab.alloc_count = slab.alloc_count.saturating_sub(1);
            empty_slab = slab.is_reclaimable();
        }
        if empty_slab {
            if let Some(removed) = self.slabs.remove(&slab_id) {
                self.resident_slab_bytes =
                    self.resident_slab_bytes.saturating_sub(removed.size_bytes);
                return self.park_or_return_empty_slab(removed, allow_recycle);
            }
        }
        None
    }

    pub fn retire_after_fence(
        &mut self,
        res_id: u64,
        retire_seqs: [u64; 3],
        blocked_by_deferred: bool,
    ) -> bool {
        let Some((slab_id, off, len)) = self.allocs_by_res.remove(&res_id) else {
            return false;
        };
        self.live_alloc_bytes = self.live_alloc_bytes.saturating_sub(len);
        if let Some(slab) = self.slabs.get_mut(&slab_id) {
            slab.alloc_count = slab.alloc_count.saturating_sub(1);
            slab.pending_retire_count = slab.pending_retire_count.saturating_add(1);
        }
        self.pending_retires.push(PendingSlabRetire {
            slab_id,
            offset: off,
            len,
            retire_seqs,
            blocked_by_deferred,
        });
        true
    }

    pub fn reclaim_completed(&mut self, completed: [u64; 3], has_deferred_submits: bool) -> Vec<B> {
        if self.pending_retires.is_empty() {
            return Vec::new();
        }
        let mut freed_backings = Vec::new();
        let mut write_idx = 0usize;
        let len = self.pending_retires.len();
        for read_idx in 0..len {
            let p = self.pending_retires[read_idx];
            let ready = (!p.blocked_by_deferred || !has_deferred_submits)
                && completed[0] >= p.retire_seqs[0]
                && completed[1] >= p.retire_seqs[1]
                && completed[2] >= p.retire_seqs[2];
            if ready {
                let mut empty_slab = false;
                if let Some(slab) = self.slabs.get_mut(&p.slab_id) {
                    slab.free_and_coalesce(p.offset, p.len);
                    slab.pending_retire_count = slab.pending_retire_count.saturating_sub(1);
                    empty_slab = slab.is_reclaimable();
                }
                if empty_slab {
                    if let Some(removed) = self.slabs.remove(&p.slab_id) {
                        self.resident_slab_bytes =
                            self.resident_slab_bytes.saturating_sub(removed.size_bytes);
                        if let Some(backing) = self.park_or_return_empty_slab(removed, true) {
                            freed_backings.push(backing);
                        }
                    }
                }
            } else {
                if write_idx != read_idx {
                    self.pending_retires[write_idx] = p;
                }
                write_idx += 1;
            }
        }
        self.pending_retires.truncate(write_idx);
        freed_backings
    }

    pub fn on_deferred_submit(
        &mut self,
        queue_slot: usize,
        tracker_val: u64,
        still_has_deferred: bool,
    ) {
        if queue_slot >= 3 {
            return;
        }
        for p in &mut self.pending_retires {
            if p.blocked_by_deferred {
                p.retire_seqs[queue_slot] = p.retire_seqs[queue_slot].max(tracker_val);
                if !still_has_deferred {
                    p.blocked_by_deferred = false;
                }
            }
        }
    }

    pub fn drain_all_backings(&mut self) -> Vec<B> {
        self.allocs_by_res.clear();
        self.pending_retires.clear();
        self.live_alloc_bytes = 0;
        self.resident_slab_bytes = 0;
        self.recycled_slab_bytes = 0;
        let slabs = std::mem::take(&mut self.slabs);
        let mut backings: Vec<B> = slabs.into_values().map(|s| s.backing).collect();
        backings.extend(self.recycled_slabs.drain(..).map(|r| r.backing));
        backings
    }

    #[cfg(test)]
    pub fn alloc_info(&self, res_id: u64) -> Option<(u64, u64, u64)> {
        self.allocs_by_res.get(&res_id).copied()
    }

    #[cfg(test)]
    pub fn live_ranges_disjoint_and_valid(&self) -> bool {
        let mut per_slab: BTreeMap<u64, Vec<(u64, u64)>> = BTreeMap::new();
        for &(sid, off, len) in self.allocs_by_res.values() {
            per_slab.entry(sid).or_default().push((off, off + len));
        }
        for p in &self.pending_retires {
            per_slab
                .entry(p.slab_id)
                .or_default()
                .push((p.offset, p.offset + p.len));
        }
        for (&sid, slab) in &self.slabs {
            let mut spans = per_slab.remove(&sid).unwrap_or_default();
            spans.extend_from_slice(&slab.free_ranges);
            spans.sort_unstable_by_key(|r| r.0);
            let mut cursor = 0u64;
            for (s, e) in spans {
                if s != cursor || e < s {
                    return false;
                }
                cursor = e;
            }
            if cursor != slab.size_bytes {
                return false;
            }
        }
        per_slab.is_empty()
    }
}

pub(super) struct PendingResourceDestroy {
    pub retire_seqs: [u64; 3],
    pub blocked_by_deferred: bool,
    pub dedicated_bytes: u64,
    pub buffer: Option<VkBuffer>,
    pub buffer_views: Vec<super::ffi::VkBufferView>,
    pub buffer_dedicated_mem: Option<(VkDeviceMemory, usize)>,
    pub image: Option<VkImage>,
    pub image_views: Vec<VkImageView>,
    pub image_dedicated_mem: Option<VkDeviceMemory>,
    pub accel_structs: Vec<u64>,
}

/// Closed-loop policy deciding whether pending dedicated resource destructions should be drained
/// before issuing a new dedicated `vkAllocateMemory`.
///
/// Scales smoothly from live `VK_EXT_memory_budget` headroom and relative self-churn rather than
/// fixed GPU-specific byte cliffs.
#[must_use]
pub(super) fn should_proactively_drain_pending_dedicated(
    pending_bytes: u64,
    live_bytes: u64,
    alloc_bytes: u64,
    budget: Option<&crate::MemoryBudgetSnapshot>,
) -> bool {
    if pending_bytes == 0 {
        return false;
    }
    if let Some(snap) = budget.filter(|s| s.is_valid()) {
        if snap.is_oversubscribed() {
            return true;
        }
        let headroom = snap.headroom_bytes();
        if pending_bytes.saturating_add(alloc_bytes) >= headroom / 4 {
            return true;
        }
        if pending_bytes >= snap.budget_bytes / 16 {
            return true;
        }
    }
    // Relative churn bound: when already-destroyed dedicated memory outweighs live tracked
    // allocations and exceeds 2x the incoming allocation (e.g. rapid resolution-switch storms
    // on a cold or busy GPU), retire the oldest in-flight frame to keep VRAM bounded.
    pending_bytes > live_bytes && pending_bytes >= alloc_bytes.saturating_mul(2)
}

pub(super) struct SparseImageState {
    pub tiling: D3d12ExecResourceTiling,
    pub is_buffer: bool,
    pub is_3d: bool,
    pub mip_levels: u32,
    pub gpu_backed: bool,
    pub aspect_mask: VkFlags,
    pub memory_type_bits: u32,
    pub mem_alignment: u64,
    pub mip_tail_offset: u64,
    pub mip_tail_size: u64,
    pub mip_tail_stride: u64,
    pub sparse_format_flags: VkFlags,
    pub mappings: Vec<Option<(u64, u32)>>,
}

#[derive(Default)]
struct SparseBindPlan {
    buf_binds: Vec<VkSparseMemoryBind>,
    img_binds: Vec<VkSparseImageMemoryBind>,
    opaque_binds: Vec<VkSparseMemoryBind>,
    accepted_updates: Vec<(u32, Option<(u64, u32)>)>,
    rejected_count: usize,
}

#[derive(Clone, Copy)]
struct SparseBindTargetDesc<'a> {
    is_buffer: bool,
    is_3d: bool,
    mip_levels: u32,
    tiling: &'a D3d12ExecResourceTiling,
    buffer_size: u64,
    width: u32,
    height: u32,
    depth: u32,
    aspect_mask: VkFlags,
    mem_type_bits: u32,
    mem_alignment: u64,
    mip_tail_offset: u64,
    mip_tail_size: u64,
}

/// Validates and lowers D3D12 tile mapping updates into spec-compliant Vulkan sparse bind structs.
/// Returns both the Vulkan bind arrays and the subset of updates that passed bounds, alignment,
/// and memory-type validation (so CPU state stays in sync with GPU bindings).
fn build_sparse_bind_plan<F>(
    desc: SparseBindTargetDesc<'_>,
    updates: &[(u32, Option<(u64, u32)>)],
    mut resolve_heap: F,
) -> SparseBindPlan
where
    F: FnMut(u64) -> Option<(VkDeviceMemory, u32, u64)>,
{
    let mut plan = SparseBindPlan::default();
    let tw = desc.tiling.tile_shape.width_in_texels.max(1);
    let th = desc.tiling.tile_shape.height_in_texels.max(1);
    let td = desc.tiling.tile_shape.depth_in_texels.max(1);
    let align = desc.mem_alignment.max(1);
    let aspect = if desc.aspect_mask != 0 {
        desc.aspect_mask
    } else {
        VK_IMAGE_ASPECT_COLOR_BIT
    };

    for &(tile_idx, target) in updates {
        if tile_idx >= desc.tiling.num_tiles_for_entire_resource {
            plan.rejected_count += 1;
            continue;
        }
        let (mem, mem_off, is_null) = match target {
            Some((hid, heap_tile)) => {
                let Some((heap_mem, heap_mem_type_idx, heap_size)) = resolve_heap(hid) else {
                    plan.rejected_count += 1;
                    continue;
                };
                if heap_mem == VK_NULL_HANDLE {
                    plan.rejected_count += 1;
                    continue;
                }
                if desc.mem_type_bits != 0
                    && 1u32
                        .checked_shl(heap_mem_type_idx)
                        .map_or(true, |bit| (desc.mem_type_bits & bit) == 0)
                {
                    plan.rejected_count += 1;
                    continue;
                }
                let Some(byte_off) =
                    u64::from(heap_tile).checked_mul(D3D12_STANDARD_TILE_SIZE_BYTES)
                else {
                    plan.rejected_count += 1;
                    continue;
                };
                if byte_off % align != 0 {
                    plan.rejected_count += 1;
                    continue;
                }
                if byte_off.saturating_add(D3D12_STANDARD_TILE_SIZE_BYTES) > heap_size {
                    plan.rejected_count += 1;
                    continue;
                }
                (heap_mem, byte_off, false)
            }
            None => (VK_NULL_HANDLE, 0, true),
        };

        if desc.is_buffer {
            let Some(off) = u64::from(tile_idx).checked_mul(D3D12_STANDARD_TILE_SIZE_BYTES) else {
                plan.rejected_count += 1;
                continue;
            };
            if off >= desc.buffer_size || off % align != 0 {
                plan.rejected_count += 1;
                continue;
            }
            let bind_size = D3D12_STANDARD_TILE_SIZE_BYTES.min(desc.buffer_size - off);
            if bind_size == 0 || (off + bind_size < desc.buffer_size && bind_size % align != 0) {
                plan.rejected_count += 1;
                continue;
            }
            plan.buf_binds.push(VkSparseMemoryBind {
                resource_offset: off,
                size: bind_size,
                memory: mem,
                memory_offset: if is_null { 0 } else { mem_off },
                flags: 0,
            });
            plan.accepted_updates.push((tile_idx, target));
            continue;
        }

        match tile_index_to_location(desc.tiling, tile_idx) {
            Some(TileIndexLoc::Standard {
                mip: sub_idx,
                x,
                y,
                z,
            }) => {
                let mips = desc.mip_levels.max(1);
                let (mip, array_layer) = if desc.is_3d {
                    (sub_idx, 0)
                } else {
                    (sub_idx % mips, sub_idx / mips)
                };
                let mw = desc.width.max(1).checked_shr(mip).unwrap_or(0).max(1);
                let mh = desc.height.max(1).checked_shr(mip).unwrap_or(0).max(1);
                let md = if desc.is_3d {
                    desc.depth.max(1).checked_shr(mip).unwrap_or(0).max(1)
                } else {
                    1
                };
                let Some(ox) = x.checked_mul(tw) else {
                    plan.rejected_count += 1;
                    continue;
                };
                let Some(oy) = y.checked_mul(th) else {
                    plan.rejected_count += 1;
                    continue;
                };
                let Some(oz) = z.checked_mul(td) else {
                    plan.rejected_count += 1;
                    continue;
                };
                if ox >= mw || oy >= mh || oz >= md {
                    plan.rejected_count += 1;
                    continue;
                }
                plan.img_binds.push(VkSparseImageMemoryBind {
                    subresource: VkImageSubresource {
                        aspect_mask: aspect,
                        mip_level: mip,
                        array_layer,
                    },
                    offset: VkOffset3D {
                        x: ox as i32,
                        y: oy as i32,
                        z: oz as i32,
                    },
                    extent: VkExtent3D {
                        width: tw.min(mw - ox),
                        height: th.min(mh - oy),
                        depth: if desc.is_3d { td.min(md - oz) } else { 1 },
                    },
                    memory: mem,
                    memory_offset: if is_null { 0 } else { mem_off },
                    flags: 0,
                });
                plan.accepted_updates.push((tile_idx, target));
            }
            Some(TileIndexLoc::Packed(packed_idx)) => {
                let Some(tile_byte_off) =
                    u64::from(packed_idx).checked_mul(D3D12_STANDARD_TILE_SIZE_BYTES)
                else {
                    plan.rejected_count += 1;
                    continue;
                };
                if desc.mip_tail_size > 0 && tile_byte_off >= desc.mip_tail_size {
                    plan.rejected_count += 1;
                    continue;
                }
                let res_off = desc.mip_tail_offset.saturating_add(tile_byte_off);
                if res_off % align != 0 {
                    plan.rejected_count += 1;
                    continue;
                }
                let bind_size = if desc.mip_tail_size > tile_byte_off {
                    D3D12_STANDARD_TILE_SIZE_BYTES.min(desc.mip_tail_size - tile_byte_off)
                } else {
                    D3D12_STANDARD_TILE_SIZE_BYTES
                };
                if bind_size == 0
                    || (desc.mip_tail_size > 0
                        && tile_byte_off + bind_size < desc.mip_tail_size
                        && bind_size % align != 0)
                {
                    plan.rejected_count += 1;
                    continue;
                }
                plan.opaque_binds.push(VkSparseMemoryBind {
                    resource_offset: res_off,
                    size: bind_size,
                    memory: mem,
                    memory_offset: if is_null { 0 } else { mem_off },
                    flags: 0,
                });
                plan.accepted_updates.push((tile_idx, target));
            }
            None => {
                plan.rejected_count += 1;
            }
        }
    }
    plan
}

pub(super) const COMMITTED_SLAB_BYTES: u64 = 4 * 1024 * 1024;
pub(super) const COMMITTED_SLAB_MAX_ALLOC_BYTES: u64 = 2 * 1024 * 1024;
pub(super) const DEFAULT_SLAB_RECYCLE_CAP: usize = 6;

const MAX_ENUMERATED_TILES: usize = 1_048_576;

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
            .min(tiling.packed_mip_info.num_tiles_for_packed_mips)
            .min(MAX_ENUMERATED_TILES as u32);
        let Some(base) = packed_start.checked_add(coord.x) else {
            return Vec::new();
        };
        return (0..count)
            .filter_map(|i| {
                let idx = base.checked_add(i)?;
                (idx < total).then_some(idx)
            })
            .collect();
    }
    let Some(sub) = tiling.subresource_tilings.get(coord.subresource as usize) else {
        return Vec::new();
    };
    if sub.width_in_tiles == 0
        || sub.height_in_tiles == 0
        || sub.depth_in_tiles == 0
        || sub.start_tile_index_in_overall_resource == super::types::D3D12_PACKED_TILE_INDEX
        || sub.start_tile_index_in_overall_resource >= total
    {
        return Vec::new();
    }
    let sw = sub.width_in_tiles;
    let sh = u32::from(sub.height_in_tiles);
    let Some(slice_tiles) = sw.checked_mul(sh) else {
        return Vec::new();
    };
    if region.use_box {
        let rw = region.width.max(1);
        let rh = u32::from(region.height.max(1));
        let rd = u32::from(region.depth.max(1));
        let cap = (rw as usize)
            .saturating_mul(rh as usize)
            .saturating_mul(rd as usize)
            .min(total as usize)
            .min(MAX_ENUMERATED_TILES);
        let mut out = Vec::with_capacity(cap);
        'outer: for dz in 0..rd {
            let Some(tz) = coord.z.checked_add(dz) else {
                break 'outer;
            };
            let Some(z_off) = tz.checked_mul(slice_tiles) else {
                break 'outer;
            };
            if sub
                .start_tile_index_in_overall_resource
                .checked_add(z_off)
                .map_or(true, |base| base >= total)
            {
                break 'outer;
            }
            for dy in 0..rh {
                let Some(ty) = coord.y.checked_add(dy) else {
                    break;
                };
                let Some(y_off) = ty.checked_mul(sw) else {
                    break;
                };
                let Some(zy_off) = z_off.checked_add(y_off) else {
                    break;
                };
                if sub
                    .start_tile_index_in_overall_resource
                    .checked_add(zy_off)
                    .map_or(true, |base| base >= total)
                {
                    break;
                }
                for dx in 0..rw {
                    if out.len() >= MAX_ENUMERATED_TILES {
                        break 'outer;
                    }
                    let Some(tx) = coord.x.checked_add(dx) else {
                        break;
                    };
                    let Some(idx) = zy_off.checked_add(tx).and_then(|local| {
                        sub.start_tile_index_in_overall_resource.checked_add(local)
                    }) else {
                        break;
                    };
                    if idx < total {
                        out.push(idx);
                    } else {
                        break;
                    }
                }
            }
        }
        out
    } else {
        let Some(local_start) = coord
            .z
            .checked_mul(slice_tiles)
            .and_then(|z_off| {
                coord
                    .y
                    .checked_mul(sw)
                    .and_then(|y_off| z_off.checked_add(y_off))
            })
            .and_then(|zy| zy.checked_add(coord.x))
        else {
            return Vec::new();
        };
        let Some(start) = sub
            .start_tile_index_in_overall_resource
            .checked_add(local_start)
        else {
            return Vec::new();
        };
        if start >= total {
            return Vec::new();
        }
        let count = region
            .num_tiles
            .max(1)
            .min(total - start)
            .min(MAX_ENUMERATED_TILES as u32);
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
        let Some(slice_tiles) = sw.checked_mul(sh) else {
            continue;
        };
        let Some(sub_count) = slice_tiles.checked_mul(sd) else {
            continue;
        };
        if sub_count == 0 {
            continue;
        }
        let end = sub
            .start_tile_index_in_overall_resource
            .saturating_add(sub_count);
        if overall_idx >= sub.start_tile_index_in_overall_resource && overall_idx < end {
            let local = overall_idx - sub.start_tile_index_in_overall_resource;
            let z = local / slice_tiles.max(1);
            let rem = local % slice_tiles.max(1);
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
                is_uav: false,
                allow_simultaneous_access: false,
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
            ..
        } = params;
        let mut vk_format = dxgi_to_vk_image_format(dxgi_format, is_depth);
        if vk_format == 129
            && (self.vk_dev.optimal_tiling_features(129) & (0x0000_0001 | 0x0000_0200))
                != (0x0000_0001 | 0x0000_0200)
        {
            vk_format = 130; // Fall back from D24_UNORM_S8_UINT to D32_SFLOAT_S8_UINT when unsupported.
        }
        let effective_depth = matches!(vk_format, 124..=130);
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
        let vk_samples = match sc {
            2 => 2,
            4 => 4,
            8 => 8,
            16 => 16,
            _ => VK_SAMPLE_COUNT_1_BIT,
        };
        let supports_storage_tiling = !effective_depth
            && params.is_uav
            && (self.vk_dev.optimal_tiling_features(vk_format)
                & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
                != 0;
        let spec = compute_image_create_spec(
            params,
            create_flags,
            vk_format,
            supports_storage_tiling,
            self.queue_family_indices.len(),
            true,
        );
        let has_fsr_attachment_usage = !effective_depth
            && !params.is_rtv
            && vk_format == 13
            && image_type == VK_IMAGE_TYPE_2D
            && sc == 1
            && (create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) == 0
            && self.vk_dev.supports_fsr_attachment_format(vk_format);
        let mut usage = spec.usage;
        if has_fsr_attachment_usage {
            usage |= crate::vulkan::VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
        }
        let (sharing_mode, qf_count, qf_ptr) = if spec.sharing_mode == VK_SHARING_MODE_CONCURRENT {
            self.image_sharing_mode_params()
        } else {
            (VK_SHARING_MODE_EXCLUSIVE, 0, ptr::null())
        };
        let info = self.vk_dev.adapter_info();
        let supports_format_list = info.api_version_major > 1
            || (info.api_version_major == 1 && info.api_version_minor >= 2);
        let format_list_buf = spec.format_list.unwrap_or([vk_format, vk_format]);
        let format_list_ci = VkImageFormatListCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            p_next: ptr::null(),
            view_format_count: format_list_buf.len() as u32,
            p_view_formats: format_list_buf.as_ptr(),
        };
        let p_next = if spec.format_list.is_some() && supports_format_list {
            (&raw const format_list_ci).cast()
        } else {
            ptr::null()
        };
        let ci = VkImageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            p_next,
            flags: spec.create_flags,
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
            has_storage_usage: spec.has_storage_usage,
            has_fsr_attachment_usage,
            is_mutable: spec.is_mutable,
            is_exclusive: sharing_mode == VK_SHARING_MODE_EXCLUSIVE,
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
        let sparse_buf_bits = if !spec.host_visible && self.vk_dev.supports_sparse_binding() {
            let mut sbuf_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
            if self.vk_dev.supports_sparse_residency_buffer() {
                sbuf_flags |= VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
            }
            self.alloc_raw_buffer_with_flags(4096, sbuf_flags)
                .ok()
                .map(|(sb, sr)| {
                    unsafe { (dfns.destroy_buffer)(dev, sb, ptr::null()) };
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
            if let Some(sbb) = sparse_buf_bits {
                if (both & sbb) != 0 {
                    both &= sbb;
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
        let mut memory: VkDeviceMemory = 0;
        let res = self.allocate_vk_memory(
            alloc_size,
            memory_type_index,
            p_next,
            if spec.host_visible { 0.5 } else { 0.75 },
            &mut memory,
        );
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkAllocateMemory(heap) failed: {res}"),
            ));
        }
        let mut mapped_addr = 0usize;
        if spec.host_visible {
            let mut mapped: *mut c_void = ptr::null_mut();
            if unsafe { (dfns.map_memory)(dev, memory, 0, alloc_size, 0, &mut mapped) }
                == VK_SUCCESS
            {
                mapped_addr = mapped as usize;
            }
        }
        self.heaps.insert(
            spec.id,
            GpuHeapRes {
                memory,
                size_bytes: alloc_size,
                memory_type_index,
                host_visible: spec.host_visible,
                mapped_addr,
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
                if h.mapped_addr != 0 {
                    (dfns.unmap_memory)(dev, h.memory);
                }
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

    /// Evicts live Vulkan buffer/image allocations for non-resident resources, deferring
    /// destruction behind active GPU timeline fences when work is in flight and freeing
    /// immediately when the executor is idle. Host-side D3D12 metadata is preserved so
    /// later `MakeResident` works cleanly.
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
        self.retire_completed_submissions();
        let mut freed = 0u64;
        if self.pending_submits.is_empty() && self.deferred_shared_submits.is_empty() {
            for &rid in res_ids {
                freed =
                    freed.saturating_add(self.release_exec_resource_inner_ex(rid, false, false));
            }
            for backing in self.slab_pool.drain_recycled_backings() {
                if let Some(prof) = self.profiler.as_mut() {
                    prof.counters.ensure_res_slab_frees += 1;
                }
                self.free_slab_backing(backing);
            }
        } else {
            for &rid in res_ids {
                freed = freed.saturating_add(self.retire_exec_resource_deferred(rid, false));
            }
        }
        freed
    }

    /// Allocates device memory, chaining `VkMemoryPriorityAllocateInfoEXT` when enabled.
    fn allocate_vk_memory(
        &self,
        size: u64,
        mem_idx: u32,
        p_next: *const c_void,
        priority: f32,
        out_memory: &mut VkDeviceMemory,
    ) -> i32 {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let prio_info = crate::vulkan::VkMemoryPriorityAllocateInfoEXT {
            s_type: crate::vulkan::VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT,
            p_next,
            priority: priority.clamp(0.0, 1.0),
        };
        let eff_p_next = if self.vk_dev.memory_priority_enabled() {
            (&raw const prio_info).cast()
        } else {
            p_next
        };
        let ai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: eff_p_next,
            allocation_size: size,
            memory_type_index: mem_idx,
        };
        unsafe { (dfns.allocate_memory)(dev, &ai, ptr::null(), out_memory) }
    }

    pub(super) fn free_slab_backing(&self, backing: VkSlabBacking) {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        unsafe {
            if backing.mapped_addr != 0 {
                (dfns.unmap_memory)(dev, backing.memory);
            }
            (dfns.free_memory)(dev, backing.memory, ptr::null());
        }
    }

    pub(super) fn destroy_pending_resource_entry(&self, entry: PendingResourceDestroy) {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        unsafe {
            // Destroy acceleration structures before their backing VkBuffer and VkDeviceMemory
            // so strict Vulkan drivers (e.g. AMD Adrenalin) never dereference freed buffer state.
            if let Some(destroy_as) = self.rt_fns.destroy_as {
                for handle in entry.accel_structs {
                    destroy_as(dev, handle, ptr::null());
                }
            }
            for bv in entry.buffer_views {
                (self.fns.destroy_buffer_view)(dev, bv, ptr::null());
            }
            if let Some(buf) = entry.buffer {
                (dfns.destroy_buffer)(dev, buf, ptr::null());
            }
            if let Some((mem, mapped_addr)) = entry.buffer_dedicated_mem {
                if mapped_addr != 0 {
                    (dfns.unmap_memory)(dev, mem);
                }
                (dfns.free_memory)(dev, mem, ptr::null());
            }
            for iv in entry.image_views {
                (dfns.destroy_image_view)(dev, iv, ptr::null());
            }
            if let Some(img) = entry.image {
                (dfns.destroy_image)(dev, img, ptr::null());
            }
            if let Some(mem) = entry.image_dedicated_mem {
                (dfns.free_memory)(dev, mem, ptr::null());
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_committed_memory_or_slab(
        &mut self,
        res_id: u64,
        reqs: VkMemoryRequirements,
        mem_idx: u32,
        bda: bool,
        host_visible: bool,
        p_next: *const c_void,
        priority: f32,
    ) -> Result<(VkDeviceMemory, u64, bool, usize), AlError> {
        let align = reqs.alignment.max(1);
        let size = reqs.size.max(1);
        if size <= self.slab_pool.max_alloc_bytes() {
            let key = SlabBlockKey {
                memory_type_index: mem_idx,
                bda,
                host_visible,
            };
            let slab_size = self.slab_pool.slab_bytes().max(size);
            if let Some((slab_id, r_idx, aligned)) =
                self.slab_pool.find_best_placement(key, size, align)
            {
                if let Some(backing) = self
                    .slab_pool
                    .alloc_in_existing(res_id, slab_id, r_idx, aligned, size)
                {
                    let mem = backing.memory;
                    let mapped_addr = if backing.mapped_addr != 0 {
                        backing.mapped_addr + aligned as usize
                    } else {
                        0
                    };
                    self.res_allocated_bytes.insert(res_id, size);
                    if let Some(prof) = self.profiler.as_mut() {
                        prof.counters.ensure_res_slab_hits += 1;
                    }
                    return Ok((mem, aligned, false, mapped_addr));
                }
            }
            if let Some((recycled_backing, recycled_size)) =
                self.slab_pool.take_recycled_slab(key, slab_size)
            {
                let (_, aligned, backing) = self.slab_pool.insert_slab_and_alloc(
                    res_id,
                    key,
                    recycled_backing,
                    recycled_size,
                    size,
                    align,
                );
                let mem = backing.memory;
                let mapped_addr = if backing.mapped_addr != 0 {
                    backing.mapped_addr + aligned as usize
                } else {
                    0
                };
                self.res_allocated_bytes.insert(res_id, size);
                if let Some(prof) = self.profiler.as_mut() {
                    prof.counters.ensure_res_slab_recycles += 1;
                }
                return Ok((mem, aligned, false, mapped_addr));
            }
            if self.slab_pool.pending_retire_count() > 0 || !self.pending_res_destroys.is_empty() {
                self.retire_completed_submissions();
                if let Some((slab_id, r_idx, aligned)) =
                    self.slab_pool.find_best_placement(key, size, align)
                {
                    if let Some(backing) = self
                        .slab_pool
                        .alloc_in_existing(res_id, slab_id, r_idx, aligned, size)
                    {
                        let mem = backing.memory;
                        let mapped_addr = if backing.mapped_addr != 0 {
                            backing.mapped_addr + aligned as usize
                        } else {
                            0
                        };
                        self.res_allocated_bytes.insert(res_id, size);
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.ensure_res_slab_hits += 1;
                        }
                        return Ok((mem, aligned, false, mapped_addr));
                    }
                }
                if let Some((recycled_backing, recycled_size)) =
                    self.slab_pool.take_recycled_slab(key, slab_size)
                {
                    let (_, aligned, backing) = self.slab_pool.insert_slab_and_alloc(
                        res_id,
                        key,
                        recycled_backing,
                        recycled_size,
                        size,
                        align,
                    );
                    let mem = backing.memory;
                    let mapped_addr = if backing.mapped_addr != 0 {
                        backing.mapped_addr + aligned as usize
                    } else {
                        0
                    };
                    self.res_allocated_bytes.insert(res_id, size);
                    if let Some(prof) = self.profiler.as_mut() {
                        prof.counters.ensure_res_slab_recycles += 1;
                    }
                    return Ok((mem, aligned, false, mapped_addr));
                }
            }
            let mut slab_mem: VkDeviceMemory = 0;
            let t_alloc = self.profiler.is_some().then(std::time::Instant::now);
            let mut alloc_res =
                self.allocate_vk_memory(slab_size, mem_idx, p_next, 0.75, &mut slab_mem);
            if (alloc_res == VK_ERROR_OUT_OF_DEVICE_MEMORY
                || alloc_res == VK_ERROR_OUT_OF_HOST_MEMORY)
                && self.slab_pool.recycled_slab_count() > 0
            {
                for backing in self.slab_pool.drain_recycled_backings() {
                    if let Some(prof) = self.profiler.as_mut() {
                        prof.counters.ensure_res_slab_frees += 1;
                    }
                    self.free_slab_backing(backing);
                }
                alloc_res =
                    self.allocate_vk_memory(slab_size, mem_idx, p_next, 0.75, &mut slab_mem);
            }
            if let (Some(t), Some(prof)) = (t_alloc, self.profiler.as_mut()) {
                prof.counters.cpu_ensure_res_vk_alloc_ns += t.elapsed().as_nanos() as u64;
                prof.counters.ensure_res_slab_allocs += 1;
            }
            if alloc_res == VK_SUCCESS {
                let mut slab_mapped_addr = 0usize;
                let mut map_ok = true;
                if host_visible {
                    let dfns = self.vk_dev.device_fns();
                    let dev = self.vk_dev.vk_device();
                    let mut mapped: *mut c_void = ptr::null_mut();
                    if unsafe { (dfns.map_memory)(dev, slab_mem, 0, slab_size, 0, &mut mapped) }
                        == VK_SUCCESS
                    {
                        slab_mapped_addr = mapped as usize;
                    } else {
                        map_ok = false;
                    }
                }
                if map_ok {
                    let (_, aligned, backing) = self.slab_pool.insert_slab_and_alloc(
                        res_id,
                        key,
                        VkSlabBacking {
                            memory: slab_mem,
                            mapped_addr: slab_mapped_addr,
                        },
                        slab_size,
                        size,
                        align,
                    );
                    let mem = backing.memory;
                    let mapped_addr = if backing.mapped_addr != 0 {
                        backing.mapped_addr + aligned as usize
                    } else {
                        0
                    };
                    self.res_allocated_bytes.insert(res_id, size);
                    return Ok((mem, aligned, false, mapped_addr));
                }
                unsafe {
                    (self.vk_dev.device_fns().free_memory)(
                        self.vk_dev.vk_device(),
                        slab_mem,
                        ptr::null(),
                    );
                }
            }
        }
        let (mem, off, owns) =
            self.alloc_dedicated_memory(res_id, size, mem_idx, p_next, priority)?;
        Ok((mem, off, owns, 0))
    }

    fn pending_dedicated_destroy_bytes(&self) -> u64 {
        self.pending_res_destroys
            .iter()
            .fold(0u64, |acc, e| acc.saturating_add(e.dedicated_bytes))
    }

    fn wait_oldest_pending_destroy_submission(&mut self) -> Result<bool, AlError> {
        let target_seqs = self
            .pending_res_destroys
            .iter()
            .filter(|e| e.dedicated_bytes > 0 && !e.blocked_by_deferred)
            .min_by_key(|e| e.retire_seqs.iter().copied().sum::<u64>())
            .map(|e| e.retire_seqs);
        let Some(seqs) = target_seqs else {
            return Ok(false);
        };
        for (slot, target) in seqs.into_iter().enumerate() {
            if target > 0 && target <= self.exec_tracker_seqs[slot] {
                let completed = self
                    .vk_dev
                    .timeline_semaphore_value(self.exec_tracker_sems[slot])
                    .unwrap_or(0);
                if target > completed {
                    self.vk_dev
                        .wait_timeline_semaphore(self.exec_tracker_sems[slot], target)?;
                }
            }
        }
        self.retire_completed_submissions();
        Ok(true)
    }

    fn alloc_dedicated_memory(
        &mut self,
        res_id: u64,
        size: u64,
        mem_idx: u32,
        p_next: *const c_void,
        priority: f32,
    ) -> Result<(VkDeviceMemory, u64, bool), AlError> {
        // Non-stalling reclamation of GPU-completed destroyed resources and empty slabs
        // before allocating new large dedicated memory (e.g. across resolution switches).
        if !self.pending_res_destroys.is_empty() || self.slab_pool.pending_retire_count() > 0 {
            self.retire_completed_submissions();
        }
        // Closed-loop proactive drain guard: if rapid resolution-switch churn leaves large
        // unreleased dedicated memory queued behind older in-flight fences, retire the oldest
        // unblocked submission before piling up another dedicated allocation.
        let t_drain = self.profiler.is_some().then(std::time::Instant::now);
        let max_drain_iters = self.pending_res_destroys.len();
        for _ in 0..max_drain_iters {
            let pending_bytes = self.pending_dedicated_destroy_bytes();
            if pending_bytes == 0 {
                break;
            }
            let live_bytes = self
                .res_allocated_bytes
                .values()
                .copied()
                .fold(0u64, u64::saturating_add);
            let budget = crate::GraphicsDevice::query_memory_budget(&self.vk_dev).ok();
            if !should_proactively_drain_pending_dedicated(
                pending_bytes,
                live_bytes,
                size,
                budget.as_ref(),
            ) {
                break;
            }
            if let Some(prof) = self.profiler.as_mut() {
                prof.counters.ensure_res_drain_waits += 1;
            }
            if !self.wait_oldest_pending_destroy_submission()? {
                break;
            }
        }
        if let (Some(t), Some(prof)) = (t_drain, self.profiler.as_mut()) {
            prof.counters.cpu_ensure_res_drain_ns += t.elapsed().as_nanos() as u64;
        }
        let mut memory: VkDeviceMemory = 0;
        let t_alloc = self.profiler.is_some().then(std::time::Instant::now);
        let mut res = self.allocate_vk_memory(size, mem_idx, p_next, priority, &mut memory);
        if let (Some(t), Some(prof)) = (t_alloc, self.profiler.as_mut()) {
            prof.counters.cpu_ensure_res_vk_alloc_ns += t.elapsed().as_nanos() as u64;
            prof.counters.ensure_res_dedicated_allocs += 1;
        }
        if (res == VK_ERROR_OUT_OF_DEVICE_MEMORY || res == VK_ERROR_OUT_OF_HOST_MEMORY)
            && (!self.pending_res_destroys.is_empty()
                || !self.pending_submits.is_empty()
                || self.slab_pool.pending_retire_count() > 0
                || self.slab_pool.recycled_slab_count() > 0)
        {
            // Drain standby recycled slabs and in-flight submissions so queued destroys and
            // empty slabs return memory to the driver, then retry the allocation once.
            for backing in self.slab_pool.drain_recycled_backings() {
                if let Some(prof) = self.profiler.as_mut() {
                    prof.counters.ensure_res_slab_frees += 1;
                }
                self.free_slab_backing(backing);
            }
            let _ = self.wait_all_pending_submissions();
            self.retire_completed_submissions();
            for backing in self.slab_pool.drain_recycled_backings() {
                if let Some(prof) = self.profiler.as_mut() {
                    prof.counters.ensure_res_slab_frees += 1;
                }
                self.free_slab_backing(backing);
            }
            res = self.allocate_vk_memory(size, mem_idx, p_next, priority, &mut memory);
        }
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
        self.release_exec_resource_inner_ex(res_id, drop_sparse_meta, true)
    }

    fn release_exec_resource_inner_ex(
        &mut self,
        res_id: u64,
        drop_sparse_meta: bool,
        allow_slab_recycle: bool,
    ) -> u64 {
        let dev = self.vk_dev.vk_device();
        let mut freed = 0u64;
        if let Some(b) = self.buffers.remove(&res_id) {
            self.destroy_buffer_views_for_vk_buffer(b.buffer);
            let dfns = self.vk_dev.device_fns();
            unsafe {
                (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                if b.owns_memory {
                    if b.mapped_addr != 0 {
                        (dfns.unmap_memory)(dev, b.memory);
                    }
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
        if let Some(empty_backing) = self
            .slab_pool
            .free_immediate_with_recycle(res_id, allow_slab_recycle)
        {
            if let Some(prof) = self.profiler.as_mut() {
                prof.counters.ensure_res_slab_frees += 1;
            }
            self.free_slab_backing(empty_backing);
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
                        is_uav: false,
                        allow_simultaneous_access: false,
                    });
                self.create_reserved_texture_inner(res_id, params)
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
                    is_3d: false,
                    mip_levels: 1,
                    gpu_backed: false,
                    aspect_mask: 0,
                    memory_type_bits: 0,
                    mem_alignment: 1,
                    mip_tail_offset: 0,
                    mip_tail_size: 0,
                    mip_tail_stride: 0,
                    sparse_format_flags: 0,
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
                is_3d: false,
                mip_levels: 1,
                gpu_backed: true,
                aspect_mask: 0,
                memory_type_bits: reqs.memory_type_bits,
                mem_alignment: reqs.alignment.max(1),
                mip_tail_offset: 0,
                mip_tail_size: 0,
                mip_tail_stride: 0,
                sparse_format_flags: 0,
                mappings: vec![None; tile_count as usize],
            },
        );
        self.buffers.insert(
            res_id,
            GpuBufferRes {
                buffer: buf,
                memory: VK_NULL_HANDLE,
                memory_offset: 0,
                memory_size: sz,
                owns_memory: false,
                size_bytes: sz,
                host_visible: false,
                mapped_addr: 0,
                pending_write_stage2: 0,
                pending_write_access2: 0,
                pending_read_stage2: 0,
                visible_read_stage2: 0,
                visible_read_access2: 0,
            },
        );
        Ok(tiling)
    }

    fn create_reserved_texture_inner(
        &mut self,
        res_id: u64,
        params: D3d12ExecTextureParams,
    ) -> Result<D3d12ExecResourceTiling, AlError> {
        let w = params.width.max(1);
        let h = params.height.max(1);
        let is_3d = params.dimension == 4;
        let eff_depth_dim = if is_3d {
            params.depth_or_array_size.max(1)
        } else {
            1
        };
        let eff_layers = if is_3d {
            1
        } else {
            params.depth_or_array_size.max(1)
        };
        let mips = params.mip_levels.max(1);
        let dxgi_format = params.dxgi_format;
        let is_depth = params.is_depth;
        let is_rtv = params.is_rtv;
        let supported = if is_3d {
            self.vk_dev.supports_sparse_residency_image_3d()
        } else {
            self.vk_dev.supports_sparse_residency_image_2d()
        };
        if !supported {
            let tiling = compute_resource_tiling_for_dim(
                w,
                h,
                eff_depth_dim,
                eff_layers,
                mips,
                dxgi_format,
                None,
                None,
                None,
            );
            let mapping_len = tiling.num_tiles_for_entire_resource as usize;
            let aspect_mask = if is_depth {
                VK_IMAGE_ASPECT_DEPTH_BIT
            } else {
                VK_IMAGE_ASPECT_COLOR_BIT
            };
            self.sparse_images.insert(
                res_id,
                SparseImageState {
                    tiling: tiling.clone(),
                    is_buffer: false,
                    is_3d,
                    mip_levels: mips,
                    gpu_backed: false,
                    aspect_mask,
                    memory_type_bits: 0,
                    mem_alignment: 1,
                    mip_tail_offset: 0,
                    mip_tail_size: u64::from(tiling.packed_mip_info.num_tiles_for_packed_mips)
                        * D3D12_STANDARD_TILE_SIZE_BYTES,
                    mip_tail_stride: 0,
                    sparse_format_flags: 0,
                    mappings: vec![None; mapping_len],
                },
            );
            return Ok(tiling);
        }
        if self.images.contains_key(&res_id) {
            self.destroy_resource(res_id);
        }
        let alloc = self.alloc_raw_texture_with_flags(
            params,
            VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
        )?;
        let img = alloc.image;
        let vk_format = alloc.vk_format;
        let eff_depth = alloc.is_depth;
        let mem_reqs = alloc.reqs;
        let target_aspect = if eff_depth {
            VK_IMAGE_ASPECT_DEPTH_BIT
        } else {
            VK_IMAGE_ASPECT_COLOR_BIT
        };
        let mut vk_gran: Option<[u32; 3]> = None;
        let mut vk_tail_lod: Option<u32> = None;
        let mut vk_tail_size: Option<u64> = None;
        let mut tail_offset = 0u64;
        let mut tail_stride = 0u64;
        let mut sparse_format_flags: VkFlags = 0;
        let mut reqs_list: Vec<VkSparseImageMemoryRequirements> = Vec::new();
        let dev = self.vk_dev.vk_device();
        if let Some(get_sparse2) = self.fns.get_image_sparse_memory_requirements2 {
            let info = VkImageSparseMemoryRequirementsInfo2 {
                s_type: VK_STRUCTURE_TYPE_IMAGE_SPARSE_MEMORY_REQUIREMENTS_INFO_2,
                p_next: ptr::null(),
                image: img,
            };
            let mut count = 0u32;
            unsafe { get_sparse2(dev, &info, &mut count, ptr::null_mut()) };
            if count > 0 {
                let mut reqs2 = vec![VkSparseImageMemoryRequirements2::default(); count as usize];
                unsafe { get_sparse2(dev, &info, &mut count, reqs2.as_mut_ptr()) };
                reqs_list = reqs2.into_iter().map(|r| r.memory_requirements).collect();
            }
        } else if let Some(get_sparse) = self.fns.get_image_sparse_memory_requirements {
            let mut count = 0u32;
            unsafe { get_sparse(dev, img, &mut count, ptr::null_mut()) };
            if count > 0 {
                let mut reqs = vec![VkSparseImageMemoryRequirements::default(); count as usize];
                unsafe { get_sparse(dev, img, &mut count, reqs.as_mut_ptr()) };
                reqs_list = reqs;
            }
        }
        let chosen = reqs_list
            .iter()
            .find(|r| (r.format_properties.aspect_mask & target_aspect) != 0)
            .or_else(|| reqs_list.first());
        if let Some(r) = chosen {
            let g = r.format_properties.image_granularity;
            vk_gran = Some([g.width, g.height, g.depth]);
            vk_tail_lod = Some(r.image_mip_tail_first_lod);
            vk_tail_size = Some(r.image_mip_tail_size);
            tail_offset = r.image_mip_tail_offset;
            tail_stride = r.image_mip_tail_stride;
            sparse_format_flags = r.format_properties.flags;
        }
        let tiling = compute_resource_tiling_for_dim(
            w,
            h,
            eff_depth_dim,
            eff_layers,
            mips,
            dxgi_format,
            vk_gran,
            vk_tail_lod,
            vk_tail_size,
        );
        let mapping_len = tiling.num_tiles_for_entire_resource as usize;
        self.sparse_images.insert(
            res_id,
            SparseImageState {
                tiling: tiling.clone(),
                is_buffer: false,
                is_3d,
                mip_levels: mips,
                gpu_backed: true,
                aspect_mask: target_aspect,
                memory_type_bits: mem_reqs.memory_type_bits,
                mem_alignment: mem_reqs.alignment.max(1),
                mip_tail_offset: tail_offset,
                mip_tail_size: vk_tail_size.unwrap_or(
                    u64::from(tiling.packed_mip_info.num_tiles_for_packed_mips)
                        * D3D12_STANDARD_TILE_SIZE_BYTES,
                ),
                mip_tail_stride: tail_stride,
                sparse_format_flags,
                mappings: vec![None; mapping_len],
            },
        );
        self.images.insert(
            res_id,
            GpuImageRes {
                image: img,
                memory: VK_NULL_HANDLE,
                memory_offset: 0,
                memory_size: 0,
                owns_memory: false,
                image_type: alloc.image_type,
                vk_format,
                dxgi_format,
                width: w,
                height: h,
                depth: alloc.depth,
                array_layers: alloc.array_layers,
                mip_levels: mips,
                sample_count: 1,
                is_depth: eff_depth,
                is_rtv,
                has_storage_usage: false,
                has_fsr_attachment_usage: false,
                is_sparse: true,
                is_mutable: false,
                is_exclusive: true,
                owner_queue_family: None,
                pending_write_stage2: 0,
                pending_write_access2: 0,
                current_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                subresource_layouts: Vec::new(),
                views: super::FxHashMap::default(),
            },
        );
        Ok(tiling)
    }

    /// Queries cached tiling metadata for a reserved resource, if registered.
    #[must_use]
    pub fn reserved_resource_tiling(&self, res_id: u64) -> Option<&D3d12ExecResourceTiling> {
        self.sparse_images.get(&res_id).map(|s| &s.tiling)
    }

    /// Returns whether a reserved resource is backed by a live Vulkan sparse buffer/image
    /// (as opposed to CPU-only tiling fallback when hardware sparse binding is unavailable).
    #[must_use]
    pub fn reserved_resource_is_gpu_backed(&self, res_id: u64) -> bool {
        self.sparse_images
            .get(&res_id)
            .is_some_and(|s| s.gpu_backed)
    }

    /// Returns the cached tile-to-heap mapping for `tile_index` on a reserved resource.
    #[must_use]
    pub fn reserved_resource_tile_mapping(
        &self,
        res_id: u64,
        tile_index: u32,
    ) -> Option<Option<(u64, u32)>> {
        self.sparse_images
            .get(&res_id)
            .and_then(|s| s.mappings.get(tile_index as usize).copied())
    }

    /// Returns the Vulkan aspect mask (`COLOR`/`DEPTH`/`0` for buffers) tracked for a reserved resource.
    #[must_use]
    pub fn reserved_resource_aspect_mask(&self, res_id: u64) -> Option<u32> {
        self.sparse_images.get(&res_id).map(|s| s.aspect_mask)
    }

    /// Returns the Vulkan sparse memory alignment in bytes for a reserved resource.
    #[must_use]
    pub fn reserved_resource_mem_alignment(&self, res_id: u64) -> Option<u64> {
        self.sparse_images.get(&res_id).map(|s| s.mem_alignment)
    }

    /// Returns `(mip_tail_offset, mip_tail_size, mip_tail_stride, sparse_format_flags)` for a reserved resource.
    #[must_use]
    pub fn reserved_resource_mip_tail_info(&self, res_id: u64) -> Option<(u64, u64, u64, u32)> {
        self.sparse_images.get(&res_id).map(|s| {
            (
                s.mip_tail_offset,
                s.mip_tail_size,
                s.mip_tail_stride,
                s.sparse_format_flags,
            )
        })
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
            is_3d,
            mip_levels,
            gpu_backed,
            tiling,
            buffer_handle,
            buffer_size,
            image_handle,
            aspect_mask,
            mem_type_bits,
            mem_alignment,
            width,
            height,
            depth,
            mip_tail_offset,
            mip_tail_size,
        ) = {
            let Some(sparse) = self.sparse_images.get(&res_id) else {
                return Ok(());
            };
            if sparse.is_buffer {
                let (buf_handle, buf_size) = match self.buffers.get(&res_id) {
                    Some(b) => (b.buffer, b.size_bytes),
                    None => (
                        VK_NULL_HANDLE,
                        u64::from(sparse.tiling.num_tiles_for_entire_resource)
                            * D3D12_STANDARD_TILE_SIZE_BYTES,
                    ),
                };
                (
                    true,
                    false,
                    1,
                    sparse.gpu_backed && buf_handle != VK_NULL_HANDLE,
                    sparse.tiling.clone(),
                    buf_handle,
                    buf_size,
                    VK_NULL_HANDLE,
                    sparse.aspect_mask,
                    sparse.memory_type_bits,
                    sparse.mem_alignment,
                    1,
                    1,
                    1,
                    0,
                    0,
                )
            } else {
                let (img_handle, img_w, img_h, img_d) = match self.images.get(&res_id) {
                    Some(i) => (i.image, i.width, i.height, i.depth),
                    None => (VK_NULL_HANDLE, 1, 1, 1),
                };
                (
                    false,
                    sparse.is_3d,
                    sparse.mip_levels,
                    sparse.gpu_backed && img_handle != VK_NULL_HANDLE,
                    sparse.tiling.clone(),
                    VK_NULL_HANDLE,
                    0,
                    img_handle,
                    sparse.aspect_mask,
                    sparse.memory_type_bits,
                    sparse.mem_alignment,
                    img_w,
                    img_h,
                    img_d,
                    sparse.mip_tail_offset,
                    sparse.mip_tail_size,
                )
            }
        };

        let bind_sparse = if gpu_backed {
            self.fns.queue_bind_sparse
        } else {
            None
        };
        if bind_sparse.is_none() {
            // CPU fallback mode: commit only in-bounds tile mappings.
            if let Some(sparse) = self.sparse_images.get_mut(&res_id) {
                for &(tile_idx, val) in updates {
                    if let Some(slot) = sparse.mappings.get_mut(tile_idx as usize) {
                        *slot = val;
                    }
                }
            }
            return Ok(());
        }
        let bind_sparse = bind_sparse.expect("checked above");

        let plan = build_sparse_bind_plan(
            SparseBindTargetDesc {
                is_buffer,
                is_3d,
                mip_levels,
                tiling: &tiling,
                buffer_size,
                width,
                height,
                depth,
                aspect_mask,
                mem_type_bits,
                mem_alignment,
                mip_tail_offset,
                mip_tail_size,
            },
            updates,
            |hid| {
                self.heaps
                    .get(&hid)
                    .map(|h| (h.memory, h.memory_type_index, h.size_bytes))
            },
        );

        if plan.buf_binds.is_empty() && plan.img_binds.is_empty() && plan.opaque_binds.is_empty() {
            return Ok(());
        }
        let buf_bind_info = VkSparseBufferMemoryBindInfo {
            buffer: buffer_handle,
            bind_count: plan.buf_binds.len() as u32,
            p_binds: plan.buf_binds.as_ptr(),
        };
        let img_bind_info = VkSparseImageMemoryBindInfo {
            image: image_handle,
            bind_count: plan.img_binds.len() as u32,
            p_binds: plan.img_binds.as_ptr(),
        };
        let opaque_bind_info = VkSparseImageOpaqueMemoryBindInfo {
            image: image_handle,
            bind_count: plan.opaque_binds.len() as u32,
            p_binds: plan.opaque_binds.as_ptr(),
        };
        let bind_info = VkBindSparseInfo {
            s_type: VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null::<VkSemaphore>(),
            buffer_bind_count: u32::from(!plan.buf_binds.is_empty()),
            p_buffer_binds: if plan.buf_binds.is_empty() {
                ptr::null()
            } else {
                &buf_bind_info
            },
            image_opaque_bind_count: u32::from(!plan.opaque_binds.is_empty()),
            p_image_opaque_binds: if plan.opaque_binds.is_empty() {
                ptr::null()
            } else {
                &opaque_bind_info
            },
            image_bind_count: u32::from(!plan.img_binds.is_empty()),
            p_image_binds: if plan.img_binds.is_empty() {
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
        // Commit CPU tile tracking only after validation and vkQueueBindSparse succeed.
        if let Some(sparse) = self.sparse_images.get_mut(&res_id) {
            for (tile_idx, val) in plan.accepted_updates {
                if let Some(slot) = sparse.mappings.get_mut(tile_idx as usize) {
                    *slot = val;
                }
            }
        }
        Ok(())
    }

    /// Frees Vulkan handles owned by a destroyed D3D12 resource ID, deferring destruction
    /// and slab range reuse behind active GPU timeline fences whenever work is in flight.
    pub fn destroy_resource(&mut self, res_id: u64) {
        self.retire_completed_submissions();
        self.uav_image_ids.remove(&res_id);
        self.in_flight_upload_ranges.remove(&res_id);

        if self.pending_submits.is_empty() && self.deferred_shared_submits.is_empty() {
            let as_keys: Vec<(u64, u64)> = self
                .accel_structs
                .keys()
                .copied()
                .filter(|(rid, _)| *rid == res_id)
                .collect();
            let dev = self.vk_dev.vk_device();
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
            return;
        }

        let _ = self.retire_exec_resource_deferred(res_id, true);
    }

    fn retire_exec_resource_deferred(&mut self, res_id: u64, drop_sparse_meta: bool) -> u64 {
        let blocked_by_deferred = !self.deferred_shared_submits.is_empty();
        let retire_seqs = self.exec_tracker_seqs;

        let mut buffer = None;
        let mut buffer_views = Vec::new();
        let mut buffer_dedicated_mem = None;
        if let Some(b) = self.buffers.remove(&res_id) {
            buffer_views = self.take_buffer_views_for_vk_buffer(b.buffer);
            buffer = Some(b.buffer);
            if b.owns_memory {
                buffer_dedicated_mem = Some((b.memory, b.mapped_addr));
            }
        }

        let mut image = None;
        let mut image_views = Vec::new();
        let mut image_dedicated_mem = None;
        if let Some(img) = self.images.remove(&res_id) {
            image_views = img.views.into_values().collect();
            image = Some(img.image);
            if img.owns_memory {
                image_dedicated_mem = Some(img.memory);
            }
        }

        let mut accel_structs = Vec::new();
        if drop_sparse_meta {
            let as_keys: Vec<(u64, u64)> = self
                .accel_structs
                .keys()
                .copied()
                .filter(|(rid, _)| *rid == res_id)
                .collect();
            accel_structs.reserve(as_keys.len());
            for key in as_keys {
                if let Some(as_res) = self.accel_structs.remove(&key) {
                    accel_structs.push(as_res.handle);
                }
            }
            self.sparse_images.remove(&res_id);
        }

        let removed_bytes = self.res_allocated_bytes.remove(&res_id).unwrap_or(0);
        let dedicated_bytes = if buffer_dedicated_mem.is_some() || image_dedicated_mem.is_some() {
            removed_bytes
        } else {
            0
        };
        self.slab_pool
            .retire_after_fence(res_id, retire_seqs, blocked_by_deferred);

        if buffer.is_some()
            || !buffer_views.is_empty()
            || buffer_dedicated_mem.is_some()
            || image.is_some()
            || !image_views.is_empty()
            || image_dedicated_mem.is_some()
            || !accel_structs.is_empty()
        {
            if blocked_by_deferred {
                self.pending_res_destroys_blocked = true;
            }
            self.pending_res_destroys.push(PendingResourceDestroy {
                retire_seqs,
                blocked_by_deferred,
                dedicated_bytes,
                buffer,
                buffer_views,
                buffer_dedicated_mem,
                image,
                image_views,
                image_dedicated_mem,
                accel_structs,
            });
        }
        removed_bytes
    }

    pub(super) fn promote_image_to_storage_usage(&mut self, res_id: u64) -> Result<(), AlError> {
        let Some((
            image_type,
            vk_format,
            dxgi_format,
            width,
            height,
            depth,
            array_layers,
            mip_levels,
            sample_count,
            is_depth,
            is_rtv,
            has_storage_usage,
            is_sparse,
            old_layout,
        )) = self.images.get(&res_id).map(|i| {
            (
                i.image_type,
                i.vk_format,
                i.dxgi_format,
                i.width,
                i.height,
                i.depth,
                i.array_layers,
                i.mip_levels,
                i.sample_count,
                i.is_depth,
                i.is_rtv,
                i.has_storage_usage,
                i.is_sparse,
                i.current_layout,
            )
        })
        else {
            return Ok(());
        };
        if has_storage_usage || is_sparse || is_depth || sample_count > 1 {
            return Ok(());
        }
        if (self.vk_dev.optimal_tiling_features(vk_format) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
            == 0
        {
            return Ok(());
        }
        let _ = self.wait_all_pending_submissions();
        let (dimension, depth_or_array_size) = match image_type {
            VK_IMAGE_TYPE_1D => (2, array_layers),
            VK_IMAGE_TYPE_3D => (4, depth),
            _ => (3, array_layers),
        };
        let params = D3d12ExecTextureParams {
            dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            sample_count,
            dxgi_format,
            is_depth,
            is_rtv,
            is_uav: true,
            allow_simultaneous_access: false,
        };
        if old_layout == VK_IMAGE_LAYOUT_UNDEFINED {
            self.release_exec_resource_inner(res_id, false);
            return self.create_committed_image_resource(res_id, params, None);
        }

        let old_owner = self.images.get(&res_id).and_then(|i| i.owner_queue_family);
        if old_owner.is_some_and(|qf| qf != self.vk_dev.graphics_queue_family()) {
            let _ = self.wait_all_pending_submissions();
        }
        let t_obj = self.profiler.is_some().then(std::time::Instant::now);
        let alloc = self.alloc_raw_texture_with_flags(params, 0)?;
        if let (Some(t), Some(prof)) = (t_obj, self.profiler.as_mut()) {
            prof.counters.cpu_ensure_res_vk_obj_ns += t.elapsed().as_nanos() as u64;
        }
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let mem_idx = match self.vk_dev.find_memory_type(
            alloc.reqs.memory_type_bits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        ) {
            Some(idx) => idx,
            None => {
                unsafe { (dfns.destroy_image)(dev, alloc.image, ptr::null()) };
                return Err(AlError::new(
                    ErrorKind::Unsupported,
                    "rhi::d3d12_vk_exec",
                    "no compatible Vulkan memory type for promoted UAV image",
                ));
            }
        };
        let mut new_mem: VkDeviceMemory = 0;
        let alloc_size = alloc.reqs.size.max(alloc.reqs.alignment.max(1));
        if self.allocate_vk_memory(alloc_size, mem_idx, ptr::null(), 1.0, &mut new_mem)
            != VK_SUCCESS
        {
            unsafe { (dfns.destroy_image)(dev, alloc.image, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkAllocateMemory failed during UAV promotion",
            ));
        }
        if unsafe { (dfns.bind_image_memory)(dev, alloc.image, new_mem, 0) } != VK_SUCCESS {
            unsafe {
                (dfns.destroy_image)(dev, alloc.image, ptr::null());
                (dfns.free_memory)(dev, new_mem, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkBindImageMemory failed during UAV promotion",
            ));
        }
        let old_img = self.images.get(&res_id).unwrap().image;
        let cmd = match self.vk_dev.alloc_and_begin_cmd() {
            Ok(c) => c,
            Err(e) => {
                unsafe {
                    (dfns.destroy_image)(dev, alloc.image, ptr::null());
                    (dfns.free_memory)(dev, new_mem, ptr::null());
                }
                return Err(e);
            }
        };
        let (src_stage, src_access) = super::barriers::layout_stage_access(old_layout);
        let barriers = [
            crate::vulkan::VkImageMemoryBarrier {
                s_type: crate::vulkan::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: src_access,
                dst_access_mask: crate::vulkan::VK_ACCESS_TRANSFER_READ_BIT,
                old_layout,
                new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                src_queue_family_index: crate::vulkan::VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: crate::vulkan::VK_QUEUE_FAMILY_IGNORED,
                image: old_img,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: mip_levels,
                    base_array_layer: 0,
                    layer_count: array_layers.max(1),
                },
            },
            crate::vulkan::VkImageMemoryBarrier {
                s_type: crate::vulkan::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: 0,
                dst_access_mask: crate::vulkan::VK_ACCESS_TRANSFER_WRITE_BIT,
                old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                src_queue_family_index: crate::vulkan::VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: crate::vulkan::VK_QUEUE_FAMILY_IGNORED,
                image: alloc.image,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: mip_levels,
                    base_array_layer: 0,
                    layer_count: array_layers.max(1),
                },
            },
        ];
        unsafe {
            (dfns.cmd_pipeline_barrier)(
                cmd,
                src_stage,
                crate::vulkan::VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                0,
                ptr::null(),
                0,
                ptr::null(),
                2,
                barriers.as_ptr(),
            );
        }
        let mut copies = Vec::with_capacity(mip_levels as usize);
        let is_3d = image_type == VK_IMAGE_TYPE_3D;
        let lc = if is_3d { 1 } else { array_layers.max(1) };
        for mip in 0..mip_levels {
            let mw = (width >> mip).max(1);
            let mh = (height >> mip).max(1);
            let md = if is_3d { (depth >> mip).max(1) } else { 1 };
            copies.push(super::ffi::VkImageCopy {
                src_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: lc,
                },
                src_offset: [0, 0, 0],
                dst_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: lc,
                },
                dst_offset: [0, 0, 0],
                extent: [mw, mh, md],
            });
        }
        unsafe {
            (self.fns.cmd_copy_image)(
                cmd,
                old_img,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                alloc.image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                copies.len() as u32,
                copies.as_ptr(),
            );
        }
        let copy_res = self.vk_dev.submit_and_wait(cmd);
        self.vk_dev
            .free_cmd_in_pool(self.vk_dev.command_pool(), cmd);
        if let Err(e) = copy_res {
            unsafe {
                (dfns.destroy_image)(dev, alloc.image, ptr::null());
                (dfns.free_memory)(dev, new_mem, ptr::null());
            }
            return Err(e);
        }
        self.release_exec_resource_inner(res_id, false);
        self.res_allocated_bytes.insert(res_id, alloc_size);
        self.images.insert(
            res_id,
            GpuImageRes {
                image: alloc.image,
                memory: new_mem,
                memory_offset: 0,
                memory_size: alloc_size,
                owns_memory: true,
                image_type: alloc.image_type,
                vk_format: alloc.vk_format,
                dxgi_format,
                width,
                height,
                depth: alloc.depth,
                array_layers: alloc.array_layers,
                mip_levels,
                sample_count,
                is_depth: alloc.is_depth,
                is_rtv,
                has_storage_usage: alloc.has_storage_usage,
                has_fsr_attachment_usage: alloc.has_fsr_attachment_usage,
                is_sparse: false,
                is_mutable: alloc.is_mutable,
                is_exclusive: alloc.is_exclusive,
                owner_queue_family: Some(self.vk_dev.graphics_queue_family()),
                pending_write_stage2: 0,
                pending_write_access2: 0,
                current_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                subresource_layouts: Vec::new(),
                views: super::FxHashMap::default(),
            },
        );
        Ok(())
    }

    fn create_committed_image_resource(
        &mut self,
        res_id: u64,
        params: D3d12ExecTextureParams,
        placed_heap: Option<(u64, u64)>,
    ) -> Result<(), AlError> {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        if let Some((heap_id, heap_offset)) = placed_heap {
            if let Some(heap) = self.heaps.get(&heap_id) {
                let alloc = self.alloc_raw_texture_with_flags(
                    params,
                    crate::vulkan::VK_IMAGE_CREATE_ALIAS_BIT,
                )?;
                let compat = (alloc.reqs.memory_type_bits & (1u32 << heap.memory_type_index)) != 0
                    && (heap_offset % alloc.reqs.alignment.max(1) == 0)
                    && heap_offset.saturating_add(alloc.reqs.size) <= heap.size_bytes;
                if compat
                    && unsafe {
                        (dfns.bind_image_memory)(dev, alloc.image, heap.memory, heap_offset)
                    } == VK_SUCCESS
                {
                    self.placed_bound_count += 1;
                    if let Some(prof) = self.profiler.as_mut() {
                        prof.counters.images_created += 1;
                        if alloc.is_mutable {
                            prof.counters.images_mutable += 1;
                        }
                        if alloc.is_exclusive {
                            prof.counters.images_exclusive += 1;
                        } else {
                            prof.counters.images_concurrent += 1;
                        }
                    }
                    self.images.insert(
                        res_id,
                        GpuImageRes {
                            image: alloc.image,
                            memory: heap.memory,
                            memory_offset: heap_offset,
                            memory_size: alloc.reqs.size,
                            owns_memory: false,
                            image_type: alloc.image_type,
                            vk_format: alloc.vk_format,
                            dxgi_format: params.dxgi_format,
                            width: params.width,
                            height: params.height,
                            depth: alloc.depth,
                            array_layers: alloc.array_layers,
                            mip_levels: params.mip_levels,
                            sample_count: params.sample_count,
                            is_depth: alloc.is_depth,
                            is_rtv: params.is_rtv,
                            has_storage_usage: alloc.has_storage_usage,
                            has_fsr_attachment_usage: alloc.has_fsr_attachment_usage,
                            is_sparse: false,
                            is_mutable: alloc.is_mutable,
                            is_exclusive: alloc.is_exclusive,
                            owner_queue_family: None,
                            pending_write_stage2: 0,
                            pending_write_access2: 0,
                            current_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                            subresource_layouts: Vec::new(),
                            views: super::FxHashMap::default(),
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
        let t_obj = self.profiler.is_some().then(std::time::Instant::now);
        let alloc = self.alloc_raw_texture_with_flags(params, 0)?;
        if let (Some(t), Some(prof)) = (t_obj, self.profiler.as_mut()) {
            prof.counters.cpu_ensure_res_vk_obj_ns += t.elapsed().as_nanos() as u64;
        }
        let img = alloc.image;
        let mem_idx = match self.vk_dev.find_memory_type(
            alloc.reqs.memory_type_bits,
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
        let is_attachment_or_uav = params.is_rtv || alloc.is_depth || params.is_uav;
        let img_prio = if is_attachment_or_uav { 1.0 } else { 0.5 };
        let dedicated_info = VkMemoryDedicatedAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            p_next: ptr::null(),
            image: img,
            buffer: 0,
        };
        let alloc_mem_size = alloc.reqs.size;
        let (memory, memory_offset, owns_memory, _) =
            if is_attachment_or_uav && alloc_mem_size > self.slab_pool.max_alloc_bytes() {
                match self.alloc_dedicated_memory(
                    res_id,
                    alloc_mem_size.max(1),
                    mem_idx,
                    (&raw const dedicated_info).cast(),
                    img_prio,
                ) {
                    Ok((m, off, owns)) => (m, off, owns, 0),
                    Err(err) => {
                        unsafe { destroy_image_fn(dev, img, ptr::null()) };
                        return Err(err);
                    }
                }
            } else {
                match self.alloc_committed_memory_or_slab(
                    res_id,
                    alloc.reqs,
                    mem_idx,
                    false,
                    false,
                    ptr::null(),
                    img_prio,
                ) {
                    Ok(v) => v,
                    Err(err) => {
                        unsafe { destroy_image_fn(dev, img, ptr::null()) };
                        return Err(err);
                    }
                }
            };
        if unsafe { bind_image_fn(dev, img, memory, memory_offset) } != VK_SUCCESS {
            unsafe { destroy_image_fn(dev, img, ptr::null()) };
            self.release_exec_resource_inner(res_id, false);
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkBindImageMemory failed",
            ));
        }
        if let Some(prof) = self.profiler.as_mut() {
            prof.counters.images_created += 1;
            if alloc.is_mutable {
                prof.counters.images_mutable += 1;
            }
            if alloc.is_exclusive {
                prof.counters.images_exclusive += 1;
            } else {
                prof.counters.images_concurrent += 1;
            }
        }
        self.images.insert(
            res_id,
            GpuImageRes {
                image: img,
                memory,
                memory_offset,
                memory_size: alloc_mem_size,
                owns_memory,
                image_type: alloc.image_type,
                vk_format: alloc.vk_format,
                dxgi_format: params.dxgi_format,
                width: params.width,
                height: params.height,
                depth: alloc.depth,
                array_layers: alloc.array_layers,
                mip_levels: params.mip_levels,
                sample_count: params.sample_count,
                is_depth: alloc.is_depth,
                is_rtv: params.is_rtv,
                has_storage_usage: alloc.has_storage_usage,
                has_fsr_attachment_usage: alloc.has_fsr_attachment_usage,
                is_sparse: false,
                is_mutable: alloc.is_mutable,
                is_exclusive: alloc.is_exclusive,
                owner_queue_family: None,
                pending_write_stage2: 0,
                pending_write_access2: 0,
                current_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                subresource_layouts: Vec::new(),
                views: super::FxHashMap::default(),
            },
        );
        Ok(())
    }

    pub(super) fn ensure_resource(&mut self, spec: &D3d12ExecResourceSpec) -> Result<(), AlError> {
        if !self.evicted_resources.is_empty() && self.evicted_resources.contains(&spec.id) {
            return Ok(());
        }
        match &spec.kind {
            D3d12ExecResourceKind::Buffer {
                size_bytes,
                is_upload,
                is_readback,
            } => {
                if self.buffers.contains_key(&spec.id) {
                    if let Some(prof) = self.profiler.as_mut() {
                        prof.counters.ensure_res_hits += 1;
                    }
                    return Ok(());
                }
                if let Some(prof) = self.profiler.as_mut() {
                    prof.counters.ensure_res_buf_creates += 1;
                }
                let alloc_bytes = (*size_bytes).max(256);
                let mut host_visible = *is_upload || *is_readback;
                let dfns = self.vk_dev.device_fns();
                let dev = self.vk_dev.vk_device();
                if let Some((heap_id, heap_offset)) = spec.placed_heap {
                    if let Some(heap) = self.heaps.get(&heap_id) {
                        let t_obj = self.profiler.is_some().then(std::time::Instant::now);
                        let (buf, reqs) = self.alloc_raw_buffer(alloc_bytes)?;
                        if let (Some(t), Some(prof)) = (t_obj, self.profiler.as_mut()) {
                            prof.counters.cpu_ensure_res_vk_obj_ns += t.elapsed().as_nanos() as u64;
                        }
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
                            let mapped_addr = if heap.mapped_addr != 0 {
                                heap.mapped_addr + heap_offset as usize
                            } else {
                                0
                            };
                            self.placed_bound_count += 1;
                            self.buffers.insert(
                                spec.id,
                                GpuBufferRes {
                                    buffer: buf,
                                    memory: heap.memory,
                                    memory_offset: heap_offset,
                                    memory_size: reqs.size,
                                    owns_memory: false,
                                    size_bytes: alloc_bytes,
                                    host_visible,
                                    mapped_addr,
                                    pending_write_stage2: 0,
                                    pending_write_access2: 0,
                                    pending_read_stage2: 0,
                                    visible_read_stage2: 0,
                                    visible_read_access2: 0,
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
                let t_obj = self.profiler.is_some().then(std::time::Instant::now);
                let (buf, reqs) = self.alloc_raw_buffer(alloc_bytes)?;
                if let (Some(t), Some(prof)) = (t_obj, self.profiler.as_mut()) {
                    prof.counters.cpu_ensure_res_vk_obj_ns += t.elapsed().as_nanos() as u64;
                }
                let req_props = if host_visible {
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                } else {
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                };
                let pref_props = if *is_readback && !*is_upload {
                    req_props | crate::vulkan::VK_MEMORY_PROPERTY_HOST_CACHED_BIT
                } else {
                    req_props
                };
                let mem_idx =
                    match self
                        .vk_dev
                        .find_memory_type(reqs.memory_type_bits, pref_props, req_props)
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
                let (memory, memory_offset, owns_memory, slab_mapped_addr) = match self
                    .alloc_committed_memory_or_slab(
                        spec.id,
                        VkMemoryRequirements {
                            size: reqs.size.max(alloc_bytes),
                            alignment: reqs.alignment,
                            memory_type_bits: reqs.memory_type_bits,
                        },
                        mem_idx,
                        bda,
                        host_visible,
                        p_next,
                        if alloc_bytes <= 8 * 1024 * 1024 {
                            0.75
                        } else {
                            0.5
                        },
                    ) {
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
                let mut mapped_addr = slab_mapped_addr;
                if owns_memory && host_visible {
                    let dfns = self.vk_dev.device_fns();
                    let dev = self.vk_dev.vk_device();
                    let mut mapped: *mut c_void = ptr::null_mut();
                    if unsafe { (dfns.map_memory)(dev, memory, 0, alloc_bytes, 0, &mut mapped) }
                        == VK_SUCCESS
                    {
                        mapped_addr = mapped as usize;
                    }
                }
                self.buffers.insert(
                    spec.id,
                    GpuBufferRes {
                        buffer: buf,
                        memory,
                        memory_offset,
                        memory_size: reqs.size.max(alloc_bytes),
                        owns_memory,
                        size_bytes: alloc_bytes,
                        host_visible,
                        mapped_addr,
                        pending_write_stage2: 0,
                        pending_write_access2: 0,
                        pending_read_stage2: 0,
                        visible_read_stage2: 0,
                        visible_read_access2: 0,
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
                if !self.uav_image_ids.is_empty() && self.uav_image_ids.contains(&spec.id) {
                    params.is_uav = true;
                }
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
                        if let Some(prof) = self.profiler.as_mut() {
                            prof.counters.ensure_res_hits += 1;
                        }
                        if params.is_uav && !existing.has_storage_usage {
                            return self.promote_image_to_storage_usage(spec.id);
                        }
                        return Ok(());
                    }
                    self.destroy_resource(spec.id);
                }
                if let Some(prof) = self.profiler.as_mut() {
                    prof.counters.ensure_res_img_creates += 1;
                }
                self.create_committed_image_resource(spec.id, params, spec.placed_heap)?;
            }
        }
        Ok(())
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
        get_or_create_aspect_layered_view_with_dev(
            &self.vk_dev,
            img,
            base_mip,
            level_count,
            first_array_slice,
            array_size,
            is_array_view,
            is_3d_view,
            aspect_override,
            None,
        )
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
        let vk_dev = &self.vk_dev;
        let img = self.images.get_mut(&res_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("missing image {res_id}"))
        })?;
        get_or_create_aspect_layered_view_with_dev(
            vk_dev,
            img,
            base_mip,
            level_count,
            first_array_slice,
            array_size,
            is_array_view,
            is_3d_view,
            aspect_override,
            None,
        )
    }

    /// Resolves or creates a color `VkImageView` for `res_id`, optionally reinterpreting its
    /// format via `vk_format_override` when the backing image was created mutable.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn get_or_create_color_view_with_format_for_id(
        &mut self,
        res_id: u64,
        base_mip: u32,
        level_count: u32,
        first_array_slice: u32,
        array_size: u32,
        vk_format_override: Option<u32>,
    ) -> Result<VkImageView, AlError> {
        let vk_dev = &self.vk_dev;
        let img = self.images.get_mut(&res_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("missing image {res_id}"))
        })?;
        get_or_create_aspect_layered_view_with_dev(
            vk_dev,
            img,
            base_mip,
            level_count,
            first_array_slice,
            array_size,
            false,
            false,
            Some(VK_IMAGE_ASPECT_COLOR_BIT),
            vk_format_override,
        )
    }

    /// Resolves or creates a 1-mip storage-image `VkImageView` for `res_id`, optionally applying
    /// a typed `vk_format_override` for mutable/typeless images (such as `R32_TYPELESS` -> `R32_UINT`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn get_or_create_storage_image_view_for_id(
        &mut self,
        res_id: u64,
        base_mip: u32,
        first_array_slice: u32,
        array_size: u32,
        is_array_view: bool,
        is_3d_view: bool,
        vk_format_override: Option<u32>,
    ) -> Result<VkImageView, AlError> {
        let vk_dev = &self.vk_dev;
        let img = self.images.get_mut(&res_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("missing image {res_id}"))
        })?;
        get_or_create_aspect_layered_view_with_dev(
            vk_dev,
            img,
            base_mip,
            1,
            first_array_slice,
            array_size,
            is_array_view,
            is_3d_view,
            None,
            vk_format_override,
        )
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
        let vk_dev = &self.vk_dev;
        let img = self.images.get_mut(&res_id).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", format!("missing image {res_id}"))
        })?;
        let base = most_detailed_mip.min(img.mip_levels.saturating_sub(1));
        let max_avail = img.mip_levels.saturating_sub(base).max(1);
        let mut levels = if mip_levels == 0 || mip_levels == u32::MAX {
            max_avail
        } else {
            mip_levels.min(max_avail)
        };
        let eff_dxgi = if srv_dxgi_format == 0 {
            img.dxgi_format
        } else {
            srv_dxgi_format
        };
        let mut is_block_texel_cast = false;
        let (vk_format, aspect_mask) = if img.is_depth {
            let aspect = if matches!(eff_dxgi, 22 | 47) && matches!(img.vk_format, 129 | 130) {
                VK_IMAGE_ASPECT_STENCIL_BIT
            } else {
                VK_IMAGE_ASPECT_DEPTH_BIT
            };
            (img.vk_format, aspect)
        } else {
            let block_texel_compat = is_dxgi_typeless(img.dxgi_format)
                && bc_block_bytes(eff_dxgi).is_none()
                && bc_block_bytes(img.dxgi_format)
                    .is_some_and(|bb| dxgi_format_byte_size(eff_dxgi) == bb);
            let same_class = eff_dxgi == img.dxgi_format
                || block_texel_compat
                || (bc_block_bytes(eff_dxgi) == bc_block_bytes(img.dxgi_format)
                    && (bc_block_bytes(eff_dxgi).is_some()
                        || dxgi_format_byte_size(eff_dxgi)
                            == dxgi_format_byte_size(img.dxgi_format)));
            let fmt = if img.is_mutable && same_class && eff_dxgi != 0 {
                let candidate = dxgi_to_vk_image_format(eff_dxgi, false);
                if !is_dxgi_typeless(img.dxgi_format) {
                    if let Some([a, b]) = paired_srgb_linear_vk_formats(img.dxgi_format) {
                        if candidate == a || candidate == b {
                            candidate
                        } else {
                            img.vk_format
                        }
                    } else {
                        img.vk_format
                    }
                } else {
                    if block_texel_compat {
                        is_block_texel_cast = true;
                        levels = 1;
                    }
                    candidate
                }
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
        } else if is_block_texel_cast {
            let max_layers = img.array_layers.max(1);
            (first_array_slice.min(max_layers - 1), 1)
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
        create_cached_image_view_with_dev(vk_dev, img, key)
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
        if buf.mapped_addr != 0 {
            unsafe {
                ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    (buf.mapped_addr as *mut u8).add(offset as usize),
                    copy_len,
                );
            }
            return Ok(());
        }
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        let map_off = buf.memory_offset.checked_add(offset).ok_or_else(|| {
            AlError::invalid_input("rhi::d3d12_vk_exec", "upload buffer memory offset overflow")
        })?;
        let mut mapped: *mut c_void = ptr::null_mut();
        if unsafe { (dfns.map_memory)(dev, buf.memory, map_off, copy_len as u64, 0, &mut mapped) }
            != VK_SUCCESS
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
            if buf.mapped_addr != 0 {
                let mut out = vec![0u8; read_len];
                unsafe {
                    ptr::copy_nonoverlapping(
                        (buf.mapped_addr as *const u8).add(off as usize),
                        out.as_mut_ptr(),
                        read_len,
                    );
                }
                return Ok(out);
            }
            let map_off = buf.memory_offset.checked_add(off).ok_or_else(|| {
                AlError::invalid_input(
                    "rhi::d3d12_vk_exec",
                    "readback buffer memory offset overflow",
                )
            })?;
            return self.map_and_read_memory(buf.memory, map_off, read_len);
        }
        let src_buf = buf.buffer;
        let req_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let pref_props = req_props | crate::vulkan::VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        let (stg_buf, stg_mem) = self.vk_dev.create_buffer_with_memory(
            read_len as u64,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            pref_props,
            req_props,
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
        self.readback_buffer_slice_nowait(res_id, 0, len)
    }

    /// Reads `[offset..offset+len)` directly from a host-visible Vulkan buffer without
    /// waiting on any GPU queue. Callers MUST ensure any GPU writes to this byte range
    /// have already completed (e.g. via [`Self::queue_timeline_waiter`] or [`Self::wait_queue_timeline`]).
    pub fn readback_buffer_slice_nowait(
        &self,
        res_id: u64,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, AlError> {
        let Some(buf) = self.buffers.get(&res_id) else {
            return Ok(Vec::new());
        };
        if !buf.host_visible || len == 0 {
            return Ok(Vec::new());
        }
        let off = offset.min(buf.size_bytes);
        let read_len = len.min((buf.size_bytes - off) as usize);
        if read_len == 0 {
            return Ok(Vec::new());
        }
        if buf.mapped_addr != 0 {
            let mut out = vec![0u8; read_len];
            unsafe {
                ptr::copy_nonoverlapping(
                    (buf.mapped_addr as *const u8).add(off as usize),
                    out.as_mut_ptr(),
                    read_len,
                );
            }
            return Ok(out);
        }
        let map_off = buf.memory_offset.checked_add(off).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                "readback buffer memory offset overflow",
            )
        })?;
        self.map_and_read_memory(buf.memory, map_off, read_len)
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
            memory_size: alloc_bytes,
            owns_memory: true,
            size_bytes: alloc_bytes,
            host_visible: true,
            mapped_addr: 0,
            pending_write_stage2: 0,
            pending_write_access2: 0,
            pending_read_stage2: 0,
            visible_read_stage2: 0,
            visible_read_access2: 0,
        });
        Ok(buf)
    }

    /// Allocates a transient transfer bounce buffer retired with the current batch's fence.
    pub(super) fn alloc_transient_bounce_buffer(
        &mut self,
        needed: u64,
    ) -> Result<VkBuffer, AlError> {
        let alloc_bytes = needed.max(256);
        let usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        let preferred = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        let fallback = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let (buf, mem) =
            self.vk_dev
                .create_buffer_with_memory(alloc_bytes, usage, preferred, fallback)?;
        self.inline_ubo_bufs.push(GpuBufferRes {
            buffer: buf,
            memory: mem,
            memory_offset: 0,
            memory_size: alloc_bytes,
            owns_memory: true,
            size_bytes: alloc_bytes,
            host_visible: false,
            mapped_addr: 0,
            pending_write_stage2: 0,
            pending_write_access2: 0,
            pending_read_stage2: 0,
            visible_read_stage2: 0,
            visible_read_access2: 0,
        });
        Ok(buf)
    }

    /// Allocates a transient 512-byte storage + indirect + transfer-dst + BDA buffer retired with
    /// the current batch's fence for predicated `TraceRays` / `DispatchRaysIndirect` arg staging.
    pub(super) fn alloc_transient_predicated_rt_args(
        &mut self,
    ) -> Result<(VkBuffer, u64), AlError> {
        let alloc_bytes = 512u64;
        let usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | super::ffi::VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
            | super::ffi::VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        let (sharing_mode, qf_count, qf_ptr) = self.sharing_mode_params();
        let ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: alloc_bytes,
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
                format!("vkCreateBuffer(predicated_rt_args) failed: {res}"),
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
        let memory_type_index = match self.vk_dev.find_memory_type(
            reqs.memory_type_bits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        ) {
            Some(idx) => idx,
            None => match self.vk_dev.find_memory_type(reqs.memory_type_bits, 0, 0) {
                Some(idx) => idx,
                None => {
                    unsafe { (dfns.destroy_buffer)(dev, buf, ptr::null()) };
                    return Err(AlError::new(
                        ErrorKind::Unsupported,
                        "rhi::d3d12_vk_exec",
                        "no compatible Vulkan memory type for predicated RT args buffer",
                    ));
                }
            },
        };
        let flags_info = super::rt::VkMemoryAllocateFlagsInfo {
            s_type: super::ffi::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: ptr::null(),
            flags: super::ffi::VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };
        let mut mem: VkDeviceMemory = 0;
        let alloc_res = self.allocate_vk_memory(
            reqs.size.max(alloc_bytes),
            memory_type_index,
            (&raw const flags_info).cast(),
            0.75,
            &mut mem,
        );
        if alloc_res != VK_SUCCESS {
            unsafe { (dfns.destroy_buffer)(dev, buf, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkAllocateMemory(predicated_rt_args) failed: {alloc_res}"),
            ));
        }
        let bind_res = unsafe { (dfns.bind_buffer_memory)(dev, buf, mem, 0) };
        if bind_res != VK_SUCCESS {
            unsafe {
                (dfns.destroy_buffer)(dev, buf, ptr::null());
                (dfns.free_memory)(dev, mem, ptr::null());
            }
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                format!("vkBindBufferMemory(predicated_rt_args) failed: {bind_res}"),
            ));
        }
        self.inline_ubo_bufs.push(GpuBufferRes {
            buffer: buf,
            memory: mem,
            memory_offset: 0,
            memory_size: reqs.size.max(alloc_bytes),
            owns_memory: true,
            size_bytes: alloc_bytes,
            host_visible: false,
            mapped_addr: 0,
            pending_write_stage2: 0,
            pending_write_access2: 0,
            pending_read_stage2: 0,
            visible_read_stage2: 0,
            visible_read_access2: 0,
        });
        Ok((buf, alloc_bytes))
    }

    /// Allocates a transient storage + indirect buffer retired with the current batch's fence.
    pub(super) fn alloc_transient_indirect_storage_buffer(
        &mut self,
        needed: u64,
    ) -> Result<(VkBuffer, u64), AlError> {
        let alloc_bytes = needed.max(256);
        let usage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | super::ffi::VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        let preferred = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        let fallback = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let (buf, mem) =
            self.vk_dev
                .create_buffer_with_memory(alloc_bytes, usage, preferred, fallback)?;
        self.inline_ubo_bufs.push(GpuBufferRes {
            buffer: buf,
            memory: mem,
            memory_offset: 0,
            memory_size: alloc_bytes,
            owns_memory: true,
            size_bytes: alloc_bytes,
            host_visible: false,
            mapped_addr: 0,
            pending_write_stage2: 0,
            pending_write_access2: 0,
            pending_read_stage2: 0,
            visible_read_stage2: 0,
            visible_read_access2: 0,
        });
        Ok((buf, alloc_bytes))
    }

    pub(super) fn alloc_inline_ubo_slice(
        &mut self,
        words: &[u32],
    ) -> Result<(VkBuffer, u64, u64), AlError> {
        if let Some(prof) = self.profiler.as_mut() {
            prof.counters.inline_ubo_allocs += 1;
        }
        const CHUNK_BYTES: u64 = 1024 * 1024;
        let align = self
            .vk_dev
            .adapter_info()
            .min_uniform_buffer_offset_alignment
            .max(256);
        let raw_bytes = (words.len() * 4).max(256) as u64;
        let aligned_bytes = raw_bytes.next_multiple_of(align);

        if let Some(chunk) = self.inline_ubo_active_chunks.last_mut() {
            if chunk.used_bytes + aligned_bytes <= chunk.size_bytes {
                let offset = chunk.used_bytes;
                chunk.used_bytes += aligned_bytes;
                unsafe {
                    let dst = std::slice::from_raw_parts_mut(
                        (chunk.mapped_addr as *mut u8).add(offset as usize),
                        raw_bytes as usize,
                    );
                    write_inline_ubo_words(dst, words);
                }
                return Ok((chunk.buffer, offset, raw_bytes));
            }
        }

        let reuse_idx = self
            .inline_ubo_free_chunks
            .iter()
            .position(|c| c.size_bytes >= aligned_bytes);
        let mut chunk = if let Some(idx) = reuse_idx {
            let mut c = self.inline_ubo_free_chunks.swap_remove(idx);
            c.used_bytes = 0;
            c
        } else {
            let chunk_size = aligned_bytes.max(CHUNK_BYTES);
            let props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            let (buf, mem) = self.vk_dev.create_buffer_with_memory(
                chunk_size,
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                props,
                props,
            )?;
            let dfns = self.vk_dev.device_fns();
            let dev = self.vk_dev.vk_device();
            let mut mapped: *mut c_void = ptr::null_mut();
            let map_res = unsafe { (dfns.map_memory)(dev, mem, 0, chunk_size, 0, &mut mapped) };
            if map_res != VK_SUCCESS {
                unsafe {
                    (dfns.destroy_buffer)(dev, buf, ptr::null());
                    (dfns.free_memory)(dev, mem, ptr::null());
                }
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12_vk_exec",
                    format!("vkMapMemory(inline_ubo_chunk) failed: {map_res}"),
                ));
            }
            InlineUboChunk {
                buffer: buf,
                memory: mem,
                size_bytes: chunk_size,
                mapped_addr: mapped as usize,
                used_bytes: 0,
            }
        };

        let offset = 0u64;
        chunk.used_bytes = aligned_bytes;
        unsafe {
            let dst =
                std::slice::from_raw_parts_mut(chunk.mapped_addr as *mut u8, raw_bytes as usize);
            write_inline_ubo_words(dst, words);
        }
        let buffer = chunk.buffer;
        self.inline_ubo_active_chunks.push(chunk);
        Ok((buffer, offset, raw_bytes))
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

    pub(super) fn destroy_inline_ubo_chunk(&self, chunk: InlineUboChunk) {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        unsafe {
            if chunk.mapped_addr != 0 {
                (dfns.unmap_memory)(dev, chunk.memory);
            }
            (dfns.destroy_buffer)(dev, chunk.buffer, ptr::null());
            (dfns.free_memory)(dev, chunk.memory, ptr::null());
        }
    }

    pub(super) fn clear_inline_ubos(&mut self) {
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        for b in self.inline_ubo_bufs.drain(..) {
            unsafe {
                (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                if b.owns_memory {
                    if b.mapped_addr != 0 {
                        (dfns.unmap_memory)(dev, b.memory);
                    }
                    (dfns.free_memory)(dev, b.memory, ptr::null());
                }
            }
        }
        let active = std::mem::take(&mut self.inline_ubo_active_chunks);
        for chunk in active {
            self.destroy_inline_ubo_chunk(chunk);
        }
        let free = std::mem::take(&mut self.inline_ubo_free_chunks);
        for chunk in free {
            self.destroy_inline_ubo_chunk(chunk);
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

fn write_inline_ubo_words(dst: &mut [u8], words: &[u32]) {
    let byte_len = (words.len() * 4).min(dst.len());
    if byte_len > 0 {
        let src_bytes =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), byte_len) };
        dst[..byte_len].copy_from_slice(src_bytes);
    }
    if byte_len < dst.len() {
        dst[byte_len..].fill(0);
    }
}

fn create_cached_image_view_with_dev(
    vk_dev: &crate::vulkan::VulkanDevice,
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
        (vk_dev.device_fns().create_image_view)(vk_dev.vk_device(), &ci, ptr::null(), &mut view)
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
fn get_or_create_aspect_layered_view_with_dev(
    vk_dev: &crate::vulkan::VulkanDevice,
    img: &mut GpuImageRes,
    base_mip: u32,
    level_count: u32,
    first_array_slice: u32,
    array_size: u32,
    is_array_view: bool,
    is_3d_view: bool,
    aspect_override: Option<VkFlags>,
    vk_format_override: Option<u32>,
) -> Result<VkImageView, AlError> {
    let base = base_mip.min(img.mip_levels.saturating_sub(1));
    let max_avail = img.mip_levels.saturating_sub(base).max(1);
    let levels = if level_count == 0 || level_count == u32::MAX {
        max_avail
    } else {
        level_count.min(max_avail)
    };
    let aspect = aspect_override
        .unwrap_or_else(|| super::barriers::image_barrier_aspect_mask(img.is_depth, img.vk_format));
    let (view_type, base_layer, layer_count) = if is_3d_view && img.image_type == VK_IMAGE_TYPE_3D {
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
        vk_format: vk_format_override.unwrap_or(img.vk_format),
        components: [0, 0, 0, 0],
        aspect_mask: aspect,
        base_mip: base,
        level_count: levels,
        base_layer,
        layer_count,
    };
    create_cached_image_view_with_dev(vk_dev, img, key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::VK_FORMAT_R8G8B8A8_UNORM;

    fn base_params(dxgi_format: u32) -> D3d12ExecTextureParams {
        D3d12ExecTextureParams {
            dimension: 3,
            width: 1920,
            height: 1080,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_count: 1,
            dxgi_format,
            is_depth: false,
            is_rtv: true,
            is_uav: false,
            allow_simultaneous_access: false,
        }
    }

    #[test]
    fn plain_rgba8_unorm_non_uav_gets_exclusive_and_no_storage_bit() {
        let params = base_params(28); // DXGI_FORMAT_R8G8B8A8_UNORM
        let spec = compute_image_create_spec(params, 0, VK_FORMAT_R8G8B8A8_UNORM, true, 1, false);
        assert_eq!(spec.sharing_mode, VK_SHARING_MODE_EXCLUSIVE);
        assert_eq!(spec.usage & crate::vulkan::VK_IMAGE_USAGE_STORAGE_BIT, 0);
        assert!(!spec.has_storage_usage);
        assert_eq!(spec.create_flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT, 0);
        // Paired UNORM/SRGB uses a strict 2-format list so DCC stays intact.
        assert_eq!(spec.format_list, Some([37, 43]));
    }

    #[test]
    fn concrete_hdr_rtv_omits_mutable_extended_and_storage_flags() {
        let params = base_params(10); // DXGI_FORMAT_R16G16B16A16_FLOAT
        let spec = compute_image_create_spec(
            params,
            0,
            crate::vulkan::VK_FORMAT_R16G16B16A16_SFLOAT,
            true,
            1,
            false,
        );
        assert_eq!(spec.sharing_mode, VK_SHARING_MODE_EXCLUSIVE);
        assert_eq!(spec.usage & crate::vulkan::VK_IMAGE_USAGE_STORAGE_BIT, 0);
        assert_eq!(spec.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, 0);
        assert_eq!(spec.create_flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT, 0);
        assert!(!spec.is_mutable);
        assert_eq!(spec.format_list, None);
    }

    #[test]
    fn allow_uav_and_typeless_images_preserve_storage_and_mutable_bits() {
        let mut uav_params = base_params(10); // R16G16B16A16_FLOAT
        uav_params.is_uav = true;
        let uav_spec = compute_image_create_spec(
            uav_params,
            0,
            crate::vulkan::VK_FORMAT_R16G16B16A16_SFLOAT,
            true,
            1,
            false,
        );
        assert_ne!(
            uav_spec.usage & crate::vulkan::VK_IMAGE_USAGE_STORAGE_BIT,
            0
        );
        assert!(uav_spec.has_storage_usage);

        let typeless_params = base_params(27); // R8G8B8A8_TYPELESS
        let typeless_spec =
            compute_image_create_spec(typeless_params, 0, VK_FORMAT_R8G8B8A8_UNORM, true, 1, false);
        assert_ne!(
            typeless_spec.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
            0
        );
        assert_ne!(
            typeless_spec.create_flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
            0
        );
        assert!(typeless_spec.is_mutable);
        assert_eq!(typeless_spec.format_list, None);

        let bc3_typeless_params = base_params(76); // BC3_TYPELESS
        let bc3_typeless_spec =
            compute_image_create_spec(bc3_typeless_params, 0, 137, true, 1, false);
        assert_ne!(
            bc3_typeless_spec.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
            0
        );
        assert_ne!(
            bc3_typeless_spec.create_flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT,
            0
        );
        assert_ne!(
            bc3_typeless_spec.create_flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
            0
        );
        assert!(bc3_typeless_spec.is_mutable);

        // With ownership transfers enabled, only ALLOW_SIMULTANEOUS_ACCESS uses CONCURRENT.
        let non_sim =
            compute_image_create_spec(base_params(28), 0, VK_FORMAT_R8G8B8A8_UNORM, true, 3, true);
        assert_eq!(non_sim.sharing_mode, VK_SHARING_MODE_EXCLUSIVE);
        let mut sim_params = base_params(28);
        sim_params.allow_simultaneous_access = true;
        let sim = compute_image_create_spec(sim_params, 0, VK_FORMAT_R8G8B8A8_UNORM, true, 3, true);
        assert_eq!(sim.sharing_mode, VK_SHARING_MODE_CONCURRENT);
    }

    #[derive(Debug, Clone, Copy)]
    struct StressRunMetrics {
        total_allocs: usize,
        peak_live_bytes: u64,
        peak_slab_bytes: u64,
        peak_slab_count: usize,
        peak_overhead_ratio: f64,
        post_drain_slab_bytes: u64,
        post_drain_live_bytes: u64,
    }

    /// Legacy oldest-slab-first, first-fit, `size.max(align)` baseline used solely in tests
    /// to quantify before-vs-after peak slab overhead and straggler pinning.
    fn run_legacy_first_fit_baseline(
        slab_bytes: u64,
        workload: &[(usize, u64, u64, bool)],
    ) -> StressRunMetrics {
        struct LegacySlab {
            free_ranges: Vec<(u64, u64)>,
            alloc_count: u32,
        }
        let mut slabs: BTreeMap<u64, LegacySlab> = BTreeMap::new();
        let mut allocs: BTreeMap<u64, (u64, u64, u64)> = BTreeMap::new();
        let mut next_sid = 1u64;
        let mut resident = 0u64;
        let mut live = 0u64;
        let mut peak_live = 0u64;
        let mut peak_slab = 0u64;
        let mut peak_count = 0usize;

        let mut live_ids: Vec<(u64, bool)> = Vec::new();
        for (idx, &(_, raw_size, align, keep_long)) in workload.iter().enumerate() {
            let res_id = (idx + 1) as u64;
            let eff_size = raw_size.max(align);
            let mut chosen = None;
            for (&sid, slab) in &slabs {
                for (r_idx, &(rs, re)) in slab.free_ranges.iter().enumerate() {
                    let rem = rs % align;
                    let aligned = if rem == 0 { rs } else { rs + (align - rem) };
                    if aligned + eff_size <= re {
                        chosen = Some((sid, r_idx, aligned));
                        break;
                    }
                }
                if chosen.is_some() {
                    break;
                }
            }
            let (sid, r_idx, aligned) = match chosen {
                Some(hit) => hit,
                None => {
                    let sid = next_sid;
                    next_sid += 1;
                    let s_sz = slab_bytes.max(eff_size);
                    slabs.insert(
                        sid,
                        LegacySlab {
                            free_ranges: vec![(0, s_sz)],
                            alloc_count: 0,
                        },
                    );
                    resident += s_sz;
                    (sid, 0, 0)
                }
            };
            let slab = slabs.get_mut(&sid).unwrap();
            let (rs, re) = slab.free_ranges.remove(r_idx);
            if aligned > rs {
                slab.free_ranges.push((rs, aligned));
            }
            let end = aligned + eff_size;
            if end < re {
                slab.free_ranges.push((end, re));
            }
            slab.free_ranges.sort_unstable_by_key(|r| r.0);
            slab.alloc_count += 1;
            allocs.insert(res_id, (sid, aligned, eff_size));
            live += eff_size;
            live_ids.push((res_id, keep_long));

            peak_live = peak_live.max(live);
            peak_slab = peak_slab.max(resident);
            peak_count = peak_count.max(slabs.len());

            // Interleaved out-of-order frees at wave boundaries and mid-wave churn.
            if idx % 5 == 3 && live_ids.len() > 24 {
                let target_idx = (idx * 7) % live_ids.len();
                if !live_ids[target_idx].1 {
                    let (fid, _) = live_ids.swap_remove(target_idx);
                    if let Some((fsid, off, len)) = allocs.remove(&fid) {
                        live -= len;
                        let mut empty = false;
                        if let Some(s) = slabs.get_mut(&fsid) {
                            s.free_ranges.push((off, off + len));
                            s.free_ranges.sort_unstable_by_key(|r| r.0);
                            let mut merged: Vec<(u64, u64)> =
                                Vec::with_capacity(s.free_ranges.len());
                            for (a, b) in s.free_ranges.drain(..) {
                                if let Some(last) = merged.last_mut() {
                                    if a <= last.1 {
                                        last.1 = last.1.max(b);
                                        continue;
                                    }
                                }
                                merged.push((a, b));
                            }
                            s.free_ranges = merged;
                            s.alloc_count -= 1;
                            empty = s.alloc_count == 0;
                        }
                        if empty {
                            slabs.remove(&fsid);
                            resident -= slab_bytes;
                        }
                    }
                }
            }
        }
        // Drain all transient buffers, leaving only long-lived stragglers.
        let mut remaining = Vec::new();
        for (fid, keep_long) in live_ids {
            if keep_long {
                remaining.push(fid);
            } else if let Some((fsid, off, len)) = allocs.remove(&fid) {
                live -= len;
                let mut empty = false;
                if let Some(s) = slabs.get_mut(&fsid) {
                    s.free_ranges.push((off, off + len));
                    s.free_ranges.sort_unstable_by_key(|r| r.0);
                    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(s.free_ranges.len());
                    for (a, b) in s.free_ranges.drain(..) {
                        if let Some(last) = merged.last_mut() {
                            if a <= last.1 {
                                last.1 = last.1.max(b);
                                continue;
                            }
                        }
                        merged.push((a, b));
                    }
                    s.free_ranges = merged;
                    s.alloc_count -= 1;
                    empty = s.alloc_count == 0;
                }
                if empty {
                    slabs.remove(&fsid);
                    resident -= slab_bytes;
                }
            }
        }
        let post_drain_slab_bytes = resident;
        let post_drain_live_bytes = live;
        for fid in remaining {
            if let Some((fsid, off, len)) = allocs.remove(&fid) {
                let _ = (off, len);
                let mut empty = false;
                if let Some(s) = slabs.get_mut(&fsid) {
                    s.alloc_count -= 1;
                    empty = s.alloc_count == 0;
                }
                if empty {
                    slabs.remove(&fsid);
                    resident -= slab_bytes;
                }
            }
        }
        assert_eq!(resident, 0);
        StressRunMetrics {
            total_allocs: workload.len(),
            peak_live_bytes: peak_live,
            peak_slab_bytes: peak_slab,
            peak_slab_count: peak_count,
            peak_overhead_ratio: peak_slab as f64 / peak_live.max(1) as f64,
            post_drain_slab_bytes,
            post_drain_live_bytes,
        }
    }

    fn run_slab_pool_stress(
        slab_bytes: u64,
        max_alloc_bytes: u64,
        workload: &[(usize, u64, u64, bool)],
    ) -> StressRunMetrics {
        let mut pool: SlabPool<u32, u64> = SlabPool::new(slab_bytes, max_alloc_bytes);
        let mut next_backing = 1u64;
        let mut peak_live = 0u64;
        let mut peak_slab = 0u64;
        let mut peak_count = 0usize;
        let mut submitted_fence = 1u64;
        let mut live_ids: Vec<(u64, bool)> = Vec::new();

        for (idx, &(_, size, align, keep_long)) in workload.iter().enumerate() {
            let res_id = (idx + 1) as u64;
            let key = 0u32;
            if let Some((sid, r_idx, aligned)) = pool.find_best_placement(key, size, align) {
                pool.alloc_in_existing(res_id, sid, r_idx, aligned, size)
                    .unwrap();
            } else {
                let b = next_backing;
                next_backing += 1;
                pool.insert_slab_and_alloc(res_id, key, b, slab_bytes.max(size), size, align);
            }
            live_ids.push((res_id, keep_long));

            if idx % 100 == 0 {
                assert!(pool.live_ranges_disjoint_and_valid());
            }

            peak_live = peak_live.max(pool.live_alloc_bytes());
            peak_slab = peak_slab.max(pool.resident_slab_bytes());
            peak_count = peak_count.max(pool.active_slab_count());

            // Retire transient allocations gated on timeline fences and advance completed fence.
            if idx % 5 == 3 && live_ids.len() > 24 {
                let target_idx = (idx * 7) % live_ids.len();
                if !live_ids[target_idx].1 {
                    let (fid, _) = live_ids.swap_remove(target_idx);
                    pool.retire_after_fence(fid, [submitted_fence, 0, 0], false);
                    if idx % 20 == 18 {
                        submitted_fence += 1;
                        let completed_fence = submitted_fence.saturating_sub(1);
                        let _ = pool.reclaim_completed([completed_fence, 0, 0], false);
                    }
                }
            }
        }
        assert!(pool.live_ranges_disjoint_and_valid());

        // Drain all transient buffers, leaving only long-lived stragglers, and retire fences.
        let mut remaining = Vec::new();
        for (fid, keep_long) in live_ids {
            if keep_long {
                remaining.push(fid);
            } else {
                pool.retire_after_fence(fid, [submitted_fence, 0, 0], false);
            }
        }
        let _ = pool.reclaim_completed([submitted_fence, 0, 0], false);
        assert!(pool.live_ranges_disjoint_and_valid());

        let post_drain_slab_bytes = pool.resident_slab_bytes();
        let post_drain_live_bytes = pool.live_alloc_bytes();

        for fid in remaining {
            pool.retire_after_fence(fid, [submitted_fence + 1, 0, 0], false);
        }
        // Before fence retires, slabs MUST stay pinned (not prematurely freed).
        assert!(pool.resident_slab_bytes() >= post_drain_slab_bytes.min(1));
        let _ = pool.reclaim_completed([submitted_fence + 1, 0, 0], false);
        assert_eq!(pool.active_slab_count(), 0);
        assert_eq!(pool.resident_slab_bytes(), 0);
        assert_eq!(pool.live_alloc_bytes(), 0);

        StressRunMetrics {
            total_allocs: workload.len(),
            peak_live_bytes: peak_live,
            peak_slab_bytes: peak_slab,
            peak_slab_count: peak_count,
            peak_overhead_ratio: peak_slab as f64 / peak_live.max(1) as f64,
            post_drain_slab_bytes,
            post_drain_live_bytes,
        }
    }

    #[test]
    fn small_buffer_slab_6500_mixed_stress_compares_granularity_and_reclaims_all() {
        // Deterministic multi-wave workload: 6,600 mixed-size small buffers (256 B .. 256 KiB)
        // with alignments 16B / 64B / 256B / 4096B and ~2% long-lived stragglers.
        let alignments = [16u64, 64, 256, 4096];
        let sizes = [
            256u64, 512, 1024, 2048, 4096, 8192, 16_384, 32_768, 65_536, 131_072, 262_144,
        ];
        let mut workload = Vec::with_capacity(6600);
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..6600usize {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let sz = sizes[(rng as usize) % sizes.len()];
            let al = alignments[((rng >> 8) as usize) % alignments.len()];
            // Keep ~2% as long-lived stragglers from early waves so slab-packing behavior is tested.
            let keep_long = i < 1500 && (i % 37 == 0);
            workload.push((i, sz, al, keep_long));
        }

        let baseline_32m = run_legacy_first_fit_baseline(32 * 1024 * 1024, &workload);
        let improved_8m = run_slab_pool_stress(8 * 1024 * 1024, 2 * 1024 * 1024, &workload);
        let improved_4m = run_slab_pool_stress(4 * 1024 * 1024, 2 * 1024 * 1024, &workload);

        eprintln!(
            "[slab-stress 6600] baseline_32m: peak_live={:.2} MiB peak_slab={:.2} MiB ({} slabs) ratio={:.3} post_drain_slab={:.2} MiB post_drain_live={:.2} MiB",
            baseline_32m.peak_live_bytes as f64 / (1024.0 * 1024.0),
            baseline_32m.peak_slab_bytes as f64 / (1024.0 * 1024.0),
            baseline_32m.peak_slab_count,
            baseline_32m.peak_overhead_ratio,
            baseline_32m.post_drain_slab_bytes as f64 / (1024.0 * 1024.0),
            baseline_32m.post_drain_live_bytes as f64 / (1024.0 * 1024.0),
        );
        eprintln!(
            "[slab-stress 6600] improved_8m : peak_live={:.2} MiB peak_slab={:.2} MiB ({} slabs) ratio={:.3} post_drain_slab={:.2} MiB post_drain_live={:.2} MiB",
            improved_8m.peak_live_bytes as f64 / (1024.0 * 1024.0),
            improved_8m.peak_slab_bytes as f64 / (1024.0 * 1024.0),
            improved_8m.peak_slab_count,
            improved_8m.peak_overhead_ratio,
            improved_8m.post_drain_slab_bytes as f64 / (1024.0 * 1024.0),
            improved_8m.post_drain_live_bytes as f64 / (1024.0 * 1024.0),
        );
        eprintln!(
            "[slab-stress 6600] improved_4m : peak_live={:.2} MiB peak_slab={:.2} MiB ({} slabs) ratio={:.3} post_drain_slab={:.2} MiB post_drain_live={:.2} MiB",
            improved_4m.peak_live_bytes as f64 / (1024.0 * 1024.0),
            improved_4m.peak_slab_bytes as f64 / (1024.0 * 1024.0),
            improved_4m.peak_slab_count,
            improved_4m.peak_overhead_ratio,
            improved_4m.post_drain_slab_bytes as f64 / (1024.0 * 1024.0),
            improved_4m.post_drain_live_bytes as f64 / (1024.0 * 1024.0),
        );

        assert!(improved_4m.total_allocs >= 6500);
        assert!(improved_4m.peak_overhead_ratio <= 1.25);
        assert!(improved_4m.peak_slab_bytes < baseline_32m.peak_slab_bytes);
        assert!(improved_4m.post_drain_slab_bytes < baseline_32m.post_drain_slab_bytes);
        assert!(improved_8m.post_drain_slab_bytes < baseline_32m.post_drain_slab_bytes);
    }

    #[test]
    fn fence_gated_slab_retirement_blocks_premature_reuse_and_reclaims_when_signaled() {
        let mut pool: SlabPool<SlabBlockKey, u64> =
            SlabPool::new(COMMITTED_SLAB_BYTES, COMMITTED_SLAB_MAX_ALLOC_BYTES);
        let key = SlabBlockKey {
            memory_type_index: 0,
            bda: true,
            host_visible: false,
        };

        pool.insert_slab_and_alloc(1, key, 100, COMMITTED_SLAB_BYTES, 65_536, 256);
        let (sid1, off1, len1) = pool.alloc_info(1).unwrap();
        assert_eq!(off1, 0);
        assert_eq!(len1, 65_536);

        let (sid2, r_idx2, aligned2) = pool.find_best_placement(key, 65_536, 256).unwrap();
        assert_eq!(sid2, sid1);
        pool.alloc_in_existing(2, sid2, r_idx2, aligned2, 65_536)
            .unwrap();
        assert_eq!(pool.alloc_info(2).unwrap().1, 65_536);

        // Retire resource 1 at Direct fence 5 while GPU has only reached fence 4.
        assert!(pool.retire_after_fence(1, [5, 0, 0], false));
        let freed_early = pool.reclaim_completed([4, 0, 0], false);
        assert!(freed_early.is_empty());

        // New allocation MUST NOT reuse offset 0 while fence 5 is incomplete.
        let (sid3, r_idx3, aligned3) = pool.find_best_placement(key, 65_536, 256).unwrap();
        pool.alloc_in_existing(3, sid3, r_idx3, aligned3, 65_536)
            .unwrap();
        assert_ne!(
            aligned3, 0,
            "retired range must stay quarantined before fence 5"
        );
        assert!(pool.live_ranges_disjoint_and_valid());

        // Even if resources 2 and 3 are retired, the slab MUST stay resident until fence 5 completes.
        assert!(pool.retire_after_fence(2, [5, 0, 0], false));
        assert!(pool.retire_after_fence(3, [6, 0, 0], false));
        assert!(pool.reclaim_completed([4, 0, 0], false).is_empty());
        assert_eq!(pool.active_slab_count(), 1);

        // At fence 5, resources 1 & 2 coalesce back into free_ranges, but resource 3 (fence 6) keeps slab alive.
        assert!(pool.reclaim_completed([5, 0, 0], false).is_empty());
        assert_eq!(pool.active_slab_count(), 1);
        // Offset 0 is now safe to reuse!
        let (sid4, r_idx4, aligned4) = pool.find_best_placement(key, 65_536, 256).unwrap();
        assert_eq!(sid4, sid1);
        assert_eq!(aligned4, 0);
        pool.alloc_in_existing(4, sid4, r_idx4, aligned4, 65_536)
            .unwrap();
        assert!(pool.live_ranges_disjoint_and_valid());

        // Retire resource 4 at fence 6, then advance fence to 6 -> all empty slabs reclaim to 0 bytes.
        assert!(pool.retire_after_fence(4, [6, 0, 0], false));
        let freed = pool.reclaim_completed([6, 0, 0], false);
        assert_eq!(freed, vec![100]);
        assert_eq!(pool.active_slab_count(), 0);
        assert_eq!(pool.resident_slab_bytes(), 0);
    }

    #[test]
    fn fullest_slab_first_drains_nearly_empty_slab_instead_of_pinning_it() {
        let slab_sz = 1024 * 1024;
        let mut pool: SlabPool<u32, u64> = SlabPool::new(slab_sz, slab_sz / 2);
        // Slab 1: allocate 2 x 256 KiB + 1 x 128 KiB (640 KiB used, 384 KiB free).
        pool.insert_slab_and_alloc(1, 0, 1, slab_sz, 256 * 1024, 256);
        let (s, ri, al) = pool.find_best_placement(0, 256 * 1024, 256).unwrap();
        pool.alloc_in_existing(2, s, ri, al, 256 * 1024).unwrap();
        let (s, ri, al) = pool.find_best_placement(0, 128 * 1024, 256).unwrap();
        pool.alloc_in_existing(3, s, ri, al, 128 * 1024).unwrap();

        // Slab 2: 512 KiB + 256 KiB directly in Slab 2 (768 KiB used, 256 KiB free).
        let (sid2, _, _) = pool.insert_slab_and_alloc(4, 0, 2, slab_sz, 512 * 1024, 256);
        assert_eq!(sid2, 2);
        pool.alloc_in_existing(5, sid2, 0, 512 * 1024, 256 * 1024)
            .unwrap();

        // Drain Slab 1 down to just 1 x 256 KiB (768 KiB free), while Slab 2 has 768 KiB used (256 KiB free).
        assert!(pool.free_immediate(2).is_none());
        assert!(pool.free_immediate(3).is_none());

        // Next 128 KiB allocation MUST land in Slab 2 (the fullest slab), leaving Slab 1 untouched to drain!
        let (chosen_sid, _, _) = pool.find_best_placement(0, 128 * 1024, 256).unwrap();
        assert_eq!(chosen_sid, 2, "must pack into fullest eligible slab");

        // Free Slab 1's remaining allocation -> Slab 1 immediately drains and returns backing 1.
        assert_eq!(pool.free_immediate(1), Some(1));
        assert_eq!(pool.active_slab_count(), 1);
    }

    #[test]
    fn sparse_bind_plan_validates_buffer_image_depth_and_bounds() {
        // 1. Buffer bind + null unbind + out-of-bounds / wrong-mem-type / missing-heap rejection.
        let buf_tiling = D3d12ExecResourceTiling {
            num_tiles_for_entire_resource: 4,
            packed_mip_info: D3d12PackedMipInfo::default(),
            tile_shape: D3d12ExecTileShape {
                width_in_texels: D3D12_STANDARD_TILE_SIZE_BYTES as u32,
                height_in_texels: 1,
                depth_in_texels: 1,
            },
            subresource_tilings: vec![D3d12ExecSubresourceTiling {
                width_in_tiles: 4,
                height_in_tiles: 1,
                depth_in_tiles: 1,
                start_tile_index_in_overall_resource: 0,
            }],
        };
        let buf_plan = build_sparse_bind_plan(
            SparseBindTargetDesc {
                is_buffer: true,
                is_3d: false,
                mip_levels: 1,
                tiling: &buf_tiling,
                buffer_size: 4 * D3D12_STANDARD_TILE_SIZE_BYTES,
                width: 1,
                height: 1,
                depth: 1,
                aspect_mask: 0,
                mem_type_bits: 0b0100, // only memory type 2
                mem_alignment: D3D12_STANDARD_TILE_SIZE_BYTES,
                mip_tail_offset: 0,
                mip_tail_size: 0,
            },
            &[
                (0, Some((1, 0))), // valid
                (1, None),         // valid null unbind
                (2, Some((1, 4))), // OOB heap tile
                (2, Some((2, 0))), // incompatible memory type
                (2, Some((9, 0))), // missing heap
                (9, Some((1, 0))), // OOB resource tile
            ],
            |hid| match hid {
                1 => Some((0x1111, 2, 4 * D3D12_STANDARD_TILE_SIZE_BYTES)),
                2 => Some((0x2222, 0, 4 * D3D12_STANDARD_TILE_SIZE_BYTES)),
                _ => None,
            },
        );
        assert_eq!(buf_plan.buf_binds.len(), 2);
        assert_eq!(buf_plan.buf_binds[0].resource_offset, 0);
        assert_eq!(buf_plan.buf_binds[0].memory, 0x1111);
        assert_eq!(buf_plan.buf_binds[0].size, D3D12_STANDARD_TILE_SIZE_BYTES);
        assert_eq!(
            buf_plan.buf_binds[1].resource_offset,
            D3D12_STANDARD_TILE_SIZE_BYTES
        );
        assert_eq!(buf_plan.buf_binds[1].memory, VK_NULL_HANDLE);
        assert_eq!(buf_plan.accepted_updates.len(), 2);
        assert_eq!(buf_plan.rejected_count, 4);

        // 2. Depth 2D image propagates VK_IMAGE_ASPECT_DEPTH_BIT and clamps partial edge tiles.
        let img_tiling = compute_resource_tiling(
            200,
            150,
            3,
            40,
            Some([128, 128, 1]),
            Some(1),
            Some(D3D12_STANDARD_TILE_SIZE_BYTES),
        );
        let img_plan = build_sparse_bind_plan(
            SparseBindTargetDesc {
                is_buffer: false,
                is_3d: false,
                mip_levels: 3,
                tiling: &img_tiling,
                buffer_size: 0,
                width: 200,
                height: 150,
                depth: 1,
                aspect_mask: VK_IMAGE_ASPECT_DEPTH_BIT,
                mem_type_bits: 0b0001,
                mem_alignment: D3D12_STANDARD_TILE_SIZE_BYTES,
                mip_tail_offset: 2 * D3D12_STANDARD_TILE_SIZE_BYTES,
                mip_tail_size: D3D12_STANDARD_TILE_SIZE_BYTES,
            },
            &[
                (0, Some((1, 0))), // standard (0,0) -> full 128x128
                (1, Some((1, 1))), // standard (1,0) -> edge 72x128
                (3, Some((1, 2))), // standard (1,1) -> corner 72x22
                (4, Some((1, 3))), // packed mip tail tile 0 -> opaque bind
                (4, None),         // packed mip tail null unbind
            ],
            |_| Some((0xABCD, 0, 8 * D3D12_STANDARD_TILE_SIZE_BYTES)),
        );
        assert_eq!(img_plan.img_binds.len(), 3);
        assert_eq!(
            img_plan.img_binds[0].subresource.aspect_mask,
            VK_IMAGE_ASPECT_DEPTH_BIT
        );
        assert_eq!(img_plan.img_binds[0].extent.width, 128);
        assert_eq!(img_plan.img_binds[0].extent.height, 128);
        assert_eq!(img_plan.img_binds[1].offset.x, 128);
        assert_eq!(img_plan.img_binds[1].extent.width, 72);
        assert_eq!(img_plan.img_binds[2].offset.x, 128);
        assert_eq!(img_plan.img_binds[2].offset.y, 128);
        assert_eq!(img_plan.img_binds[2].extent.width, 72);
        assert_eq!(img_plan.img_binds[2].extent.height, 22);
        assert_eq!(img_plan.opaque_binds.len(), 2);
        assert_eq!(
            img_plan.opaque_binds[0].resource_offset,
            2 * D3D12_STANDARD_TILE_SIZE_BYTES
        );
        assert_eq!(img_plan.opaque_binds[1].memory, VK_NULL_HANDLE);
        assert_eq!(img_plan.rejected_count, 0);

        // 3. Misaligned resource offset rejected when alignment exceeds tile size.
        let unaligned_plan = build_sparse_bind_plan(
            SparseBindTargetDesc {
                is_buffer: true,
                is_3d: false,
                mip_levels: 1,
                tiling: &buf_tiling,
                buffer_size: 4 * D3D12_STANDARD_TILE_SIZE_BYTES,
                width: 1,
                height: 1,
                depth: 1,
                aspect_mask: 0,
                mem_type_bits: 0b0001,
                mem_alignment: 2 * D3D12_STANDARD_TILE_SIZE_BYTES,
                mip_tail_offset: 0,
                mip_tail_size: 0,
            },
            &[(1, Some((1, 0)))],
            |_| Some((0x5555, 0, 4 * D3D12_STANDARD_TILE_SIZE_BYTES)),
        );
        assert!(unaligned_plan.buf_binds.is_empty());
        assert_eq!(unaligned_plan.rejected_count, 1);
    }

    #[test]
    fn resolution_switch_dedicated_rt_cycles_reclaim_vram_without_growth_or_budget_collapse() {
        use crate::d3d12_vk_exec::types::{D3d12ExecCommand, D3d12ExecQueueKind};
        use crate::{AdaptiveBudgetConfig, AdaptiveVramController, GraphicsDevice, VulkanDevice};

        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
        let base_snap = exec.vulkan_device().query_memory_budget().ok();
        let mut vram_ctrl =
            AdaptiveVramController::new(AdaptiveBudgetConfig::default()).expect("controller");

        let resolutions = [(1280u32, 720u32), (1920, 1080), (2560, 1440), (3840, 2160)];
        let mut next_res_id = 90_000u64;
        let mut prev_ids: Vec<u64> = Vec::new();
        let mut cycle1_peak_used = 0u64;
        let mut cycle4_peak_used = 0u64;

        for cycle in 0..4usize {
            for &(w, h) in &resolutions {
                let rtv_id = next_res_id;
                let dsv_id = next_res_id + 1;
                let uav_id = next_res_id + 2;
                let buf_id = next_res_id + 3;
                next_res_id += 4;

                let specs = [
                    D3d12ExecResourceSpec {
                        id: rtv_id,
                        kind: D3d12ExecResourceKind::Texture2D {
                            width: w,
                            height: h,
                            mip_levels: 1,
                            dxgi_format: 10, // DXGI_FORMAT_R16G16B16A16_FLOAT
                            is_depth: false,
                            is_rtv: true,
                        },
                        placed_heap: None,
                    },
                    D3d12ExecResourceSpec {
                        id: dsv_id,
                        kind: D3d12ExecResourceKind::Texture2D {
                            width: w,
                            height: h,
                            mip_levels: 1,
                            dxgi_format: 40, // DXGI_FORMAT_D32_FLOAT
                            is_depth: true,
                            is_rtv: false,
                        },
                        placed_heap: None,
                    },
                    D3d12ExecResourceSpec {
                        id: uav_id,
                        kind: D3d12ExecResourceKind::Texture2D {
                            width: w,
                            height: h,
                            mip_levels: 1,
                            dxgi_format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
                            is_depth: false,
                            is_rtv: true,
                        },
                        placed_heap: None,
                    },
                    D3d12ExecResourceSpec {
                        id: buf_id,
                        kind: D3d12ExecResourceKind::Buffer {
                            size_bytes: 16 * 1024 * 1024,
                            is_upload: false,
                            is_readback: false,
                        },
                        placed_heap: None,
                    },
                ];
                let cmds = [D3d12ExecCommand::ClearRtv {
                    resource_id: rtv_id,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.1, 0.2, 0.3, 1.0],
                    rects: Vec::new(),
                }];

                // Destroy prior preset's targets while GPU work may still be in flight, then
                // immediately allocate and submit the next resolution's targets.
                for old_id in prev_ids.drain(..) {
                    exec.destroy_resource(old_id);
                }

                exec.execute_batch_on_queue(
                    D3d12ExecQueueKind::Direct,
                    &specs,
                    &[],
                    &[],
                    &[],
                    &[],
                    &cmds,
                    &[],
                    &[],
                    false,
                    None,
                )
                .expect("execute resolution-switch batch");
                prev_ids.extend([rtv_id, dsv_id, uav_id, buf_id]);

                if let Ok(snap) = exec.vulkan_device().query_memory_budget() {
                    if cycle == 0 {
                        cycle1_peak_used = cycle1_peak_used.max(snap.used_bytes);
                    } else if cycle == 3 {
                        cycle4_peak_used = cycle4_peak_used.max(snap.used_bytes);
                    }
                    if snap.is_valid() {
                        let act = vram_ctrl.update(&snap).expect("vram controller update");
                        if !snap.is_oversubscribed() {
                            let reported_budget = ((snap.budget_bytes as f64)
                                * f64::from(act.reported_budget_clamp_ratio))
                                as u64;
                            assert!(
                                reported_budget >= snap.used_bytes,
                                "reported budget {reported_budget} dropped below live usage {}",
                                snap.used_bytes
                            );
                        }
                    }
                }
            }
            // Synchronize the per-cycle Direct queue fence cleanly so cold/idle GPU P-states
            // cannot accumulate unreleased dedicated targets across full resolution cycles.
            exec.wait_queue_submissions(0)
                .expect("wait resolution-switch cycle fence");
        }

        for old_id in prev_ids.drain(..) {
            exec.destroy_resource(old_id);
        }
        exec.wait_all_pending_submissions()
            .expect("drain pending submissions");
        exec.retire_completed();

        assert!(
            exec.pending_res_destroys.is_empty(),
            "all destroyed resources must retire after queue drain"
        );
        assert!(
            exec.res_allocated_bytes.is_empty(),
            "all resolution-switch allocations must be reclaimed (remaining: {})",
            exec.res_allocated_bytes.len()
        );
        assert_eq!(
            exec.tracked_allocated_bytes(),
            0,
            "tracked allocated bytes must return to zero after full teardown"
        );
        assert_eq!(
            exec.slab_pool.active_slab_count(),
            0,
            "active slab count must return to zero after full teardown"
        );
        assert_eq!(
            exec.slab_pool.resident_slab_bytes(),
            0,
            "resident slab bytes must return to zero after full teardown"
        );
        assert_eq!(
            exec.slab_pool.pending_retire_count(),
            0,
            "pending retired slabs must drain completely"
        );
        assert_eq!(
            exec.slab_pool.recycled_slab_count(),
            0,
            "recycled slabs must drain completely after teardown"
        );
        // Only assert driver-reported VK_EXT_memory_budget growth/residual on discrete GPUs with
        // dedicated VRAM; software/CPU adapters like llvmpipe report shared host RAM where glibc
        // arenas and system allocator caches retain freed pages across cycles.
        if exec.vulkan_device().adapter_info().is_discrete {
            if let (Some(before), Ok(after)) =
                (base_snap, exec.vulkan_device().query_memory_budget())
            {
                // 4 cycles of 720p..4K RT/DSV/UAV + 16 MiB buffers must not grow unboundedly.
                let growth = cycle4_peak_used.saturating_sub(cycle1_peak_used);
                assert!(
                    growth <= 128 * 1024 * 1024,
                    "unbounded VRAM growth across 4 resolution-switch cycles: {growth} bytes"
                );
                let residual = after.used_bytes.saturating_sub(before.used_bytes);
                assert!(
                    residual <= 64 * 1024 * 1024,
                    "residual VRAM after full teardown exceeded tolerance: {residual} bytes"
                );
            }
        }
    }

    #[test]
    fn proactive_drain_policy_scales_with_live_headroom_and_churn() {
        use crate::MemoryBudgetSnapshot;

        let mib = 1024 * 1024u64;
        let healthy = MemoryBudgetSnapshot {
            used_bytes: 2 * 1024 * mib,
            budget_bytes: 8 * 1024 * mib,
            external_process_bytes: 0,
            timestamp_ns: 1,
        };
        assert!(!should_proactively_drain_pending_dedicated(
            0,
            512 * mib,
            64 * mib,
            Some(&healthy)
        ));
        assert!(!should_proactively_drain_pending_dedicated(
            128 * mib,
            2 * 1024 * mib,
            64 * mib,
            Some(&healthy)
        ));

        // Oversubscribed always drains.
        let oversub = MemoryBudgetSnapshot {
            used_bytes: 9 * 1024 * mib,
            budget_bytes: 8 * 1024 * mib,
            external_process_bytes: 0,
            timestamp_ns: 2,
        };
        assert!(should_proactively_drain_pending_dedicated(
            16 * mib,
            2 * 1024 * mib,
            8 * mib,
            Some(&oversub)
        ));

        // Pending + incoming >= 25% of remaining headroom drains.
        let tight = MemoryBudgetSnapshot {
            used_bytes: 7 * 1024 * mib,
            budget_bytes: 8 * 1024 * mib,
            external_process_bytes: 0,
            timestamp_ns: 3,
        };
        assert!(should_proactively_drain_pending_dedicated(
            200 * mib,
            2 * 1024 * mib,
            64 * mib,
            Some(&tight)
        ));

        // Pending >= 1/16 of total budget (512 MiB on 8 GiB) drains.
        assert!(should_proactively_drain_pending_dedicated(
            512 * mib,
            2 * 1024 * mib,
            64 * mib,
            Some(&healthy)
        ));

        // Resolution-switch churn storm (pending > live and pending >= 2x incoming) drains
        // even when overall device headroom is still generous.
        assert!(should_proactively_drain_pending_dedicated(
            160 * mib,
            0,
            64 * mib,
            Some(&healthy)
        ));
        assert!(should_proactively_drain_pending_dedicated(
            160 * mib,
            64 * mib,
            64 * mib,
            None
        ));
    }

    #[test]
    fn entry945_sparse_bind_plan_rejects_oob_mem_type_index_and_high_mip() {
        let tiling = compute_resource_tiling_for_dim(256, 256, 1, 1, 1, 28, None, None, None);
        let desc = SparseBindTargetDesc {
            is_buffer: false,
            is_3d: false,
            mip_levels: 1,
            tiling: &tiling,
            buffer_size: 0,
            width: 256,
            height: 256,
            depth: 1,
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            mem_type_bits: 0x0000_0001,
            mem_alignment: 65536,
            mip_tail_offset: 0,
            mip_tail_size: 0,
        };
        // heap_mem_type_idx = 32 previously panicked with shift-left overflow on `1u32 << 32`.
        let plan = build_sparse_bind_plan(desc, &[(0, Some((1, 0)))], |_| {
            Some((0x1234, 32, 65536 * 4))
        });
        assert_eq!(plan.rejected_count, 1);
        assert!(plan.accepted_updates.is_empty());

        // Synthetic 3D tiling with subresource index >= 32 previously panicked on `>> mip`.
        let high_mip_tiling = D3d12ExecResourceTiling {
            num_tiles_for_entire_resource: 1,
            packed_mip_info: D3d12PackedMipInfo::default(),
            tile_shape: D3d12ExecTileShape {
                width_in_texels: 1,
                height_in_texels: 1,
                depth_in_texels: 1,
            },
            subresource_tilings: vec![
                D3d12ExecSubresourceTiling {
                    width_in_tiles: 0,
                    height_in_tiles: 0,
                    depth_in_tiles: 0,
                    start_tile_index_in_overall_resource: 0,
                };
                35
            ],
        };
        let mut high_tiling = high_mip_tiling;
        high_tiling.subresource_tilings[34] = D3d12ExecSubresourceTiling {
            width_in_tiles: 1,
            height_in_tiles: 1,
            depth_in_tiles: 1,
            start_tile_index_in_overall_resource: 0,
        };
        let desc_3d = SparseBindTargetDesc {
            is_buffer: false,
            is_3d: true,
            mip_levels: 35,
            tiling: &high_tiling,
            buffer_size: 0,
            width: 256,
            height: 256,
            depth: 64,
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            mem_type_bits: 0x0000_0001,
            mem_alignment: 65536,
            mip_tail_offset: 0,
            mip_tail_size: 0,
        };
        let plan_3d = build_sparse_bind_plan(desc_3d, &[(0, Some((1, 0)))], |_| {
            Some((0x1234, 0, 65536 * 4))
        });
        assert_eq!(plan_3d.accepted_updates.len(), 1);
    }
}
