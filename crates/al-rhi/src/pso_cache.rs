//! Stage 6 (`M5`) Dynamic Vulkan 1.4 Graphics PSO Cache, Multi-Frame
//! `DescriptorPoolRing`, and 120-Frame Opaque / AlphaBlend / Additive + Depth
//! State Matrix (`--m5-pso-matrix`).
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkGraphicsPipelineCreateInfo.html
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkDescriptorPool.html

use crate::allocator::GpuResourceAllocator;
use crate::oracle::{compute_ssim_rgba8, diff_rgba8, fnv1a_64, sha256_hex, CullMode};
use crate::vulkan::{
    device_proc, VkBufferImageCopy, VkBufferMemoryBarrier, VkClearColorValue, VkClearValue,
    VkCommandBuffer, VkDevice, VkDeviceSize, VkFlags, VkGraphicsPipelineCreateInfo, VkImage,
    VkImageMemoryBarrier, VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView,
    VkImageViewCreateInfo, VkPipeline, VkPipelineColorBlendAttachmentState,
    VkPipelineColorBlendStateCreateInfo, VkPipelineDepthStencilStateCreateInfo,
    VkPipelineDynamicStateCreateInfo, VkPipelineInputAssemblyStateCreateInfo, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineMultisampleStateCreateInfo,
    VkPipelineRasterizationStateCreateInfo, VkPipelineRenderingCreateInfo,
    VkPipelineShaderStageCreateInfo, VkPipelineVertexInputStateCreateInfo,
    VkPipelineViewportStateCreateInfo, VkRect2D, VkRenderingAttachmentInfo, VkRenderingInfo,
    VkResult, VkShaderModule, VkShaderModuleCreateInfo, VkStencilOpState,
    VkVertexInputAttributeDescription, VkVertexInputBindingDescription, VkViewport, VulkanDevice,
    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
    VK_ACCESS_INDEX_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
    VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COLOR_COMPONENT_ALL,
    VK_COMPARE_OP_LESS, VK_CULL_MODE_BACK_BIT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_VIEWPORT,
    VK_FALSE, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_IMAGE_ASPECT_COLOR_BIT,
    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    VK_IMAGE_VIEW_TYPE_2D, VK_INDEX_TYPE_UINT16, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_PIPELINE_BIND_POINT_GRAPHICS,
    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, VK_POLYGON_MODE_FILL,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_QUEUE_FAMILY_IGNORED, VK_SAMPLE_COUNT_1_BIT,
    VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT,
    VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL, VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO_VAL,
    VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL, VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL, VK_SUCCESS, VK_TRUE,
    VK_VERTEX_INPUT_RATE_VERTEX, VK_WHOLE_SIZE,
};
use crate::vulkan_3d::{
    check_depth_occlusion_inversions, Vertex3d, M4_3D_HEIGHT, M4_3D_READBACK_CHUNK_ROWS,
    M4_3D_WIDTH,
};
use crate::vulkan_streaming::VulkanStreamingEngine;
use al_core::{
    AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use al_shader::CompiledRdna2Shader;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

/// Default number of frames in flight for `DescriptorPoolRing`.
pub const DEFAULT_FRAMES_IN_FLIGHT: usize = 3;
/// Default frame count for the `--m5-pso-matrix` paced hardware run.
pub const M5_PSO_MATRIX_FRAMES: u32 = 120;

type VkDescriptorSetLayout = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkSampler = u64;

const VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO: u32 = 31;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;

const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
const VK_FILTER_LINEAR: u32 = 1;
const VK_SAMPLER_MIPMAP_MODE_NEAREST: u32 = 0;
const VK_SAMPLER_ADDRESS_MODE_REPEAT: u32 = 0;
const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: u32 = 5;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;

const VK_CULL_MODE_NONE_VAL: VkFlags = 0;
const VK_CULL_MODE_FRONT_BIT_VAL: VkFlags = 1;
const VK_COMPARE_OP_ALWAYS_VAL: u32 = 7;

const VK_BLEND_FACTOR_ZERO: u32 = 0;
const VK_BLEND_FACTOR_ONE: u32 = 1;
const VK_BLEND_FACTOR_SRC_ALPHA: u32 = 6;
const VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: u32 = 7;
const VK_BLEND_OP_ADD: u32 = 0;

#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: VkFlags,
    p_immutable_samplers: *const u64,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct VkDescriptorImageInfo {
    sampler: VkSampler,
    image_view: VkImageView,
    image_layout: u32,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const VkDescriptorImageInfo,
    p_buffer_info: *const c_void,
    p_texel_buffer_view: *const u64,
}

#[repr(C)]
struct VkSamplerCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    mag_filter: u32,
    min_filter: u32,
    mipmap_mode: u32,
    address_mode_u: u32,
    address_mode_v: u32,
    address_mode_w: u32,
    mip_lod_bias: f32,
    anisotropy_enable: u32,
    max_anisotropy: f32,
    compare_enable: u32,
    compare_op: u32,
    min_lod: f32,
    max_lod: f32,
    border_color: u32,
    unnormalized_coordinates: u32,
}

type FnCreateSampler = unsafe extern "system" fn(
    VkDevice,
    *const VkSamplerCreateInfo,
    *const c_void,
    *mut VkSampler,
) -> VkResult;
type FnDestroySampler = unsafe extern "system" fn(VkDevice, VkSampler, *const c_void);
type FnCreateDescriptorSetLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
type FnDestroyDescriptorSetLayout =
    unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
type FnCreateDescriptorPool = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
type FnDestroyDescriptorPool = unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void);
type FnResetDescriptorPool =
    unsafe extern "system" fn(VkDevice, VkDescriptorPool, VkFlags) -> VkResult;
type FnAllocateDescriptorSets = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> VkResult;
type FnUpdateDescriptorSets =
    unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type FnCmdBindDescriptorSets = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);

struct PsoDescFns {
    create_sampler: FnCreateSampler,
    destroy_sampler: FnDestroySampler,
    create_descriptor_set_layout: FnCreateDescriptorSetLayout,
    destroy_descriptor_set_layout: FnDestroyDescriptorSetLayout,
    create_descriptor_pool: FnCreateDescriptorPool,
    destroy_descriptor_pool: FnDestroyDescriptorPool,
    reset_descriptor_pool: FnResetDescriptorPool,
    allocate_descriptor_sets: FnAllocateDescriptorSets,
    update_descriptor_sets: FnUpdateDescriptorSets,
    cmd_bind_descriptor_sets: FnCmdBindDescriptorSets,
}

impl PsoDescFns {
    unsafe fn load(vk_dev: &VulkanDevice) -> Result<Self, AlError> {
        let gdpa = vk_dev.instance_fns().get_device_proc_addr;
        let dev = vk_dev.vk_device();
        Ok(Self {
            create_sampler: device_proc(gdpa, dev, b"vkCreateSampler\0")?,
            destroy_sampler: device_proc(gdpa, dev, b"vkDestroySampler\0")?,
            create_descriptor_set_layout: device_proc(gdpa, dev, b"vkCreateDescriptorSetLayout\0")?,
            destroy_descriptor_set_layout: device_proc(
                gdpa,
                dev,
                b"vkDestroyDescriptorSetLayout\0",
            )?,
            create_descriptor_pool: device_proc(gdpa, dev, b"vkCreateDescriptorPool\0")?,
            destroy_descriptor_pool: device_proc(gdpa, dev, b"vkDestroyDescriptorPool\0")?,
            reset_descriptor_pool: device_proc(gdpa, dev, b"vkResetDescriptorPool\0")?,
            allocate_descriptor_sets: device_proc(gdpa, dev, b"vkAllocateDescriptorSets\0")?,
            update_descriptor_sets: device_proc(gdpa, dev, b"vkUpdateDescriptorSets\0")?,
            cmd_bind_descriptor_sets: device_proc(gdpa, dev, b"vkCmdBindDescriptorSets\0")?,
        })
    }
}

/// Graphics color-attachment blending mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BlendMode {
    Opaque,
    AlphaBlend,
    Additive,
}

impl BlendMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Opaque => "opaque",
            Self::AlphaBlend => "alpha_blend",
            Self::Additive => "additive",
        }
    }
}

/// Complete graphics pipeline state key used by `PsoCache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PsoKey {
    pub vs_hash: u64,
    pub fs_hash: u64,
    pub cull_mode: CullMode,
    pub depth_test: bool,
    pub depth_write: bool,
    pub blend_mode: BlendMode,
    pub color_format: u32,
    pub depth_format: u32,
}

impl PsoKey {
    /// Computes a deterministic 64-bit FNV-1a digest over every state field in this `PsoKey`.
    #[must_use]
    pub fn digest_fnv1a(&self) -> u64 {
        let cull_byte = match self.cull_mode {
            CullMode::None => 0u8,
            CullMode::Back => 1u8,
            CullMode::Front => 2u8,
        };
        let blend_byte = match self.blend_mode {
            BlendMode::Opaque => 0u8,
            BlendMode::AlphaBlend => 1u8,
            BlendMode::Additive => 2u8,
        };
        let mut bytes = [0u8; 28];
        bytes[0..8].copy_from_slice(&self.vs_hash.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.fs_hash.to_le_bytes());
        bytes[16] = cull_byte;
        bytes[17] = u8::from(self.depth_test);
        bytes[18] = u8::from(self.depth_write);
        bytes[19] = blend_byte;
        bytes[20..24].copy_from_slice(&self.color_format.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.depth_format.to_le_bytes());
        fnv1a_64(&bytes)
    }
}

/// Runtime accounting snapshot returned by `PsoCache::stats`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsoCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub live_entries: usize,
    pub max_entries: usize,
}

impl PsoCacheStats {
    /// Returns cache hit ratio in `[0.0, 1.0]` (`0.0` if no lookups have occurred).
    #[must_use]
    pub fn hit_ratio(&self) -> f64 {
        let total = u128::from(self.hits) + u128::from(self.misses);
        if total == 0 {
            0.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }
}

#[derive(Debug, Clone)]
struct PsoSlot<T> {
    value: T,
    last_used_seq: u64,
}

/// Deterministic bounded graphics PSO cache with LRU eviction and explicit lifecycle cleanup.
#[derive(Debug)]
pub struct PsoCache<T> {
    entries: BTreeMap<PsoKey, PsoSlot<T>>,
    max_entries: usize,
    access_seq: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl<T> PsoCache<T> {
    /// Creates a bounded `PsoCache` retaining up to `max_entries` live pipeline objects.
    pub fn new(max_entries: usize) -> Result<Self, AlError> {
        if max_entries == 0 {
            return Err(AlError::invalid_input(
                "rhi::pso_cache",
                "PsoCache max_entries must be >= 1",
            ));
        }
        Ok(Self {
            entries: BTreeMap::new(),
            max_entries,
            access_seq: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        })
    }

    /// Looks up `key` or compiles it via `compile(&key)` on a cold miss.
    /// Returns `(&T, was_cache_hit)`. If at capacity, evicts the least-recently-used
    /// entry deterministically and hands `(evicted_key, evicted_value)` to `on_evict`.
    pub fn get_or_compile_with<F, E>(
        &mut self,
        key: PsoKey,
        compile: F,
        mut on_evict: E,
    ) -> Result<(&T, bool), AlError>
    where
        F: FnOnce(&PsoKey) -> Result<T, AlError>,
        E: FnMut(PsoKey, T),
    {
        self.access_seq = self.access_seq.saturating_add(1);
        let seq = self.access_seq;
        if self.entries.contains_key(&key) {
            self.hits += 1;
            let slot = self.entries.get_mut(&key).expect("checked contains_key");
            slot.last_used_seq = seq;
            return Ok((&self.entries[&key].value, true));
        }

        self.misses += 1;
        let value = compile(&key)?;
        if self.entries.len() >= self.max_entries {
            if let Some((&lru_key, _)) = self
                .entries
                .iter()
                .min_by_key(|(k, v)| (v.last_used_seq, *k))
            {
                if let Some(evicted) = self.entries.remove(&lru_key) {
                    self.evictions += 1;
                    on_evict(lru_key, evicted.value);
                }
            }
        }
        self.entries.insert(
            key,
            PsoSlot {
                value,
                last_used_seq: seq,
            },
        );
        Ok((&self.entries[&key].value, false))
    }

    /// Returns `true` if `key` is already resident in the cache without mutating hit counters.
    #[must_use]
    pub fn contains(&self, key: &PsoKey) -> bool {
        self.entries.contains_key(key)
    }

    /// Looks up a cached entry by `key`, updating LRU recency and hit telemetry on success.
    #[must_use]
    pub fn get_cloned(&mut self, key: &PsoKey) -> Option<T>
    where
        T: Clone,
    {
        if self.entries.contains_key(key) {
            self.access_seq = self.access_seq.saturating_add(1);
            let seq = self.access_seq;
            self.hits += 1;
            if let Some(slot) = self.entries.get_mut(key) {
                slot.last_used_seq = seq;
                return Some(slot.value.clone());
            }
        }
        None
    }

    /// Inserts a pre-warmed pipeline value directly into the cache without incrementing miss
    /// counters. If the cache is full, evicts the least-recently-used entry via `on_evict`.
    /// Returns `true` if newly inserted, or `false` if `key` was already present.
    pub fn insert_prewarmed(
        &mut self,
        key: PsoKey,
        value: T,
        mut on_evict: impl FnMut(PsoKey, T),
    ) -> bool {
        self.access_seq = self.access_seq.saturating_add(1);
        let seq = self.access_seq;
        if self.entries.contains_key(&key) {
            if let Some(slot) = self.entries.get_mut(&key) {
                slot.last_used_seq = seq;
            }
            return false;
        }
        if self.entries.len() >= self.max_entries {
            if let Some((&lru_key, _)) = self
                .entries
                .iter()
                .min_by_key(|(k, s)| (s.last_used_seq, *k))
            {
                if let Some(evicted) = self.entries.remove(&lru_key) {
                    self.evictions += 1;
                    on_evict(lru_key, evicted.value);
                }
            }
        }
        self.entries.insert(
            key,
            PsoSlot {
                value,
                last_used_seq: seq,
            },
        );
        true
    }

    /// Returns current hit/miss/eviction statistics.
    #[must_use]
    pub fn stats(&self) -> PsoCacheStats {
        PsoCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            live_entries: self.entries.len(),
            max_entries: self.max_entries,
        }
    }

    /// Deterministically destroys all cached entries via `destroy`.
    pub fn clear_with(&mut self, mut destroy: impl FnMut(PsoKey, T)) {
        let drained: Vec<(PsoKey, PsoSlot<T>)> =
            std::mem::take(&mut self.entries).into_iter().collect();
        for (k, slot) in drained {
            destroy(k, slot.value);
        }
    }
}

/// Per-frame-in-flight descriptor pool slot tracked by `DescriptorPoolRing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorPoolSlot {
    pub slot_index: usize,
    pub pool_handle: u64,
    pub sets_allocated: u32,
    pub max_sets: u32,
    pub reset_count: u64,
}

/// Summary counters for `DescriptorPoolRing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorPoolRingStats {
    pub frames_in_flight: usize,
    pub max_sets_per_pool: u32,
    pub total_frames_begun: u64,
    pub total_sets_allocated: u64,
    pub total_resets: u64,
    pub peak_sets_per_frame: u32,
    pub exhaustion_errors: u64,
}

/// Bounded rotating multi-frame-in-flight descriptor pool ring.
/// Cycles across `frames_in_flight` slots and resets the reused slot on wraparound
/// so descriptor allocation never leaks or exhausts across long frame sequences.
#[derive(Debug, Clone)]
pub struct DescriptorPoolRing {
    slots: Vec<DescriptorPoolSlot>,
    active_slot: usize,
    total_frames_begun: u64,
    total_sets_allocated: u64,
    total_resets: u64,
    peak_sets_per_frame: u32,
    exhaustion_errors: u64,
}

impl DescriptorPoolRing {
    /// Initializes a `DescriptorPoolRing` from pre-created pool handles (1 per frame in flight).
    pub fn new(pool_handles: Vec<u64>, max_sets_per_pool: u32) -> Result<Self, AlError> {
        if pool_handles.is_empty() || max_sets_per_pool == 0 {
            return Err(AlError::invalid_input(
                "rhi::descriptor_ring",
                "DescriptorPoolRing requires >= 1 pool handle and max_sets_per_pool >= 1",
            ));
        }
        let slots = pool_handles
            .into_iter()
            .enumerate()
            .map(|(slot_index, pool_handle)| DescriptorPoolSlot {
                slot_index,
                pool_handle,
                sets_allocated: 0,
                max_sets: max_sets_per_pool,
                reset_count: 0,
            })
            .collect();
        Ok(Self {
            slots,
            active_slot: 0,
            total_frames_begun: 0,
            total_sets_allocated: 0,
            total_resets: 0,
            peak_sets_per_frame: 0,
            exhaustion_errors: 0,
        })
    }

    /// Selects the pool slot for `frame_index`, resetting its allocation counter when
    /// wrapping around past `frames_in_flight`. Returns `(slot_index, pool_handle, needs_reset)`.
    pub fn begin_frame(&mut self, frame_index: u64) -> (usize, u64, bool) {
        let idx = (frame_index % (self.slots.len() as u64)) as usize;
        self.active_slot = idx;
        self.total_frames_begun += 1;
        let slot = &mut self.slots[idx];
        let needs_reset = slot.sets_allocated > 0;
        if needs_reset {
            slot.sets_allocated = 0;
            slot.reset_count += 1;
            self.total_resets += 1;
        }
        (idx, slot.pool_handle, needs_reset)
    }

    /// Reserves `count` descriptor sets from the active frame's pool slot.
    pub fn allocate_from_active(&mut self, count: u32) -> Result<u64, AlError> {
        let slot = &mut self.slots[self.active_slot];
        let Some(next) = slot
            .sets_allocated
            .checked_add(count)
            .filter(|&n| n <= slot.max_sets)
        else {
            self.exhaustion_errors += 1;
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "rhi::descriptor_ring",
                format!(
                    "descriptor pool slot {} exhausted ({} + {} > {})",
                    slot.slot_index, slot.sets_allocated, count, slot.max_sets
                ),
            ));
        };
        slot.sets_allocated = next;
        self.total_sets_allocated += u64::from(count);
        self.peak_sets_per_frame = self.peak_sets_per_frame.max(next);
        Ok(slot.pool_handle)
    }

    /// Returns a snapshot of all slot states.
    #[must_use]
    pub fn slots(&self) -> &[DescriptorPoolSlot] {
        &self.slots
    }

    /// Returns all underlying pool handles for explicit teardown.
    #[must_use]
    pub fn pool_handles(&self) -> Vec<u64> {
        self.slots.iter().map(|s| s.pool_handle).collect()
    }

    /// Returns summary accounting metrics.
    #[must_use]
    pub fn stats(&self) -> DescriptorPoolRingStats {
        DescriptorPoolRingStats {
            frames_in_flight: self.slots.len(),
            max_sets_per_pool: self.slots[0].max_sets,
            total_frames_begun: self.total_frames_begun,
            total_sets_allocated: self.total_sets_allocated,
            total_resets: self.total_resets,
            peak_sets_per_frame: self.peak_sets_per_frame,
            exhaustion_errors: self.exhaustion_errors,
        }
    }
}

/// Vulkan `VkResult` value for `VK_ERROR_OUT_OF_POOL_MEMORY` (`-1000069000`).
pub const VK_ERROR_OUT_OF_POOL_MEMORY: i32 = -1_000_069_000;
/// Vulkan `VkResult` value for `VK_ERROR_FRAGMENTED_POOL` (`-12`).
pub const VK_ERROR_FRAGMENTED_POOL: i32 = -12;

/// Returns `true` when a Vulkan `VkResult` signals descriptor pool exhaustion or fragmentation
/// that can be recovered by growing a new pool chunk cleanly.
#[must_use]
pub const fn is_pool_exhaustion_vk_result(vk_result: i32) -> bool {
    vk_result == VK_ERROR_OUT_OF_POOL_MEMORY || vk_result == VK_ERROR_FRAGMENTED_POOL
}

/// Policy configuration for [`AdaptiveDescriptorPoolManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorPoolManagerConfig {
    pub frames_in_flight: usize,
    pub initial_sets_per_chunk: u32,
    pub growth_factor: u32,
    pub max_total_sets_per_frame: u32,
    pub max_chunks_per_frame: usize,
}

impl Default for DescriptorPoolManagerConfig {
    fn default() -> Self {
        Self {
            frames_in_flight: DEFAULT_FRAMES_IN_FLIGHT,
            initial_sets_per_chunk: 256,
            growth_factor: 2,
            max_total_sets_per_frame: 16_384,
            max_chunks_per_frame: 8,
        }
    }
}

impl DescriptorPoolManagerConfig {
    /// Validates descriptor pool manager bounds before creating any backend handles.
    pub fn validate(&self) -> Result<(), AlError> {
        if self.frames_in_flight == 0 {
            return Err(AlError::invalid_input(
                "rhi::descriptor_pool_mgr",
                "frames_in_flight must be >= 1",
            ));
        }
        if self.initial_sets_per_chunk == 0 {
            return Err(AlError::invalid_input(
                "rhi::descriptor_pool_mgr",
                "initial_sets_per_chunk must be >= 1",
            ));
        }
        if self.growth_factor < 1 {
            return Err(AlError::invalid_input(
                "rhi::descriptor_pool_mgr",
                "growth_factor must be >= 1",
            ));
        }
        if self.max_total_sets_per_frame < self.initial_sets_per_chunk {
            return Err(AlError::invalid_input(
                "rhi::descriptor_pool_mgr",
                "max_total_sets_per_frame must be >= initial_sets_per_chunk",
            ));
        }
        if self.max_chunks_per_frame == 0 {
            return Err(AlError::invalid_input(
                "rhi::descriptor_pool_mgr",
                "max_chunks_per_frame must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Error returned by a backend descriptor-set allocation callback inside
/// [`AdaptiveDescriptorPoolManager::allocate_with_recovery`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DescriptorPoolError {
    /// Driver returned `VK_ERROR_OUT_OF_POOL_MEMORY`.
    OutOfPoolMemory,
    /// Driver returned `VK_ERROR_FRAGMENTED_POOL`.
    FragmentedPool,
    /// Non-recoverable backend error.
    Other(AlError),
}

impl DescriptorPoolError {
    /// Maps a raw Vulkan `VkResult` status code into a typed pool error.
    #[must_use]
    pub fn from_vk_result(vk_result: i32, context: &str) -> Self {
        if vk_result == VK_ERROR_OUT_OF_POOL_MEMORY {
            Self::OutOfPoolMemory
        } else if vk_result == VK_ERROR_FRAGMENTED_POOL {
            Self::FragmentedPool
        } else {
            Self::Other(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::descriptor_pool_mgr",
                format!("{context} (VkResult={vk_result})"),
            ))
        }
    }
}

/// Metadata for a single growable descriptor pool chunk owned by one frame-in-flight bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorPoolChunk {
    pub chunk_index: usize,
    pub pool_handle: u64,
    pub sets_allocated: u32,
    pub capacity_sets: u32,
    pub exhausted: bool,
    pub reset_count: u64,
}

#[derive(Debug, Clone)]
struct FrameDescriptorBucket {
    chunks: Vec<DescriptorPoolChunk>,
    submitted_fence: Option<u64>,
    active_sets: u32,
    total_capacity_sets: u32,
}

/// Point-in-time telemetry snapshot for [`AdaptiveDescriptorPoolManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorPoolManagerStats {
    pub frames_in_flight: usize,
    pub total_frames_begun: u64,
    pub total_fences_reclaimed: u64,
    pub total_allocations: u64,
    pub total_sets_allocated: u64,
    pub total_chunks_created: u64,
    pub total_chunks_destroyed: u64,
    pub out_of_pool_memory_recoveries: u64,
    pub fragmented_pool_recoveries: u64,
    pub growth_events: u64,
    pub high_water_sets_per_frame: u32,
    pub cap_rejections: u64,
    pub total_resets: u64,
    pub active_frame_chunks: usize,
    pub active_frame_capacity_sets: u32,
}

/// Adaptive descriptor pool state machine with automatic chunk growth, bounded high-water
/// caps, `VK_ERROR_OUT_OF_POOL_MEMORY` / `VK_ERROR_FRAGMENTED_POOL` recovery, and
/// fence-gated per-frame pool reclamation.
#[derive(Debug, Clone)]
pub struct AdaptiveDescriptorPoolManager {
    config: DescriptorPoolManagerConfig,
    buckets: Vec<FrameDescriptorBucket>,
    active_slot: usize,
    total_frames_begun: u64,
    total_fences_reclaimed: u64,
    total_allocations: u64,
    total_sets_allocated: u64,
    total_chunks_created: u64,
    total_chunks_destroyed: u64,
    out_of_pool_memory_recoveries: u64,
    fragmented_pool_recoveries: u64,
    growth_events: u64,
    high_water_sets_per_frame: u32,
    cap_rejections: u64,
    total_resets: u64,
}

impl AdaptiveDescriptorPoolManager {
    /// Initializes `frames_in_flight` frame buckets, each starting with one pool chunk
    /// sized to `config.initial_sets_per_chunk`.
    pub fn new(
        config: DescriptorPoolManagerConfig,
        mut create_pool: impl FnMut(u32) -> Result<u64, AlError>,
    ) -> Result<Self, AlError> {
        config.validate()?;
        let mut buckets = Vec::with_capacity(config.frames_in_flight);
        let mut created = 0u64;
        for _ in 0..config.frames_in_flight {
            let handle = create_pool(config.initial_sets_per_chunk)?;
            created += 1;
            buckets.push(FrameDescriptorBucket {
                chunks: vec![DescriptorPoolChunk {
                    chunk_index: 0,
                    pool_handle: handle,
                    sets_allocated: 0,
                    capacity_sets: config.initial_sets_per_chunk,
                    exhausted: false,
                    reset_count: 0,
                }],
                submitted_fence: None,
                active_sets: 0,
                total_capacity_sets: config.initial_sets_per_chunk,
            });
        }
        Ok(Self {
            config,
            buckets,
            active_slot: 0,
            total_frames_begun: 0,
            total_fences_reclaimed: 0,
            total_allocations: 0,
            total_sets_allocated: 0,
            total_chunks_created: created,
            total_chunks_destroyed: 0,
            out_of_pool_memory_recoveries: 0,
            fragmented_pool_recoveries: 0,
            growth_events: 0,
            high_water_sets_per_frame: 0,
            cap_rejections: 0,
            total_resets: 0,
        })
    }

    /// Reclaims every frame bucket whose submitted fence has completed (`fence <= completed_fence`),
    /// resetting all chunks in those buckets via `reset_pool`. Returns reclaimed pool count.
    pub fn reclaim_completed_fences(
        &mut self,
        completed_fence: u64,
        mut reset_pool: impl FnMut(u64),
    ) -> usize {
        let mut reclaimed_pools = 0usize;
        for bucket in &mut self.buckets {
            let ready = bucket
                .submitted_fence
                .is_some_and(|submitted| submitted <= completed_fence);
            if !ready {
                continue;
            }
            bucket.submitted_fence = None;
            bucket.active_sets = 0;
            self.total_fences_reclaimed += 1;
            for chunk in &mut bucket.chunks {
                if chunk.sets_allocated > 0 || chunk.exhausted {
                    chunk.sets_allocated = 0;
                    chunk.exhausted = false;
                    chunk.reset_count += 1;
                    self.total_resets += 1;
                    reclaimed_pools += 1;
                    reset_pool(chunk.pool_handle);
                }
            }
        }
        reclaimed_pools
    }

    /// Selects the bucket for `frame_index`, first reclaiming any buckets completed at
    /// `completed_fence`. Returns `(slot_index, handles_to_reset)`.
    pub fn begin_frame(&mut self, frame_index: u64, completed_fence: u64) -> (usize, Vec<u64>) {
        let mut to_reset = Vec::new();
        self.reclaim_completed_fences(completed_fence, |h| to_reset.push(h));
        let idx = (frame_index % (self.buckets.len() as u64)) as usize;
        self.active_slot = idx;
        self.total_frames_begun += 1;
        let bucket = &mut self.buckets[idx];
        for chunk in &mut bucket.chunks {
            if chunk.sets_allocated > 0 || chunk.exhausted {
                chunk.sets_allocated = 0;
                chunk.exhausted = false;
                chunk.reset_count += 1;
                self.total_resets += 1;
                to_reset.push(chunk.pool_handle);
            }
        }
        bucket.active_sets = 0;
        bucket.submitted_fence = None;
        (idx, to_reset)
    }

    /// Records the timeline fence value submitted for `frame_index` so future calls to
    /// [`Self::reclaim_completed_fences`] or [`Self::begin_frame`] can safely reclaim its pools.
    pub fn mark_frame_submitted(&mut self, frame_index: u64, fence_value: u64) {
        let idx = (frame_index % (self.buckets.len() as u64)) as usize;
        self.buckets[idx].submitted_fence = Some(fence_value);
    }

    /// Allocates `set_count` descriptor sets from the active frame bucket using `alloc_fn`,
    /// automatically recovering from `VK_ERROR_OUT_OF_POOL_MEMORY` and
    /// `VK_ERROR_FRAGMENTED_POOL` by growing a bounded new pool chunk via `create_pool_fn`.
    pub fn allocate_with_recovery<T, F, C>(
        &mut self,
        set_count: u32,
        mut alloc_fn: F,
        mut create_pool_fn: C,
    ) -> Result<(u64, T), AlError>
    where
        F: FnMut(u64, u32) -> Result<T, DescriptorPoolError>,
        C: FnMut(u32) -> Result<u64, AlError>,
    {
        if set_count == 0 {
            return Err(AlError::invalid_input(
                "rhi::descriptor_pool_mgr",
                "set_count must be >= 1",
            ));
        }

        let slot = self.active_slot;
        let max_total = self.config.max_total_sets_per_frame;
        if !self.buckets[slot]
            .active_sets
            .checked_add(set_count)
            .is_some_and(|t| t <= max_total)
        {
            self.cap_rejections += 1;
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "rhi::descriptor_pool_mgr",
                format!(
                    "descriptor pool frame cap reached (slot={slot}, active={} + req={set_count} > cap={max_total})",
                    self.buckets[slot].active_sets
                ),
            ));
        }

        let existing_len = self.buckets[slot].chunks.len();
        for i in 0..existing_len {
            let (handle, has_room) = {
                let chunk = &self.buckets[slot].chunks[i];
                let room = !chunk.exhausted
                    && chunk
                        .sets_allocated
                        .checked_add(set_count)
                        .is_some_and(|n| n <= chunk.capacity_sets);
                (chunk.pool_handle, room)
            };
            if !has_room {
                continue;
            }
            match alloc_fn(handle, set_count) {
                Ok(val) => {
                    let bucket = &mut self.buckets[slot];
                    bucket.chunks[i].sets_allocated += set_count;
                    bucket.active_sets += set_count;
                    self.total_allocations += 1;
                    self.total_sets_allocated += u64::from(set_count);
                    self.high_water_sets_per_frame =
                        self.high_water_sets_per_frame.max(bucket.active_sets);
                    return Ok((handle, val));
                }
                Err(DescriptorPoolError::OutOfPoolMemory) => {
                    self.buckets[slot].chunks[i].exhausted = true;
                    self.out_of_pool_memory_recoveries += 1;
                }
                Err(DescriptorPoolError::FragmentedPool) => {
                    self.buckets[slot].chunks[i].exhausted = true;
                    self.fragmented_pool_recoveries += 1;
                }
                Err(DescriptorPoolError::Other(err)) => return Err(err),
            }
        }

        let current_chunks = self.buckets[slot].chunks.len();
        let current_cap = self.buckets[slot].total_capacity_sets;
        let remaining_cap = max_total.saturating_sub(current_cap);
        if current_chunks >= self.config.max_chunks_per_frame || remaining_cap < set_count {
            self.cap_rejections += 1;
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "rhi::descriptor_pool_mgr",
                format!(
                    "descriptor pool growth capped (slot={slot}, chunks={current_chunks}/{}, cap_used={current_cap}/{max_total}, req={set_count})",
                    self.config.max_chunks_per_frame
                ),
            ));
        }

        let prev_cap = self.buckets[slot]
            .chunks
            .last()
            .map_or(self.config.initial_sets_per_chunk, |c| c.capacity_sets);
        let scaled_cap = prev_cap
            .saturating_mul(self.config.growth_factor)
            .max(set_count);
        let new_cap = scaled_cap.min(remaining_cap);

        let new_handle = create_pool_fn(new_cap)?;
        let chunk_index = self.buckets[slot].chunks.len();
        self.buckets[slot].chunks.push(DescriptorPoolChunk {
            chunk_index,
            pool_handle: new_handle,
            sets_allocated: 0,
            capacity_sets: new_cap,
            exhausted: false,
            reset_count: 0,
        });
        self.buckets[slot].total_capacity_sets = self.buckets[slot]
            .total_capacity_sets
            .saturating_add(new_cap);
        self.total_chunks_created += 1;
        self.growth_events += 1;

        match alloc_fn(new_handle, set_count) {
            Ok(val) => {
                let bucket = &mut self.buckets[slot];
                bucket.chunks[chunk_index].sets_allocated += set_count;
                bucket.active_sets += set_count;
                self.total_allocations += 1;
                self.total_sets_allocated += u64::from(set_count);
                self.high_water_sets_per_frame =
                    self.high_water_sets_per_frame.max(bucket.active_sets);
                Ok((new_handle, val))
            }
            Err(DescriptorPoolError::OutOfPoolMemory) => {
                self.buckets[slot].chunks[chunk_index].exhausted = true;
                self.out_of_pool_memory_recoveries += 1;
                Err(AlError::new(
                    ErrorKind::BudgetExhausted,
                    "rhi::descriptor_pool_mgr",
                    format!(
                        "newly grown descriptor pool {new_handle} still exhausted for {set_count} sets"
                    ),
                ))
            }
            Err(DescriptorPoolError::FragmentedPool) => {
                self.buckets[slot].chunks[chunk_index].exhausted = true;
                self.fragmented_pool_recoveries += 1;
                Err(AlError::new(
                    ErrorKind::BudgetExhausted,
                    "rhi::descriptor_pool_mgr",
                    format!(
                        "newly grown descriptor pool {new_handle} fragmented for {set_count} sets"
                    ),
                ))
            }
            Err(DescriptorPoolError::Other(err)) => Err(err),
        }
    }

    /// Logical-count allocation convenience wrapper backed by [`Self::allocate_with_recovery`].
    pub fn allocate_sets(
        &mut self,
        set_count: u32,
        create_pool_fn: impl FnMut(u32) -> Result<u64, AlError>,
    ) -> Result<u64, AlError> {
        let (handle, ()) = self.allocate_with_recovery(set_count, |_, _| Ok(()), create_pool_fn)?;
        Ok(handle)
    }

    /// Returns chunks belonging to `slot_index` for inspection or diagnostics.
    #[must_use]
    pub fn chunks_for_slot(&self, slot_index: usize) -> &[DescriptorPoolChunk] {
        self.buckets
            .get(slot_index)
            .map_or(&[], |b| b.chunks.as_slice())
    }

    /// Explicitly tears down all owned descriptor pool handles across all frame buckets.
    pub fn drain_and_destroy_with(&mut self, mut destroy_pool: impl FnMut(u64)) {
        for bucket in &mut self.buckets {
            bucket.submitted_fence = None;
            bucket.active_sets = 0;
            bucket.total_capacity_sets = 0;
            for chunk in bucket.chunks.drain(..) {
                self.total_chunks_destroyed += 1;
                destroy_pool(chunk.pool_handle);
            }
        }
    }

    /// Returns a point-in-time telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> DescriptorPoolManagerStats {
        let active = &self.buckets[self.active_slot];
        DescriptorPoolManagerStats {
            frames_in_flight: self.buckets.len(),
            total_frames_begun: self.total_frames_begun,
            total_fences_reclaimed: self.total_fences_reclaimed,
            total_allocations: self.total_allocations,
            total_sets_allocated: self.total_sets_allocated,
            total_chunks_created: self.total_chunks_created,
            total_chunks_destroyed: self.total_chunks_destroyed,
            out_of_pool_memory_recoveries: self.out_of_pool_memory_recoveries,
            fragmented_pool_recoveries: self.fragmented_pool_recoveries,
            growth_events: self.growth_events,
            high_water_sets_per_frame: self.high_water_sets_per_frame,
            cap_rejections: self.cap_rejections,
            total_resets: self.total_resets,
            active_frame_chunks: active.chunks.len(),
            active_frame_capacity_sets: active.total_capacity_sets,
        }
    }
}

/// Draw group inside the 3-PSO state matrix scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsoMatrixDraw {
    pub label: &'static str,
    pub blend_mode: BlendMode,
    pub depth_test: bool,
    pub depth_write: bool,
    pub cull_mode: CullMode,
    pub first_index: u32,
    pub index_count: u32,
}

fn push_quad(
    vertices: &mut Vec<Vertex3d>,
    indices: &mut Vec<u16>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    color: [f32; 4],
) {
    let base = vertices.len() as u16;
    vertices.push(Vertex3d {
        clip_pos: [p0[0], p0[1], p0[2], 1.0],
        uv: [0.0, 0.0],
        color,
    });
    vertices.push(Vertex3d {
        clip_pos: [p1[0], p1[1], p1[2], 1.0],
        uv: [1.0, 0.0],
        color,
    });
    vertices.push(Vertex3d {
        clip_pos: [p2[0], p2[1], p2[2], 1.0],
        uv: [1.0, 1.0],
        color,
    });
    vertices.push(Vertex3d {
        clip_pos: [p3[0], p3[1], p3[2], 1.0],
        uv: [0.0, 1.0],
        color,
    });
    // CCW in Y-down screen space: p0(TL) -> p3(BL) -> p2(BR), p0(TL) -> p2(BR) -> p1(TR)
    indices.extend_from_slice(&[base, base + 3, base + 2, base, base + 2, base + 1]);
}

fn push_diamond(
    vertices: &mut Vec<Vertex3d>,
    indices: &mut Vec<u16>,
    center: [f32; 3],
    radii: [f32; 2],
    color: [f32; 4],
) {
    let [cx, cy, z] = center;
    let [rx, ry] = radii;
    let base = vertices.len() as u16;
    // Top, Right, Bottom, Left (CCW in Y-down: Top -> Left -> Bottom -> Right)
    vertices.push(Vertex3d {
        clip_pos: [cx, cy - ry, z, 1.0],
        uv: [0.5, 0.0],
        color,
    });
    vertices.push(Vertex3d {
        clip_pos: [cx - rx, cy, z, 1.0],
        uv: [0.0, 0.5],
        color,
    });
    vertices.push(Vertex3d {
        clip_pos: [cx, cy + ry, z, 1.0],
        uv: [0.5, 1.0],
        color,
    });
    vertices.push(Vertex3d {
        clip_pos: [cx + rx, cy, z, 1.0],
        uv: [1.0, 0.5],
        color,
    });
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Builds the canonical 3-material 3D state-matrix scene combining:
/// 1. Opaque depth-tested 3D geometry (cobalt backdrop + slanted coral slab + foreground emerald pillar at z=0.22)
/// 2. Translucent alpha-blended cyan glass pane (`alpha = 0.52`, `depth_test = true`, `depth_write = false`, z=0.38)
/// 3. Additive warm golden light accents (`depth_test = true`, `depth_write = false`, z=0.30 & z=0.42)
#[must_use]
pub fn build_m5_pso_matrix_scene() -> (Vec<Vertex3d>, Vec<u16>, Vec<PsoMatrixDraw>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut draws = Vec::new();

    // Draw 0: Opaque Depth-Tested Geometry (Back-face culled, depth_write = true)
    let opaque_start = indices.len() as u32;
    // Cobalt backdrop quad (z = 0.72)
    push_quad(
        &mut vertices,
        &mut indices,
        [-0.80, -0.70, 0.72],
        [0.32, -0.70, 0.72],
        [0.32, 0.70, 0.72],
        [-0.80, 0.70, 0.72],
        [0.16, 0.40, 0.86, 1.0],
    );
    // Slanted coral/terracotta 3D slab (z = 0.62 on left -> 0.46 on right)
    push_quad(
        &mut vertices,
        &mut indices,
        [-0.42, -0.35, 0.62],
        [0.64, -0.35, 0.46],
        [0.64, 0.62, 0.46],
        [-0.42, 0.62, 0.62],
        [0.90, 0.34, 0.24, 1.0],
    );
    // Foreground emerald pillar (z = 0.22 — closer than both glass z=0.38 and additive z=0.30/0.42)
    push_quad(
        &mut vertices,
        &mut indices,
        [0.44, -0.62, 0.22],
        [0.74, -0.62, 0.22],
        [0.74, 0.62, 0.22],
        [0.44, 0.62, 0.22],
        [0.12, 0.78, 0.46, 1.0],
    );
    draws.push(PsoMatrixDraw {
        label: "opaque_3d_geometry",
        blend_mode: BlendMode::Opaque,
        depth_test: true,
        depth_write: true,
        cull_mode: CullMode::Back,
        first_index: opaque_start,
        index_count: (indices.len() as u32) - opaque_start,
    });

    // Draw 1: Translucent Alpha-Blended Cyan Glass Pane (depth_test = true, depth_write = false)
    let alpha_start = indices.len() as u32;
    push_quad(
        &mut vertices,
        &mut indices,
        [-0.64, -0.54, 0.38],
        [0.56, -0.54, 0.38],
        [0.56, 0.26, 0.38],
        [-0.64, 0.26, 0.38],
        [0.16, 0.88, 0.96, 0.52],
    );
    draws.push(PsoMatrixDraw {
        label: "alpha_blend_glass_pane",
        blend_mode: BlendMode::AlphaBlend,
        depth_test: true,
        depth_write: false,
        cull_mode: CullMode::Back,
        first_index: alpha_start,
        index_count: (indices.len() as u32) - alpha_start,
    });

    // Draw 2: Additive Glowing Light Accents (depth_test = true, depth_write = false)
    // Diamond A (z = 0.30) sits in front of glass; Diamond B (z = 0.42) sits behind glass z=0.38
    // (proving glass had depth_write=false) yet behind emerald pillar z=0.22 (proving depth_test=true).
    let add_start = indices.len() as u32;
    push_diamond(
        &mut vertices,
        &mut indices,
        [-0.22, -0.12, 0.30],
        [0.26, 0.34],
        [0.85, 0.62, 0.14, 0.85],
    );
    push_diamond(
        &mut vertices,
        &mut indices,
        [0.34, 0.04, 0.42],
        [0.24, 0.30],
        [0.78, 0.30, 0.82, 0.80],
    );
    draws.push(PsoMatrixDraw {
        label: "additive_light_glow",
        blend_mode: BlendMode::Additive,
        depth_test: true,
        depth_write: false,
        cull_mode: CullMode::Back,
        first_index: add_start,
        index_count: (indices.len() as u32) - add_start,
    });

    (vertices, indices, draws)
}

#[inline]
fn unorm8_to_float(b: u8) -> f32 {
    f32::from(b) / 255.0
}

#[inline]
fn float_to_unorm8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Pure-Rust CPU reference compositor matching Vulkan dynamic rendering,
/// `VK_FORMAT_D32_SFLOAT`, top-left subpixel rasterization, and `Opaque` /
/// `AlphaBlend` / `Additive` color blending.
#[must_use]
pub fn reference_m5_pso_matrix_rgba8(width: u32, height: u32) -> (Vec<u8>, Vec<f32>) {
    let (vertices, indices, draws) = build_m5_pso_matrix_scene();
    let total = (width as usize) * (height as usize);
    let mut fb = vec![0u8; total * 4];
    let clear = [15u8, 20, 36, 255];
    for px in fb.chunks_exact_mut(4) {
        px.copy_from_slice(&clear);
    }
    let mut zbuf = vec![1.0f32; total];
    let wf = width as f32;
    let hf = height as f32;

    for draw in &draws {
        let start = draw.first_index as usize;
        let end = start + draw.index_count as usize;
        for tri in indices[start..end].chunks_exact(3) {
            let v0 = vertices[tri[0] as usize];
            let v1 = vertices[tri[1] as usize];
            let v2 = vertices[tri[2] as usize];

            let inv_w0 = 1.0 / v0.clip_pos[3];
            let inv_w1 = 1.0 / v1.clip_pos[3];
            let inv_w2 = 1.0 / v2.clip_pos[3];

            let sx0 = (v0.clip_pos[0] * inv_w0 * 0.5 + 0.5) * wf;
            let sy0 = (v0.clip_pos[1] * inv_w0 * 0.5 + 0.5) * hf;
            let z0 = v0.clip_pos[2] * inv_w0;

            let sx1 = (v1.clip_pos[0] * inv_w1 * 0.5 + 0.5) * wf;
            let sy1 = (v1.clip_pos[1] * inv_w1 * 0.5 + 0.5) * hf;
            let z1 = v1.clip_pos[2] * inv_w1;

            let sx2 = (v2.clip_pos[0] * inv_w2 * 0.5 + 0.5) * wf;
            let sy2 = (v2.clip_pos[1] * inv_w2 * 0.5 + 0.5) * hf;
            let z2 = v2.clip_pos[2] * inv_w2;

            const SUB: i64 = 256;
            let qx0 = (f64::from(sx0) * (SUB as f64)).round() as i64;
            let qy0 = (f64::from(sy0) * (SUB as f64)).round() as i64;
            let qx1 = (f64::from(sx1) * (SUB as f64)).round() as i64;
            let qy1 = (f64::from(sy1) * (SUB as f64)).round() as i64;
            let qx2 = (f64::from(sx2) * (SUB as f64)).round() as i64;
            let qy2 = (f64::from(sy2) * (SUB as f64)).round() as i64;

            let area_i = (qx1 - qx0) * (qy2 - qy0) - (qy1 - qy0) * (qx2 - qx0);
            match draw.cull_mode {
                CullMode::Back if area_i >= 0 => continue,
                CullMode::Front if area_i <= 0 => continue,
                CullMode::None if area_i == 0 => continue,
                _ => {}
            }
            let sign = if area_i < 0 { -1i64 } else { 1i64 };
            let area_f = area_i.abs() as f64;
            let is_tl =
                |ax: i64, ay: i64, bx: i64, by: i64| -> bool { (ay == by && bx < ax) || (by > ay) };
            let bias0: i64 = if is_tl(qx1, qy1, qx2, qy2) { 0 } else { -1 };
            let bias1: i64 = if is_tl(qx2, qy2, qx0, qy0) { 0 } else { -1 };
            let bias2: i64 = if is_tl(qx0, qy0, qx1, qy1) { 0 } else { -1 };

            let min_x = ((qx0.min(qx1).min(qx2) >> 8).max(0) as u32).min(width);
            let min_y = ((qy0.min(qy1).min(qy2) >> 8).max(0) as u32).min(height);
            let max_x = (((qx0.max(qx1).max(qx2) + SUB - 1) >> 8).max(0) as u32).min(width);
            let max_y = (((qy0.max(qy1).max(qy2) + SUB - 1) >> 8).max(0) as u32).min(height);

            for py in min_y..max_y {
                let cy = i64::from(py) * SUB + SUB / 2;
                for px in min_x..max_x {
                    let cx = i64::from(px) * SUB + SUB / 2;
                    let e0 = sign * ((qx2 - qx1) * (cy - qy1) - (qy2 - qy1) * (cx - qx1));
                    let e1 = sign * ((qx0 - qx2) * (cy - qy2) - (qy0 - qy2) * (cx - qx2));
                    let e2 = sign * ((qx1 - qx0) * (cy - qy0) - (qy1 - qy0) * (cx - qx0));
                    if e0 + bias0 >= 0 && e1 + bias1 >= 0 && e2 + bias2 >= 0 {
                        let b0 = ((e0 as f64) / area_f) as f32;
                        let b1 = ((e1 as f64) / area_f) as f32;
                        let b2 = ((e2 as f64) / area_f) as f32;

                        let depth = b0 * z0 + b1 * z1 + b2 * z2;
                        let pidx = (py as usize) * (width as usize) + (px as usize);
                        if draw.depth_test && !(depth >= 0.0 && depth < zbuf[pidx]) {
                            continue;
                        }
                        if draw.depth_write {
                            zbuf[pidx] = depth;
                        }

                        let w0 = b0 * inv_w0;
                        let w1 = b1 * inv_w1;
                        let w2 = b2 * inv_w2;
                        let inv_w = w0 + w1 + w2;

                        let mut src = [0.0f32; 4];
                        for (ch, s) in src.iter_mut().enumerate() {
                            *s =
                                (v0.color[ch] * w0 + v1.color[ch] * w1 + v2.color[ch] * w2) / inv_w;
                        }

                        let dst_off = pidx * 4;
                        let dst = [
                            unorm8_to_float(fb[dst_off]),
                            unorm8_to_float(fb[dst_off + 1]),
                            unorm8_to_float(fb[dst_off + 2]),
                            unorm8_to_float(fb[dst_off + 3]),
                        ];
                        let out = match draw.blend_mode {
                            BlendMode::Opaque => src,
                            BlendMode::AlphaBlend => {
                                let a = src[3];
                                let inv_a = 1.0 - a;
                                [
                                    src[0] * a + dst[0] * inv_a,
                                    src[1] * a + dst[1] * inv_a,
                                    src[2] * a + dst[2] * inv_a,
                                    a + dst[3] * inv_a,
                                ]
                            }
                            BlendMode::Additive => {
                                let a = src[3];
                                [
                                    (src[0] * a + dst[0]).min(1.0),
                                    (src[1] * a + dst[1]).min(1.0),
                                    (src[2] * a + dst[2]).min(1.0),
                                    dst[3],
                                ]
                            }
                        };
                        for ch in 0..4 {
                            fb[dst_off + ch] = float_to_unorm8(out[ch]);
                        }
                    }
                }
            }
        }
    }
    (fb, zbuf)
}

/// Complete telemetry & pixel-verification report for `--m5-pso-matrix`.
#[derive(Debug, Clone, PartialEq)]
pub struct M5PsoMatrixRunResult {
    pub width: u32,
    pub height: u32,
    pub frames_rendered: u32,
    pub cold_compiles: u64,
    pub cache_hits: u64,
    pub cache_hit_ratio: f64,
    pub pool_ring_slots: usize,
    pub pool_ring_sets_allocated: u64,
    pub pool_ring_resets: u64,
    pub pool_ring_exhaustions: u64,
    pub frame_gpu_times_us: Vec<u64>,
    pub mean_gpu_us: f64,
    pub p50_gpu_us: u64,
    pub p95_gpu_us: u64,
    pub p99_gpu_us: u64,
    pub ssim: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub depth_occlusion_inversions: usize,
    pub opaque_zone_rgb: [u8; 3],
    pub alpha_zone_rgb: [u8; 3],
    pub additive_zone_rgb: [u8; 3],
    pub occluded_emerald_rgb: [u8; 3],
    pub framebuffer_rgba8: Vec<u8>,
    pub ref_framebuffer_rgba8: Vec<u8>,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub ref_fnv1a_64_hex: String,
    pub ref_sha256_hex: String,
    pub readback_chunks: u32,
    pub readback_chunk_bytes: u64,
    pub small_tex_saved_alignment_bytes: u64,
    pub total_wall_time_us: u64,
}

fn percentile_sorted(sorted: &[u64], numer: usize, denom: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) * numer) / denom;
    sorted[idx]
}

#[inline]
fn sample_pixel_rgb(fb: &[u8], width: u32, height: u32, ndc_x: f32, ndc_y: f32) -> [u8; 3] {
    let px = (((ndc_x * 0.5 + 0.5) * (width as f32)) as u32).min(width - 1);
    let py = (((ndc_y * 0.5 + 0.5) * (height as f32)) as u32).min(height - 1);
    let off = ((py as usize) * (width as usize) + (px as usize)) * 4;
    [fb[off], fb[off + 1], fb[off + 2]]
}

/// Executes 120 continuous paced `1280x720` Vulkan 1.4 frames using `PsoCache` +
/// `DescriptorPoolRing` across 3 distinct PSO states (`Opaque`, `AlphaBlend`, `Additive`),
/// reads back the final frame in bounded `<= 4 MiB` `HOST_CACHED` chunks, verifies
/// `SSIM >= 0.999` and `0` depth inversions, and destroys every Vulkan resource cleanly.
#[allow(clippy::too_many_arguments)]
pub fn execute_m5_pso_blend_matrix(
    vk_dev: &VulkanDevice,
    streaming: &mut VulkanStreamingEngine<'_>,
    allocator: &mut GpuResourceAllocator,
    vert_shader: &CompiledRdna2Shader,
    frag_shader: &CompiledRdna2Shader,
    frame_count: u32,
    recorder: Option<&FlightRecorder>,
) -> Result<M5PsoMatrixRunResult, AlError> {
    if !vk_dev.dynamic_rendering_enabled() {
        return Err(AlError::new(
            ErrorKind::Unsupported,
            "rhi::pso_cache",
            "dynamicRendering not supported on selected Vulkan device",
        ));
    }
    if frame_count == 0 {
        return Err(AlError::invalid_input(
            "rhi::pso_cache",
            "frame_count must be >= 1",
        ));
    }

    let wall_start = Instant::now();
    let width = M4_3D_WIDTH;
    let height = M4_3D_HEIGHT;
    let fb_bytes = u64::from(width) * u64::from(height) * 4;
    let chunk_bytes = u64::from(width) * u64::from(M4_3D_READBACK_CHUNK_ROWS) * 4;

    // 1. Upload solid-white 32x32 4 KiB-pooled RGBA8 texture so shader sampling hits
    //    real texture/sampler descriptor sets from DescriptorPoolRing every draw.
    let white_tex = vec![255u8; 32 * 32 * 4];
    let (small_tex, upload_fence) =
        streaming.alloc_and_upload_small_texture(32, 32, &white_tex, recorder)?;
    streaming.wait_fence(upload_fence)?;
    let stream_stats = streaming.stats();

    let (vertices, indices, draws) = build_m5_pso_matrix_scene();
    let vb_bytes = std::mem::size_of_val(vertices.as_slice()) as u64;
    let ib_bytes = std::mem::size_of_val(indices.as_slice()) as u64;

    let desc_fns = unsafe { PsoDescFns::load(vk_dev)? };
    let dfns = vk_dev.device_fns();
    let dev = vk_dev.vk_device();

    let gpu_placed = allocator.alloc_placed(
        TelemetryMemoryClass::DeviceLocal,
        fb_bytes,
        64 * 1024,
        recorder,
    )?;
    let rb_handle = allocator.alloc_readback_buffer(chunk_bytes, recorder)?;

    let (color_img, color_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    )?;
    let (depth_img, depth_mem) = vk_dev.create_image_2d_with_format(
        width,
        height,
        VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
    )?;
    let (vb_upload, vb_upload_mem) = vk_dev.create_buffer_with_memory(
        vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (vb_gpu, vb_gpu_mem) = vk_dev.create_buffer_with_memory(
        vb_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (ib_upload, ib_upload_mem) = vk_dev.create_buffer_with_memory(
        ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let (ib_gpu, ib_gpu_mem) = vk_dev.create_buffer_with_memory(
        ib_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )?;
    let (rb_buf, rb_mem) = vk_dev.create_buffer_with_memory(
        chunk_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;

    let mut color_view: VkImageView = VK_NULL_HANDLE;
    let mut depth_view: VkImageView = VK_NULL_HANDLE;
    let mut tex_view: VkImageView = VK_NULL_HANDLE;
    let mut sampler: VkSampler = VK_NULL_HANDLE;
    let mut vert_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut frag_mod: VkShaderModule = VK_NULL_HANDLE;
    let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let mut pipe_layout: VkPipelineLayout = VK_NULL_HANDLE;
    let mut pso_cache: PsoCache<VkPipeline> = PsoCache::new(64)?;
    let mut pool_handles: Vec<VkDescriptorPool> = Vec::new();

    let exec_res = (|| -> Result<M5PsoMatrixRunResult, AlError> {
        unsafe {
            let mut p: *mut c_void = ptr::null_mut();
            if (dfns.map_memory)(dev, vb_upload_mem, 0, vb_bytes, 0, &mut p) != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::pso_cache",
                    "failed to map vertex upload buffer",
                ));
            }
            ptr::copy_nonoverlapping(vertices.as_ptr().cast::<u8>(), p.cast(), vb_bytes as usize);
            (dfns.unmap_memory)(dev, vb_upload_mem);

            let mut p_ib: *mut c_void = ptr::null_mut();
            if (dfns.map_memory)(dev, ib_upload_mem, 0, ib_bytes, 0, &mut p_ib) != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::pso_cache",
                    "failed to map index upload buffer",
                ));
            }
            ptr::copy_nonoverlapping(
                indices.as_ptr().cast::<u8>(),
                p_ib.cast(),
                ib_bytes as usize,
            );
            (dfns.unmap_memory)(dev, ib_upload_mem);
        }

        let create_view =
            |image: VkImage, format: u32, aspect_mask: VkFlags| -> Result<VkImageView, AlError> {
                let info = VkImageViewCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    image,
                    view_type: VK_IMAGE_VIEW_TYPE_2D,
                    format,
                    components: [0, 0, 0, 0],
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                let mut view: VkImageView = VK_NULL_HANDLE;
                let res = unsafe { (dfns.create_image_view)(dev, &info, ptr::null(), &mut view) };
                if res != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::pso_cache",
                        format!("vkCreateImageView failed: {res}"),
                    ));
                }
                Ok(view)
            };

        color_view = create_view(
            color_img,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;
        depth_view = create_view(depth_img, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT)?;
        tex_view = create_view(
            small_tex.image,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT,
        )?;

        let samp_info = VkSamplerCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            mag_filter: VK_FILTER_LINEAR,
            min_filter: VK_FILTER_LINEAR,
            mipmap_mode: VK_SAMPLER_MIPMAP_MODE_NEAREST,
            address_mode_u: VK_SAMPLER_ADDRESS_MODE_REPEAT,
            address_mode_v: VK_SAMPLER_ADDRESS_MODE_REPEAT,
            address_mode_w: VK_SAMPLER_ADDRESS_MODE_REPEAT,
            mip_lod_bias: 0.0,
            anisotropy_enable: 0,
            max_anisotropy: 1.0,
            compare_enable: 0,
            compare_op: 0,
            min_lod: 0.0,
            max_lod: 0.0,
            border_color: 0,
            unnormalized_coordinates: 0,
        };
        let res = unsafe { (desc_fns.create_sampler)(dev, &samp_info, ptr::null(), &mut sampler) };
        if res != VK_SUCCESS {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::pso_cache",
                format!("vkCreateSampler failed: {res}"),
            ));
        }

        let vs_words = &vert_shader.spirv.words;
        let fs_words = &frag_shader.spirv.words;
        let vs_hash = fnv1a_64(unsafe {
            std::slice::from_raw_parts(vs_words.as_ptr().cast::<u8>(), vs_words.len() * 4)
        });
        let fs_hash = fnv1a_64(unsafe {
            std::slice::from_raw_parts(fs_words.as_ptr().cast::<u8>(), fs_words.len() * 4)
        });

        let vs_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: vs_words.len() * 4,
            p_code: vs_words.as_ptr(),
        };
        let fs_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            code_size: fs_words.len() * 4,
            p_code: fs_words.as_ptr(),
        };
        if unsafe { (dfns.create_shader_module)(dev, &vs_info, ptr::null(), &mut vert_mod) }
            != VK_SUCCESS
            || unsafe { (dfns.create_shader_module)(dev, &fs_info, ptr::null(), &mut frag_mod) }
                != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::pso_cache",
                "vkCreateShaderModule failed for PSO matrix shaders",
            ));
        }

        let dsl_bindings = [
            VkDescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            },
            VkDescriptorSetLayoutBinding {
                binding: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_FRAGMENT_BIT,
                p_immutable_samplers: ptr::null(),
            },
        ];
        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: 2,
            p_bindings: dsl_bindings.as_ptr(),
        };
        if unsafe {
            (desc_fns.create_descriptor_set_layout)(dev, &dsl_info, ptr::null(), &mut set_layout)
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::pso_cache",
                "vkCreateDescriptorSetLayout failed",
            ));
        }

        let pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &set_layout,
            push_constant_range_count: 0,
            p_push_constant_ranges: ptr::null(),
        };
        if unsafe { (dfns.create_pipeline_layout)(dev, &pl_info, ptr::null(), &mut pipe_layout) }
            != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::pso_cache",
                "vkCreatePipelineLayout failed",
            ));
        }

        // Create 3-slot DescriptorPoolRing (3 frames in flight, 4 sets max per slot).
        let max_sets_per_pool = 4u32;
        let pool_sizes = [
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: max_sets_per_pool,
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: max_sets_per_pool,
            },
        ];
        for _ in 0..DEFAULT_FRAMES_IN_FLIGHT {
            let dp_info = VkDescriptorPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                max_sets: max_sets_per_pool,
                pool_size_count: 2,
                p_pool_sizes: pool_sizes.as_ptr(),
            };
            let mut pool: VkDescriptorPool = VK_NULL_HANDLE;
            let res =
                unsafe { (desc_fns.create_descriptor_pool)(dev, &dp_info, ptr::null(), &mut pool) };
            if res != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::pso_cache",
                    format!("vkCreateDescriptorPool failed: {res}"),
                ));
            }
            pool_handles.push(pool);
        }
        let mut pool_ring = DescriptorPoolRing::new(pool_handles.clone(), max_sets_per_pool)?;

        // Upload VB/IB once upfront before paced frame loop.
        {
            let cmd = vk_dev.alloc_and_begin_cmd()?;
            unsafe {
                (dfns.cmd_copy_buffer)(cmd, vb_upload, vb_gpu, 1, &[0, 0, vb_bytes]);
                (dfns.cmd_copy_buffer)(cmd, ib_upload, ib_gpu, 1, &[0, 0, ib_bytes]);
            }
            let buf_barriers = [
                VkBufferMemoryBarrier {
                    s_type: crate::vulkan::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: vb_gpu,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
                VkBufferMemoryBarrier {
                    s_type: crate::vulkan::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_INDEX_READ_BIT,
                    src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                    buffer: ib_gpu,
                    offset: 0,
                    size: VK_WHOLE_SIZE,
                },
            ];
            let tex_barrier = VkImageMemoryBarrier {
                s_type: crate::vulkan::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: 0,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                old_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                new_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                image: small_tex.image,
                subresource_range: VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            };
            unsafe {
                (dfns.cmd_pipeline_barrier)(
                    cmd,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    0,
                    0,
                    ptr::null(),
                    2,
                    buf_barriers.as_ptr(),
                    1,
                    &tex_barrier,
                );
            }
            let copy_res = vk_dev.submit_and_wait(cmd);
            unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
            copy_res?;
        }

        // Static vertex/stage/MSAA/dynamic pipeline descriptors reused by `compile_pso`.
        let entry = b"main\0";
        let stages = [
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: vert_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: frag_mod,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
        ];
        let binding_desc = VkVertexInputBindingDescription {
            binding: 0,
            stride: size_of::<Vertex3d>() as u32,
            input_rate: VK_VERTEX_INPUT_RATE_VERTEX,
        };
        let attr_descs = [
            VkVertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 0,
            },
            VkVertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: VK_FORMAT_R32G32_SFLOAT,
                offset: 16,
            },
            VkVertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 24,
            },
        ];
        let vertex_input = VkPipelineVertexInputStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            vertex_binding_description_count: 1,
            p_vertex_binding_descriptions: &binding_desc,
            vertex_attribute_description_count: 3,
            p_vertex_attribute_descriptions: attr_descs.as_ptr(),
        };
        let input_assembly = VkPipelineInputAssemblyStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart_enable: 0,
        };
        let viewport_state = VkPipelineViewportStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            viewport_count: 1,
            p_viewports: ptr::null(),
            scissor_count: 1,
            p_scissors: ptr::null(),
        };
        let multisample = VkPipelineMultisampleStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            rasterization_samples: VK_SAMPLE_COUNT_1_BIT,
            sample_shading_enable: 0,
            min_sample_shading: 1.0,
            p_sample_mask: ptr::null(),
            alpha_to_coverage_enable: 0,
            alpha_to_one_enable: 0,
        };
        let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let dynamic_state = VkPipelineDynamicStateCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO_VAL,
            p_next: ptr::null(),
            flags: 0,
            dynamic_state_count: 2,
            p_dynamic_states: dyn_states.as_ptr(),
        };

        let compile_vk_pipeline = |key: &PsoKey| -> Result<VkPipeline, AlError> {
            let color_format = key.color_format;
            let rendering_info = VkPipelineRenderingCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_VAL,
                p_next: ptr::null(),
                view_mask: 0,
                color_attachment_count: 1,
                p_color_attachment_formats: &color_format,
                depth_attachment_format: key.depth_format,
                stencil_attachment_format: 0,
            };
            let raster = VkPipelineRasterizationStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                depth_clamp_enable: 0,
                rasterizer_discard_enable: 0,
                polygon_mode: VK_POLYGON_MODE_FILL,
                cull_mode: match key.cull_mode {
                    CullMode::None => VK_CULL_MODE_NONE_VAL,
                    CullMode::Back => VK_CULL_MODE_BACK_BIT,
                    CullMode::Front => VK_CULL_MODE_FRONT_BIT_VAL,
                },
                front_face: VK_FRONT_FACE_COUNTER_CLOCKWISE,
                depth_bias_enable: 0,
                depth_bias_constant_factor: 0.0,
                depth_bias_clamp: 0.0,
                depth_bias_slope_factor: 0.0,
                line_width: 1.0,
            };
            let depth_stencil = VkPipelineDepthStencilStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                depth_test_enable: if key.depth_test { VK_TRUE } else { VK_FALSE },
                depth_write_enable: if key.depth_write { VK_TRUE } else { VK_FALSE },
                depth_compare_op: if key.depth_test {
                    VK_COMPARE_OP_LESS
                } else {
                    VK_COMPARE_OP_ALWAYS_VAL
                },
                depth_bounds_test_enable: VK_FALSE,
                stencil_test_enable: VK_FALSE,
                front: VkStencilOpState::default(),
                back: VkStencilOpState::default(),
                min_depth_bounds: 0.0,
                max_depth_bounds: 1.0,
            };
            let blend_attach = match key.blend_mode {
                BlendMode::Opaque => VkPipelineColorBlendAttachmentState {
                    blend_enable: VK_FALSE,
                    src_color_blend_factor: VK_BLEND_FACTOR_ONE,
                    dst_color_blend_factor: VK_BLEND_FACTOR_ZERO,
                    color_blend_op: VK_BLEND_OP_ADD,
                    src_alpha_blend_factor: VK_BLEND_FACTOR_ONE,
                    dst_alpha_blend_factor: VK_BLEND_FACTOR_ZERO,
                    alpha_blend_op: VK_BLEND_OP_ADD,
                    color_write_mask: VK_COLOR_COMPONENT_ALL,
                },
                BlendMode::AlphaBlend => VkPipelineColorBlendAttachmentState {
                    blend_enable: VK_TRUE,
                    src_color_blend_factor: VK_BLEND_FACTOR_SRC_ALPHA,
                    dst_color_blend_factor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    color_blend_op: VK_BLEND_OP_ADD,
                    src_alpha_blend_factor: VK_BLEND_FACTOR_ONE,
                    dst_alpha_blend_factor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    alpha_blend_op: VK_BLEND_OP_ADD,
                    color_write_mask: VK_COLOR_COMPONENT_ALL,
                },
                BlendMode::Additive => VkPipelineColorBlendAttachmentState {
                    blend_enable: VK_TRUE,
                    src_color_blend_factor: VK_BLEND_FACTOR_SRC_ALPHA,
                    dst_color_blend_factor: VK_BLEND_FACTOR_ONE,
                    color_blend_op: VK_BLEND_OP_ADD,
                    src_alpha_blend_factor: VK_BLEND_FACTOR_ZERO,
                    dst_alpha_blend_factor: VK_BLEND_FACTOR_ONE,
                    alpha_blend_op: VK_BLEND_OP_ADD,
                    color_write_mask: VK_COLOR_COMPONENT_ALL,
                },
            };
            let color_blend = VkPipelineColorBlendStateCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO_VAL,
                p_next: ptr::null(),
                flags: 0,
                logic_op_enable: 0,
                logic_op: 0,
                attachment_count: 1,
                p_attachments: &blend_attach,
                blend_constants: [0.0; 4],
            };
            let gp_info = VkGraphicsPipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO_VAL,
                p_next: (&raw const rendering_info).cast(),
                flags: 0,
                stage_count: 2,
                p_stages: stages.as_ptr(),
                p_vertex_input_state: &vertex_input,
                p_input_assembly_state: &input_assembly,
                p_tessellation_state: ptr::null(),
                p_viewport_state: &viewport_state,
                p_rasterization_state: &raster,
                p_multisample_state: &multisample,
                p_depth_stencil_state: (&raw const depth_stencil).cast(),
                p_color_blend_state: &color_blend,
                p_dynamic_state: &dynamic_state,
                layout: pipe_layout,
                render_pass: 0,
                subpass: 0,
                base_pipeline_handle: VK_NULL_HANDLE,
                base_pipeline_index: -1,
            };
            let mut pipe: VkPipeline = VK_NULL_HANDLE;
            let res = unsafe {
                (dfns.create_graphics_pipelines)(dev, 0, 1, &gp_info, ptr::null(), &mut pipe)
            };
            if res != VK_SUCCESS || pipe == VK_NULL_HANDLE {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::pso_cache",
                    format!("vkCreateGraphicsPipelines failed: {res}"),
                ));
            }
            Ok(pipe)
        };

        let mut frame_gpu_times_us = Vec::with_capacity(frame_count as usize);

        for frame_idx in 0..frame_count {
            let (_slot_idx, pool, needs_reset) = pool_ring.begin_frame(u64::from(frame_idx));
            if needs_reset {
                let res = unsafe { (desc_fns.reset_descriptor_pool)(dev, pool, 0) };
                if res != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::pso_cache",
                        format!("vkResetDescriptorPool failed on frame {frame_idx}: {res}"),
                    ));
                }
            }

            // Allocate and bind 3 distinct descriptor sets (1 per draw) from the active ring pool.
            let mut draw_pipelines = Vec::with_capacity(draws.len());
            let mut draw_desc_sets = Vec::with_capacity(draws.len());
            for draw in &draws {
                let active_pool = pool_ring.allocate_from_active(1)?;
                let alloc_ds = VkDescriptorSetAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    descriptor_pool: active_pool,
                    descriptor_set_count: 1,
                    p_set_layouts: &set_layout,
                };
                let mut desc_set: VkDescriptorSet = VK_NULL_HANDLE;
                let res =
                    unsafe { (desc_fns.allocate_descriptor_sets)(dev, &alloc_ds, &mut desc_set) };
                if res != VK_SUCCESS {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::pso_cache",
                        format!("vkAllocateDescriptorSets failed: {res}"),
                    ));
                }
                let img_info = VkDescriptorImageInfo {
                    sampler: 0,
                    image_view: tex_view,
                    image_layout: VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                };
                let samp_desc_info = VkDescriptorImageInfo {
                    sampler,
                    image_view: 0,
                    image_layout: 0,
                };
                let writes = [
                    VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: ptr::null(),
                        dst_set: desc_set,
                        dst_binding: 0,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                        p_image_info: &img_info,
                        p_buffer_info: ptr::null(),
                        p_texel_buffer_view: ptr::null(),
                    },
                    VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: ptr::null(),
                        dst_set: desc_set,
                        dst_binding: 1,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_SAMPLER,
                        p_image_info: &samp_desc_info,
                        p_buffer_info: ptr::null(),
                        p_texel_buffer_view: ptr::null(),
                    },
                ];
                unsafe {
                    (desc_fns.update_descriptor_sets)(dev, 2, writes.as_ptr(), 0, ptr::null());
                }

                let key = PsoKey {
                    vs_hash,
                    fs_hash,
                    cull_mode: draw.cull_mode,
                    depth_test: draw.depth_test,
                    depth_write: draw.depth_write,
                    blend_mode: draw.blend_mode,
                    color_format: VK_FORMAT_R8G8B8A8_UNORM,
                    depth_format: VK_FORMAT_D32_SFLOAT,
                };
                let (&pipe, _hit) =
                    pso_cache.get_or_compile_with(key, compile_vk_pipeline, |_, p| {
                        if p != VK_NULL_HANDLE {
                            unsafe { (dfns.destroy_pipeline)(dev, p, ptr::null()) };
                        }
                    })?;
                draw_pipelines.push(pipe);
                draw_desc_sets.push(desc_set);
            }

            let is_final = frame_idx + 1 == frame_count;
            let cmd = vk_dev.alloc_and_begin_cmd()?;
            let frame_res = (|| -> Result<u64, AlError> {
                let pre_barriers = [
                    VkImageMemoryBarrier {
                        s_type: crate::vulkan::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        p_next: ptr::null(),
                        src_access_mask: 0,
                        dst_access_mask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                        old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                        new_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        image: color_img,
                        subresource_range: VkImageSubresourceRange {
                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                    },
                    VkImageMemoryBarrier {
                        s_type: crate::vulkan::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        p_next: ptr::null(),
                        src_access_mask: 0,
                        dst_access_mask: VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                            | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                        new_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        image: depth_img,
                        subresource_range: VkImageSubresourceRange {
                            aspect_mask: VK_IMAGE_ASPECT_DEPTH_BIT,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                    },
                ];
                unsafe {
                    (dfns.cmd_pipeline_barrier)(
                        cmd,
                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
                            | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                        0,
                        0,
                        ptr::null(),
                        0,
                        ptr::null(),
                        2,
                        pre_barriers.as_ptr(),
                    );
                }

                let color_att = VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: color_view,
                    image_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    resolve_mode: 0,
                    resolve_image_view: 0,
                    resolve_image_layout: 0,
                    load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: VkClearValue {
                        color: VkClearColorValue {
                            float32: [15.0 / 255.0, 20.0 / 255.0, 36.0 / 255.0, 1.0],
                        },
                    },
                };
                let depth_att = VkRenderingAttachmentInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_VAL,
                    p_next: ptr::null(),
                    image_view: depth_view,
                    image_layout: VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    resolve_mode: 0,
                    resolve_image_view: 0,
                    resolve_image_layout: 0,
                    load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
                    store_op: VK_ATTACHMENT_STORE_OP_STORE,
                    clear_value: VkClearValue {
                        depth_stencil: [1.0f32.to_bits(), 0],
                    },
                };
                let render_info = VkRenderingInfo {
                    s_type: VK_STRUCTURE_TYPE_RENDERING_INFO_VAL,
                    p_next: ptr::null(),
                    flags: 0,
                    render_area: VkRect2D {
                        offset: [0, 0],
                        extent: [width, height],
                    },
                    layer_count: 1,
                    view_mask: 0,
                    color_attachment_count: 1,
                    p_color_attachments: &color_att,
                    p_depth_attachment: (&raw const depth_att).cast(),
                    p_stencil_attachment: ptr::null(),
                };
                let vp = VkViewport {
                    x: 0.0,
                    y: 0.0,
                    width: width as f32,
                    height: height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                let scissor = VkRect2D {
                    offset: [0, 0],
                    extent: [width, height],
                };
                let vb_offset: VkDeviceSize = 0;

                unsafe {
                    (dfns.cmd_begin_rendering)(cmd, &render_info);
                    (dfns.cmd_set_viewport)(cmd, 0, 1, &vp);
                    (dfns.cmd_set_scissor)(cmd, 0, 1, &scissor);
                    (dfns.cmd_bind_vertex_buffers)(cmd, 0, 1, &vb_gpu, &vb_offset);
                    (dfns.cmd_bind_index_buffer)(cmd, ib_gpu, 0, VK_INDEX_TYPE_UINT16);
                    for (draw_idx, draw) in draws.iter().enumerate() {
                        (dfns.cmd_bind_pipeline)(
                            cmd,
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            draw_pipelines[draw_idx],
                        );
                        (desc_fns.cmd_bind_descriptor_sets)(
                            cmd,
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipe_layout,
                            0,
                            1,
                            &draw_desc_sets[draw_idx],
                            0,
                            ptr::null(),
                        );
                        (dfns.cmd_draw_indexed)(cmd, draw.index_count, 1, draw.first_index, 0, 0);
                    }
                    (dfns.cmd_end_rendering)(cmd);
                }

                if is_final {
                    let post_barrier = VkImageMemoryBarrier {
                        s_type: crate::vulkan::VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        p_next: ptr::null(),
                        src_access_mask: VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                        dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
                        old_layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        new_layout: VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                        image: color_img,
                        subresource_range: VkImageSubresourceRange {
                            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                    };
                    unsafe {
                        (dfns.cmd_pipeline_barrier)(
                            cmd,
                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
                                | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0,
                            0,
                            ptr::null(),
                            0,
                            ptr::null(),
                            1,
                            &post_barrier,
                        );
                    }
                }
                let gpu_t0 = Instant::now();
                vk_dev.submit_and_wait(cmd)?;
                Ok(gpu_t0.elapsed().as_micros().max(1) as u64)
            })();
            unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd) };
            let frame_us = frame_res?;
            if let Some(rec) = recorder {
                rec.record_frame_sample((frame_us.max(1) as f64) / 1000.0, 0, frame_us, 1, 0);
            }
            frame_gpu_times_us.push(frame_us);
        }

        // Bounded <= 4 MiB HOST_CACHED chunked readback of the final frame.
        let mut framebuffer = vec![0u8; fb_bytes as usize];
        let mut readback_chunks = 0u32;
        let mut y_off = 0u32;
        while y_off < height {
            let chunk_rows = (height - y_off).min(M4_3D_READBACK_CHUNK_ROWS);
            let copy_bytes_u64 = u64::from(width) * u64::from(chunk_rows) * 4;
            let copy_bytes = usize::try_from(copy_bytes_u64)
                .map_err(|_| AlError::invalid_input("rhi::pso_cache", "chunk size overflow"))?;
            allocator.begin_frame();
            allocator.submit_readback(&gpu_placed, &rb_handle, copy_bytes_u64, recorder)?;
            let cmd_rb = vk_dev.alloc_and_begin_cmd()?;
            let region = VkBufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: VkImageSubresourceLayers {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: [0, y_off as i32, 0],
                image_extent: [width, chunk_rows, 1],
            };
            let host_barrier = VkBufferMemoryBarrier {
                s_type: crate::vulkan::VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
                buffer: rb_buf,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            unsafe {
                (dfns.cmd_copy_image_to_buffer)(
                    cmd_rb,
                    color_img,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    rb_buf,
                    1,
                    &region,
                );
                (dfns.cmd_pipeline_barrier)(
                    cmd_rb,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0,
                    0,
                    ptr::null(),
                    1,
                    &host_barrier,
                    0,
                    ptr::null(),
                );
            }
            let rb_res = vk_dev.submit_and_wait(cmd_rb);
            unsafe { (dfns.free_command_buffers)(dev, vk_dev.command_pool(), 1, &cmd_rb) };
            rb_res?;

            unsafe {
                let mut p_rb: *mut c_void = ptr::null_mut();
                if (dfns.map_memory)(dev, rb_mem, 0, copy_bytes as u64, 0, &mut p_rb) != VK_SUCCESS
                {
                    return Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::pso_cache",
                        "failed to map PSO matrix readback buffer",
                    ));
                }
                let dst_off = (y_off as usize) * (width as usize) * 4;
                ptr::copy_nonoverlapping(
                    p_rb.cast::<u8>(),
                    framebuffer[dst_off..dst_off + copy_bytes].as_mut_ptr(),
                    copy_bytes,
                );
                (dfns.unmap_memory)(dev, rb_mem);
            }
            readback_chunks += 1;
            y_off += chunk_rows;
        }

        let (ref_fb, _ref_z) = reference_m5_pso_matrix_rgba8(width, height);
        let ssim = compute_ssim_rgba8(&framebuffer, &ref_fb, width, height);
        let (diff_pixels, max_channel_diff) = diff_rgba8(&framebuffer, &ref_fb);
        let depth_occlusion_inversions =
            check_depth_occlusion_inversions(&framebuffer, &ref_fb, width, height);

        let opaque_zone_rgb = sample_pixel_rgb(&framebuffer, width, height, -0.68, 0.50);
        let alpha_zone_rgb = sample_pixel_rgb(&framebuffer, width, height, -0.52, -0.35);
        let additive_zone_rgb = sample_pixel_rgb(&framebuffer, width, height, -0.22, -0.12);
        let occluded_emerald_rgb = sample_pixel_rgb(&framebuffer, width, height, 0.52, -0.10);

        let mut sorted_times = frame_gpu_times_us.clone();
        sorted_times.sort_unstable();
        let sum_us: u64 = frame_gpu_times_us.iter().copied().sum();
        let mean_gpu_us = (sum_us as f64) / (frame_gpu_times_us.len() as f64);
        let p50_gpu_us = percentile_sorted(&sorted_times, 50, 100);
        let p95_gpu_us = percentile_sorted(&sorted_times, 95, 100);
        let p99_gpu_us = percentile_sorted(&sorted_times, 99, 100);

        let pso_stats = pso_cache.stats();
        let ring_stats = pool_ring.stats();

        let fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&framebuffer));
        let sha256 = sha256_hex(&framebuffer);
        let ref_fnv1a_64_hex = format!("0x{:016x}", fnv1a_64(&ref_fb));
        let ref_sha256 = sha256_hex(&ref_fb);
        let total_wall_time_us = wall_start.elapsed().as_micros() as u64;

        if let Some(rec) = recorder {
            rec.record_pso_activity(pso_stats.misses, pso_stats.hits, pso_stats.misses);
            rec.record_visual_hash(
                "m5_pso_matrix_frame119",
                u64::from(frame_count - 1),
                &fnv1a_64_hex,
            );
            let mut fields = BTreeMap::new();
            fields.insert(
                "frames".to_owned(),
                TelemetryValue::U64(u64::from(frame_count)),
            );
            fields.insert(
                "pso_misses".to_owned(),
                TelemetryValue::U64(pso_stats.misses),
            );
            fields.insert("pso_hits".to_owned(), TelemetryValue::U64(pso_stats.hits));
            fields.insert(
                "pso_hit_ratio".to_owned(),
                TelemetryValue::F64(pso_stats.hit_ratio()),
            );
            fields.insert(
                "pool_resets".to_owned(),
                TelemetryValue::U64(ring_stats.total_resets),
            );
            fields.insert(
                "pool_sets_allocated".to_owned(),
                TelemetryValue::U64(ring_stats.total_sets_allocated),
            );
            fields.insert("p50_gpu_us".to_owned(), TelemetryValue::U64(p50_gpu_us));
            fields.insert("p95_gpu_us".to_owned(), TelemetryValue::U64(p95_gpu_us));
            fields.insert("p99_gpu_us".to_owned(), TelemetryValue::U64(p99_gpu_us));
            fields.insert("ssim".to_owned(), TelemetryValue::F64(ssim));
            fields.insert(
                "depth_inversions".to_owned(),
                TelemetryValue::U64(depth_occlusion_inversions as u64),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "rhi.m5_pso_matrix",
                Some(total_wall_time_us),
                format!(
                    "M5 PSO matrix: {frame_count} frames, misses={}, hits={} ({:.2}%), pool_resets={}, SSIM={ssim:.6}, p50={p50_gpu_us}us p95={p95_gpu_us}us p99={p99_gpu_us}us",
                    pso_stats.misses,
                    pso_stats.hits,
                    pso_stats.hit_ratio() * 100.0,
                    ring_stats.total_resets
                ),
                fields,
            );
        }

        Ok(M5PsoMatrixRunResult {
            width,
            height,
            frames_rendered: frame_count,
            cold_compiles: pso_stats.misses,
            cache_hits: pso_stats.hits,
            cache_hit_ratio: pso_stats.hit_ratio(),
            pool_ring_slots: ring_stats.frames_in_flight,
            pool_ring_sets_allocated: ring_stats.total_sets_allocated,
            pool_ring_resets: ring_stats.total_resets,
            pool_ring_exhaustions: ring_stats.exhaustion_errors,
            frame_gpu_times_us,
            mean_gpu_us,
            p50_gpu_us,
            p95_gpu_us,
            p99_gpu_us,
            ssim,
            diff_pixels,
            max_channel_diff,
            depth_occlusion_inversions,
            opaque_zone_rgb,
            alpha_zone_rgb,
            additive_zone_rgb,
            occluded_emerald_rgb,
            framebuffer_rgba8: framebuffer,
            ref_framebuffer_rgba8: ref_fb,
            fnv1a_64_hex,
            sha256_hex: sha256,
            ref_fnv1a_64_hex,
            ref_sha256_hex: ref_sha256,
            readback_chunks,
            readback_chunk_bytes: chunk_bytes,
            small_tex_saved_alignment_bytes: stream_stats.small_tex_saved_alignment_bytes,
            total_wall_time_us,
        })
    })();

    // Deterministic reverse-order teardown of every Vulkan handle & allocation.
    unsafe {
        let _ = (dfns.device_wait_idle)(dev);
        pso_cache.clear_with(|_, p| {
            if p != VK_NULL_HANDLE {
                (dfns.destroy_pipeline)(dev, p, ptr::null());
            }
        });
        for pool in pool_handles {
            if pool != VK_NULL_HANDLE {
                (desc_fns.destroy_descriptor_pool)(dev, pool, ptr::null());
            }
        }
        if pipe_layout != VK_NULL_HANDLE {
            (dfns.destroy_pipeline_layout)(dev, pipe_layout, ptr::null());
        }
        if set_layout != VK_NULL_HANDLE {
            (desc_fns.destroy_descriptor_set_layout)(dev, set_layout, ptr::null());
        }
        if frag_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, frag_mod, ptr::null());
        }
        if vert_mod != VK_NULL_HANDLE {
            (dfns.destroy_shader_module)(dev, vert_mod, ptr::null());
        }
        if sampler != VK_NULL_HANDLE {
            (desc_fns.destroy_sampler)(dev, sampler, ptr::null());
        }
        if tex_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, tex_view, ptr::null());
        }
        if depth_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, depth_view, ptr::null());
        }
        if color_view != VK_NULL_HANDLE {
            (dfns.destroy_image_view)(dev, color_view, ptr::null());
        }
        (dfns.destroy_buffer)(dev, rb_buf, ptr::null());
        (dfns.free_memory)(dev, rb_mem, ptr::null());
        (dfns.destroy_buffer)(dev, ib_gpu, ptr::null());
        (dfns.free_memory)(dev, ib_gpu_mem, ptr::null());
        (dfns.destroy_buffer)(dev, ib_upload, ptr::null());
        (dfns.free_memory)(dev, ib_upload_mem, ptr::null());
        (dfns.destroy_buffer)(dev, vb_gpu, ptr::null());
        (dfns.free_memory)(dev, vb_gpu_mem, ptr::null());
        (dfns.destroy_buffer)(dev, vb_upload, ptr::null());
        (dfns.free_memory)(dev, vb_upload_mem, ptr::null());
        (dfns.destroy_image)(dev, depth_img, ptr::null());
        (dfns.free_memory)(dev, depth_mem, ptr::null());
        (dfns.destroy_image)(dev, color_img, ptr::null());
        (dfns.free_memory)(dev, color_mem, ptr::null());
    }
    let _ = streaming.free_small_texture(small_tex.id, recorder);
    let _ = allocator.free_dma_buffer(rb_handle.id, recorder);
    let _ = allocator.release_placed(gpu_placed.id, 1, recorder);

    exec_res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_key(blend_mode: BlendMode) -> PsoKey {
        PsoKey {
            vs_hash: 0x1111_2222_3333_4444,
            fs_hash: 0x5555_6666_7777_8888,
            cull_mode: CullMode::Back,
            depth_test: true,
            depth_write: blend_mode == BlendMode::Opaque,
            blend_mode,
            color_format: 37,
            depth_format: 126,
        }
    }

    #[test]
    fn pso_key_distinguishes_every_state_dimension_without_collisions() {
        let base = sample_key(BlendMode::Opaque);
        let variants = [
            PsoKey {
                vs_hash: base.vs_hash + 1,
                ..base
            },
            PsoKey {
                fs_hash: base.fs_hash + 1,
                ..base
            },
            PsoKey {
                cull_mode: CullMode::Front,
                ..base
            },
            PsoKey {
                cull_mode: CullMode::None,
                ..base
            },
            PsoKey {
                depth_test: false,
                ..base
            },
            PsoKey {
                depth_write: false,
                ..base
            },
            PsoKey {
                blend_mode: BlendMode::AlphaBlend,
                ..base
            },
            PsoKey {
                blend_mode: BlendMode::Additive,
                ..base
            },
            PsoKey {
                color_format: 44,
                ..base
            },
            PsoKey {
                depth_format: 124,
                ..base
            },
        ];
        let mut digests = std::collections::BTreeSet::new();
        digests.insert(base.digest_fnv1a());
        for v in variants {
            assert_ne!(v, base);
            assert!(
                digests.insert(v.digest_fnv1a()),
                "digest collision detected for {v:?}"
            );
        }
    }

    #[test]
    fn pso_cache_accounts_3_cold_misses_357_warm_hits_and_deterministic_eviction() {
        let mut cache: PsoCache<u64> = PsoCache::new(64).unwrap();
        let keys = [
            sample_key(BlendMode::Opaque),
            sample_key(BlendMode::AlphaBlend),
            sample_key(BlendMode::Additive),
        ];
        let mut next_handle = 100u64;
        for frame in 0..120u32 {
            for k in keys {
                let (&val, hit) = cache
                    .get_or_compile_with(
                        k,
                        |_| {
                            next_handle += 1;
                            Ok(next_handle)
                        },
                        |_, _| {},
                    )
                    .unwrap();
                assert!(val > 100);
                assert_eq!(hit, frame > 0);
            }
        }
        let st = cache.stats();
        assert_eq!(st.misses, 3);
        assert_eq!(st.hits, 357);
        assert!((st.hit_ratio() - (357.0 / 360.0)).abs() < 1e-9);

        // Bounded eviction + lifecycle cleanup test
        let mut tiny: PsoCache<u64> = PsoCache::new(2).unwrap();
        let mut destroyed = Vec::new();
        tiny.get_or_compile_with(keys[0], |_| Ok(1), |_, v| destroyed.push(v))
            .unwrap();
        tiny.get_or_compile_with(keys[1], |_| Ok(2), |_, v| destroyed.push(v))
            .unwrap();
        // Touch keys[0] so keys[1] is least-recently-used.
        tiny.get_or_compile_with(keys[0], |_| Ok(99), |_, v| destroyed.push(v))
            .unwrap();
        tiny.get_or_compile_with(keys[2], |_| Ok(3), |_, v| destroyed.push(v))
            .unwrap();
        assert_eq!(destroyed, vec![2]);
        assert_eq!(tiny.stats().evictions, 1);
        tiny.clear_with(|_, v| destroyed.push(v));
        assert_eq!(destroyed.len(), 3);
        assert_eq!(tiny.stats().live_entries, 0);
    }

    #[test]
    fn descriptor_pool_ring_rotates_120_frames_with_wraparound_resets_and_zero_exhaustion() {
        let mut ring = DescriptorPoolRing::new(vec![10, 20, 30], 4).unwrap();
        for frame in 0..120u64 {
            let (slot, pool, needs_reset) = ring.begin_frame(frame);
            assert_eq!(slot, (frame as usize) % 3);
            assert_eq!(pool, [10, 20, 30][slot]);
            assert_eq!(needs_reset, frame >= 3);
            for _ in 0..3 {
                let alloc_pool = ring.allocate_from_active(1).unwrap();
                assert_eq!(alloc_pool, pool);
            }
        }
        let st = ring.stats();
        assert_eq!(st.total_frames_begun, 120);
        assert_eq!(st.total_sets_allocated, 360);
        assert_eq!(st.total_resets, 117);
        assert_eq!(st.peak_sets_per_frame, 3);
        assert_eq!(st.exhaustion_errors, 0);

        // Over-allocating within a single frame reports BudgetExhausted cleanly.
        let err = ring.allocate_from_active(2).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::BudgetExhausted);
        assert_eq!(ring.stats().exhaustion_errors, 1);
    }

    #[test]
    fn cpu_reference_pso_matrix_produces_distinct_opaque_alpha_and_additive_zones() {
        let (fb, _zbuf) = reference_m5_pso_matrix_rgba8(320, 180);
        let opaque_px = sample_pixel_rgb(&fb, 320, 180, -0.68, 0.50);
        let alpha_px = sample_pixel_rgb(&fb, 320, 180, -0.52, -0.35);
        let additive_px = sample_pixel_rgb(&fb, 320, 180, -0.22, -0.12);
        let emerald_px = sample_pixel_rgb(&fb, 320, 180, 0.52, -0.10);

        assert_ne!(opaque_px, alpha_px);
        assert_ne!(alpha_px, additive_px);
        assert_ne!(opaque_px, additive_px);
        // Emerald foreground pillar at z=0.22 occludes both glass (z=0.38) and diamond B (z=0.42).
        assert!(emerald_px[1] > 180 && emerald_px[0] < 50);
    }

    #[test]
    fn pso_cache_insert_prewarmed_delivers_100_percent_warm_hits() {
        let mut cache: PsoCache<u64> = PsoCache::new(4).unwrap();
        let make_key = |h: u64| PsoKey {
            vs_hash: h,
            fs_hash: h ^ 0xAA,
            cull_mode: CullMode::Back,
            depth_test: true,
            depth_write: true,
            blend_mode: BlendMode::Opaque,
            color_format: 44,
            depth_format: 126,
        };
        let keys: Vec<PsoKey> = (1..=4).map(make_key).collect();
        for (i, k) in keys.iter().enumerate() {
            assert!(cache.insert_prewarmed(*k, (i as u64) + 100, |_, _| {}));
            assert!(cache.contains(k));
        }
        // Duplicate pre-warm insert is a no-op and does not evict or increment misses.
        assert!(!cache.insert_prewarmed(keys[0], 999, |_, _| {}));
        assert_eq!(cache.stats().misses, 0);

        for (i, k) in keys.iter().enumerate() {
            assert_eq!(cache.get_cloned(k), Some((i as u64) + 100));
        }
        let st = cache.stats();
        assert_eq!(st.hits, 4);
        assert_eq!(st.misses, 0);
        assert!((st.hit_ratio() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn adaptive_descriptor_pool_recovers_from_pool_exhaustion_and_reclaims_on_fence() {
        assert_eq!(VK_ERROR_OUT_OF_POOL_MEMORY, -1_000_069_000);
        assert_eq!(VK_ERROR_FRAGMENTED_POOL, -12);
        assert!(is_pool_exhaustion_vk_result(VK_ERROR_OUT_OF_POOL_MEMORY));
        assert!(is_pool_exhaustion_vk_result(VK_ERROR_FRAGMENTED_POOL));
        assert!(is_pool_exhaustion_vk_result(-12));
        assert!(!is_pool_exhaustion_vk_result(-1_000_069_001));
        assert!(!is_pool_exhaustion_vk_result(0));

        let next_handle = std::cell::Cell::new(100u64);
        let created_caps = std::cell::RefCell::new(Vec::new());
        let mut create_pool = |cap: u32| -> Result<u64, AlError> {
            let h = next_handle.get() + 1;
            next_handle.set(h);
            created_caps.borrow_mut().push(cap);
            Ok(h)
        };

        let cfg = DescriptorPoolManagerConfig {
            frames_in_flight: 2,
            initial_sets_per_chunk: 8,
            growth_factor: 2,
            max_total_sets_per_frame: 32,
            max_chunks_per_frame: 4,
        };
        let mut mgr = AdaptiveDescriptorPoolManager::new(cfg, &mut create_pool).unwrap();
        assert_eq!(*created_caps.borrow(), vec![8, 8]);

        let (slot0, reset0) = mgr.begin_frame(0, 0);
        assert_eq!(slot0, 0);
        assert!(reset0.is_empty());

        // Simulate VK_ERROR_OUT_OF_POOL_MEMORY on the initial chunk (101) despite logical space.
        let (h1, ()) = mgr
            .allocate_with_recovery(
                4,
                |pool, _n| {
                    if pool == 101 {
                        Err(DescriptorPoolError::from_vk_result(
                            VK_ERROR_OUT_OF_POOL_MEMORY,
                            "alloc",
                        ))
                    } else {
                        Ok(())
                    }
                },
                &mut create_pool,
            )
            .unwrap();
        assert_eq!(h1, 103); // grown 16-set chunk
        assert_eq!(*created_caps.borrow(), vec![8, 8, 16]);

        // Simulate VK_ERROR_FRAGMENTED_POOL on chunk 103 -> grows capped remaining 8-set chunk (104).
        let (h2, ()) = mgr
            .allocate_with_recovery(
                4,
                |pool, _n| {
                    if pool == 103 {
                        Err(DescriptorPoolError::from_vk_result(
                            VK_ERROR_FRAGMENTED_POOL,
                            "alloc",
                        ))
                    } else {
                        Ok(())
                    }
                },
                &mut create_pool,
            )
            .unwrap();
        assert_eq!(h2, 104);
        assert_eq!(*created_caps.borrow(), vec![8, 8, 16, 8]); // 8 + 16 + 8 == 32 high-water cap

        // Further growth past 32-set frame cap is rejected cleanly without panicking.
        let cap_err = mgr.allocate_sets(28, &mut create_pool).unwrap_err();
        assert_eq!(cap_err.kind(), ErrorKind::BudgetExhausted);

        mgr.mark_frame_submitted(0, 10);

        // Advance frame 1 before fence 10 completes: slot 0 stays untouched.
        let (slot1, reset1) = mgr.begin_frame(1, 5);
        assert_eq!(slot1, 1);
        assert!(reset1.is_empty());
        assert_eq!(mgr.chunks_for_slot(0).len(), 3);

        // Fence 10 completes: reclaim_completed_fences resets all 3 chunks in slot 0.
        let mut reclaimed = Vec::new();
        let reclaimed_count = mgr.reclaim_completed_fences(10, |h| reclaimed.push(h));
        assert_eq!(reclaimed_count, 3);
        assert_eq!(reclaimed, vec![101, 103, 104]);

        // Now slot 0 chunks are reusable with zero additional growth.
        let (slot0_again, _) = mgr.begin_frame(2, 10);
        assert_eq!(slot0_again, 0);
        let reused = mgr.allocate_sets(8, &mut create_pool).unwrap();
        assert_eq!(reused, 101);

        let st = mgr.stats();
        assert_eq!(st.out_of_pool_memory_recoveries, 1);
        assert_eq!(st.fragmented_pool_recoveries, 1);
        assert_eq!(st.growth_events, 2);
        assert_eq!(st.cap_rejections, 1);
        assert_eq!(st.total_fences_reclaimed, 1);
        assert_eq!(st.total_resets, 3);

        let mut destroyed = Vec::new();
        mgr.drain_and_destroy_with(|h| destroyed.push(h));
        assert_eq!(destroyed.len(), 4);
        assert_eq!(mgr.stats().total_chunks_destroyed, 4);
    }

    #[test]
    fn mt_pso_cache_and_adaptive_pool_fragmented_recovery_stress() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Arc, Mutex, PoisonError};

        let pso_cache = Arc::new(Mutex::new(PsoCache::<u64>::new(12).unwrap()));
        let next_handle = Arc::new(AtomicU64::new(1000));
        let created_handles = Arc::new(Mutex::new(Vec::<u64>::new()));
        let cfg = DescriptorPoolManagerConfig {
            frames_in_flight: 3,
            initial_sets_per_chunk: 8,
            growth_factor: 2,
            max_chunks_per_frame: 8,
            max_total_sets_per_frame: 512,
        };
        let pool_mgr = Arc::new(Mutex::new({
            let next_h = Arc::clone(&next_handle);
            let created = Arc::clone(&created_handles);
            AdaptiveDescriptorPoolManager::new(cfg, move |_| {
                let h = next_h.fetch_add(1, Ordering::Relaxed);
                created
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(h);
                Ok(h)
            })
            .unwrap()
        }));

        let threads = 8usize;
        let ops_per_thread = 24usize;
        let mut joins = Vec::with_capacity(threads);
        for tid in 0..threads {
            let cache = Arc::clone(&pso_cache);
            let mgr = Arc::clone(&pool_mgr);
            let next_h = Arc::clone(&next_handle);
            let created = Arc::clone(&created_handles);
            joins.push(std::thread::spawn(move || {
                for step in 0..ops_per_thread {
                    let key = if step % 4 == 0 {
                        // Hot shared working set (4 keys < capacity 12) so hits are
                        // deterministic even on 2-vCPU CI runners without interleaving.
                        let hot = ((step / 4) % 4) as u64;
                        PsoKey {
                            vs_hash: hot,
                            fs_hash: hot,
                            cull_mode: CullMode::Back,
                            depth_test: true,
                            depth_write: true,
                            blend_mode: BlendMode::Opaque,
                            color_format: 37,
                            depth_format: 126,
                        }
                    } else {
                        PsoKey {
                            vs_hash: ((tid * 7 + step) % 20) as u64,
                            fs_hash: (step % 6) as u64,
                            cull_mode: match step % 3 {
                                0 => CullMode::None,
                                1 => CullMode::Back,
                                _ => CullMode::Front,
                            },
                            depth_test: (tid + step) % 2 == 0,
                            depth_write: step % 3 == 0,
                            blend_mode: if step % 2 == 0 {
                                BlendMode::Opaque
                            } else {
                                BlendMode::AlphaBlend
                            },
                            color_format: 37,
                            depth_format: 126,
                        }
                    };
                    let mut c = cache.lock().unwrap_or_else(PoisonError::into_inner);
                    let (&val, _) = c
                        .get_or_compile_with(key, |k| Ok(k.digest_fnv1a()), |_, _| {})
                        .unwrap();
                    assert_eq!(val, key.digest_fnv1a());
                    drop(c);

                    let mut m = mgr.lock().unwrap_or_else(PoisonError::into_inner);
                    if step > 0 && step % 6 == 0 {
                        let _ = m.reclaim_completed_fences(u64::MAX, |_| {});
                        let _ = m.begin_frame((tid * ops_per_thread + step) as u64, u64::MAX);
                    }
                    let inject_frag = (tid + step) % 11 == 0;
                    let inject_oom = (tid + step) % 13 == 0;
                    let mut first_try = true;
                    let alloc_once = |mgr_ref: &mut AdaptiveDescriptorPoolManager,
                                      first_flag: &mut bool| {
                        mgr_ref.allocate_with_recovery(
                            2,
                            |h, _| {
                                if *first_flag && inject_frag {
                                    *first_flag = false;
                                    return Err(DescriptorPoolError::from_vk_result(
                                        VK_ERROR_FRAGMENTED_POOL,
                                        "mt_stress",
                                    ));
                                }
                                if *first_flag && inject_oom {
                                    *first_flag = false;
                                    return Err(DescriptorPoolError::from_vk_result(
                                        VK_ERROR_OUT_OF_POOL_MEMORY,
                                        "mt_stress",
                                    ));
                                }
                                Ok(h)
                            },
                            |_| {
                                let h = next_h.fetch_add(1, Ordering::Relaxed);
                                created
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner)
                                    .push(h);
                                Ok(h)
                            },
                        )
                    };
                    let (handle, _) = match alloc_once(&mut m, &mut first_try) {
                        Ok(ok) => ok,
                        Err(err) if err.kind() == ErrorKind::BudgetExhausted => {
                            let _ = m.reclaim_completed_fences(u64::MAX, |_| {});
                            let _ = m.begin_frame((tid * ops_per_thread + step) as u64, u64::MAX);
                            alloc_once(&mut m, &mut first_try).expect("post-reclaim alloc")
                        }
                        Err(err) => panic!("unexpected descriptor pool error: {err:?}"),
                    };
                    assert!(handle >= 1000);
                }
            }));
        }
        for j in joins {
            j.join().expect("worker thread panicked");
        }

        let cache_stats = pso_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .stats();
        assert!(cache_stats.live_entries <= 12);
        assert!(cache_stats.hits > 0);
        assert!(cache_stats.misses > 0);
        assert!(cache_stats.evictions > 0);

        let mut mgr = pool_mgr.lock().unwrap_or_else(PoisonError::into_inner);
        let mgr_stats = mgr.stats();
        assert!(mgr_stats.fragmented_pool_recoveries > 0);
        assert!(mgr_stats.out_of_pool_memory_recoveries > 0);
        assert!(mgr_stats.growth_events > 0);

        let mut destroyed = Vec::new();
        mgr.drain_and_destroy_with(|h| destroyed.push(h));
        destroyed.sort_unstable();
        let mut created = created_handles
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        created.sort_unstable();
        assert_eq!(destroyed, created);
    }
}
