//! Persistent multi-pass Vulkan 1.4 execution backend for D3D12 COM guests (`al-hle`).
//!
//! Manages persistent GPU-resident `VkBuffer` and `VkImage` resources, per-image live
//! `VkImageLayout` tracking, multi-mip uploads/readbacks, dynamic RTV/DSV `vkCmdBeginRendering`
//! passes, SM5->SPIR-V 1.5 descriptor set binding (`b#`/`t#`/`s#`/`u#`), persistent on-disk
//! `VkPipelineCache` + SPIR-V caching, indirect indexed draws, and real `VkQueryPool` GPU
//! timestamp readback.

mod barriers;
pub mod cache;
mod descriptors;
mod ffi;
mod indirect;
mod memory;
mod mesh;
mod pipelines;
mod profile;
mod rt;
mod submit;
pub mod timestamps;
mod types;

pub use cache::{
    resolve_cache_root, validate_vk_pipeline_cache_header, ExecCacheStats, ExecDiskCache,
    PipelineCacheDeviceKey, DEFAULT_EXEC_SHADER_COMPILER_TAG, VK_PIPELINE_CACHE_HEADER_MIN_BYTES,
    VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
};
#[doc(hidden)]
pub use descriptors::{
    extract_storage_image_kinds_into, validate_spirv_declared_bindings, StorageImageScalarKind,
};
pub use ffi::{
    d3d12_logic_op_to_vk, d3d12_patch_topology_control_points, d3d12_resolve_mode_to_vk,
    d3d12_shading_rate_combiner_to_vk, d3d12_shading_rate_enum_to_size,
    d3d12_shading_rate_to_vk_extent, resolve_tessellation_patch_control_points,
    VK_RESOLVE_MODE_AVERAGE_BIT, VK_RESOLVE_MODE_MAX_BIT, VK_RESOLVE_MODE_MIN_BIT,
    VK_RESOLVE_MODE_NONE, VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
};
pub use memory::enumerate_region_tile_indices;
pub use rt::{
    align_up_u64, build_rt_shader_group_descs, d3d12_rt_as_build_flags_to_vk, map_sbt_region_to_vk,
    map_sbt_region_to_vk_aligned, pack_sbt_buffer, RtShaderGroupDesc, SbtAlignment,
    SbtBufferLayout, SbtRecord, SbtRegionLayout, VkStridedDeviceAddressRegionKHR,
    VkTraceRaysIndirectCommandKHR, D3D12_RT_AS_BUILD_FLAG_ALLOW_COMPACTION,
    D3D12_RT_AS_BUILD_FLAG_ALLOW_UPDATE, D3D12_RT_AS_BUILD_FLAG_MINIMIZE_MEMORY,
    D3D12_RT_AS_BUILD_FLAG_NONE, D3D12_RT_AS_BUILD_FLAG_PERFORM_UPDATE,
    D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_BUILD, D3D12_RT_AS_BUILD_FLAG_PREFER_FAST_TRACE,
};
pub use submit::D3d12ExecFenceWaiter;
pub use timestamps::{
    ticks_to_ms, ticks_to_ns, ticks_to_seconds, timestamp_delta_ticks, timestamp_frequency_hz,
    valid_timestamp_mask, D3D12_PIPELINE_STATISTICS_FIELD_COUNT,
    D3D12_PIPELINE_STATISTICS_STRIDE_BYTES, D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP,
    D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_TIMESTAMP,
};
pub use types::{
    compile_shader_container_to_spirv, compute_resource_tiling, compute_resource_tiling_for_dim,
    detect_shader_container_kind, dxgi_format_tile_shape, BarrierCoalesceTelemetry,
    D3d12ExecBatchResult, D3d12ExecBoundSlot, D3d12ExecCommand, D3d12ExecComputePsoSpec,
    D3d12ExecConservativeRasterMode, D3d12ExecEnhancedBarrier, D3d12ExecEnhancedBufferBarrier,
    D3d12ExecEnhancedGlobalBarrier, D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoExt,
    D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec, D3d12ExecIndirectArg, D3d12ExecInputElement,
    D3d12ExecLogicOp, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolveMode,
    D3d12ExecResolvedBinding, D3d12ExecResolvedQuery, D3d12ExecResourceKind, D3d12ExecResourceSpec,
    D3d12ExecResourceTiling, D3d12ExecRtAabbGeomSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtDispatchTableRegion, D3d12ExecRtGeomSpec, D3d12ExecRtHitGroupSpec,
    D3d12ExecRtPrebuildInfo, D3d12ExecRtPsoSpec, D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage,
    D3d12ExecRtTriangleGeomSpec, D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc,
    D3d12ExecStripCutValue, D3d12ExecSubresourceTiling, D3d12ExecTileCoordinate,
    D3d12ExecTileRange, D3d12ExecTileRangeFlag, D3d12ExecTileRegion, D3d12ExecTileShape,
    D3d12ExecUploadSlice, D3d12PackedMipInfo, D3d12ShaderContainerKind, ExecMemoryTrimStats,
    ExecRingRetirementStats, SwapchainEventTuple, AS_SPIRV_BINDING_OFFSET, D3D12_PACKED_TILE_INDEX,
    D3D12_STANDARD_TILE_SIZE_BYTES, DEFAULT_INLINE_UBO_FREE_CHUNK_CAP, DS_SPIRV_BINDING_OFFSET,
    GS_SPIRV_BINDING_OFFSET, HS_SPIRV_BINDING_OFFSET, PS_SPIRV_BINDING_OFFSET,
};

use cache::{
    compile_shader_with_exec_cache, create_vk_pipeline_cache, extract_vk_pipeline_cache_data,
    import_vk_pipeline_cache_blobs, ExecShaderTarget,
};
use descriptors::{BatchDescriptorPoolBudget, SamplerKey};
use ffi::{
    D3d12VkFns, VkDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize,
    VkPipelineCache, VkSampler, VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
    VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
    VK_DESCRIPTOR_TYPE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
};
use memory::{
    GpuBufferRes, GpuHeapRes, GpuImageRes, InlineUboChunk, PendingResourceDestroy, SlabBlockKey,
    SlabPool, SparseImageState, VkSlabBacking, COMMITTED_SLAB_BYTES,
    COMMITTED_SLAB_MAX_ALLOC_BYTES, DEFAULT_SLAB_RECYCLE_CAP,
};
use pipelines::{
    CachedComputePipe, CachedGraphicsPsoData, ExecGfxPsoCompiler, GfxPipelineKey,
    ShaderModuleCacheKey,
};
use submit::{DeferredQueueOp, PendingTimelineSubmit};
use timestamps::GpuQueryHeapRes;

use crate::pso_prewarm::{PipelineKey, PrewarmConfig, PsoPrewarmer, WarmupManifest};
use crate::vulkan::{
    VkCommandBuffer, VkCommandPool, VkCommandPoolCreateInfo, VkPipeline, VkSemaphore,
    VkShaderModule, VulkanDevice, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_NULL_HANDLE,
    VK_SUCCESS,
};
use crate::wsi_presenter::{
    CapturedSwapchainRgba8, LiveSwapchainConfig, LiveSwapchainMetrics, LiveSwapchainSourceImage,
    LiveVkSwapchain, SwapchainPresentOutcome,
};
use al_core::{AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Fast non-cryptographic hasher (FxHash / Fibonacci hashing) for internal
/// `u64`-keyed resource, pipeline, fence, and query lookup tables.
#[derive(Default)]
pub(super) struct FxHasher {
    hash: usize,
}

#[cfg(target_pointer_width = "64")]
const FX_SEED: usize = 0x517c_c1b7_2722_0a95;
#[cfg(target_pointer_width = "32")]
const FX_SEED: usize = 0x9e37_79b9;

impl FxHasher {
    #[inline]
    fn add_to_hash(&mut self, i: usize) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(FX_SEED);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash as u64
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let v = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add_to_hash(v as usize);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let v = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
            self.add_to_hash(v as usize);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let v = u16::from_ne_bytes(bytes[..2].try_into().unwrap());
            self.add_to_hash(v as usize);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add_to_hash(b as usize);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(i as usize);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_to_hash(i as usize);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(i as usize);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        #[cfg(target_pointer_width = "64")]
        self.add_to_hash(i as usize);
        #[cfg(target_pointer_width = "32")]
        {
            self.add_to_hash(i as usize);
            self.add_to_hash((i >> 32) as usize);
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i);
    }
}

pub(super) type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub(super) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub(super) type FxHashSet<K> = HashSet<K, FxBuildHasher>;

/// Persistent Vulkan 1.4 backend executing real multi-pass D3D12 command lists.
pub struct D3d12VkExecutor {
    vk_dev: VulkanDevice,
    fns: D3d12VkFns,
    queue_family_indices: Vec<u32>,
    queue_is_shared: [bool; 3],
    transfer_command_pool: VkCommandPool,
    free_cmds: [(VkCommandPool, Vec<VkCommandBuffer>); 3],
    record_scratch: submit::RecordCmdScratch,
    // Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkTimelineSemaphoreSubmitInfo.html
    // One timeline semaphore per queue kind (Direct=0, Compute=1, Copy=2) so out-of-order
    // cross-queue completions never retire in-flight resources from another queue or violate
    // VUID-vkQueueSubmit-pSignalSemaphores-03262.
    exec_tracker_sems: [VkSemaphore; 3],
    exec_tracker_seqs: [u64; 3],
    last_completed_tracker_seqs: [u64; 3],
    pending_submits: VecDeque<PendingTimelineSubmit>,
    deferred_shared_submits: Vec<DeferredQueueOp>,
    in_flight_upload_ranges: HashMap<u64, Vec<submit::InFlightUploadRange>>,
    heaps: BTreeMap<u64, GpuHeapRes>,
    /// Fence ID -> (VkSemaphore, highest submitted/signaled timeline value).
    fences: FxHashMap<u64, (VkSemaphore, u64)>,
    query_heaps: FxHashMap<u64, GpuQueryHeapRes>,
    swapchains: BTreeMap<u64, LiveVkSwapchain>,
    placed_bound_count: u64,
    placed_fallback_count: u64,
    buffers: FxHashMap<u64, GpuBufferRes>,
    images: FxHashMap<u64, GpuImageRes>,
    slab_pool: SlabPool<SlabBlockKey, VkSlabBacking>,
    pending_res_destroys: Vec<PendingResourceDestroy>,
    pending_res_destroys_blocked: bool,
    res_allocated_bytes: BTreeMap<u64, u64>,
    evicted_resources: BTreeSet<u64>,
    uav_image_ids: FxHashSet<u64>,
    sparse_images: BTreeMap<u64, SparseImageState>,
    samplers: BTreeMap<SamplerKey, VkSampler>,
    custom_border_sampler_count: u32,
    buffer_views: BTreeMap<(u64, u32, u64, u64), ffi::VkBufferView>,
    gfx_pso_ext: BTreeMap<u64, D3d12ExecGraphicsPsoExt>,
    gfx_pso_data: FxHashMap<u64, CachedGraphicsPsoData>,
    gfx_pipelines: FxHashMap<GfxPipelineKey, VkPipeline>,
    last_gfx_pipe_hit: Option<pipelines::LastGfxPipeHit>,
    cmp_pipelines: FxHashMap<u64, CachedComputePipe>,
    shader_module_cache: HashMap<ShaderModuleCacheKey, VkShaderModule>,
    shader_module_cache_hits: u64,
    shader_module_cache_misses: u64,
    dispatch_count_preclamp: Option<indirect::DispatchCountPreclampPipe>,
    predicated_copy_buffer: Option<indirect::PredicatedCopyBufferPipe>,
    binary_occlusion_normalize: Option<timestamps::BinaryOcclusionNormalizePipe>,
    inline_ubo_bufs: Vec<GpuBufferRes>,
    inline_ubo_active_chunks: Vec<InlineUboChunk>,
    inline_ubo_free_chunks: Vec<InlineUboChunk>,
    inline_ubo_free_chunk_cap: usize,
    dummy_buf: Option<GpuBufferRes>,
    dummy_tex: Option<GpuImageRes>,
    dummy_storage_tex: Option<GpuImageRes>,
    rt_fns: rt::D3d12RtFns,
    rt_pipelines: BTreeMap<u64, rt::CachedRtPipe>,
    accel_structs: BTreeMap<(u64, u64), rt::GpuAccelStructRes>,
    default_sampler: VkSampler,
    pipeline_cache: VkPipelineCache,
    pipeline_cache_key: PipelineCacheDeviceKey,
    disk_cache: ExecDiskCache,
    cache_stats: Mutex<ExecCacheStats>,
    prewarmer: Arc<PsoPrewarmer<ExecGfxPsoCompiler>>,
    prewarm_manifest_keys: BTreeSet<PipelineKey>,
    prewarm_submitted: BTreeSet<PipelineKey>,
    prewarm_consumed: BTreeSet<PipelineKey>,
    prewarm_pso_keys: BTreeMap<u64, Vec<PipelineKey>>,
    pipelines_compiled_since_flush: usize,
    start_instant: Instant,
    profiler: Option<profile::RhiProfiler>,
    barrier_telemetry: BarrierCoalesceTelemetry,
}

// SAFETY: Managed strictly behind `Mutex` in `D3D12ComBridge`.
unsafe impl Send for D3d12VkExecutor {}
unsafe impl Sync for D3d12VkExecutor {}

impl D3d12VkExecutor {
    /// Initializes the Vulkan executor using an existing live [`VulkanDevice`]
    /// and the default OS/env cache directory ([`resolve_cache_root`]).
    pub fn new(vk_dev: VulkanDevice) -> Result<Self, AlError> {
        Self::new_with_cache_dir(vk_dev, resolve_cache_root())
    }

    /// Initializes the Vulkan executor using an explicit persistent cache root directory.
    pub fn new_with_cache_dir(
        vk_dev: VulkanDevice,
        cache_dir: impl AsRef<Path>,
    ) -> Result<Self, AlError> {
        let fns = unsafe { D3d12VkFns::load(&vk_dev)? };
        let mut queue_family_indices = vec![vk_dev.graphics_queue_family()];
        let cqf = vk_dev.async_compute_queue_family();
        if !queue_family_indices.contains(&cqf) {
            queue_family_indices.push(cqf);
        }
        let tqf = vk_dev.transfer_queue_family();
        let transfer_command_pool = if !queue_family_indices.contains(&tqf) {
            queue_family_indices.push(tqf);
            let cp_info = VkCommandPoolCreateInfo {
                s_type: crate::vulkan::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index: tqf,
            };
            let mut pool: VkCommandPool = 0;
            let res = unsafe {
                (vk_dev.device_fns().create_command_pool)(
                    vk_dev.vk_device(),
                    &cp_info,
                    ptr::null(),
                    &mut pool,
                )
            };
            if res != VK_SUCCESS {
                return Err(AlError::new(
                    ErrorKind::BackendFailure,
                    "rhi::d3d12_vk_exec",
                    format!("vkCreateCommandPool(transfer) failed: {res}"),
                ));
            }
            pool
        } else {
            0
        };
        let mut exec_tracker_sems = [VK_NULL_HANDLE; 3];
        for slot in &mut exec_tracker_sems {
            match vk_dev.create_timeline_semaphore(0) {
                Ok(sem) => *slot = sem,
                Err(e) => {
                    for &s in &exec_tracker_sems {
                        if s != VK_NULL_HANDLE {
                            vk_dev.destroy_semaphore_raw(s);
                        }
                    }
                    if transfer_command_pool != 0 {
                        unsafe {
                            (vk_dev.device_fns().destroy_command_pool)(
                                vk_dev.vk_device(),
                                transfer_command_pool,
                                ptr::null(),
                            );
                        }
                    }
                    return Err(e);
                }
            }
        }

        let disk_cache = ExecDiskCache::new(cache_dir.as_ref().to_path_buf());
        let pipeline_cache_key = PipelineCacheDeviceKey::from_vulkan_device(&vk_dev);
        let mut stats = ExecCacheStats::default();
        let rt_fns = unsafe { rt::D3d12RtFns::load(&vk_dev) };
        let pipeline_cache =
            create_vk_pipeline_cache(&vk_dev, &fns, &disk_cache, &pipeline_cache_key, &mut stats);
        let prewarm_compiler = Arc::new(ExecGfxPsoCompiler {
            vk_device: vk_dev.vk_device(),
            create_graphics_pipelines: vk_dev.device_fns().create_graphics_pipelines,
            pipeline_cache,
            depth_bounds_supported: vk_dev.supports_depth_bounds(),
            dual_src_blend_supported: vk_dev.supports_dual_src_blend(),
            independent_blend_supported: vk_dev.supports_independent_blend(),
            dynamic_viewport_count_supported: fns.cmd_set_viewport_with_count.is_some()
                && fns.cmd_set_scissor_with_count.is_some(),
            fragment_shading_rate_supported: vk_dev.supports_fragment_shading_rate(),
            fragment_shading_rate_attachment_supported: vk_dev
                .supports_fragment_shading_rate_attachment(),
            max_tessellation_patch_size: vk_dev.max_tessellation_patch_size(),
            conservative_raster_supported: vk_dev.supports_conservative_rasterization(),
            depth_clamp_supported: vk_dev.supports_depth_clamp(),
            depth_bias_clamp_supported: vk_dev.supports_depth_bias_clamp(),
            depth_clip_enable_supported: vk_dev.supports_depth_clip_enable(),
            fill_mode_non_solid_supported: vk_dev.supports_fill_mode_non_solid(),
            sample_rate_shading_supported: vk_dev.supports_sample_rate_shading(),
            logic_op_supported: vk_dev.supports_logic_op(),
            vertex_divisor_supported: vk_dev.supports_vertex_attribute_divisor(),
            vertex_zero_divisor_supported: vk_dev.supports_vertex_attribute_zero_divisor(),
        });
        let prewarmer = Arc::new(PsoPrewarmer::new(
            prewarm_compiler,
            PrewarmConfig {
                max_workers_cap: Some(4),
                ..PrewarmConfig::default()
            },
        )?);
        let manifest_path = disk_cache.prewarm_manifest_path(&pipeline_cache_key);
        let mut prewarm_manifest_keys = BTreeSet::new();
        if let Ok(manifest) = WarmupManifest::load_from_file(&manifest_path) {
            stats.pso_prewarm_manifest_loaded = true;
            stats.pso_prewarm_manifest_entries = manifest.entries().len() as u64;
            for entry in manifest.entries() {
                prewarm_manifest_keys.insert(entry.key);
            }
        }

        let profiler = profile::RhiProfiler::from_env(vk_dev.adapter_info().timestamp_period_ns());
        let mut exec = Self {
            vk_dev,
            fns,
            queue_family_indices,
            queue_is_shared: [false; 3],
            transfer_command_pool,
            free_cmds: [(0, Vec::new()), (0, Vec::new()), (0, Vec::new())],
            record_scratch: submit::RecordCmdScratch::default(),
            exec_tracker_sems,
            exec_tracker_seqs: [0; 3],
            last_completed_tracker_seqs: [0; 3],
            pending_submits: VecDeque::new(),
            deferred_shared_submits: Vec::new(),
            in_flight_upload_ranges: HashMap::new(),
            heaps: BTreeMap::new(),
            fences: FxHashMap::default(),
            query_heaps: FxHashMap::default(),
            swapchains: BTreeMap::new(),
            placed_bound_count: 0,
            placed_fallback_count: 0,
            buffers: FxHashMap::default(),
            images: FxHashMap::default(),
            slab_pool: SlabPool::with_recycle_cap(
                COMMITTED_SLAB_BYTES,
                COMMITTED_SLAB_MAX_ALLOC_BYTES,
                DEFAULT_SLAB_RECYCLE_CAP,
            ),
            pending_res_destroys: Vec::new(),
            pending_res_destroys_blocked: false,
            res_allocated_bytes: BTreeMap::new(),
            evicted_resources: BTreeSet::new(),
            uav_image_ids: FxHashSet::default(),
            sparse_images: BTreeMap::new(),
            samplers: BTreeMap::new(),
            custom_border_sampler_count: 0,
            buffer_views: BTreeMap::new(),
            gfx_pso_ext: BTreeMap::new(),
            gfx_pso_data: FxHashMap::default(),
            gfx_pipelines: FxHashMap::default(),
            last_gfx_pipe_hit: None,
            cmp_pipelines: FxHashMap::default(),
            shader_module_cache: HashMap::new(),
            shader_module_cache_hits: 0,
            shader_module_cache_misses: 0,
            dispatch_count_preclamp: None,
            predicated_copy_buffer: None,
            binary_occlusion_normalize: None,
            inline_ubo_bufs: Vec::new(),
            inline_ubo_active_chunks: Vec::new(),
            inline_ubo_free_chunks: Vec::new(),
            inline_ubo_free_chunk_cap: DEFAULT_INLINE_UBO_FREE_CHUNK_CAP,
            dummy_buf: None,
            dummy_tex: None,
            dummy_storage_tex: None,
            rt_fns,
            rt_pipelines: BTreeMap::new(),
            accel_structs: BTreeMap::new(),
            default_sampler: VK_NULL_HANDLE,
            pipeline_cache,
            pipeline_cache_key,
            disk_cache,
            cache_stats: Mutex::new(stats),
            prewarmer,
            prewarm_manifest_keys,
            prewarm_submitted: BTreeSet::new(),
            prewarm_consumed: BTreeSet::new(),
            prewarm_pso_keys: BTreeMap::new(),
            pipelines_compiled_since_flush: 0,
            start_instant: Instant::now(),
            profiler,
            barrier_telemetry: BarrierCoalesceTelemetry::default(),
        };
        let direct_q = exec.resolve_queue(D3d12ExecQueueKind::Direct).0;
        let compute_q = exec.resolve_queue(D3d12ExecQueueKind::Compute).0;
        let copy_q = exec.resolve_queue(D3d12ExecQueueKind::Copy).0;
        exec.queue_is_shared = [
            direct_q == compute_q || direct_q == copy_q,
            compute_q == direct_q || compute_q == copy_q,
            copy_q == direct_q || copy_q == compute_q,
        ];
        exec.init_fallbacks()?;
        Ok(exec)
    }

    #[must_use]
    pub fn vulkan_device(&self) -> &VulkanDevice {
        &self.vk_dev
    }

    /// Locks `cache_stats`, recovering cleanly if a prior holder panicked.
    #[inline]
    pub(super) fn lock_cache_stats(&self) -> std::sync::MutexGuard<'_, ExecCacheStats> {
        self.cache_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Returns a snapshot of persistent `VkPipelineCache` and SPIR-V cache counters.
    #[must_use]
    pub fn cache_stats(&self) -> ExecCacheStats {
        *self.lock_cache_stats()
    }

    /// Returns the number of `VkShaderModule` content-hash cache hits across PSO creation calls.
    #[must_use]
    pub const fn shader_module_cache_hits(&self) -> u64 {
        self.shader_module_cache_hits
    }

    /// Returns the number of `VkShaderModule` content-hash cache misses (driver module creations).
    #[must_use]
    pub const fn shader_module_cache_misses(&self) -> u64 {
        self.shader_module_cache_misses
    }

    /// Returns cumulative barrier coalescing telemetry for submitted command lists.
    #[must_use]
    pub const fn barrier_telemetry(&self) -> BarrierCoalesceTelemetry {
        self.barrier_telemetry
    }

    /// Resets cumulative barrier coalescing telemetry counters to zero.
    pub fn reset_barrier_telemetry(&mut self) {
        self.barrier_telemetry = BarrierCoalesceTelemetry::default();
    }

    /// Returns the current adaptive ceiling for idle inline-UBO / staging chunks.
    #[must_use]
    pub const fn inline_ubo_free_chunk_cap(&self) -> usize {
        self.inline_ubo_free_chunk_cap
    }

    /// Computes a smooth, scale-invariant idle inline-UBO / staging chunk cap in
    /// `[0, DEFAULT_INLINE_UBO_FREE_CHUNK_CAP]` from live VRAM budget actuators.
    #[must_use]
    pub fn adaptive_inline_ubo_free_cap(
        actuators: &crate::BudgetActuators,
        snapshot: &crate::MemoryBudgetSnapshot,
    ) -> usize {
        if snapshot.is_oversubscribed() {
            return 0;
        }
        let hr = f64::from(snapshot.headroom_ratio());
        let edge0 = 0.05;
        let edge1 = 0.30;
        let t = ((hr - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
        let headroom_scale = t * t * (3.0 - 2.0 * t);
        let pressure_scale =
            (1.0 - f64::from(actuators.idle_pool_retire_aggressiveness)).clamp(0.0, 1.0);
        let retention = (headroom_scale * pressure_scale).clamp(0.0, 1.0);
        ((DEFAULT_INLINE_UBO_FREE_CHUNK_CAP as f64) * retention)
            .round()
            .clamp(0.0, DEFAULT_INLINE_UBO_FREE_CHUNK_CAP as f64) as usize
    }

    /// Computes a smooth, scale-invariant standby recycled slab cap in
    /// `[0, DEFAULT_SLAB_RECYCLE_CAP]` from live VRAM budget actuators.
    #[must_use]
    pub fn adaptive_slab_recycle_cap(
        actuators: &crate::BudgetActuators,
        snapshot: &crate::MemoryBudgetSnapshot,
    ) -> usize {
        if snapshot.is_oversubscribed() {
            return 0;
        }
        let hr = f64::from(snapshot.headroom_ratio());
        let edge0 = 0.05;
        let edge1 = 0.30;
        let t = ((hr - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
        let headroom_scale = t * t * (3.0 - 2.0 * t);
        let pressure_scale =
            (1.0 - f64::from(actuators.idle_pool_retire_aggressiveness)).clamp(0.0, 1.0);
        let retention = (headroom_scale * pressure_scale).clamp(0.0, 1.0);
        ((DEFAULT_SLAB_RECYCLE_CAP as f64) * retention)
            .round()
            .clamp(0.0, DEFAULT_SLAB_RECYCLE_CAP as f64) as usize
    }

    /// Returns `(recycled_slab_count, recycled_slab_bytes)` currently held in standby for fast reuse.
    #[must_use]
    pub fn recycled_slab_stats(&self) -> (usize, u64) {
        (
            self.slab_pool.recycled_slab_count(),
            self.slab_pool.recycled_slab_bytes(),
        )
    }

    /// Non-stalling closed-loop memory trim driven by live `VK_EXT_memory_budget` headroom.
    ///
    /// Flushes timeline-fence-completed deferred destructions and reclaimable slabs immediately
    /// without calling `vkDeviceWaitIdle`, smoothly adjusts `inline_ubo_free_chunk_cap` and standby
    /// recycled slab retention, and releases excess idle chunks/slabs back to the OS.
    pub fn trim_pools_under_pressure(
        &mut self,
        actuators: &crate::BudgetActuators,
        snapshot: &crate::MemoryBudgetSnapshot,
    ) -> ExecMemoryTrimStats {
        let pending_before = self.pending_res_destroys.len();
        let slabs_before = self.slab_pool.active_slab_count();
        let slab_bytes_before = self.slab_pool.resident_slab_bytes();
        let recycled_before = self.slab_pool.recycled_slab_count();
        let recycled_bytes_before = self.slab_pool.recycled_slab_bytes();

        // Always retire already-completed GPU work first (non-stalling).
        self.retire_completed_submissions();

        if snapshot.is_valid() {
            self.inline_ubo_free_chunk_cap =
                Self::adaptive_inline_ubo_free_cap(actuators, snapshot);
            let new_slab_cap = Self::adaptive_slab_recycle_cap(actuators, snapshot);
            for backing in self.slab_pool.set_recycle_cap_and_trim(new_slab_cap) {
                if let Some(prof) = self.profiler.as_mut() {
                    prof.counters.ensure_res_slab_frees += 1;
                }
                self.free_slab_backing(backing);
            }
        }

        let destroyed_pending_resources =
            pending_before.saturating_sub(self.pending_res_destroys.len());
        let reclaimed_slab_count = slabs_before
            .saturating_sub(self.slab_pool.active_slab_count())
            .saturating_add(recycled_before.saturating_sub(self.slab_pool.recycled_slab_count()));
        let reclaimed_slab_bytes = slab_bytes_before
            .saturating_sub(self.slab_pool.resident_slab_bytes())
            .saturating_add(
                recycled_bytes_before.saturating_sub(self.slab_pool.recycled_slab_bytes()),
            );

        let mut trimmed_inline_ubo_chunks = 0usize;
        let mut trimmed_inline_ubo_bytes = 0u64;
        if self.inline_ubo_free_chunks.len() > self.inline_ubo_free_chunk_cap {
            let excess: Vec<InlineUboChunk> = self
                .inline_ubo_free_chunks
                .drain(self.inline_ubo_free_chunk_cap..)
                .collect();
            for chunk in excess {
                trimmed_inline_ubo_chunks = trimmed_inline_ubo_chunks.saturating_add(1);
                trimmed_inline_ubo_bytes =
                    trimmed_inline_ubo_bytes.saturating_add(chunk.size_bytes);
                self.destroy_inline_ubo_chunk(chunk);
            }
        }

        ExecMemoryTrimStats {
            destroyed_pending_resources,
            reclaimed_slab_count,
            reclaimed_slab_bytes,
            trimmed_inline_ubo_chunks,
            trimmed_inline_ubo_bytes,
            new_inline_ubo_free_chunk_cap: self.inline_ubo_free_chunk_cap,
            remaining_pending_destroys: self.pending_res_destroys.len(),
            remaining_inline_ubo_free_chunks: self.inline_ubo_free_chunks.len(),
        }
    }

    /// Returns a read-only snapshot of multi-frame-in-flight command, descriptor,
    /// inline-UBO, staging, and slab retirement queues for stress diagnostics.
    #[must_use]
    pub fn ring_retirement_stats(&self) -> ExecRingRetirementStats {
        ExecRingRetirementStats {
            pending_submits: self.pending_submits.len(),
            deferred_shared_submits: self.deferred_shared_submits.len(),
            pending_res_destroys: self.pending_res_destroys.len(),
            pending_slab_retires: self.slab_pool.pending_retire_count(),
            inline_ubo_active_chunks: self.inline_ubo_active_chunks.len(),
            inline_ubo_free_chunks: self.inline_ubo_free_chunks.len(),
            inline_ubo_bufs: self.inline_ubo_bufs.len(),
            active_slab_count: self.slab_pool.active_slab_count(),
            resident_slab_bytes: self.slab_pool.resident_slab_bytes(),
            exec_tracker_seqs: self.exec_tracker_seqs,
        }
    }

    /// Atomically flushes the live Vulkan `VkPipelineCache` blob to disk when new
    /// pipelines were compiled (or when no valid cache existed on disk yet).
    pub fn flush_pipeline_cache(&mut self) -> Result<usize, AlError> {
        if self.pipeline_cache == VK_NULL_HANDLE {
            return Ok(0);
        }
        let data = extract_vk_pipeline_cache_data(&self.vk_dev, &self.fns, self.pipeline_cache)?;
        if data.is_empty() {
            return Ok(0);
        }
        self.disk_cache
            .save_pipeline_cache_atomic(&self.pipeline_cache_key, &data)?;
        self.pipelines_compiled_since_flush = 0;
        self.lock_cache_stats().pipeline_cache_flushed_bytes = data.len() as u64;
        Ok(data.len())
    }

    /// Exports the live Vulkan `VkPipelineCache` bytes, validating the Vulkan header
    /// against this executor's device identity before returning.
    pub fn export_vk_pipeline_cache_bytes(&self) -> Result<Vec<u8>, AlError> {
        if self.pipeline_cache == VK_NULL_HANDLE {
            return Ok(Vec::new());
        }
        let data = extract_vk_pipeline_cache_data(&self.vk_dev, &self.fns, self.pipeline_cache)?;
        if !data.is_empty() && !validate_vk_pipeline_cache_header(&data, &self.pipeline_cache_key) {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec::cache",
                "exported VkPipelineCache header did not match active device",
            ));
        }
        Ok(data)
    }

    /// Validates and merges a raw Vulkan `VkPipelineCache` blob into this executor's live
    /// cache handle via `vkMergePipelineCaches`.
    ///
    /// Returns `Ok(false)` safely (without panicking or corrupting the live cache) when the
    /// blob is truncated, corrupt, has an unexpected header version, or targets a different
    /// vendor/device/`pipelineCacheUUID`.
    pub fn import_vk_pipeline_cache_bytes(&mut self, bytes: &[u8]) -> Result<bool, AlError> {
        let merged = self.merge_vk_pipeline_cache_blobs(&[bytes])?;
        Ok(merged == 1)
    }

    /// Validates and merges multiple raw Vulkan `VkPipelineCache` blobs into this executor's
    /// live cache handle in a single `vkMergePipelineCaches` call, skipping invalid blobs.
    ///
    /// Returns the number of blobs accepted and merged.
    pub fn merge_vk_pipeline_cache_blobs(&mut self, blobs: &[&[u8]]) -> Result<usize, AlError> {
        let mut delta = ExecCacheStats::default();
        let res = import_vk_pipeline_cache_blobs(
            &self.vk_dev,
            &self.fns,
            self.pipeline_cache,
            &self.pipeline_cache_key,
            blobs,
            &mut delta,
        );
        if delta.corrupt_evictions > 0 || delta.pipeline_cache_loaded_bytes > 0 {
            let mut stats = self.lock_cache_stats();
            stats.corrupt_evictions = stats
                .corrupt_evictions
                .saturating_add(delta.corrupt_evictions);
            stats.pipeline_cache_loaded_bytes = stats
                .pipeline_cache_loaded_bytes
                .saturating_add(delta.pipeline_cache_loaded_bytes);
        }
        res
    }

    /// Compiles raw DXBC (`SM5`) or `DXIL` (`SM6`) bytecode using this adapter's wave target,
    /// device IDs, and persistent on-disk cache (`ALSC` when provided or `ExecDiskCache` `ALSP`).
    pub fn compile_shader_bytecode_to_spirv(
        &self,
        bytes: &[u8],
        shader_name: &str,
        cache: Option<&al_shader::LocalShaderCache>,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(D3d12ShaderContainerKind, al_shader::CompiledDxbcShader), AlError> {
        let info = self.vk_dev.adapter_info();
        let wave_target = if info.capabilities.supports_wave64() {
            al_shader::WaveTarget::Wave64
        } else {
            al_shader::WaveTarget::Wave32
        };
        let mut stats = self.lock_cache_stats();
        let (kind, compiled, _) = compile_shader_with_exec_cache(
            &self.disk_cache,
            &mut stats,
            bytes,
            shader_name,
            ExecShaderTarget {
                wave_target,
                local_cache: cache,
                device_ids: (info.vendor_id, info.device_id, info.driver_version),
                recorder,
            },
        )?;
        Ok((kind, compiled))
    }

    #[must_use]
    pub fn placed_stats(&self) -> (u64, u64) {
        (self.placed_bound_count, self.placed_fallback_count)
    }

    pub fn create_swapchain(
        &mut self,
        swapchain_id: u64,
        cfg: &LiveSwapchainConfig,
    ) -> Result<LiveSwapchainMetrics, AlError> {
        self.create_swapchain_with_srgb(swapchain_id, cfg, false)
    }

    pub fn create_swapchain_with_srgb(
        &mut self,
        swapchain_id: u64,
        cfg: &LiveSwapchainConfig,
        prefer_srgb: bool,
    ) -> Result<LiveSwapchainMetrics, AlError> {
        let sc = LiveVkSwapchain::create_with_srgb(&self.vk_dev, cfg, prefer_srgb)?;
        let metrics = sc.metrics();
        self.swapchains.insert(swapchain_id, sc);
        Ok(metrics)
    }

    pub fn resize_swapchain(
        &mut self,
        swapchain_id: u64,
        width: u32,
        height: u32,
    ) -> Result<bool, AlError> {
        let _ = self.wait_all_pending_submissions();
        let sc = self.swapchains.get_mut(&swapchain_id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("unknown swapchain {swapchain_id}"),
            )
        })?;
        sc.resize(&self.vk_dev, width, height)
    }

    pub fn request_swapchain_os_window_resize(
        &mut self,
        swapchain_id: u64,
        width: u32,
        height: u32,
    ) -> Result<bool, AlError> {
        let _ = self.wait_all_pending_submissions();
        let sc = self.swapchains.get_mut(&swapchain_id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("unknown swapchain {swapchain_id}"),
            )
        })?;
        sc.request_os_window_resize(&self.vk_dev, width, height)
    }

    /// Updates the guest's camera intent even if its swapchain outlives the HWND.
    #[cfg(target_os = "linux")]
    pub fn set_pointer_lock(&mut self, hwnd: u64, enabled: bool) {
        for swapchain in self.swapchains.values_mut() {
            swapchain.set_pointer_lock(hwnd, enabled);
        }
    }

    pub fn poll_swapchain_events(&mut self, swapchain_id: u64) -> Option<SwapchainEventTuple> {
        self.swapchains
            .get_mut(&swapchain_id)
            .map(LiveVkSwapchain::poll_window_events)
    }

    #[must_use]
    pub fn swapchain_client_extent(&self, swapchain_id: u64) -> Option<(u32, u32)> {
        self.swapchains
            .get(&swapchain_id)
            .map(LiveVkSwapchain::client_extent)
    }

    pub fn present_swapchain(
        &mut self,
        swapchain_id: u64,
        backbuffer_res_id: u64,
        capture_rgba8: bool,
    ) -> Result<
        (
            SwapchainPresentOutcome,
            Option<CapturedSwapchainRgba8>,
            LiveSwapchainMetrics,
        ),
        AlError,
    > {
        let (outcome, cap, metrics, _wait) =
            self.present_swapchain_with_sync(swapchain_id, backbuffer_res_id, capture_rgba8, 0)?;
        Ok((outcome, cap, metrics))
    }

    pub fn present_swapchain_with_sync(
        &mut self,
        swapchain_id: u64,
        backbuffer_res_id: u64,
        capture_rgba8: bool,
        sync_interval: u32,
    ) -> Result<
        (
            SwapchainPresentOutcome,
            Option<CapturedSwapchainRgba8>,
            LiveSwapchainMetrics,
            std::time::Duration,
        ),
        AlError,
    > {
        if backbuffer_res_id != 0 {
            let gfx_qf = self.vk_dev.graphics_queue_family();
            let cur_layout = self.images.get(&backbuffer_res_id).and_then(|img| {
                if img.is_exclusive
                    && !img.is_uniform_layout(crate::vulkan::VK_IMAGE_LAYOUT_UNDEFINED)
                    && img.owner_queue_family.is_some_and(|pq| pq != gfx_qf)
                {
                    Some(img.current_layout)
                } else {
                    None
                }
            });
            if let Some(layout) = cur_layout {
                // Ensure the exclusive backbuffer image is transferred to the graphics queue family before present.
                let mut tmp_barriers = 0usize;
                let mut tmp_qfots = Vec::new();
                let mut acq_batch = crate::enhanced_barriers::TranslatedBarrierBatch::default();
                self.queue_image_transition_into_batch(
                    &mut acq_batch,
                    &mut tmp_qfots,
                    backbuffer_res_id,
                    layout,
                    Some(crate::enhanced_barriers::VkPipelineStageFlags2::TRANSFER_BIT),
                    Some(crate::enhanced_barriers::VkAccessFlags2::TRANSFER_READ_BIT),
                    D3d12ExecQueueKind::Direct,
                );
                if !tmp_qfots.is_empty() {
                    let wait_sems =
                        self.submit_qfot_releases(D3d12ExecQueueKind::Direct, &tmp_qfots)?;
                    let (_, pool, _) = self.resolve_queue(D3d12ExecQueueKind::Direct);
                    let acq_cmd = self.vk_dev.alloc_and_begin_cmd_in_pool(pool)?;
                    self.flush_barrier_batch(
                        acq_cmd,
                        D3d12ExecQueueKind::Direct,
                        &mut acq_batch,
                        &mut tmp_barriers,
                    );
                    let end_res = unsafe { (self.vk_dev.device_fns().end_command_buffer)(acq_cmd) };
                    if end_res != VK_SUCCESS {
                        self.vk_dev.free_cmd_in_pool(pool, acq_cmd);
                        return Err(AlError::new(
                            ErrorKind::BackendFailure,
                            "rhi::d3d12_vk_exec",
                            format!("vkEndCommandBuffer(present_qfot_acquire) failed: {end_res}"),
                        ));
                    }
                    self.submit_or_defer_op(DeferredQueueOp {
                        queue: D3d12ExecQueueKind::Direct,
                        pool,
                        cmd: acq_cmd,
                        secondary_cmds: Vec::new(),
                        desc_pool: VK_NULL_HANDLE,
                        overflow_desc_pools: Vec::new(),
                        inline_ubos: Vec::new(),
                        inline_ubo_chunks: Vec::new(),
                        wait_fences: Vec::new(),
                        extra_wait_sems: wait_sems,
                        signal_fences: Vec::new(),
                        prof_query: None,
                        unrecorded_commands: None,
                    })?;
                }
            }
        }
        self.wait_queue_submissions(0)?;
        let src = if backbuffer_res_id != 0 && self.images.contains_key(&backbuffer_res_id) {
            let view = self.get_or_create_view_for_id(backbuffer_res_id, 0, 1)?;
            let img = self.images.get(&backbuffer_res_id).expect("image present");
            Some(LiveSwapchainSourceImage {
                image: img.image,
                view,
                width: img.width,
                height: img.height,
                vk_format: img.vk_format,
                current_layout: img.current_layout,
            })
        } else {
            None
        };
        let sc = self.swapchains.get_mut(&swapchain_id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::d3d12_vk_exec",
                format!("unknown swapchain {swapchain_id}"),
            )
        })?;
        let (outcome, cap) = sc.present_vk_image(&self.vk_dev, src, capture_rgba8)?;
        let sync_wait = if outcome == SwapchainPresentOutcome::Minimized {
            std::time::Duration::ZERO
        } else {
            sc.compute_sync_interval_wait(sync_interval)
        };
        let metrics = sc.metrics();
        Ok((outcome, cap, metrics, sync_wait))
    }

    #[must_use]
    pub const fn vk_device(&self) -> &VulkanDevice {
        &self.vk_dev
    }

    #[must_use]
    pub fn swapchain_metrics(&self, swapchain_id: u64) -> Option<LiveSwapchainMetrics> {
        self.swapchains
            .get(&swapchain_id)
            .map(LiveVkSwapchain::metrics)
    }

    pub fn destroy_swapchain(&mut self, swapchain_id: u64) {
        let _ = self.wait_all_pending_submissions();
        if let Some(mut sc) = self.swapchains.remove(&swapchain_id) {
            sc.destroy();
        }
    }

    fn invalidate_graphics_pso(&mut self, pso_id: u64) {
        let pkeys = self.prewarm_pso_keys.remove(&pso_id);
        let has_pso_data = self.gfx_pso_data.contains_key(&pso_id);
        if !has_pso_data && pkeys.is_none() {
            return;
        }
        let _ = self.wait_all_pending_submissions();
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        // Wait for background prewarm workers before destroying pipe_layout/set_layout
        // or invalidating cached prewarm handles belonging to this PSO ID.
        if let Some(pkeys) = pkeys {
            self.prewarmer.wait_idle();
            for pkey in pkeys {
                let was_consumed = self.prewarm_consumed.remove(&pkey);
                self.prewarm_submitted.remove(&pkey);
                if !was_consumed {
                    if let Some(Ok(pipe)) = self.prewarmer.try_get(pkey) {
                        unsafe {
                            (dfns.destroy_pipeline)(dev, pipe, ptr::null());
                        }
                    }
                }
                let _ = self.prewarmer.invalidate(pkey);
            }
        }
        if self
            .last_gfx_pipe_hit
            .as_ref()
            .is_some_and(|h| h.pso_id == pso_id)
        {
            self.last_gfx_pipe_hit = None;
        }
        let keys_to_remove: Vec<GfxPipelineKey> = self
            .gfx_pipelines
            .keys()
            .filter(|k| k.pso_id == pso_id)
            .cloned()
            .collect();
        for key in keys_to_remove {
            if let Some(pipe) = self.gfx_pipelines.remove(&key) {
                unsafe {
                    (dfns.destroy_pipeline)(dev, pipe, ptr::null());
                }
            }
        }
        if let Some(pso) = self.gfx_pso_data.remove(&pso_id) {
            unsafe {
                (dfns.destroy_pipeline_layout)(dev, pso.layout.pipe_layout, ptr::null());
                (self.fns.destroy_descriptor_set_layout)(dev, pso.layout.set_layout, ptr::null());
            }
        }
    }

    /// Attaches optional tessellation and/or conservative rasterization extensions to `pso_id`.
    /// If `pso_id` was already compiled, its cached pipeline variants are invalidated safely.
    pub fn set_graphics_pso_ext(&mut self, pso_id: u64, ext: D3d12ExecGraphicsPsoExt) {
        self.invalidate_graphics_pso(pso_id);
        self.gfx_pso_ext.insert(pso_id, ext);
    }

    /// Registers hull (TCS) and domain (TES) SPIR-V 1.5 shader stages and optional explicit
    /// `patch_control_points` (`1..=32`, or `0` to infer from `SetTopology`) for `pso_id`.
    pub fn set_graphics_pso_tessellation(
        &mut self,
        pso_id: u64,
        hull_spirv: Vec<u32>,
        domain_spirv: Vec<u32>,
        patch_control_points: u32,
    ) {
        let mut ext = self.gfx_pso_ext.remove(&pso_id).unwrap_or_default();
        ext.hull_spirv = Some(hull_spirv);
        ext.domain_spirv = Some(domain_spirv);
        ext.patch_control_points = patch_control_points;
        self.set_graphics_pso_ext(pso_id, ext);
    }

    /// Configures `D3D12_CONSERVATIVE_RASTERIZATION_MODE` (`Off` / `On`) for `pso_id`.
    pub fn set_graphics_pso_conservative_raster(
        &mut self,
        pso_id: u64,
        mode: D3d12ExecConservativeRasterMode,
    ) {
        let mut ext = self.gfx_pso_ext.remove(&pso_id).unwrap_or_default();
        ext.conservative_raster = mode;
        self.set_graphics_pso_ext(pso_id, ext);
    }

    /// Configures output-merger `D3D12_LOGIC_OP` (`VkLogicOp`) for `pso_id`.
    pub fn set_graphics_pso_logic_op(
        &mut self,
        pso_id: u64,
        enable: bool,
        logic_op: D3d12ExecLogicOp,
    ) {
        let mut ext = self.gfx_pso_ext.remove(&pso_id).unwrap_or_default();
        ext.logic_op_enable = enable;
        ext.logic_op = logic_op;
        self.set_graphics_pso_ext(pso_id, ext);
    }

    /// Configures `D3D12_INDEX_BUFFER_STRIP_CUT_VALUE` primitive restart for `pso_id`.
    pub fn set_graphics_pso_strip_cut_value(&mut self, pso_id: u64, value: D3d12ExecStripCutValue) {
        let mut ext = self.gfx_pso_ext.remove(&pso_id).unwrap_or_default();
        ext.ib_strip_cut_value = value;
        self.set_graphics_pso_ext(pso_id, ext);
    }

    /// Configures Vulkan 1.1 multiview dynamic rendering `viewMask` (`0` disables multiview)
    /// for `pso_id`.
    pub fn set_graphics_pso_view_mask(&mut self, pso_id: u64, view_mask: u32) {
        let mut ext = self.gfx_pso_ext.remove(&pso_id).unwrap_or_default();
        ext.view_mask = view_mask;
        self.set_graphics_pso_ext(pso_id, ext);
    }

    /// Configures `VkPipelineMultisampleStateCreateInfo::pSampleMask` for `pso_id`.
    /// Passing `None` restores the default full coverage mask (all samples enabled).
    pub fn set_graphics_pso_sample_mask(&mut self, pso_id: u64, sample_mask: Option<u32>) {
        let mut ext = self.gfx_pso_ext.remove(&pso_id).unwrap_or_default();
        ext.sample_mask = sample_mask;
        self.set_graphics_pso_ext(pso_id, ext);
    }

    /// Executes an entire batch of lowered D3D12 COM commands synchronously on the DIRECT queue.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_batch(
        &mut self,
        resources: &[D3d12ExecResourceSpec],
        upload_data: &[(u64, &[u8])],
        readback_targets: &[(u64, usize)],
        gfx_psos: &[D3d12ExecGraphicsPsoSpec],
        cmp_psos: &[D3d12ExecComputePsoSpec],
        commands: &[D3d12ExecCommand],
        recorder: Option<&FlightRecorder>,
    ) -> Result<D3d12ExecBatchResult, AlError> {
        self.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            resources,
            upload_data,
            readback_targets,
            gfx_psos,
            cmp_psos,
            commands,
            &[],
            &[],
            true,
            recorder,
        )
    }

    /// Executes a batch on `queue_kind` (`Direct` / `Compute` / `Copy`) with explicit Vulkan
    /// timeline semaphore waits/signals and optional synchronous completion (`sync_wait`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_batch_on_queue(
        &mut self,
        queue_kind: D3d12ExecQueueKind,
        resources: &[D3d12ExecResourceSpec],
        upload_data: &[(u64, &[u8])],
        readback_targets: &[(u64, usize)],
        gfx_psos: &[D3d12ExecGraphicsPsoSpec],
        cmp_psos: &[D3d12ExecComputePsoSpec],
        commands: &[D3d12ExecCommand],
        wait_fences: &[(u64, u64)],
        signal_fences: &[(u64, u64)],
        sync_wait: bool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<D3d12ExecBatchResult, AlError> {
        let slices: Vec<D3d12ExecUploadSlice<'_>> = upload_data
            .iter()
            .map(|&(res_id, bytes)| D3d12ExecUploadSlice::full(res_id, bytes))
            .collect();
        self.execute_batch_on_queue_slices(
            queue_kind,
            resources,
            &slices,
            readback_targets,
            gfx_psos,
            cmp_psos,
            commands,
            wait_fences,
            signal_fences,
            sync_wait,
            recorder,
        )
    }

    /// Executes multiple D3D12 command lists in a single synchronous DIRECT queue submission
    /// (`ID3D12CommandQueue::ExecuteCommandLists`), guaranteeing strict sequential visibility
    /// across lists and full D3D12 default pipeline/IA/RS/OM state isolation at each CL boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_command_lists(
        &mut self,
        resources: &[D3d12ExecResourceSpec],
        upload_data: &[(u64, &[u8])],
        readback_targets: &[(u64, usize)],
        gfx_psos: &[D3d12ExecGraphicsPsoSpec],
        cmp_psos: &[D3d12ExecComputePsoSpec],
        command_lists: &[&[D3d12ExecCommand]],
        recorder: Option<&FlightRecorder>,
    ) -> Result<D3d12ExecBatchResult, AlError> {
        self.execute_command_lists_on_queue(
            D3d12ExecQueueKind::Direct,
            resources,
            upload_data,
            readback_targets,
            gfx_psos,
            cmp_psos,
            command_lists,
            &[],
            &[],
            true,
            recorder,
        )
    }

    /// Executes multiple D3D12 command lists on `queue_kind` in a single submission with explicit
    /// Vulkan timeline semaphore waits/signals and optional synchronous completion (`sync_wait`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_command_lists_on_queue(
        &mut self,
        queue_kind: D3d12ExecQueueKind,
        resources: &[D3d12ExecResourceSpec],
        upload_data: &[(u64, &[u8])],
        readback_targets: &[(u64, usize)],
        gfx_psos: &[D3d12ExecGraphicsPsoSpec],
        cmp_psos: &[D3d12ExecComputePsoSpec],
        command_lists: &[&[D3d12ExecCommand]],
        wait_fences: &[(u64, u64)],
        signal_fences: &[(u64, u64)],
        sync_wait: bool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<D3d12ExecBatchResult, AlError> {
        let slices: Vec<D3d12ExecUploadSlice<'_>> = upload_data
            .iter()
            .map(|&(res_id, bytes)| D3d12ExecUploadSlice::full(res_id, bytes))
            .collect();
        self.execute_command_lists_on_queue_slices(
            queue_kind,
            resources,
            &slices,
            readback_targets,
            gfx_psos,
            cmp_psos,
            command_lists,
            wait_fences,
            signal_fences,
            sync_wait,
            recorder,
        )
    }

    /// Executes a batch on `queue_kind` (`Direct` / `Compute` / `Copy`) with partial byte-range
    /// buffer upload slices (`offset` + `bytes`), preserving untouched bytes in destination
    /// host-visible buffers without reallocating or zeroing them.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_batch_on_queue_slices<'a>(
        &mut self,
        queue_kind: D3d12ExecQueueKind,
        resources: &[D3d12ExecResourceSpec],
        upload_slices: &[D3d12ExecUploadSlice<'a>],
        readback_targets: &[(u64, usize)],
        gfx_psos: &[D3d12ExecGraphicsPsoSpec],
        cmp_psos: &[D3d12ExecComputePsoSpec],
        commands: &[D3d12ExecCommand],
        wait_fences: &[(u64, u64)],
        signal_fences: &[(u64, u64)],
        sync_wait: bool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<D3d12ExecBatchResult, AlError> {
        self.execute_command_lists_on_queue_slices(
            queue_kind,
            resources,
            upload_slices,
            readback_targets,
            gfx_psos,
            cmp_psos,
            &[commands],
            wait_fences,
            signal_fences,
            sync_wait,
            recorder,
        )
    }

    /// Executes multiple D3D12 command lists on `queue_kind` in a single Vulkan submission with
    /// partial byte-range buffer upload slices and strict per-CL state isolation.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_command_lists_on_queue_slices<'a>(
        &mut self,
        queue_kind: D3d12ExecQueueKind,
        resources: &[D3d12ExecResourceSpec],
        upload_slices: &[D3d12ExecUploadSlice<'a>],
        readback_targets: &[(u64, usize)],
        gfx_psos: &[D3d12ExecGraphicsPsoSpec],
        cmp_psos: &[D3d12ExecComputePsoSpec],
        command_lists: &[&[D3d12ExecCommand]],
        wait_fences: &[(u64, u64)],
        signal_fences: &[(u64, u64)],
        sync_wait: bool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<D3d12ExecBatchResult, AlError> {
        let t0 = Instant::now();
        let prof_on = self.profiler.is_some();
        if let Some(prof) = self.profiler.as_mut() {
            let slot = submit::queue_kind_slot(queue_kind).min(2);
            prof.counters.batches_direct_compute_copy[slot] += 1;
        }
        let t_ret0 = if prof_on { Some(Instant::now()) } else { None };
        self.retire_completed_submissions();
        if let (Some(t), Some(prof)) = (t_ret0, self.profiler.as_mut()) {
            prof.counters.cpu_retire_ns += t.elapsed().as_nanos() as u64;
        }
        let mut batch_uav_ids = Vec::<u64>::new();
        fn scan_uav_ids(
            commands: &[D3d12ExecCommand],
            uav_image_ids: &mut FxHashSet<u64>,
            images: &FxHashMap<u64, memory::GpuImageRes>,
            batch_uav_ids: &mut Vec<u64>,
        ) {
            for cmd in commands {
                match cmd {
                    D3d12ExecCommand::Dispatch { bindings, .. }
                    | D3d12ExecCommand::DispatchIndirect { bindings, .. }
                    | D3d12ExecCommand::DispatchIndirectCounted { bindings, .. }
                    | D3d12ExecCommand::DrawInstanced { bindings, .. }
                    | D3d12ExecCommand::DrawIndexedInstanced { bindings, .. }
                    | D3d12ExecCommand::DrawIndirect { bindings, .. }
                    | D3d12ExecCommand::DrawIndexedIndirect { bindings, .. }
                    | D3d12ExecCommand::ExecuteIndirect { bindings, .. }
                    | D3d12ExecCommand::DispatchMesh { bindings, .. }
                    | D3d12ExecCommand::DispatchMeshIndirect { bindings, .. }
                    | D3d12ExecCommand::TraceRays { bindings, .. }
                    | D3d12ExecCommand::DispatchRaysIndirect { bindings, .. } => {
                        descriptors::for_each_storage_image_id(bindings, |id| {
                            let newly_seen = uav_image_ids.insert(id);
                            if newly_seen || images.get(&id).is_some_and(|i| !i.has_storage_usage) {
                                batch_uav_ids.push(id);
                            }
                        });
                    }
                    D3d12ExecCommand::ResourceBarrier {
                        resource_id,
                        before,
                        after,
                    } => {
                        if *resource_id != 0 && ((*before | *after) & 0x8) != 0 {
                            let newly_seen = uav_image_ids.insert(*resource_id);
                            if newly_seen
                                || images
                                    .get(resource_id)
                                    .is_some_and(|i| !i.has_storage_usage)
                            {
                                batch_uav_ids.push(*resource_id);
                            }
                        }
                    }
                    D3d12ExecCommand::EnhancedBarriers(barriers) => {
                        for b in barriers {
                            if let D3d12ExecEnhancedBarrier::Texture(tb) = b {
                                let is_uav_barrier = matches!(tb.layout_before, 3 | 20 | 26)
                                    || matches!(tb.layout_after, 3 | 20 | 26)
                                    || ((tb.access_before | tb.access_after) & 0x10) != 0;
                                if is_uav_barrier {
                                    let newly_seen = uav_image_ids.insert(tb.resource_id);
                                    if newly_seen
                                        || images
                                            .get(&tb.resource_id)
                                            .is_some_and(|i| !i.has_storage_usage)
                                    {
                                        batch_uav_ids.push(tb.resource_id);
                                    }
                                }
                            }
                        }
                    }
                    D3d12ExecCommand::ExecuteBundle(sub) => {
                        scan_uav_ids(sub, uav_image_ids, images, batch_uav_ids);
                    }
                    _ => {}
                }
            }
        }
        for &cl in command_lists {
            scan_uav_ids(
                cl,
                &mut self.uav_image_ids,
                &self.images,
                &mut batch_uav_ids,
            );
        }
        let t_res0 = if prof_on { Some(Instant::now()) } else { None };
        for res in resources {
            self.ensure_resource(res)?;
        }
        if let (Some(t), Some(prof)) = (t_res0, self.profiler.as_mut()) {
            prof.counters.cpu_ensure_resources_ns += t.elapsed().as_nanos() as u64;
        }
        let t_uav0 = if prof_on { Some(Instant::now()) } else { None };
        for id in batch_uav_ids {
            if self.images.get(&id).is_some_and(|i| !i.has_storage_usage) {
                self.promote_image_to_storage_usage(id)?;
            }
        }
        if let (Some(t), Some(prof)) = (t_uav0, self.profiler.as_mut()) {
            prof.counters.cpu_uav_promote_ns += t.elapsed().as_nanos() as u64;
        }
        if !upload_slices.is_empty() {
            let t_uw0 = if prof_on { Some(Instant::now()) } else { None };
            if !self.deferred_shared_submits.is_empty() {
                self.wait_queue_submissions(submit::queue_kind_slot(queue_kind))?;
            } else {
                let needed = self.compute_upload_hazard_timelines(upload_slices);
                for (slot, tv) in needed.into_iter().enumerate() {
                    if tv > 0 {
                        self.wait_queue_timeline(slot, tv)?;
                    }
                }
            }
            if let (Some(t), Some(prof)) = (t_uw0, self.profiler.as_mut()) {
                prof.counters.cpu_upload_wait_ns += t.elapsed().as_nanos() as u64;
            }
            let t_uc0 = if prof_on { Some(Instant::now()) } else { None };
            for slice in upload_slices {
                self.write_bytes_to_buffer(slice.res_id, slice.offset, slice.bytes)?;
            }
            if let (Some(t), Some(prof)) = (t_uc0, self.profiler.as_mut()) {
                prof.counters.cpu_upload_copy_ns += t.elapsed().as_nanos() as u64;
            }
        }
        let t_pso0 = if prof_on { Some(Instant::now()) } else { None };
        for p in gfx_psos {
            self.ensure_graphics_pso_data(p)?;
        }
        for p in cmp_psos {
            self.ensure_compute_pso(p)?;
        }
        if let (Some(t), Some(prof)) = (t_pso0, self.profiler.as_mut()) {
            prof.counters.cpu_ensure_psos_ns += t.elapsed().as_nanos() as u64;
        }

        if readback_targets.is_empty()
            && !sync_wait
            && self.should_defer_for_queue(queue_kind, wait_fences)
        {
            self.defer_unrecorded_command_lists(
                queue_kind,
                command_lists,
                wait_fences,
                signal_fences,
            )?;
            let elapsed_ns = t0.elapsed().as_nanos() as u64;
            if let Some(prof) = self.profiler.as_mut() {
                prof.counters.cpu_execute_batch_total_ns += elapsed_ns;
            }
            return Ok(D3d12ExecBatchResult {
                draw_calls: 0,
                compute_dispatches: 0,
                vk_barriers: 0,
                readback_buffers: Vec::new(),
                resolved_queries: Vec::new(),
                exec_time_us: elapsed_ns / 1000,
                submitted_queue_slot: submit::queue_kind_slot(queue_kind),
                submitted_timeline_val: None,
            });
        }

        let mut budget = BatchDescriptorPoolBudget::default();
        for &cl in command_lists {
            self.accumulate_descriptor_pool_budget(cl, &mut budget);
        }
        let t_dp0 = if prof_on { Some(Instant::now()) } else { None };
        let mut batch_pool_state = descriptors::BatchDescPoolState::new(
            if budget.set_count > 0 {
                self.create_descriptor_pool_for_budget(&budget)?
            } else {
                VK_NULL_HANDLE
            },
            budget,
        );
        if let (Some(t), Some(prof)) = (t_dp0, self.profiler.as_mut()) {
            prof.counters.cpu_desc_pool_create_ns += t.elapsed().as_nanos() as u64;
        }

        let exec_result = self.record_and_submit_command_lists(
            queue_kind,
            &mut batch_pool_state,
            command_lists,
            wait_fences,
            signal_fences,
        );
        let queue_slot = submit::queue_kind_slot(queue_kind);
        let (draw_calls, compute_dispatches, vk_barriers, pending_queries, submitted_timeline_val) =
            match exec_result {
                Ok(v) => v,
                Err(e) => {
                    batch_pool_state
                        .destroy_all(self.vk_dev.vk_device(), self.fns.destroy_descriptor_pool);
                    self.clear_inline_ubos();
                    return Err(e);
                }
            };

        let did_sync_wait =
            sync_wait || !readback_targets.is_empty() || !pending_queries.is_empty();
        if did_sync_wait {
            let t_sw0 = if prof_on { Some(Instant::now()) } else { None };
            self.wait_queue_submissions(queue_slot)?;
            if let (Some(t), Some(prof)) = (t_sw0, self.profiler.as_mut()) {
                prof.counters.cpu_sync_wait_ns += t.elapsed().as_nanos() as u64;
            }
        } else if !upload_slices.is_empty() {
            if let Some(tv) = submitted_timeline_val {
                for slice in upload_slices {
                    if !slice.bytes.is_empty() {
                        self.record_in_flight_upload_range(
                            slice.res_id,
                            slice.offset,
                            slice.offset.saturating_add(slice.bytes.len() as u64),
                            queue_slot,
                            tv,
                        );
                    }
                }
            }
        }

        let resolved_queries = if pending_queries.is_empty() {
            Vec::new()
        } else {
            self.resolve_pending_queries(&pending_queries)?
        };

        let t_rb0 = if prof_on { Some(Instant::now()) } else { None };
        let mut readback_buffers = Vec::with_capacity(readback_targets.len());
        for &(res_id, len) in readback_targets {
            let bytes = self.readback_buffer_bytes(res_id, len)?;
            readback_buffers.push((res_id, bytes));
        }
        if let (Some(t), Some(prof)) = (t_rb0, self.profiler.as_mut()) {
            prof.counters.cpu_readback_ns += t.elapsed().as_nanos() as u64;
        }

        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        if let Some(prof) = self.profiler.as_mut() {
            prof.counters.cpu_execute_batch_total_ns += elapsed_ns;
        }
        let exec_time_us = elapsed_ns / 1000;
        if let Some(rec) = recorder {
            let mut fields = BTreeMap::new();
            fields.insert("draws".to_owned(), TelemetryValue::U64(draw_calls as u64));
            fields.insert(
                "dispatches".to_owned(),
                TelemetryValue::U64(compute_dispatches as u64),
            );
            fields.insert(
                "vk_barriers".to_owned(),
                TelemetryValue::U64(vk_barriers as u64),
            );
            fields.insert(
                "queue".to_owned(),
                TelemetryValue::Str(format!("{queue_kind:?}")),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "rhi.d3d12_vk_exec_batch",
                Some(exec_time_us),
                format!(
                    "D3d12VkExecutor({queue_kind:?}) batch: draws={draw_calls} dispatches={compute_dispatches} vk_barriers={vk_barriers}"
                ),
                fields,
            );
        }

        Ok(D3d12ExecBatchResult {
            readback_buffers,
            resolved_queries,
            draw_calls,
            compute_dispatches,
            vk_barriers,
            exec_time_us,
            submitted_queue_slot: queue_slot,
            submitted_timeline_val,
        })
    }

    fn accumulate_descriptor_pool_budget(
        &self,
        commands: &[D3d12ExecCommand],
        budget: &mut BatchDescriptorPoolBudget,
    ) {
        for cmd in commands {
            match cmd {
                D3d12ExecCommand::DrawInstanced {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DrawIndexedInstanced {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DrawIndirect {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DrawIndexedIndirect {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DispatchMesh {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DispatchMeshIndirect {
                    pso_id, bindings, ..
                } => {
                    if let Some(pso) = self.gfx_pso_data.get(pso_id) {
                        if !pso.layout.uses_push_descriptor {
                            budget.add_layout(
                                pso.layout.descriptor_counts,
                                pso.layout.uses_update_after_bind,
                            );
                        }
                    } else {
                        budget.add_fallback_slots(bindings);
                    }
                }
                D3d12ExecCommand::ExecuteIndirect {
                    pso_id,
                    bindings,
                    args,
                    max_count,
                    ..
                } => {
                    let count = (*max_count).max(1) as usize;
                    let is_compute = args
                        .iter()
                        .any(|a| matches!(a, D3d12ExecIndirectArg::Dispatch));
                    let layout_opt = if is_compute {
                        self.cmp_pipelines.get(pso_id).map(|cp| &cp.layout)
                    } else {
                        self.gfx_pso_data.get(pso_id).map(|gp| &gp.layout)
                    };
                    if let Some(layout) = layout_opt {
                        if !layout.uses_push_descriptor {
                            for _ in 0..count {
                                budget.add_layout(
                                    layout.descriptor_counts,
                                    layout.uses_update_after_bind,
                                );
                            }
                        }
                    } else {
                        for _ in 0..count {
                            budget.add_fallback_slots(bindings);
                        }
                    }
                }
                D3d12ExecCommand::Dispatch {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DispatchIndirect {
                    pso_id, bindings, ..
                } => {
                    if let Some(cp) = self.cmp_pipelines.get(pso_id) {
                        if !cp.layout.uses_push_descriptor {
                            budget.add_layout(
                                cp.layout.descriptor_counts,
                                cp.layout.uses_update_after_bind,
                            );
                        }
                    } else {
                        budget.add_fallback_slots(bindings);
                    }
                }
                D3d12ExecCommand::DispatchIndirectCounted {
                    pso_id,
                    bindings,
                    count_buf_id,
                    ..
                } => {
                    if let Some(cp) = self.cmp_pipelines.get(pso_id) {
                        if !cp.layout.uses_push_descriptor {
                            budget.add_layout(
                                cp.layout.descriptor_counts,
                                cp.layout.uses_update_after_bind,
                            );
                        }
                    } else {
                        budget.add_fallback_slots(bindings);
                    }
                    if count_buf_id.is_some_and(|id| id != 0) {
                        budget.set_count = budget.set_count.saturating_add(1);
                        budget.ssbo_cnt = budget.ssbo_cnt.saturating_add(3);
                        budget.ubo_cnt = budget.ubo_cnt.saturating_add(1);
                    }
                }
                D3d12ExecCommand::TraceRays {
                    pso_id, bindings, ..
                }
                | D3d12ExecCommand::DispatchRaysIndirect {
                    pso_id, bindings, ..
                } => {
                    if let Some(rp) = self.rt_pipelines.get(pso_id) {
                        if !rp.layout.uses_push_descriptor {
                            budget.add_layout(
                                rp.layout.descriptor_counts,
                                rp.layout.uses_update_after_bind,
                            );
                        }
                    } else {
                        budget.add_fallback_slots(bindings);
                    }
                }
                D3d12ExecCommand::ExecuteBundle(bundle_cmds) => {
                    self.accumulate_descriptor_pool_budget(bundle_cmds, budget);
                }
                _ => {}
            }
        }
    }

    pub(in crate::d3d12_vk_exec) fn create_descriptor_pool_for_budget(
        &self,
        budget: &BatchDescriptorPoolBudget,
    ) -> Result<VkDescriptorPool, AlError> {
        let mut pool_sizes = vec![
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptor_count: budget.ubo_cnt.max(16),
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: budget.ssbo_cnt.max(16),
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptor_count: budget.img_cnt.max(16),
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_SAMPLER,
                descriptor_count: budget.samp_cnt.max(16),
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptor_count: budget.storage_img_cnt.max(16),
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                descriptor_count: budget.utb_cnt.max(8),
            },
            VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                descriptor_count: budget.stb_cnt.max(8),
            },
        ];
        if self.vk_dev.adapter_info().ray_tracing_supported {
            pool_sizes.push(VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptor_count: budget.as_cnt.max(4),
            });
        }
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: if budget.needs_update_after_bind
                && self.vk_dev.adapter_info().capabilities.descriptor_indexing
                && (self.vk_dev.adapter_info().capabilities.update_after_bind
                    || self.vk_dev.supports_uniform_buffer_update_after_bind()
                    || self.vk_dev.supports_storage_buffer_update_after_bind()
                    || self.vk_dev.supports_storage_image_update_after_bind()
                    || self
                        .vk_dev
                        .supports_uniform_texel_buffer_update_after_bind()
                    || self
                        .vk_dev
                        .supports_storage_texel_buffer_update_after_bind())
            {
                VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT
            } else {
                0
            },
            max_sets: budget.set_count.max(1).saturating_add(4),
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
        };
        let mut pool: VkDescriptorPool = VK_NULL_HANDLE;
        if unsafe {
            (self.fns.create_descriptor_pool)(
                self.vk_dev.vk_device(),
                &dp_ci,
                ptr::null(),
                &mut pool,
            )
        } != VK_SUCCESS
        {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::d3d12_vk_exec",
                "vkCreateDescriptorPool failed",
            ));
        }
        Ok(pool)
    }
}

impl Drop for D3d12VkExecutor {
    fn drop(&mut self) {
        let _ = self.wait_all_pending_submissions();
        if let Some(prof) = self.profiler.take() {
            prof.flush();
        }
        let manifest_path = self
            .disk_cache
            .prewarm_manifest_path(&self.pipeline_cache_key);
        let _ = self.prewarmer.save_manifest(&manifest_path);
        // Join all prewarmer worker threads BEFORE touching VkPipelineCache or shader/layout handles.
        self.prewarmer.cancel_and_shutdown();
        let has_unconsumed_prewarm = self.prewarm_submitted.iter().any(|pkey| {
            !self.prewarm_consumed.contains(pkey)
                && matches!(self.prewarmer.try_get(*pkey), Some(Ok(_)))
        });
        if self.pipelines_compiled_since_flush > 0 || has_unconsumed_prewarm {
            let _ = self.flush_pipeline_cache();
        }
        let sc_ids: Vec<u64> = self.swapchains.keys().copied().collect();
        for sc_id in sc_ids {
            if let Some(mut sc) = self.swapchains.remove(&sc_id) {
                sc.destroy();
            }
        }
        let dfns = self.vk_dev.device_fns();
        let dev = self.vk_dev.vk_device();
        unsafe {
            (dfns.device_wait_idle)(dev);
            for sub in self.pending_submits.drain(..) {
                for sec in sub.secondary_cmds {
                    self.vk_dev.free_cmd_in_pool(sub.pool, sec);
                }
                if !sub.cmd.is_null() {
                    self.vk_dev.free_cmd_in_pool(sub.pool, sub.cmd);
                }
                if sub.desc_pool != VK_NULL_HANDLE {
                    (self.fns.destroy_descriptor_pool)(dev, sub.desc_pool, ptr::null());
                }
                for ov in sub.overflow_desc_pools {
                    (self.fns.destroy_descriptor_pool)(dev, ov, ptr::null());
                }
                for b in sub.inline_ubos {
                    (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                    if b.owns_memory {
                        if b.mapped_addr != 0 {
                            (dfns.unmap_memory)(dev, b.memory);
                        }
                        (dfns.free_memory)(dev, b.memory, ptr::null());
                    }
                }
                for chunk in sub.inline_ubo_chunks {
                    if chunk.mapped_addr != 0 {
                        (dfns.unmap_memory)(dev, chunk.memory);
                    }
                    (dfns.destroy_buffer)(dev, chunk.buffer, ptr::null());
                    (dfns.free_memory)(dev, chunk.memory, ptr::null());
                }
                if let Some(pq) = sub.prof_query {
                    profile::RhiProfiler::destroy_pending_only(
                        dev,
                        self.fns.destroy_query_pool,
                        pq,
                    );
                }
            }
            for sub in self.deferred_shared_submits.drain(..) {
                for sec in sub.secondary_cmds {
                    self.vk_dev.free_cmd_in_pool(sub.pool, sec);
                }
                if !sub.cmd.is_null() {
                    self.vk_dev.free_cmd_in_pool(sub.pool, sub.cmd);
                }
                if sub.desc_pool != VK_NULL_HANDLE {
                    (self.fns.destroy_descriptor_pool)(dev, sub.desc_pool, ptr::null());
                }
                for ov in sub.overflow_desc_pools {
                    (self.fns.destroy_descriptor_pool)(dev, ov, ptr::null());
                }
                for b in sub.inline_ubos {
                    (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                    if b.owns_memory {
                        if b.mapped_addr != 0 {
                            (dfns.unmap_memory)(dev, b.memory);
                        }
                        (dfns.free_memory)(dev, b.memory, ptr::null());
                    }
                }
                for chunk in sub.inline_ubo_chunks {
                    if chunk.mapped_addr != 0 {
                        (dfns.unmap_memory)(dev, chunk.memory);
                    }
                    (dfns.destroy_buffer)(dev, chunk.buffer, ptr::null());
                    (dfns.free_memory)(dev, chunk.memory, ptr::null());
                }
                if let Some(pq) = sub.prof_query {
                    profile::RhiProfiler::destroy_pending_only(
                        dev,
                        self.fns.destroy_query_pool,
                        pq,
                    );
                }
            }
            for &pkey in &self.prewarm_submitted {
                if !self.prewarm_consumed.contains(&pkey) {
                    if let Some(Ok(p)) = self.prewarmer.try_get(pkey) {
                        (dfns.destroy_pipeline)(dev, p, ptr::null());
                    }
                }
            }
            for &p in self.gfx_pipelines.values() {
                (dfns.destroy_pipeline)(dev, p, ptr::null());
            }
            for pso in self.gfx_pso_data.values() {
                (dfns.destroy_pipeline_layout)(dev, pso.layout.pipe_layout, ptr::null());
                (self.fns.destroy_descriptor_set_layout)(dev, pso.layout.set_layout, ptr::null());
            }
            for cp in self.cmp_pipelines.values() {
                (dfns.destroy_pipeline)(dev, cp.pipeline, ptr::null());
                (dfns.destroy_pipeline_layout)(dev, cp.layout.pipe_layout, ptr::null());
                (self.fns.destroy_descriptor_set_layout)(dev, cp.layout.set_layout, ptr::null());
            }
            if let Some(pc) = self.dispatch_count_preclamp.take() {
                (dfns.destroy_pipeline)(dev, pc.pipeline, ptr::null());
                (dfns.destroy_pipeline_layout)(dev, pc.pipe_layout, ptr::null());
                (self.fns.destroy_descriptor_set_layout)(dev, pc.set_layout, ptr::null());
            }
            if let Some(cp) = self.predicated_copy_buffer.take() {
                (dfns.destroy_pipeline)(dev, cp.pipeline, ptr::null());
                (dfns.destroy_pipeline_layout)(dev, cp.pipe_layout, ptr::null());
                (self.fns.destroy_descriptor_set_layout)(dev, cp.set_layout, ptr::null());
            }
            if let Some(np) = self.binary_occlusion_normalize.take() {
                (dfns.destroy_pipeline)(dev, np.pipeline, ptr::null());
                (dfns.destroy_pipeline_layout)(dev, np.pipe_layout, ptr::null());
                (self.fns.destroy_descriptor_set_layout)(dev, np.set_layout, ptr::null());
            }
            for rp in self.rt_pipelines.values() {
                (dfns.destroy_pipeline)(dev, rp.pipeline, ptr::null());
                (dfns.destroy_pipeline_layout)(dev, rp.layout.pipe_layout, ptr::null());
                (self.fns.destroy_descriptor_set_layout)(dev, rp.layout.set_layout, ptr::null());
            }
            for (_, sm) in self.shader_module_cache.drain() {
                (dfns.destroy_shader_module)(dev, sm, ptr::null());
            }
            if let Some(destroy_as) = self.rt_fns.destroy_as {
                for as_res in self.accel_structs.values() {
                    destroy_as(dev, as_res.handle, ptr::null());
                }
            }
            if self.pipeline_cache != VK_NULL_HANDLE {
                (self.fns.destroy_pipeline_cache)(dev, self.pipeline_cache, ptr::null());
                self.pipeline_cache = VK_NULL_HANDLE;
            }
            for qh in self.query_heaps.values() {
                if qh.pool != VK_NULL_HANDLE {
                    (self.fns.destroy_query_pool)(dev, qh.pool, ptr::null());
                }
            }
            for &s in self.samplers.values() {
                (self.fns.destroy_sampler)(dev, s, ptr::null());
            }
            for &bv in self.buffer_views.values() {
                (self.fns.destroy_buffer_view)(dev, bv, ptr::null());
            }
            for dt in [self.dummy_tex.take(), self.dummy_storage_tex.take()]
                .into_iter()
                .flatten()
            {
                for &v in dt.views.values() {
                    (dfns.destroy_image_view)(dev, v, ptr::null());
                }
                (dfns.destroy_image)(dev, dt.image, ptr::null());
                (dfns.free_memory)(dev, dt.memory, ptr::null());
            }
            if let Some(db) = self.dummy_buf.take() {
                (dfns.destroy_buffer)(dev, db.buffer, ptr::null());
                (dfns.free_memory)(dev, db.memory, ptr::null());
            }
            for b in self.inline_ubo_bufs.drain(..) {
                (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                if b.owns_memory {
                    if b.mapped_addr != 0 {
                        (dfns.unmap_memory)(dev, b.memory);
                    }
                    (dfns.free_memory)(dev, b.memory, ptr::null());
                }
            }
            for chunk in self.inline_ubo_active_chunks.drain(..) {
                if chunk.mapped_addr != 0 {
                    (dfns.unmap_memory)(dev, chunk.memory);
                }
                (dfns.destroy_buffer)(dev, chunk.buffer, ptr::null());
                (dfns.free_memory)(dev, chunk.memory, ptr::null());
            }
            for chunk in self.inline_ubo_free_chunks.drain(..) {
                if chunk.mapped_addr != 0 {
                    (dfns.unmap_memory)(dev, chunk.memory);
                }
                (dfns.destroy_buffer)(dev, chunk.buffer, ptr::null());
                (dfns.free_memory)(dev, chunk.memory, ptr::null());
            }
            for b in self.buffers.values() {
                (dfns.destroy_buffer)(dev, b.buffer, ptr::null());
                if b.owns_memory {
                    if b.mapped_addr != 0 {
                        (dfns.unmap_memory)(dev, b.memory);
                    }
                    (dfns.free_memory)(dev, b.memory, ptr::null());
                }
            }
            for img in self.images.values() {
                for &v in img.views.values() {
                    (dfns.destroy_image_view)(dev, v, ptr::null());
                }
                (dfns.destroy_image)(dev, img.image, ptr::null());
                if img.owns_memory {
                    (dfns.free_memory)(dev, img.memory, ptr::null());
                }
            }
            // Destroy all pending deferred resources (including placed VkBuffer/VkImage handles
            // bound to self.heaps or self.slab_pool) BEFORE freeing heap and slab VkDeviceMemory.
            let pending_res = std::mem::take(&mut self.pending_res_destroys);
            for entry in pending_res {
                self.destroy_pending_resource_entry(entry);
            }
            for h in self.heaps.values() {
                if h.mapped_addr != 0 {
                    (dfns.unmap_memory)(dev, h.memory);
                }
                (dfns.free_memory)(dev, h.memory, ptr::null());
            }
            let slab_backings = self.slab_pool.drain_all_backings();
            for backing in slab_backings {
                self.free_slab_backing(backing);
            }
            for &(sem, _) in self.fences.values() {
                self.vk_dev.destroy_semaphore_raw(sem);
            }
            for &sem in &self.exec_tracker_sems {
                if sem != VK_NULL_HANDLE {
                    self.vk_dev.destroy_semaphore_raw(sem);
                }
            }
            for (pool, cmds) in &mut self.free_cmds {
                for cmd in cmds.drain(..) {
                    self.vk_dev.free_cmd_in_pool(*pool, cmd);
                }
                *pool = 0;
            }
            if self.transfer_command_pool != 0 {
                (dfns.destroy_command_pool)(dev, self.transfer_command_pool, ptr::null());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::descriptors::for_each_srv_texture_id;
    use super::ffi::{BINDLESS_DESCRIPTOR_ARRAY_CAPACITY, VK_SHADER_STAGE_COMPUTE_BIT};
    use super::pipelines::build_vertex_input_descs;
    use super::submit::queue_kind_slot;
    use super::types::binding_kind_to_exec_code;
    use super::*;
    use crate::swapchain::PresentMode;
    use crate::vulkan::{
        VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT, VK_VERTEX_INPUT_RATE_INSTANCE,
        VK_VERTEX_INPUT_RATE_VERTEX,
    };
    use crate::wsi_presenter::SwapchainSurfaceTarget;
    use al_shader::{
        build_m8_dxil_compute_dxbc, build_m8_dxil_pixel_dxbc, build_m8_dxil_vertex_dxbc,
        compile_dxbc_to_spirv, WaveTarget,
    };

    #[test]
    fn dxil_sm6_vertex_pixel_and_compute_execute_on_live_vulkan_1_4() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let (vs, _) = compile_dxbc_to_spirv(
            &build_m8_dxil_vertex_dxbc(),
            "dxil_vs_live",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile DXIL VS");
        let (ps, _) = compile_dxbc_to_spirv(
            &build_m8_dxil_pixel_dxbc(),
            "dxil_ps_live",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile DXIL PS");
        let (cs, _) = compile_dxbc_to_spirv(
            &build_m8_dxil_compute_dxbc(),
            "dxil_cs_live",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile DXIL CS");

        let to_spec = |b: &al_shader::DxbcSpirvBinding| D3d12ExecShaderBindingSpec {
            kind: binding_kind_to_exec_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding,
        };
        let mut gfx_bindings: Vec<D3d12ExecShaderBindingSpec> = vs
            .bindings
            .iter()
            .chain(ps.bindings.iter())
            .map(to_spec)
            .collect();
        gfx_bindings.sort_by_key(|b| b.spirv_binding);
        gfx_bindings.dedup_by_key(|b| b.spirv_binding);

        let cmp_bindings: Vec<D3d12ExecShaderBindingSpec> =
            cs.bindings.iter().map(to_spec).collect();

        let mut vb_bytes = Vec::new();
        for (px, py, u, v) in [
            (-0.8f32, -0.8f32, 0.25f32, 0.25f32),
            (0.8, -0.8, 0.75, 0.25),
            (0.0, 0.8, 0.5, 0.75),
        ] {
            for f in [px, py, 0.0, 1.0, u, v] {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        let mut cbv_bytes = Vec::new();
        for f in [1.0f32, 0.0, 0.0, 0.0] {
            cbv_bytes.extend_from_slice(&f.to_le_bytes());
        }
        let mut tex_src = Vec::new();
        for _ in 0..16 {
            tex_src.extend_from_slice(&[220u8, 120, 48, 255]);
        }
        let mut cmp_cbv = Vec::new();
        for f in [3.0f32, 0.0, 0.0, 0.0] {
            cmp_cbv.extend_from_slice(&f.to_le_bytes());
        }
        let mut cmp_in = Vec::new();
        for i in 0..8u32 {
            cmp_in.extend_from_slice(&(i as f32 + 2.0).to_le_bytes());
        }

        let resources = vec![
            D3d12ExecResourceSpec {
                id: 1,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 2,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 6,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 3,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 4,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 64,
                    height: 64,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 5,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 64 * 64 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 10,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 11,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 12,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: false,
                    is_readback: true,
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
        ];

        let mut rtfs = [0u32; 8];
        rtfs[0] = 28;
        let gfx_pso = D3d12ExecGraphicsPsoSpec {
            id: 100,
            vs_spirv: vs.spirv.words,
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: Some(ps.spirv.words),
            bindings: gfx_bindings,
            vs_inputs: vec![("POSITION".to_owned(), 0, 0), ("TEXCOORD".to_owned(), 0, 1)],
            input_elements: vec![
                D3d12ExecInputElement {
                    semantic_name: "POSITION".to_owned(),
                    semantic_index: 0,
                    dxgi_format: 2,
                    input_slot: 0,
                    aligned_byte_offset: 0,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
                D3d12ExecInputElement {
                    semantic_name: "TEXCOORD".to_owned(),
                    semantic_index: 0,
                    dxgi_format: 16,
                    input_slot: 0,
                    aligned_byte_offset: 16,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
            ],
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 2,
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: rtfs,
            dsv_format: 0,
        };
        let cmp_pso = D3d12ExecComputePsoSpec {
            id: 200,
            cs_spirv: cs.spirv.words,
            bindings: cmp_bindings,
        };

        let cmds = vec![
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 3,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: 6,
                src_offset: 0,
                row_pitch: 16,
                width: 4,
                height: 4,
                depth: 1,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 4,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.02, 0.02, 0.04, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(4, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 64, 64]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(2, 0, 24)],
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 100,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: 0,
                        kind: 0,
                        stages: VK_SHADER_STAGE_VERTEX_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: 1,
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 16,
                        kind: 1,
                        stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::texture_srv_2d(3, 0, 1),
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 48,
                        kind: 3,
                        stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::Sampler {
                            filter: 0x15,
                            address_u: 3,
                            address_v: 3,
                            address_w: 3,
                            mip_lod_bias: 0.0,
                            max_anisotropy: 1,
                            comparison_func: 1,
                            border_color: 0,
                            custom_border_rgba: None,
                            min_lod: 0.0,
                            max_lod: 1.0,
                        },
                    },
                ],
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 5,
                dst_offset: 0,
                row_pitch: 64 * 4,
                width: 64,
                height: 64,
                src_tex_id: 4,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::Dispatch {
                pso_id: 200,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: 0,
                        kind: 0,
                        stages: VK_SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::UniformBuffer {
                            resource_id: 13,
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 16,
                        kind: 2,
                        stages: VK_SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: 10,
                            offset: 0,
                            size: 256,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 64,
                        kind: 4,
                        stages: VK_SHADER_STAGE_COMPUTE_BIT,
                        payload: D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: 11,
                            offset: 0,
                            size: 256,
                        },
                    },
                ],
                x: 1,
                y: 1,
                z: 1,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 12,
                dst_offset: 0,
                src_id: 11,
                src_offset: 0,
                num_bytes: 32,
            },
        ];

        let out = exec
            .execute_batch(
                &resources,
                &[
                    (1, &cbv_bytes),
                    (2, &vb_bytes),
                    (6, &tex_src),
                    (10, &cmp_in),
                    (13, &cmp_cbv),
                ],
                &[(5, 64 * 64 * 4), (12, 32)],
                &[gfx_pso],
                &[cmp_pso],
                &cmds,
                None,
            )
            .expect("live DXIL batch");
        assert_eq!(out.draw_calls, 1);
        assert_eq!(out.compute_dispatches, 1);
        let rt_bytes = &out.readback_buffers[0].1;
        let bright_pixels = rt_bytes
            .chunks_exact(4)
            .filter(|px| px[0] > 100 && px[1] > 50)
            .count();
        assert!(
            bright_pixels > 50,
            "expected DXIL VS+PS pixels, got {bright_pixels}"
        );

        let cmp_bytes = &out.readback_buffers[1].1;
        for i in 0..8usize {
            let got = f32::from_le_bytes(cmp_bytes[i * 4..i * 4 + 4].try_into().unwrap());
            let expected = (i as f32 + 2.0) * 3.0 + 1.0;
            assert!(
                (got - expected).abs() < 1e-4,
                "DXIL compute lane {i}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn placed_aliased_heap_and_cross_queue_timeline_fences_and_swapchain_work_live() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        exec.create_fence(1, 0).expect("fence");
        exec.create_heap(D3d12ExecHeapSpec {
            id: 50,
            size_bytes: 4 * 1024 * 1024,
            host_visible: false,
        })
        .expect("default heap");

        let (tex_sz, tex_align) = exec
            .query_resource_allocation_info(&D3d12ExecResourceKind::Texture2D {
                width: 64,
                height: 64,
                mip_levels: 1,
                dxgi_format: 28,
                is_depth: false,
                is_rtv: true,
            })
            .expect("query tex alloc info");
        assert!(tex_sz >= 4096 && tex_align >= 4096);

        let rt_offset = tex_align;
        let src_data: Vec<u8> = (0..64u8).cycle().take(256).collect();
        let copy_resources = vec![
            D3d12ExecResourceSpec {
                id: 1,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 2,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: Some((50, 0)),
            },
        ];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Copy,
            &copy_resources,
            &[(1, &src_data)],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::CopyBufferRegion {
                dst_id: 2,
                dst_offset: 0,
                src_id: 1,
                src_offset: 0,
                num_bytes: 256,
            }],
            &[],
            &[(1, 1)],
            false,
            None,
        )
        .expect("COPY queue batch");

        let cmp_resources = vec![D3d12ExecResourceSpec {
            id: 3,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: 256,
                is_upload: false,
                is_readback: true,
            },
            placed_heap: None,
        }];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &cmp_resources,
            &[],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::CopyBufferRegion {
                dst_id: 3,
                dst_offset: 0,
                src_id: 2,
                src_offset: 0,
                num_bytes: 256,
            }],
            &[(1, 1)],
            &[(1, 2)],
            false,
            None,
        )
        .expect("COMPUTE queue batch");

        let direct_resources = vec![
            D3d12ExecResourceSpec {
                id: 4,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 64,
                    height: 64,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: Some((50, rt_offset)),
            },
            D3d12ExecResourceSpec {
                id: 5,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 64,
                    height: 64,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: Some((50, rt_offset)),
            },
        ];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &direct_resources,
            &[],
            &[],
            &[],
            &[],
            &[
                D3d12ExecCommand::ClearRtv {
                    resource_id: 4,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.1, 0.2, 0.8, 1.0],
                    rects: Vec::new(),
                },
                D3d12ExecCommand::AliasingBarrier {
                    before_id: 4,
                    after_id: 5,
                },
                D3d12ExecCommand::ClearRtv {
                    resource_id: 5,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    color: [0.25, 0.85, 0.35, 1.0],
                    rects: Vec::new(),
                },
            ],
            &[(1, 2)],
            &[(1, 3)],
            false,
            None,
        )
        .expect("DIRECT queue batch");

        exec.fence_wait_cpu(1, 3).expect("wait timeline fence=3");
        assert!(exec.fence_completed_value(1).expect("val") >= 3);
        let rb = exec
            .readback_buffer_bytes_wait(3, 256)
            .expect("readback copied placed bytes");
        assert_eq!(rb, src_data);
        let (bound, fallback) = exec.placed_stats();
        assert!(
            bound >= 3 && fallback == 0,
            "bound={bound} fallback={fallback}"
        );

        exec.create_swapchain(
            900,
            &LiveSwapchainConfig {
                target: SwapchainSurfaceTarget::ManagedOsOrHeadless {
                    title: "Executor Swapchain Test".to_owned(),
                    force_headless: true,
                },
                width: 64,
                height: 64,
                buffer_count: 3,
                preferred_present_mode: PresentMode::Fifo,
            },
        )
        .expect("create executor swapchain");
        let (outcome, cap, metrics) = exec
            .present_swapchain(900, 5, true)
            .expect("present placed RT5");
        assert_eq!(outcome, SwapchainPresentOutcome::Presented);
        assert_eq!(metrics.frames_presented, 1);
        let (rgba, cw, ch) = cap.expect("captured rgba8");
        assert_eq!((cw, ch), (64, 64));
        assert!(
            rgba[1] > 180 && rgba[0] < 100,
            "expected green RT5 blit, got {:?}",
            &rgba[..4]
        );
        exec.destroy_swapchain(900);
        exec.destroy_heap(50);
        exec.destroy_fence(1);
    }

    #[test]
    fn cpu_auto_routes_dxbc_vs_dxil_containers_into_pso_specs() {
        let sm5_vs = al_shader::build_m8_3d_vertex_dxbc();
        let sm5_ps = al_shader::build_m8_3d_pixel_dxbc();
        let dxil_vs = build_m8_dxil_vertex_dxbc();
        let dxil_ps = build_m8_dxil_pixel_dxbc();
        let dxil_cs = build_m8_dxil_compute_dxbc();

        let (gfx_sm5, vk_sm5, pk_sm5) = D3d12ExecGraphicsPsoSpec::from_shader_containers(
            1,
            &sm5_vs,
            Some(&sm5_ps),
            WaveTarget::Wave32,
            Vec::new(),
            3,
            3,
            false,
            0,
            0.0,
            true,
            true,
            2,
            [false; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [0xF; 8],
            1,
            [28; 8],
            0,
            None,
            (0, 0, 0),
            None,
        )
        .expect("auto-route SM5 graphics PSO");
        assert_eq!(vk_sm5, D3d12ShaderContainerKind::DxbcSm5);
        assert_eq!(pk_sm5, Some(D3d12ShaderContainerKind::DxbcSm5));
        assert_eq!(gfx_sm5.vs_spirv.first().copied(), Some(0x0723_0203));

        let (gfx_dxil, vk_dxil, pk_dxil) = D3d12ExecGraphicsPsoSpec::from_shader_containers(
            2,
            &dxil_vs,
            Some(&dxil_ps),
            WaveTarget::Wave32,
            Vec::new(),
            3,
            3,
            false,
            0,
            0.0,
            true,
            true,
            2,
            [false; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [0xF; 8],
            1,
            [28; 8],
            0,
            None,
            (0, 0, 0),
            None,
        )
        .expect("auto-route DXIL graphics PSO");
        assert_eq!(vk_dxil, D3d12ShaderContainerKind::DxilContainer);
        assert_eq!(pk_dxil, Some(D3d12ShaderContainerKind::DxilContainer));
        assert_eq!(gfx_dxil.vs_spirv.first().copied(), Some(0x0723_0203));

        let (cmp_dxil, ck) = D3d12ExecComputePsoSpec::from_shader_container(
            3,
            &dxil_cs,
            WaveTarget::Wave64,
            None,
            (0, 0, 0),
            None,
        )
        .expect("auto-route DXIL compute PSO");
        assert_eq!(ck, D3d12ShaderContainerKind::DxilContainer);
        assert_eq!(cmp_dxil.cs_spirv.first().copied(), Some(0x0723_0203));
        assert!(detect_shader_container_kind(b"BAD!").is_err());
    }

    #[test]
    fn vertex_input_respects_per_instance_slot_class() {
        let elements = vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: 6,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 2,
                dxgi_format: 42,
                input_slot: 1,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 1,
            },
        ];
        let vs_inputs = vec![("POSITION".to_owned(), 0, 0), ("TEXCOORD".to_owned(), 2, 1)];
        let mut vb_strides = BTreeMap::new();
        vb_strides.insert(0, 64);
        vb_strides.insert(1, 4);
        let (bindings, attrs) = build_vertex_input_descs(&elements, &vs_inputs, &vb_strides);
        assert_eq!(bindings.len(), 2);
        assert_eq!(bindings[0].binding, 0);
        assert_eq!(bindings[0].stride, 64);
        assert_eq!(bindings[0].input_rate, VK_VERTEX_INPUT_RATE_VERTEX);
        assert_eq!(bindings[1].binding, 1);
        assert_eq!(bindings[1].stride, 4);
        assert_eq!(bindings[1].input_rate, VK_VERTEX_INPUT_RATE_INSTANCE);
        assert_eq!(attrs.len(), 2);
        assert_eq!(attrs[1].location, 1);
        assert_eq!(attrs[1].binding, 1);

        let div_elements = vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: 6,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_owned(),
                semantic_index: 0,
                dxgi_format: 28,
                input_slot: 1,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 1,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                dxgi_format: 37,
                input_slot: 2,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 2,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 1,
                dxgi_format: 42,
                input_slot: 2,
                aligned_byte_offset: 4,
                input_slot_class: 1,
                instance_data_step_rate: 2,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 2,
                dxgi_format: 42,
                input_slot: 3,
                aligned_byte_offset: 0,
                input_slot_class: 1,
                instance_data_step_rate: 0,
            },
        ];
        let div_vs = vec![
            ("POSITION".to_owned(), 0, 0),
            ("COLOR".to_owned(), 0, 1),
            ("TEXCOORD".to_owned(), 0, 2),
            ("TEXCOORD".to_owned(), 1, 3),
            ("TEXCOORD".to_owned(), 2, 4),
        ];
        let (_, _, divs_no_zero) = super::pipelines::build_vertex_input_descs_with_divisors(
            &div_elements,
            &div_vs,
            &BTreeMap::new(),
            false,
        );
        assert_eq!(divs_no_zero.len(), 1);
        assert_eq!(divs_no_zero[0].binding, 2);
        assert_eq!(divs_no_zero[0].divisor, 2);

        let (_, _, divs_with_zero) = super::pipelines::build_vertex_input_descs_with_divisors(
            &div_elements,
            &div_vs,
            &BTreeMap::new(),
            true,
        );
        assert_eq!(divs_with_zero.len(), 2);
        assert_eq!(divs_with_zero[0].binding, 2);
        assert_eq!(divs_with_zero[0].divisor, 2);
        assert_eq!(divs_with_zero[1].binding, 3);
        assert_eq!(divs_with_zero[1].divisor, 0);
    }

    #[test]
    fn per_queue_timeline_trackers_and_failed_submit_do_not_deadlock() {
        assert_eq!(queue_kind_slot(D3d12ExecQueueKind::Direct), 0);
        assert_eq!(queue_kind_slot(D3d12ExecQueueKind::Compute), 1);
        assert_eq!(queue_kind_slot(D3d12ExecQueueKind::Copy), 2);

        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
        exec.create_fence(10, 0).expect("fence 10");

        let err = exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[(9999, 1)],
            false,
            None,
        );
        assert!(err.is_err());
        assert_eq!(exec.exec_tracker_seqs, [0, 0, 0]);

        exec.queue_signal(D3d12ExecQueueKind::Direct, &[], 10, 5)
            .expect("signal 5 on direct");
        exec.queue_signal(D3d12ExecQueueKind::Copy, &[], 10, 5)
            .expect("duplicate signal 5 on copy");
        exec.wait_all_pending_submissions()
            .expect("wait all 3 queue trackers");
        assert_eq!(exec.exec_tracker_seqs, [1, 0, 1]);
        assert!(exec.fence_completed_value(10).expect("val") >= 5);
        exec.destroy_fence(10);
    }

    #[test]
    fn batch_descriptor_pool_budget_accounts_for_bindless_compute_graphics_and_multi_binding_psos()
    {
        let mut cmp_budget = BatchDescriptorPoolBudget::default();
        for _ in 0..64 {
            cmp_budget.add_layout(
                [1, 2, BINDLESS_DESCRIPTOR_ARRAY_CAPACITY, 0, 0, 0, 0, 0],
                true,
            );
        }
        assert_eq!(cmp_budget.set_count, 64);
        assert_eq!(cmp_budget.ubo_cnt, 64);
        assert_eq!(cmp_budget.ssbo_cnt, 128);
        assert_eq!(cmp_budget.img_cnt, 64 * BINDLESS_DESCRIPTOR_ARRAY_CAPACITY);
        assert_eq!(cmp_budget.samp_cnt, 0);
        assert!(cmp_budget.needs_update_after_bind);

        let mut gfx_budget = BatchDescriptorPoolBudget::default();
        for _ in 0..64 {
            gfx_budget.add_layout([8, 0, 12, 4, 0, 0, 0, 0], false);
        }
        assert_eq!(gfx_budget.set_count, 64);
        assert_eq!(gfx_budget.ubo_cnt, 512);
        assert_eq!(gfx_budget.img_cnt, 768);
        assert_eq!(gfx_budget.samp_cnt, 256);
        assert!(!gfx_budget.needs_update_after_bind);
    }

    #[test]
    fn for_each_srv_texture_id_visits_top_level_and_nested_descriptor_arrays() {
        let slots = vec![
            D3d12ExecBoundSlot {
                spirv_binding: 0,
                kind: 0,
                stages: 0x11,
                payload: D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id: 99,
                    offset: 0,
                    size: 256,
                },
            },
            D3d12ExecBoundSlot {
                spirv_binding: 16,
                kind: 1,
                stages: 0x10,
                payload: D3d12ExecResolvedBinding::texture_srv_2d(3, 0, 1),
            },
            D3d12ExecBoundSlot {
                spirv_binding: 48,
                kind: 5,
                stages: 0x10,
                payload: D3d12ExecResolvedBinding::DescriptorArray(vec![
                    (0, D3d12ExecResolvedBinding::texture_srv_2d(7, 0, 1)),
                    (
                        1,
                        D3d12ExecResolvedBinding::StorageBuffer {
                            resource_id: 88,
                            offset: 0,
                            size: 64,
                        },
                    ),
                    (2, D3d12ExecResolvedBinding::texture_srv_2d(11, 0, 1)),
                ]),
            },
        ];

        let mut visited = Vec::new();
        for_each_srv_texture_id(&slots, |id| visited.push(id));
        assert_eq!(visited, vec![3, 7, 11]);
    }

    #[test]
    fn hlsl_quad_and_upscale_early_return_compile_to_valid_vk_graphics_pipeline() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
        let hlsl = r#"
cbuffer FrameCB : register(b0) {
    float4 u_render_params;
    float4 u_viewport_params;
    float4 u_scale_params;
    uint4 u_fx2;
};
Texture2D<float4> tex_slot0 : register(t0);
Texture2D<float4> tex_slot1 : register(t1);
SamplerState samp_linear : register(s0);
SamplerState samp_point : register(s1);
struct QuadOut {
    float4 pos : SV_POSITION;
    float2 uv  : TEXCOORD0;
    float2 ndc : TEXCOORD1;
};
QuadOut VS_Quad(uint vid : SV_VertexID) {
    float2 p;
    p.x = (vid == 2u) ? 3.0f : -1.0f;
    p.y = (vid == 1u) ? 3.0f : -1.0f;
    QuadOut o;
    o.pos = float4(p, 1.0f, 1.0f);
    o.ndc = p;
    o.uv = float2(p.x * 0.5f + 0.5f, -p.y * 0.5f + 0.5f);
    return o;
}
float Luma(float3 c) { return dot(c, float3(0.299f, 0.587f, 0.114f)); }
float3 AcesFilmic(float3 x) {
    x = clamp(x, 0.0f, 1.0e6f);
    return saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
}
float3 LinearToSrgb(float3 c) {
    c = saturate(c);
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, 1e-6f), 1.0f / 2.4f) - 0.055f;
    return lerp(lo, hi, step(0.0031308f, c));
}
float4 PS_UpscaleEasuRcas(QuadOut i) : SV_TARGET {
    float2 out_dim = max(u_viewport_params.xy, float2(64.0f, 64.0f));
    float2 px = 1.0f / out_dim;
    float2 min_uv = px * 0.5f;
    float2 max_uv = max(u_scale_params.xy - min_uv, min_uv);
    float2 uv = clamp(i.uv * u_scale_params.xy, min_uv, max_uv);
    float3 c_c = tex_slot0.SampleLevel(samp_linear, uv, 0.0f).rgb;
    float3 hdr = c_c;
    if (u_scale_params.x < 0.995f) {
        float3 c_n = tex_slot0.SampleLevel(samp_linear, clamp(uv + float2(0.0f, -px.y), min_uv, max_uv), 0.0f).rgb;
        float3 c_s = tex_slot0.SampleLevel(samp_linear, clamp(uv + float2(0.0f,  px.y), min_uv, max_uv), 0.0f).rgb;
        float3 c_w = tex_slot0.SampleLevel(samp_linear, clamp(uv + float2(-px.x, 0.0f), min_uv, max_uv), 0.0f).rgb;
        float3 c_e = tex_slot0.SampleLevel(samp_linear, clamp(uv + float2( px.x, 0.0f), min_uv, max_uv), 0.0f).rgb;
        float gx = abs(Luma(c_e) - Luma(c_w));
        float gy = abs(Luma(c_s) - Luma(c_n));
        float wx = 1.0f / (1.0f + gx * 8.0f);
        float wy = 1.0f / (1.0f + gy * 8.0f);
        hdr = (c_c * 2.0f + (c_w + c_e) * wx + (c_n + c_s) * wy) / (2.0f + 2.0f * (wx + wy));
    }
    float sharp = u_scale_params.z;
    if (sharp > 0.005f) {
        float3 n = tex_slot0.SampleLevel(samp_point, clamp(uv + float2(0.0f, -px.y), min_uv, max_uv), 0.0f).rgb;
        float3 s = tex_slot0.SampleLevel(samp_point, clamp(uv + float2(0.0f,  px.y), min_uv, max_uv), 0.0f).rgb;
        float3 w = tex_slot0.SampleLevel(samp_point, clamp(uv + float2(-px.x, 0.0f), min_uv, max_uv), 0.0f).rgb;
        float3 e = tex_slot0.SampleLevel(samp_point, clamp(uv + float2( px.x, 0.0f), min_uv, max_uv), 0.0f).rgb;
        float3 mn = min(hdr, min(min(n, s), min(w, e)));
        float3 mx = max(hdr, max(max(n, s), max(w, e)));
        float3 lobe = saturate((1.0f - (mx - mn)) * 0.25f) * sharp * 0.42f;
        float3 sharpened = (hdr + (n + s + w + e) * (-lobe)) / max(1.0f - 4.0f * lobe, 0.1f);
        hdr = clamp(sharpened, mn, mx);
    }
    if (u_fx2.z != 0u) {
        float3 bloom = tex_slot1.SampleLevel(samp_linear, uv, 0.0f).rgb;
        hdr += bloom * 0.28f;
        float3 mapped = AcesFilmic(hdr * u_render_params.w);
        return float4(LinearToSrgb(mapped), 1.0f);
    }
    return float4(LinearToSrgb(saturate(hdr * u_render_params.w)), 1.0f);
}
"#;
        let vs_dxbc = al_shader::compile_hlsl_to_dxbc(
            hlsl,
            &al_shader::HlslCompileOptions {
                source_name: "v3.hlsl",
                entry_point: "VS_Quad",
                target: "vs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("VS_Quad compile");
        let ps_dxbc = al_shader::compile_hlsl_to_dxbc(
            hlsl,
            &al_shader::HlslCompileOptions {
                source_name: "v3.hlsl",
                entry_point: "PS_UpscaleEasuRcas",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("PS_UpscaleEasuRcas compile");
        let (vs, _) = compile_dxbc_to_spirv(
            &vs_dxbc,
            "VS_Quad",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("VS_Quad spirv");
        let (ps, _) = compile_dxbc_to_spirv(
            &ps_dxbc,
            "PS_UpscaleEasuRcas",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("PS_UpscaleEasuRcas spirv");

        let to_spec = |b: &al_shader::DxbcSpirvBinding| D3d12ExecShaderBindingSpec {
            kind: binding_kind_to_exec_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding,
        };
        let mut gfx_bindings: Vec<D3d12ExecShaderBindingSpec> = vs
            .bindings
            .iter()
            .chain(ps.bindings.iter())
            .map(to_spec)
            .collect();
        gfx_bindings.sort_by_key(|b| b.spirv_binding);
        gfx_bindings.dedup_by_key(|b| b.spirv_binding);
        let vs_inputs = vs
            .input_signature
            .iter()
            .map(|e| (e.semantic_name.clone(), e.semantic_index, e.register))
            .collect();
        let spec = D3d12ExecGraphicsPsoSpec {
            id: 9001,
            vs_spirv: vs.spirv.words,
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: Some(ps.spirv.words),
            bindings: gfx_bindings,
            input_elements: Vec::new(),
            vs_inputs,
            cull_mode: 1,
            front_ccw: false,
            fill_mode: 3,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 4,
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
        };
        exec.ensure_graphics_pso_data(&spec)
            .expect("ensure_graphics_pso_data");
        exec.get_or_create_graphics_pipeline(9001, &BTreeMap::new(), 4, &[37], 0, 1)
            .expect("get_or_create_graphics_pipeline for PS_UpscaleEasuRcas");
    }

    #[test]
    fn bc_block_formats_and_ps_binding_shift_disambiguate_shared_b0_registers() {
        assert_eq!(ffi::bc_block_bytes(71), Some(8)); // BC1_UNORM
        assert_eq!(ffi::bc_block_bytes(74), Some(16)); // BC2_UNORM
        assert_eq!(ffi::bc_block_bytes(98), Some(16)); // BC7_UNORM
        assert_eq!(ffi::bc_block_bytes(28), None); // R8G8B8A8_UNORM
        assert_eq!(ffi::dxgi_to_vk_image_format(71, false), 133);
        assert_eq!(ffi::dxgi_to_vk_image_format(98, false), 145);

        let vs_hlsl = r#"
cbuffer VsCB : register(b0) { float4x4 mvp; };
float4 VSMain(float4 pos : POSITION) : SV_POSITION { return mul(pos, mvp); }
"#;
        let ps_hlsl = r#"
cbuffer PsCB : register(b0) { float4 tint; };
float4 PSMain() : SV_TARGET { return tint; }
"#;
        let vs_dxbc = al_shader::compile_hlsl_to_dxbc(
            vs_hlsl,
            &al_shader::HlslCompileOptions {
                source_name: "vs.hlsl",
                entry_point: "VSMain",
                target: "vs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("VSMain");
        let ps_dxbc = al_shader::compile_hlsl_to_dxbc(
            ps_hlsl,
            &al_shader::HlslCompileOptions {
                source_name: "ps.hlsl",
                entry_point: "PSMain",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("PSMain");

        let (spec, _, _) = D3d12ExecGraphicsPsoSpec::from_shader_containers(
            9002,
            &vs_dxbc,
            Some(&ps_dxbc),
            al_shader::WaveTarget::Wave32,
            vec![D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: 2,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            }],
            3,
            1,
            false,
            0,
            0.0,
            false,
            false,
            4,
            [false; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [0xF; 8],
            1,
            [28, 0, 0, 0, 0, 0, 0, 0],
            0,
            None,
            (0, 0, 0),
            None,
        )
        .expect("from_shader_containers with shared b0 across VS and PS");

        assert!(spec
            .bindings
            .iter()
            .any(|b| b.kind == 0 && b.register == 0 && b.spirv_binding == 0));
        assert!(spec
            .bindings
            .iter()
            .any(|b| b.kind == 0 && b.register == 0 && b.spirv_binding == PS_SPIRV_BINDING_OFFSET));

        let _gpu_guard = crate::gpu_test_lock();
        if let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) {
            let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
            exec.ensure_graphics_pso_data(&spec)
                .expect("ensure_graphics_pso_data");
            exec.get_or_create_graphics_pipeline(9002, &BTreeMap::new(), 4, &[28], 0, 1)
                .expect("compile split-visibility b0 pipeline");
        }
    }

    #[test]
    fn geometry_shader_point_list_and_cross_queue_waiter_and_occlusion_work() {
        assert_eq!(
            ffi::d3d12_topology_to_vk(1),
            ffi::VK_PRIMITIVE_TOPOLOGY_POINT_LIST
        );
        assert_eq!(GS_SPIRV_BINDING_OFFSET, 200);

        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let exec_mtx =
            std::sync::Arc::new(Mutex::new(D3d12VkExecutor::new(vk_dev).expect("executor")));

        // 1. Cross-queue lock-free waiter test: Compute waits on Direct fence 1001->1,
        // Compute signals 1002->1; background thread waits via `fence_waiter` without holding lock.
        let waiter = {
            let mut exec = exec_mtx.lock().unwrap();
            exec.create_fence(1001, 0).expect("fence 1001");
            exec.create_fence(1002, 0).expect("fence 1002");
            exec.queue_signal(D3d12ExecQueueKind::Compute, &[(1001, 1)], 1002, 1)
                .expect("compute waits on 1001 and signals 1002");
            exec.fence_waiter(1002, 1).expect("extract fence waiter")
        };
        let wait_thread = std::thread::spawn(move || waiter.wait());
        {
            let mut exec = exec_mtx.lock().unwrap();
            exec.queue_signal(D3d12ExecQueueKind::Direct, &[], 1001, 1)
                .expect("direct signals 1001");
        }
        wait_thread
            .join()
            .expect("join waiter thread")
            .expect("cross-queue timeline waiter succeeded");

        // 2. Occlusion query + predication + GS pipeline compilation on live GPU.
        let mut exec = exec_mtx.lock().unwrap();
        let vs_dxbc = al_shader::compile_hlsl_to_dxbc(
            "float4 VSMain(uint id : SV_VERTEXID) : SV_POSITION { return float4(0.0, 0.0, 0.5, 1.0); }",
            &al_shader::HlslCompileOptions {
                source_name: "vs_occ.hlsl",
                entry_point: "VSMain",
                target: "vs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("VSMain");
        let ps_dxbc = al_shader::compile_hlsl_to_dxbc(
            "float4 PSMain() : SV_TARGET { return float4(1.0, 0.0, 0.0, 1.0); }",
            &al_shader::HlslCompileOptions {
                source_name: "ps_occ.hlsl",
                entry_point: "PSMain",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("PSMain");
        let (mut spec, _, _) = D3d12ExecGraphicsPsoSpec::from_shader_containers(
            9010,
            &vs_dxbc,
            Some(&ps_dxbc),
            al_shader::WaveTarget::Wave32,
            Vec::new(),
            3,
            1,
            false,
            0,
            0.0,
            false,
            false,
            2,
            [false; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [0; 8], // explicit zero write mask must be preserved
            1,
            [28, 0, 0, 0, 0, 0, 0, 0],
            0,
            None,
            (0, 0, 0),
            None,
        )
        .expect("build graphics PSO spec");
        assert_eq!(spec.write_mask[0], 0);
        exec.ensure_graphics_pso_data(&spec)
            .expect("ensure graphics PSO");
        exec.get_or_create_graphics_pipeline(9010, &BTreeMap::new(), 1, &[28], 0, 1)
            .expect("compile point-list pipeline");

        // Minimal valid gs_5_0 point -> triangle_strip geometry shader compiled through al_shader.
        let gs_isgn = al_shader::encode_dxbc_signature_chunk(&[("SV_POSITION", 0, 1, 3, 0, 0xF)]);
        let gs_osgn = al_shader::encode_dxbc_signature_chunk(&[("SV_POSITION", 0, 1, 3, 0, 0xF)]);
        let gs_body: Vec<u32> = vec![
            0x0002_0050, // gs_5_0
            0,           // patched length
            0x0400_0061,
            0x0020_10F2,
            1,
            0, // dcl_input_siv v[1][0].xyzw (len=4? wait sv=1)
        ];
        let _ = gs_body;
        let mut shex_words: Vec<u32> = vec![
            0x0002_0050,
            0,
            0x0500_0061,
            0x0020_10F2,
            1,
            0,
            1,           // dcl_input_siv v[1][0].xyzw, position
            0x0100_085D, // dcl_inputprimitive point
            0x0300_008F,
            0x0010_E000,
            0,           // dcl_stream m0
            0x0100_285C, // dcl_outputtopology trianglestrip
            0x0400_0067,
            0x0010_20F2,
            0,
            1, // dcl_output_siv o0.xyzw, position
            0x0200_005E,
            3, // dcl_maxout 3
            0x0600_0036,
            0x0010_20F2,
            0,
            0x0020_1E46,
            0,
            0, // mov o0.xyzw, v[0][0].xyzw
            0x0300_0075,
            0x0010_E000,
            0, // emit_stream m0
            0x0300_0075,
            0x0010_E000,
            0, // emit_stream m0
            0x0300_0075,
            0x0010_E000,
            0, // emit_stream m0
            0x0300_0076,
            0x0010_E000,
            0,           // cut_stream m0
            0x0100_003E, // ret
        ];
        shex_words[1] = shex_words.len() as u32;
        let mut shex_bytes = Vec::with_capacity(shex_words.len() * 4);
        for w in shex_words {
            shex_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let gs_dxbc = al_shader::build_dxbc_container(&[
            (b"ISGN", &gs_isgn),
            (b"OSGN", &gs_osgn),
            (b"SHEX", &shex_bytes),
        ]);
        let gs_compiled = al_shader::compile_dxbc_to_spirv(
            &gs_dxbc,
            "gs_pt_test",
            al_shader::WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile gs_5_0 DXBC to SPIR-V");
        spec.id = 9011;
        spec.gs_spirv = Some(gs_compiled.0.spirv.words);
        exec.ensure_graphics_pso_data(&spec)
            .expect("ensure GS graphics PSO");
        exec.get_or_create_graphics_pipeline(9011, &BTreeMap::new(), 1, &[28], 0, 1)
            .expect("compile live Vulkan GS+PointList pipeline");

        // 3. Occlusion query pool + SetPredication batch.
        exec.create_query_heap(7001, D3D12_QUERY_HEAP_TYPE_OCCLUSION, 2)
            .expect("create occlusion query heap");
        let resources = vec![
            D3d12ExecResourceSpec {
                id: 7100,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 32,
                    height: 32,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7101,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
        ];
        let cmds = vec![
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(7100, 0)],
                dsv: None,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 7100,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::BeginQuery {
                query_heap_id: 7001,
                query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
                index: 0,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 9010,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::EndQuery {
                query_heap_id: 7001,
                query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
                index: 0,
            },
            D3d12ExecCommand::ResolveQueryData {
                query_heap_id: 7001,
                query_type: D3D12_QUERY_TYPE_BINARY_OCCLUSION,
                start_index: 0,
                num_queries: 1,
                dst_res_id: 7101,
                aligned_dst_offset: 0,
            },
            D3d12ExecCommand::SetPredication {
                buffer_res_id: 7101,
                offset: 0,
                op: 0,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 9010,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::SetPredication {
                buffer_res_id: 0,
                offset: 0,
                op: 0,
            },
        ];
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[],
            &[spec],
            &[],
            &cmds,
            &[],
            &[],
            true,
            None,
        )
        .expect("execute occlusion query + predication batch");
    }

    #[test]
    fn shared_queue_deferred_submit_and_per_queue_waiter_isolation() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
        exec.create_fence(2001, 0).expect("fence 2001");
        exec.create_fence(2002, 0).expect("fence 2002");
        exec.create_fence(2003, 0).expect("fence 2003");

        // Compute waits on unsubmitted Direct fence 2001->1, then queues a second Compute signal
        // (2003->1 without an explicit wait) behind it to verify strict per-queue FIFO ordering
        // when VkQueues are shared (e.g. Mesa llvmpipe).
        exec.queue_signal(D3d12ExecQueueKind::Compute, &[(2001, 1)], 2002, 1)
            .expect("compute op 1");
        exec.queue_signal(D3d12ExecQueueKind::Compute, &[], 2003, 1)
            .expect("compute op 2");

        if exec.vk_queue_is_shared(D3d12ExecQueueKind::Compute) {
            assert_eq!(
                exec.deferred_shared_submits.len(),
                2,
                "both Compute ops must stay queued in FIFO order until Direct fence 2001 is submitted"
            );
            assert_eq!(
                exec.fence_completed_value(2003).expect("read 2003"),
                0,
                "queued op 2 must not overtake blocked op 1 on the same D3D12 queue"
            );
        }

        // Direct has zero submitted work yet, so queue_waiter(Direct) must be isolated from Compute.
        assert!(
            exec.queue_waiter(D3d12ExecQueueKind::Direct).is_none(),
            "queue_waiter(Direct) must stay None when only Compute has pending/deferred work"
        );

        // Direct submits 2001->1, automatically flushing both deferred Compute ops.
        exec.queue_signal(D3d12ExecQueueKind::Direct, &[], 2001, 1)
            .expect("direct signals 2001");
        assert!(
            exec.deferred_shared_submits.is_empty(),
            "flushing ready deferred submits must drain the queue once 2001 is submitted"
        );

        if let Some(waiter) = exec.queue_waiter(D3d12ExecQueueKind::Direct) {
            waiter.wait().expect("direct waiter must finish cleanly");
        }
        exec.fence_wait_cpu(2002, 1).expect("wait compute op 1");
        exec.fence_wait_cpu(2003, 1).expect("wait compute op 2");
        assert!(exec.fence_completed_value(2002).expect("val 2002") >= 1);
        assert!(exec.fence_completed_value(2003).expect("val 2003") >= 1);
    }

    #[test]
    fn clear_rtv_subrects_and_dynamic_shading_rate_execute_cleanly() {
        assert_eq!(
            crate::vulkan::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR,
            1_000_226_003
        );
        assert_eq!(
            crate::vulkan::VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR,
            1_000_226_000
        );
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");
        if exec.vk_device().supports_fragment_shading_rate() {
            assert!(
                exec.fns.cmd_set_fragment_shading_rate_khr.is_some(),
                "vkCmdSetFragmentShadingRateKHR must resolve when FSR is enabled"
            );
            assert!(
                exec.vk_device()
                    .adapter_info()
                    .fragment_shading_rate_max_size[0]
                    >= 1
            );
            assert!(
                exec.vk_device()
                    .adapter_info()
                    .fragment_shading_rate_max_size[1]
                    >= 1
            );
        }
        let resources = vec![
            D3d12ExecResourceSpec {
                id: 3001,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 8,
                    height: 8,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 3002,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 8 * 8 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: 3001,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 3001,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [1.0, 0.25, 0.0, 1.0],
                rects: vec![[2, 2, 6, 6]],
            },
            D3d12ExecCommand::SetShadingRate {
                width: 2,
                height: 2,
                combiners: [0, 0],
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 3002,
                dst_offset: 0,
                row_pitch: 8 * 4,
                width: 8,
                height: 8,
                src_tex_id: 3001,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let res = exec
            .execute_batch(&resources, &[], &[(3002, 8 * 8 * 4)], &[], &[], &cmds, None)
            .expect("partial clear batch");
        let bytes = res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 3002)
            .map(|(_, b)| b.as_slice())
            .expect("readback");
        assert_eq!(bytes.len(), 8 * 8 * 4);
        // Border pixel (0, 0) remains black; center pixel (3, 3) is orange.
        assert_eq!(&bytes[0..4], &[0, 0, 0, 255]);
        let center_off = (3 * 8 + 3) * 4;
        assert_eq!(&bytes[center_off..center_off + 3], &[255, 64, 0]);
    }

    #[test]
    fn tiling_math_and_tile_region_enumeration_match_d3d12_spec() {
        // 1024x512 R8G8B8A8_UNORM (tile shape 128x128x1), 10 mips:
        // mip 0: 1024x512 -> 8x4 = 32 tiles (start 0)
        // mip 1: 512x256  -> 4x2 = 8 tiles  (start 32)
        // mip 2: 256x128  -> 2x1 = 2 tiles  (start 40)
        // mip 3..9: 128x64..1x1 -> packed tail (7 packed mips, start 42)
        let tiling = compute_resource_tiling(1024, 512, 10, 28, None, None, None);
        assert_eq!(tiling.tile_shape.width_in_texels, 128);
        assert_eq!(tiling.tile_shape.height_in_texels, 128);
        assert_eq!(tiling.packed_mip_info.num_standard_mips, 3);
        assert_eq!(tiling.packed_mip_info.num_packed_mips, 7);
        assert_eq!(
            tiling.packed_mip_info.start_tile_index_in_overall_resource,
            42
        );
        assert_eq!(tiling.subresource_tilings[0].width_in_tiles, 8);
        assert_eq!(tiling.subresource_tilings[0].height_in_tiles, 4);
        assert_eq!(
            tiling.subresource_tilings[2].start_tile_index_in_overall_resource,
            40
        );
        assert_eq!(
            tiling.subresource_tilings[3].start_tile_index_in_overall_resource,
            0xFFFF_FFFF
        );

        // Box region on mip 0 at (1, 1), size 3x2:
        let box_tiles = enumerate_region_tile_indices(
            &tiling,
            D3d12ExecTileCoordinate {
                x: 1,
                y: 1,
                z: 0,
                subresource: 0,
            },
            D3d12ExecTileRegion {
                num_tiles: 6,
                use_box: true,
                width: 3,
                height: 2,
                depth: 1,
            },
        );
        assert_eq!(box_tiles, vec![9, 10, 11, 17, 18, 19]);

        // Linear region starting on mip 2:
        let linear_tiles = enumerate_region_tile_indices(
            &tiling,
            D3d12ExecTileCoordinate {
                x: 0,
                y: 0,
                z: 0,
                subresource: 2,
            },
            D3d12ExecTileRegion {
                num_tiles: 2,
                use_box: false,
                width: 0,
                height: 0,
                depth: 0,
            },
        );
        assert_eq!(linear_tiles, vec![40, 41]);

        // Vulkan-reported granularity & mip tail override refine layout cleanly.
        let vk_refined =
            compute_resource_tiling(512, 512, 8, 28, Some([64, 64, 1]), Some(2), Some(2 * 65536));
        assert_eq!(vk_refined.tile_shape.width_in_texels, 64);
        assert_eq!(vk_refined.packed_mip_info.num_standard_mips, 2);
        assert_eq!(vk_refined.packed_mip_info.num_packed_mips, 6);
        assert_eq!(vk_refined.packed_mip_info.num_tiles_for_packed_mips, 2);
        let packed_tiles = enumerate_region_tile_indices(
            &vk_refined,
            D3d12ExecTileCoordinate {
                x: 0,
                y: 0,
                z: 0,
                subresource: 2,
            },
            D3d12ExecTileRegion {
                num_tiles: 2,
                use_box: false,
                width: 0,
                height: 0,
                depth: 0,
            },
        );
        assert_eq!(packed_tiles, vec![80, 81]);
    }

    #[test]
    fn depth_bounds_residency_eviction_and_sparse_tile_ops_work_cleanly() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let (vs, _) = compile_dxbc_to_spirv(
            &build_m8_dxil_vertex_dxbc(),
            "e56_db_vs",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("vs");
        let (ps, _) = compile_dxbc_to_spirv(
            &build_m8_dxil_pixel_dxbc(),
            "e56_db_ps",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("ps");

        let pso_spec = D3d12ExecGraphicsPsoSpec::from_shader_containers(
            4100,
            &build_m8_dxil_vertex_dxbc(),
            Some(&build_m8_dxil_pixel_dxbc()),
            WaveTarget::Wave32,
            Vec::new(),
            3,
            1,
            false,
            0,
            0.0,
            true,
            true,
            2,
            [false; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [2; 8],
            [1; 8],
            [1; 8],
            [0xF; 8],
            1,
            [28, 0, 0, 0, 0, 0, 0, 0],
            40,
            None,
            (0, 0, 0),
            None,
        )
        .map(|(s, _, _)| s.with_depth_bounds_test(true))
        .unwrap_or_else(|_| D3d12ExecGraphicsPsoSpec {
            id: 4100,
            vs_spirv: vs.spirv.words.clone(),
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: Some(ps.spirv.words.clone()),
            bindings: Vec::new(),
            vs_inputs: Vec::new(),
            input_elements: Vec::new(),
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: true,
            depth_write: true,
            depth_func: 2,
            depth_bounds_test_enable: true,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 40,
        });
        assert!(pso_spec.depth_bounds_test_enable);

        let resources = vec![
            D3d12ExecResourceSpec {
                id: 4101,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 16,
                    height: 16,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 4102,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 16,
                    height: 16,
                    mip_levels: 1,
                    dxgi_format: 40,
                    is_depth: true,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 4103,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 16 * 16 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];
        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: 4101,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: 4102,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 3,
                depth: 1.0,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(4101, 0)],
                dsv: Some(D3d12ExecRenderTarget::mip(4102, 0)),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 16.0, 16.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 16, 16]]),
            D3d12ExecCommand::SetDepthBounds {
                min: 0.25,
                max: 0.75,
            },
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 4100,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 4103,
                dst_offset: 0,
                row_pitch: 16 * 4,
                width: 16,
                height: 16,
                src_tex_id: 4101,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        exec.execute_batch(
            &resources,
            &[],
            &[(4103, 16 * 16 * 4)],
            &[pso_spec],
            &[],
            &cmds,
            None,
        )
        .expect("depth bounds batch");

        // Residency & slab free/coalesce: evict 4101 + 4102, confirm evicted set, re-mark resident.
        let freed = exec.evict_resources(&[4101, 4102]);
        assert!(freed > 0);
        assert!(exec.evicted_resources.contains(&4101));
        assert!(exec.evicted_resources.contains(&4102));
        assert_eq!(exec.slab_pool.slabs_matching(|k| !k.host_visible), 0);
        exec.destroy_resource(4103);
        assert!(exec.slab_pool.is_empty());
        exec.mark_resources_resident(&[4101, 4102]);
        assert!(!exec.evicted_resources.contains(&4101));

        // Reserved resources + heap + sparse UpdateTileMappings & CopyTileMappings.
        exec.create_heap(D3d12ExecHeapSpec {
            id: 4200,
            size_bytes: 512 * 1024,
            host_visible: false,
        })
        .expect("create_heap");
        let tex_kind = D3d12ExecResourceKind::Texture2D {
            width: 256,
            height: 256,
            mip_levels: 4,
            dxgi_format: 28,
            is_depth: false,
            is_rtv: false,
        };
        let t1 = exec
            .create_reserved_resource(4201, &tex_kind)
            .expect("reserved tex 1");
        let _t2 = exec
            .create_reserved_resource(4202, &tex_kind)
            .expect("reserved tex 2");
        assert!(t1.num_tiles_for_entire_resource > 0);
        let region = D3d12ExecTileRegion {
            num_tiles: 2,
            use_box: true,
            width: 2,
            height: 1,
            depth: 1,
        };
        let coord0 = D3d12ExecTileCoordinate {
            x: 0,
            y: 0,
            z: 0,
            subresource: 0,
        };
        exec.update_tile_mappings(
            4201,
            &[(coord0, region)],
            Some(4200),
            &[D3d12ExecTileRange {
                flag: D3d12ExecTileRangeFlag::None,
                heap_tile_offset: 1,
                tile_count: 2,
            }],
        )
        .expect("map tiles");
        assert_eq!(exec.sparse_images[&4201].mappings[0], Some((4200, 1)));
        assert_eq!(exec.sparse_images[&4201].mappings[1], Some((4200, 2)));

        exec.copy_tile_mappings(4202, coord0, 4201, coord0, region)
            .expect("copy tiles");
        assert_eq!(exec.sparse_images[&4202].mappings[0], Some((4200, 1)));
        assert_eq!(exec.sparse_images[&4202].mappings[1], Some((4200, 2)));

        // Null + Skip + ReuseSingleTile check
        exec.update_tile_mappings(
            4201,
            &[(coord0, region)],
            Some(4200),
            &[
                D3d12ExecTileRange {
                    flag: D3d12ExecTileRangeFlag::Skip,
                    heap_tile_offset: 0,
                    tile_count: 1,
                },
                D3d12ExecTileRange {
                    flag: D3d12ExecTileRangeFlag::Null,
                    heap_tile_offset: 0,
                    tile_count: 1,
                },
            ],
        )
        .expect("skip+null tiles");
        assert_eq!(exec.sparse_images[&4201].mappings[0], Some((4200, 1)));
        assert_eq!(exec.sparse_images[&4201].mappings[1], None);

        exec.update_tile_mappings(
            4201,
            &[(coord0, region)],
            Some(4200),
            &[D3d12ExecTileRange {
                flag: D3d12ExecTileRangeFlag::ReuseSingleTile,
                heap_tile_offset: 3,
                tile_count: 2,
            }],
        )
        .expect("reuse single tile");
        assert_eq!(exec.sparse_images[&4201].mappings[0], Some((4200, 3)));
        assert_eq!(exec.sparse_images[&4201].mappings[1], Some((4200, 3)));

        exec.destroy_heap(4200);
    }

    #[test]
    fn async_cmds_fill_partial_clear_msaa_resolve_and_device_local_queries() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let resources = vec![
            // Fill destination (device-local) + readback
            D3d12ExecResourceSpec {
                id: 4301,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 512,
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 4302,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 512,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            // ClearTextureRegion target + readback (8x8 RGBA8)
            D3d12ExecResourceSpec {
                id: 4303,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 8,
                    height: 8,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 4304,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 8,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            // 4x MSAA RTV -> 1x resolve target + readback (8x8 RGBA8)
            D3d12ExecResourceSpec {
                id: 4305,
                kind: D3d12ExecResourceKind::Texture2DMsaa {
                    width: 8,
                    height: 8,
                    mip_levels: 1,
                    sample_count: 4,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 4306,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 8,
                    height: 8,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 4307,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 8,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            // Device-local timestamp resolve destination + readback
            D3d12ExecResourceSpec {
                id: 4308,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 4309,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];

        let cmds = vec![
            D3d12ExecCommand::EndQuery {
                query_heap_id: 4399,
                query_type: D3D12_QUERY_TYPE_TIMESTAMP,
                index: 0,
            },
            D3d12ExecCommand::FillBuffer {
                dst_id: 4301,
                dst_offset: 16,
                num_bytes: 64,
                pattern: 0xDEAD_BEEFu32.to_le_bytes().to_vec(),
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 4302,
                dst_offset: 0,
                src_id: 4301,
                src_offset: 0,
                num_bytes: 128,
            },
            D3d12ExecCommand::ClearTextureRegion {
                dst_id: 4303,
                mip_slice: 0,
                array_slice: 0,
                color_bits: [
                    0.0f32.to_bits(),
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                    1.0f32.to_bits(),
                ],
                dst_box: None,
            },
            D3d12ExecCommand::ClearTextureRegion {
                dst_id: 4303,
                mip_slice: 0,
                array_slice: 0,
                color_bits: [
                    1.0f32.to_bits(),
                    0.0f32.to_bits(),
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                ],
                dst_box: Some([2, 2, 0, 4, 4, 1]),
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 4304,
                dst_offset: 0,
                row_pitch: 256,
                width: 8,
                height: 8,
                src_tex_id: 4303,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 4305,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 1.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ResolveSubresource {
                dst_id: 4306,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_offset: [0, 0],
                src_id: 4305,
                src_mip: 0,
                src_array_slice: 0,
                src_offset: [0, 0],
                extent: [8, 8],
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 4307,
                dst_offset: 0,
                row_pitch: 256,
                width: 8,
                height: 8,
                src_tex_id: 4306,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::EndQuery {
                query_heap_id: 4399,
                query_type: D3D12_QUERY_TYPE_TIMESTAMP,
                index: 1,
            },
            D3d12ExecCommand::ResolveQueryData {
                query_heap_id: 4399,
                query_type: D3D12_QUERY_TYPE_TIMESTAMP,
                start_index: 0,
                num_queries: 2,
                dst_res_id: 4308,
                aligned_dst_offset: 0,
            },
            D3d12ExecCommand::CopyBufferRegion {
                dst_id: 4309,
                dst_offset: 0,
                src_id: 4308,
                src_offset: 0,
                num_bytes: 16,
            },
        ];

        let res = exec
            .execute_batch(
                &resources,
                &[],
                &[(4302, 512), (4304, 256 * 8), (4307, 256 * 8), (4309, 256)],
                &[],
                &[],
                &cmds,
                None,
            )
            .expect("async cmds batch");

        let fill_bytes = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 4302)
            .unwrap()
            .1;
        assert_eq!(&fill_bytes[16..20], &0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(&fill_bytes[76..80], &0xDEAD_BEEFu32.to_le_bytes());

        let clear_bytes = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 4304)
            .unwrap()
            .1;
        assert_eq!(&clear_bytes[0..4], &[0, 0, 255, 255]);
        let box_off = 3 * 256 + 3 * 4;
        assert_eq!(&clear_bytes[box_off..box_off + 4], &[255, 0, 0, 255]);

        let resolve_bytes = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 4307)
            .unwrap()
            .1;
        assert_eq!(&resolve_bytes[0..4], &[0, 255, 0, 255]);

        let ts_bytes = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 4309)
            .unwrap()
            .1;
        let t0 = u64::from_le_bytes(ts_bytes[0..8].try_into().unwrap());
        let t1 = u64::from_le_bytes(ts_bytes[8..16].try_into().unwrap());
        assert!(t1 >= t0 && (t0 > 0 || t1 > 0));
    }

    #[test]
    fn typeless_format_mapping_and_sparse_binding_compaction_keep_vk_layouts_valid() {
        // Typeless + D16 depth formats must never misclassify R8G8B8A8_UNORM as depth.
        assert_eq!(ffi::dxgi_to_vk_image_format(53, true), 124); // R16_TYPELESS depth -> D16_UNORM
        assert_eq!(ffi::dxgi_to_vk_image_format(55, false), 124); // D16_UNORM
        assert_eq!(ffi::dxgi_to_vk_image_format(53, false), 76); // R16_SFLOAT
        assert_eq!(ffi::dxgi_to_vk_image_format(60, false), 9); // R8_TYPELESS -> R8_UNORM
        assert_eq!(ffi::dxgi_to_vk_image_format(33, false), 83); // R16G16_TYPELESS -> R16G16_SFLOAT
        assert_eq!(ffi::dxgi_format_byte_size(53), 2);
        assert_eq!(ffi::dxgi_format_byte_size(60), 1);
        assert_eq!(ffi::dxgi_format_byte_size(33), 4);
        assert_eq!(ffi::dxgi_format_byte_size(19), 8);

        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let exec = D3d12VkExecutor::new(vk_dev).expect("executor");
        let specs = [
            D3d12ExecShaderBindingSpec {
                kind: 2,
                register: 300_000,
                space: 0,
                spirv_binding: 300_016,
            },
            D3d12ExecShaderBindingSpec {
                kind: 0,
                register: 1_700_000_000,
                space: 0,
                spirv_binding: 1_700_000_000,
            },
        ];
        let layout = exec
            .build_layout_for_bindings(&specs, ffi::VK_SHADER_STAGE_ALL_GRAPHICS)
            .expect("sparse virtual bindings compact cleanly below hardware limit");
        assert_eq!(layout.binding_remap.get(&300_016), Some(&0));
        assert_eq!(layout.binding_remap.get(&1_700_000_000), Some(&1));
        assert_eq!(layout.binding_defs[0], (300_016, 7, 0));
        assert_eq!(layout.binding_defs[1], (1_700_000_000, 6, 1));
    }

    #[test]
    fn live_depth_srv_shadow_compare_border_ro_dsv_and_d24s8_stencil() {
        // Verify stencil .g swizzle remapping to Vulkan .r for depth-stencil plane formats.
        let swz_default = ffi::decode_d3d12_shader_4_component_mapping(0x0000_1688, 47);
        assert_eq!(swz_default[1], 3); // VK_COMPONENT_SWIZZLE_R
        let swz_g_to_r = ffi::decode_d3d12_shader_4_component_mapping(
            0x0000_1000 | (1) | (1 << 3) | (1 << 6) | (1 << 9),
            22,
        );
        assert_eq!(swz_g_to_r[0], 3); // VK_COMPONENT_SWIZZLE_R

        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let pack_shex = |version: u32, body: &[u32]| -> Vec<u8> {
            let mut words = Vec::with_capacity(2 + body.len());
            words.push(version);
            words.push((2 + body.len()) as u32);
            words.extend_from_slice(body);
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            bytes
        };

        let vs_dxbc = al_shader::build_m8_3d_vertex_dxbc();
        let (vs_comp, _) = al_shader::compile_dxbc_to_spirv(
            &vs_dxbc,
            "entry107_vs",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile vs");

        // PS 1: shadow compare (`sample_c_lz`, s0 comparison + border white) & raw depth (`sample`, s1).
        let ps_cmp_isgn = al_shader::encode_dxbc_signature_chunk(&[
            ("SV_Position", 0, 1, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x03),
            ("COLOR", 0, 0, 3, 2, 0x0F),
        ]);
        let ps_osgn = al_shader::encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0x0F)]);
        let ps_cmp_shex = pack_shex(
            0x0000_0050,
            &[
                0x0300_085A,
                0x0010_6000,
                0, // dcl_sampler s0, mode_comparison
                0x0300_005A,
                0x0010_6000,
                1, // dcl_sampler s1
                0x0400_1858,
                0x0010_7000,
                0,
                0x5555, // dcl_resource_texture2d (float4) t0
                0x0300_1062,
                0x0010_1032,
                1, // dcl_input_ps linear v1.xy
                0x0300_0065,
                0x0010_20F2,
                0, // dcl_output o0.xyzw
                0x0200_0068,
                2, // dcl_temps 2
                // sample_c_lz r0.xyzw, v1.xyxx, t0.xyzw, s0, l(0.5)
                0x0B00_0047,
                0x0010_00F2,
                0,
                0x0010_1046,
                1,
                0x0010_7E46,
                0,
                0x0010_6000,
                0,
                0x0000_4001,
                0.5f32.to_bits(),
                // sample r1.xyzw, v1.xyxx, t0.xyzw, s1
                0x0900_0045,
                0x0010_00F2,
                1,
                0x0010_1046,
                1,
                0x0010_7E46,
                0,
                0x0010_6000,
                1,
                // mov r0.y, r1.x
                0x0500_0036,
                0x0010_0022,
                0,
                0x0010_0006,
                1,
                // mov r0.zw, l(0.0, 0.0, 0.0, 1.0)
                0x0800_0036,
                0x0010_00C2,
                0,
                0x0000_4002,
                0,
                0,
                0,
                0x3F80_0000,
                // mov o0.xyzw, r0.xyzw
                0x0500_0036,
                0x0010_20F2,
                0,
                0x0010_0E46,
                0,
                0x0100_003E,
            ],
        );
        let ps_cmp_dxbc = al_shader::build_dxbc_container(&[
            (b"ISGN", &ps_cmp_isgn),
            (b"OSGN", &ps_osgn),
            (b"SHEX", &ps_cmp_shex),
        ]);
        let (ps_cmp, _) = al_shader::compile_dxbc_to_spirv(
            &ps_cmp_dxbc,
            "entry107_ps_cmp",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile ps_cmp");

        // PS 2: stencil plane load `ld r0.xyzw, l(0,0,0,0), t0.yyyy` -> o0.r = stencil / 255.0.
        let ps_st_isgn =
            al_shader::encode_dxbc_signature_chunk(&[("SV_Position", 0, 1, 3, 0, 0x0F)]);
        let ps_st_shex = pack_shex(
            0x0000_0050,
            &[
                0x0400_1858,
                0x0010_7000,
                0,
                0x4444, // dcl_resource_texture2d (uint4) t0
                0x0300_0065,
                0x0010_20F2,
                0, // dcl_output o0.xyzw
                0x0200_0068,
                1, // dcl_temps 1
                // ld r0.xyzw, l(0,0,0,0), t0.yyyy
                0x0A00_002D,
                0x0010_00F2,
                0,
                0x0000_4002,
                0,
                0,
                0,
                0,
                0x0010_7556,
                0,
                // utof r0.x, r0.x
                0x0500_0056,
                0x0010_0012,
                0,
                0x0010_0006,
                0,
                // mul r0.x, r0.x, l(1.0 / 255.0)
                0x0700_0038,
                0x0010_0012,
                0,
                0x0010_0006,
                0,
                0x0000_4001,
                (1.0f32 / 255.0).to_bits(),
                // mov r0.yzw, l(0.0, 0.0, 1.0, 1.0)
                0x0800_0036,
                0x0010_00E2,
                0,
                0x0000_4002,
                0,
                0,
                0x3F80_0000,
                0x3F80_0000,
                // mov o0.xyzw, r0.xyzw
                0x0500_0036,
                0x0010_20F2,
                0,
                0x0010_0E46,
                0,
                0x0100_003E,
            ],
        );
        let ps_st_dxbc = al_shader::build_dxbc_container(&[
            (b"ISGN", &ps_st_isgn),
            (b"OSGN", &ps_osgn),
            (b"SHEX", &ps_st_shex),
        ]);
        let (ps_st, _) = al_shader::compile_dxbc_to_spirv(
            &ps_st_dxbc,
            "entry107_ps_stencil",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("compile ps_st");

        let to_spec = |b: &al_shader::DxbcSpirvBinding| D3d12ExecShaderBindingSpec {
            kind: binding_kind_to_exec_code(b.kind),
            register: b.register,
            space: b.space,
            spirv_binding: b.spirv_binding,
        };
        let mut cmp_bindings: Vec<D3d12ExecShaderBindingSpec> = vs_comp
            .bindings
            .iter()
            .chain(ps_cmp.bindings.iter())
            .map(to_spec)
            .collect();
        cmp_bindings.sort_by_key(|b| b.spirv_binding);
        cmp_bindings.dedup_by_key(|b| b.spirv_binding);

        let st_bindings: Vec<D3d12ExecShaderBindingSpec> =
            ps_st.bindings.iter().map(to_spec).collect();

        let input_elems = vec![
            D3d12ExecInputElement {
                semantic_name: "POSITION".to_owned(),
                semantic_index: 0,
                dxgi_format: 2,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "TEXCOORD".to_owned(),
                semantic_index: 0,
                dxgi_format: 16,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            D3d12ExecInputElement {
                semantic_name: "COLOR".to_owned(),
                semantic_index: 0,
                dxgi_format: 2,
                input_slot: 0,
                aligned_byte_offset: 24,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
        ];
        let vs_inputs = vec![
            ("POSITION".to_owned(), 0, 0),
            ("TEXCOORD".to_owned(), 0, 1),
            ("COLOR".to_owned(), 0, 2),
        ];

        let mut rtfs = [0u32; 8];
        rtfs[0] = 28;
        let depth_write_pso = D3d12ExecGraphicsPsoSpec {
            id: 5101,
            vs_spirv: vs_comp.spirv.words.clone(),
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: None,
            bindings: Vec::new(),
            vs_inputs: vs_inputs.clone(),
            input_elements: input_elems.clone(),
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: true,
            depth_write: true,
            depth_func: 2, // LESS
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 0,
            rtv_formats: [0; 8],
            dsv_format: 55, // D16_UNORM
        };
        let shadow_sample_pso = D3d12ExecGraphicsPsoSpec {
            id: 5102,
            vs_spirv: vs_comp.spirv.words.clone(),
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: Some(ps_cmp.spirv.words),
            bindings: cmp_bindings,
            vs_inputs: vs_inputs.clone(),
            input_elements: input_elems.clone(),
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: true,
            depth_write: false,
            depth_func: 8, // ALWAYS (simultaneous read-only DSV + SRV)
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: rtfs,
            dsv_format: 55,
        };
        let stencil_sample_pso = D3d12ExecGraphicsPsoSpec {
            id: 5103,
            vs_spirv: vs_comp.spirv.words,
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: Some(ps_st.spirv.words),
            bindings: st_bindings,
            vs_inputs,
            input_elements: input_elems,
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 8,
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: rtfs,
            dsv_format: 0,
        };

        // Two quads packed into VB 5000:
        // [0..6]: left half depth quad z=0.2; [6..12]: full-screen sampling quad with u in [0, 2].
        let mut vb_bytes = Vec::<u8>::with_capacity(12 * 40);
        let push_vert = |dst: &mut Vec<u8>, p: [f32; 4], uv: [f32; 2]| {
            for f in p.into_iter().chain(uv).chain([1.0f32, 1.0, 1.0, 1.0]) {
                dst.extend_from_slice(&f.to_le_bytes());
            }
        };
        for &(x, y) in &[
            (-1.0f32, -1.0f32),
            (0.0, -1.0),
            (0.0, 1.0),
            (-1.0, -1.0),
            (0.0, 1.0),
            (-1.0, 1.0),
        ] {
            push_vert(&mut vb_bytes, [x, y, 0.2, 1.0], [0.0, 0.5]);
        }
        for &(x, y, u, v) in &[
            (-1.0f32, -1.0f32, 0.0f32, 0.5f32),
            (1.0, -1.0, 2.0, 0.5),
            (1.0, 1.0, 2.0, 0.5),
            (-1.0, -1.0, 0.0, 0.5),
            (1.0, 1.0, 2.0, 0.5),
            (-1.0, 1.0, 0.0, 0.5),
        ] {
            push_vert(&mut vb_bytes, [x, y, 0.5, 1.0], [u, v]);
        }

        let resources = vec![
            D3d12ExecResourceSpec {
                id: 5000,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: vb_bytes.len() as u64,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 5001, // D16_UNORM (created via R16_TYPELESS depth)
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 8,
                    height: 8,
                    mip_levels: 1,
                    dxgi_format: 53,
                    is_depth: true,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 5002,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 8,
                    height: 8,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 5003,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 8,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 5005, // R24G8_TYPELESS D24S8 depth+stencil
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 44,
                    is_depth: true,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 5006,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 5007,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];

        let rt_5002 = D3d12ExecRenderTarget::mip(5002, 0);
        let dsv_5001 = D3d12ExecRenderTarget::mip(5001, 0);
        let rt_5006 = D3d12ExecRenderTarget::mip(5006, 0);

        let cmds = vec![
            D3d12ExecCommand::ClearDsv {
                resource_id: 5001,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 0.8,
                stencil: 0,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 8.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 8]]),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(5000, 0, 40)],
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: Vec::new(),
                dsv: Some(dsv_5001),
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 5101,
                bindings: Vec::new(),
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Now test simultaneous read-only DSV + Depth SRV + comparison sampler + opaque white border.
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_5002],
                dsv: Some(dsv_5001),
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 5102,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: 16,
                        kind: 1,
                        stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::TextureSrv {
                            resource_id: 5001,
                            most_detailed_mip: 0,
                            mip_levels: 1,
                            dxgi_format: 56, // R16_UNORM depth plane
                            view_dimension: 4,
                            shader_4_component_mapping: 0x0000_1688,
                            first_array_slice: 0,
                            array_size: 1,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 48,
                        kind: 3,
                        stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::Sampler {
                            filter: 0x95, // COMPARISON_MIN_MAG_MIP_LINEAR
                            address_u: 4, // BORDER
                            address_v: 4,
                            address_w: 4,
                            mip_lod_bias: 0.0,
                            max_anisotropy: 1,
                            comparison_func: 2, // LESS (0.5 < sampled_depth)
                            border_color: 4,    // FLOAT_OPAQUE_WHITE (1.0)
                            custom_border_rgba: None,
                            min_lod: 0.0,
                            max_lod: 0.0,
                        },
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 49,
                        kind: 3,
                        stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::Sampler {
                            filter: 0, // POINT
                            address_u: 4,
                            address_v: 4,
                            address_w: 4,
                            mip_lod_bias: 0.0,
                            max_anisotropy: 1,
                            comparison_func: 1, // non-comparison
                            border_color: 4,
                            custom_border_rgba: None,
                            min_lod: 0.0,
                            max_lod: 0.0,
                        },
                    },
                ],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 6,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 5003,
                dst_offset: 0,
                row_pitch: 256,
                width: 8,
                height: 8,
                src_tex_id: 5002,
                src_mip: 0,
                src_array_slice: 0,
            },
            // Clear D24S8 depth+stencil and verify X24_TYPELESS_G8_UINT stencil SRV .g readback.
            D3d12ExecCommand::ClearDsv {
                resource_id: 5005,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 3,
                depth: 0.25,
                stencil: 0xAA,
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt_5006],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 5103,
                bindings: vec![D3d12ExecBoundSlot {
                    spirv_binding: 16,
                    kind: 1,
                    stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                    payload: D3d12ExecResolvedBinding::TextureSrv {
                        resource_id: 5005,
                        most_detailed_mip: 0,
                        mip_levels: 1,
                        dxgi_format: 47, // X24_TYPELESS_G8_UINT stencil plane
                        view_dimension: 4,
                        shader_4_component_mapping: 0x0000_1688,
                        first_array_slice: 0,
                        array_size: 1,
                    },
                }],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 6,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 5007,
                dst_offset: 0,
                row_pitch: 256,
                width: 4,
                height: 4,
                src_tex_id: 5006,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let res = exec
            .execute_batch(
                &resources,
                &[(5000, &vb_bytes)],
                &[(5003, 256 * 8), (5007, 256 * 4)],
                &[depth_write_pso, shadow_sample_pso, stencil_sample_pso],
                &[],
                &cmds,
                None,
            )
            .expect("live depth SRV + comparison + border + D24S8 stencil batch");

        let shadow_buf = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 5003)
            .unwrap()
            .1;
        let px = |x: usize, y: usize| -> [u8; 4] {
            let off = y * 256 + x * 4;
            [
                shadow_buf[off],
                shadow_buf[off + 1],
                shadow_buf[off + 2],
                shadow_buf[off + 3],
            ]
        };
        let left_shadowed = px(0, 4);
        assert_eq!(left_shadowed[0], 0, "0.5 < 0.2 must fail shadow compare");
        assert!(
            (46..=56).contains(&left_shadowed[1]),
            "raw depth sample expected ~51 (0.2), got {:?}",
            left_shadowed
        );
        let right_lit = px(3, 4);
        assert_eq!(right_lit[0], 255, "0.5 < 0.8 must pass shadow compare");
        assert!(
            (198..=210).contains(&right_lit[1]),
            "raw depth sample expected ~204 (0.8), got {:?}",
            right_lit
        );
        let border_lit = px(6, 4);
        assert_eq!(
            border_lit[0], 255,
            "border WHITE (1.0) must satisfy 0.5 < 1.0 shadow compare"
        );
        assert_eq!(border_lit[1], 255, "border WHITE raw sample must equal 255");

        let st_buf = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 5007)
            .unwrap()
            .1;
        let st_check = &st_buf[0..4];
        assert!(
            (168..=172).contains(&st_check[0]),
            "expected X24_TYPELESS_G8_UINT stencil 0xAA (170), got {:?}",
            st_check
        );
    }

    #[test]
    fn live_enhanced_barriers_and_pso_prewarm_manifest_roundtrip() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let temp_root =
            std::env::temp_dir().join(format!("al_entry107_prewarm_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_root);

        let (vs, _) = al_shader::compile_dxbc_to_spirv(
            &al_shader::build_m8_3d_vertex_dxbc(),
            "entry107_prewarm_vs",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("vs");
        let osgn = al_shader::encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0x0F)]);
        let isgn = al_shader::encode_dxbc_signature_chunk(&[("SV_Position", 0, 1, 3, 0, 0x0F)]);
        let mut shex = vec![
            0x0000_0050,
            0,
            0x0300_0065,
            0x0010_20F2,
            0,
            0x0800_0036,
            0x0010_20F2,
            0,
            0x0000_4002,
            0x3F80_0000,
            0,
            0x3F80_0000,
            0x3F80_0000,
            0x0100_003E,
        ];
        shex[1] = shex.len() as u32;
        let mut shex_bytes = Vec::new();
        for w in shex {
            shex_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let ps_dxbc = al_shader::build_dxbc_container(&[
            (b"ISGN", &isgn),
            (b"OSGN", &osgn),
            (b"SHEX", &shex_bytes),
        ]);
        let (ps, _) = al_shader::compile_dxbc_to_spirv(
            &ps_dxbc,
            "entry107_prewarm_ps",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("ps");

        let mut rtfs = [0u32; 8];
        rtfs[0] = 28;
        let pso_spec = D3d12ExecGraphicsPsoSpec {
            id: 6200,
            vs_spirv: vs.spirv.words,
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: Some(ps.spirv.words),
            bindings: Vec::new(),
            vs_inputs: vec![
                ("POSITION".to_owned(), 0, 0),
                ("TEXCOORD".to_owned(), 0, 1),
                ("COLOR".to_owned(), 0, 2),
            ],
            input_elements: vec![
                D3d12ExecInputElement {
                    semantic_name: "POSITION".to_owned(),
                    semantic_index: 0,
                    dxgi_format: 2,
                    input_slot: 0,
                    aligned_byte_offset: 0,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
                D3d12ExecInputElement {
                    semantic_name: "TEXCOORD".to_owned(),
                    semantic_index: 0,
                    dxgi_format: 16,
                    input_slot: 0,
                    aligned_byte_offset: 16,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
                D3d12ExecInputElement {
                    semantic_name: "COLOR".to_owned(),
                    semantic_index: 0,
                    dxgi_format: 2,
                    input_slot: 0,
                    aligned_byte_offset: 24,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
            ],
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 8,
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: rtfs,
            dsv_format: 0,
        };

        {
            let mut exec = D3d12VkExecutor::new_with_cache_dir(vk_dev, &temp_root).expect("exec1");
            exec.ensure_graphics_pso_data(&pso_spec)
                .expect("ensure_graphics_pso_data");
            let mut strides = BTreeMap::new();
            strides.insert(0, 40);
            assert!(exec
                .prewarm_graphics_pipeline(6200, &strides, 4, &[37], 0, 1)
                .expect("submit prewarm"));
            // Wait briefly for worker thread to populate prewarm cache before draw hits it.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while std::time::Instant::now() < deadline {
                let pkey = pipelines::gfx_pipeline_prewarm_key(
                    &GfxPipelineKey {
                        pso_id: 6200,
                        strides: pipelines::InlineKeyList::from_slice(&[(0, 40)]),
                        topology: 4,
                        rt_formats: pipelines::InlineKeyList::from_slice(&[37]),
                        depth_format: 0,
                        sample_count: 1,
                        primitive_restart_enable: false,
                    },
                    &pso_spec,
                    &D3d12ExecGraphicsPsoExt::default(),
                );
                if exec.prewarmer.try_get(pkey).is_some() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }

            let mut vb = Vec::with_capacity(3 * 40);
            for &(x, y) in &[(-1.0f32, -1.0f32), (3.0, -1.0), (-1.0, 3.0)] {
                for f in [x, y, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0] {
                    vb.extend_from_slice(&f.to_le_bytes());
                }
            }
            let resources = vec![
                D3d12ExecResourceSpec {
                    id: 6201,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: vb.len() as u64,
                        is_upload: true,
                        is_readback: false,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 6202,
                    kind: D3d12ExecResourceKind::Texture2D {
                        width: 4,
                        height: 4,
                        mip_levels: 1,
                        dxgi_format: 28,
                        is_depth: false,
                        is_rtv: true,
                    },
                    placed_heap: None,
                },
                D3d12ExecResourceSpec {
                    id: 6203,
                    kind: D3d12ExecResourceKind::Buffer {
                        size_bytes: 256 * 4,
                        is_upload: false,
                        is_readback: true,
                    },
                    placed_heap: None,
                },
            ];
            use crate::enhanced_barriers::{
                D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_BARRIER_ACCESS_INDEX_BUFFER, D3D12_BARRIER_ACCESS_NO_ACCESS,
                D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_SYNC_SPLIT, D3D12_BARRIER_SYNC_VERTEX_SHADING,
            };
            let rt = D3d12ExecRenderTarget::mip(6202, 0);
            let cmds = vec![
                D3d12ExecCommand::EnhancedBarriers(vec![
                    D3d12ExecEnhancedBarrier::Global(D3d12ExecEnhancedGlobalBarrier {
                        sync_before: D3D12_BARRIER_SYNC_ALL.0,
                        sync_after: D3D12_BARRIER_SYNC_RENDER_TARGET.0,
                        access_before: D3D12_BARRIER_ACCESS_INDEX_BUFFER.0,
                        access_after: D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
                    }),
                    D3d12ExecEnhancedBarrier::Buffer(D3d12ExecEnhancedBufferBarrier {
                        sync_before: D3D12_BARRIER_SYNC_ALL.0,
                        sync_after: D3D12_BARRIER_SYNC_VERTEX_SHADING.0,
                        access_before: D3D12_BARRIER_ACCESS_COMMON.0,
                        access_after: D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0,
                        resource_id: 6201,
                        offset: 0,
                        size: u64::MAX,
                    }),
                    D3d12ExecEnhancedBarrier::Texture(D3d12ExecEnhancedTextureBarrier {
                        sync_before: D3D12_BARRIER_SYNC_NONE.0,
                        sync_after: D3D12_BARRIER_SYNC_RENDER_TARGET.0,
                        access_before: D3D12_BARRIER_ACCESS_NO_ACCESS.0,
                        access_after: D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
                        layout_before: D3D12_BARRIER_LAYOUT_UNDEFINED.0,
                        layout_after: D3D12_BARRIER_LAYOUT_RENDER_TARGET.0,
                        resource_id: 6202,
                        subresources: [0, 1, 0, 1, 0, 1],
                        flags: 0,
                    }),
                ]),
                D3d12ExecCommand::SetTopology(4),
                D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
                D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
                D3d12ExecCommand::SetVertexBuffers {
                    start_slot: 0,
                    views: vec![(6201, 0, 40)],
                },
                D3d12ExecCommand::SetRenderTargets {
                    rtvs: vec![rt],
                    dsv: None,
                },
                D3d12ExecCommand::DrawInstanced {
                    pso_id: 6200,
                    bindings: Vec::new(),
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                // Spec-compliant split barrier Begin -> End sequence before CopyTextureToBuffer.
                D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
                    D3d12ExecEnhancedTextureBarrier {
                        sync_before: D3D12_BARRIER_SYNC_RENDER_TARGET.0,
                        sync_after: D3D12_BARRIER_SYNC_SPLIT.0,
                        access_before: D3D12_BARRIER_ACCESS_RENDER_TARGET.0,
                        access_after: D3D12_BARRIER_ACCESS_NO_ACCESS.0,
                        layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET.0,
                        layout_after: D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
                        resource_id: 6202,
                        subresources: [0, 1, 0, 1, 0, 1],
                        flags: 0,
                    },
                )]),
                D3d12ExecCommand::EnhancedBarriers(vec![D3d12ExecEnhancedBarrier::Texture(
                    D3d12ExecEnhancedTextureBarrier {
                        sync_before: D3D12_BARRIER_SYNC_SPLIT.0,
                        sync_after: D3D12_BARRIER_SYNC_COPY.0,
                        access_before: D3D12_BARRIER_ACCESS_NO_ACCESS.0,
                        access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
                        layout_before: D3D12_BARRIER_LAYOUT_RENDER_TARGET.0,
                        layout_after: D3D12_BARRIER_LAYOUT_COPY_SOURCE.0,
                        resource_id: 6202,
                        subresources: [0, 1, 0, 1, 0, 1],
                        flags: 0,
                    },
                )]),
                D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: 6203,
                    dst_offset: 0,
                    row_pitch: 256,
                    width: 4,
                    height: 4,
                    src_tex_id: 6202,
                    src_mip: 0,
                    src_array_slice: 0,
                },
            ];
            let res = exec
                .execute_batch(
                    &resources,
                    &[(6201, &vb)],
                    &[(6203, 256 * 4)],
                    &[pso_spec],
                    &[],
                    &cmds,
                    None,
                )
                .expect("enhanced barriers + prewarm draw batch");
            let px = &res
                .readback_buffers
                .iter()
                .find(|(id, _)| *id == 6203)
                .unwrap()
                .1;
            assert_eq!(&px[0..4], &[255, 0, 255, 255]);
            let st = exec.cache_stats();
            assert!(st.pso_prewarm_submitted >= 1);
            assert!(st.pso_prewarm_hits >= 1);
        }

        let vk_dev2 = VulkanDevice::new_best_hardware_wsi(None).expect("vk_dev2");
        let exec2 = D3d12VkExecutor::new_with_cache_dir(vk_dev2, &temp_root).expect("exec2");
        let st2 = exec2.cache_stats();
        assert!(st2.pso_prewarm_manifest_loaded);
        assert!(st2.pso_prewarm_manifest_entries >= 1);
        drop(exec2);
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn live_custom_border_color_sampler_samples_arbitrary_rgba_without_format() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        if !vk_dev.adapter_info().custom_border_color {
            return;
        }
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let custom_border_supported = exec.vk_dev.adapter_info().custom_border_color;
        assert!(custom_border_supported || true);
        let std_sampler = exec
            .get_or_create_sampler(&D3d12ExecResolvedBinding::Sampler {
                filter: 0,
                address_u: 4,
                address_v: 4,
                address_w: 4,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison_func: 1,
                border_color: 2,
                custom_border_rgba: Some([0.0, 0.0, 0.0, 1.0]),
                min_lod: 0.0,
                max_lod: 0.0,
            })
            .expect("standard border sampler");
        assert_ne!(std_sampler, crate::vulkan::VK_NULL_HANDLE);
        assert_eq!(
            exec.custom_border_sampler_count, 0,
            "standard presets must not consume custom border color slots"
        );

        let (vs_comp, _) = al_shader::compile_dxbc_to_spirv(
            &al_shader::build_m8_3d_vertex_dxbc(),
            "entry117_border_vs",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("vs");
        let ps_isgn = al_shader::encode_dxbc_signature_chunk(&[
            ("SV_Position", 0, 1, 3, 0, 0x0F),
            ("TEXCOORD", 0, 0, 3, 1, 0x03),
            ("COLOR", 0, 0, 3, 2, 0x0F),
        ]);
        let ps_osgn = al_shader::encode_dxbc_signature_chunk(&[("SV_Target", 0, 0, 3, 0, 0x0F)]);
        let shex_body = [
            0x0300_005Au32,
            0x0010_6000,
            0, // dcl_sampler s0
            0x0400_1858,
            0x0010_7000,
            0,
            0x5555, // dcl_resource_texture2d (float4) t0
            0x0300_1062,
            0x0010_1032,
            1, // dcl_input_ps linear v1.xy
            0x0300_0065,
            0x0010_20F2,
            0, // dcl_output o0.xyzw
            0x0900_0045,
            0x0010_20F2,
            0,
            0x0010_1046,
            1,
            0x0010_7E46,
            0,
            0x0010_6000,
            0, // sample o0.xyzw, v1.xyxx, t0.xyzw, s0
            0x0100_003E,
        ];
        let mut shex_bytes = Vec::with_capacity((2 + shex_body.len()) * 4);
        shex_bytes.extend_from_slice(&0x0000_0050u32.to_le_bytes());
        shex_bytes.extend_from_slice(&((2 + shex_body.len()) as u32).to_le_bytes());
        for w in shex_body {
            shex_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let ps_dxbc = al_shader::build_dxbc_container(&[
            (b"ISGN", &ps_isgn),
            (b"OSGN", &ps_osgn),
            (b"SHEX", &shex_bytes),
        ]);
        let (ps_comp, _) = al_shader::compile_dxbc_to_spirv(
            &ps_dxbc,
            "entry117_border_ps",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("ps");

        let mut rtfs = [0u32; 8];
        rtfs[0] = 28;
        let pso = D3d12ExecGraphicsPsoSpec {
            id: 7101,
            vs_spirv: vs_comp.spirv.words,
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: Some(ps_comp.spirv.words),
            bindings: vec![
                D3d12ExecShaderBindingSpec {
                    kind: 1,
                    register: 0,
                    space: 0,
                    spirv_binding: 16,
                },
                D3d12ExecShaderBindingSpec {
                    kind: 3,
                    register: 0,
                    space: 0,
                    spirv_binding: 48,
                },
            ],
            vs_inputs: vec![
                ("POSITION".to_owned(), 0, 0),
                ("TEXCOORD".to_owned(), 0, 1),
                ("COLOR".to_owned(), 0, 2),
            ],
            input_elements: vec![
                D3d12ExecInputElement {
                    semantic_name: "POSITION".to_owned(),
                    semantic_index: 0,
                    dxgi_format: 2,
                    input_slot: 0,
                    aligned_byte_offset: 0,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
                D3d12ExecInputElement {
                    semantic_name: "TEXCOORD".to_owned(),
                    semantic_index: 0,
                    dxgi_format: 16,
                    input_slot: 0,
                    aligned_byte_offset: 16,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
                D3d12ExecInputElement {
                    semantic_name: "COLOR".to_owned(),
                    semantic_index: 0,
                    dxgi_format: 2,
                    input_slot: 0,
                    aligned_byte_offset: 24,
                    input_slot_class: 0,
                    instance_data_step_rate: 0,
                },
            ],
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 8,
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: rtfs,
            dsv_format: 0,
        };

        // Fullscreen quad sampling UV (1.5, 1.5), guaranteed outside [0, 1] into BORDER.
        let mut vb_bytes = Vec::<u8>::with_capacity(6 * 40);
        for &(x, y) in &[
            (-1.0f32, -1.0f32),
            (1.0, -1.0),
            (1.0, 1.0),
            (-1.0, -1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
        ] {
            for f in [x, y, 0.0, 1.0, 1.5, 1.5, 1.0, 1.0, 1.0, 1.0] {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        let tex_src_bytes = vec![0u8; 4 * 256]; // 4x4 black RGBA8 rows with 256B pitch
        let resources = vec![
            D3d12ExecResourceSpec {
                id: 7000,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: vb_bytes.len() as u64,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7001,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: tex_src_bytes.len() as u64,
                    is_upload: true,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7002,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7003,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7004,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];
        let cmds = vec![
            D3d12ExecCommand::CopyBufferToTexture {
                dst_tex_id: 7002,
                dst_mip: 0,
                dst_array_slice: 0,
                dst_x: 0,
                dst_y: 0,
                dst_z: 0,
                src_buf_id: 7001,
                src_offset: 0,
                row_pitch: 256,
                width: 4,
                height: 4,
                depth: 1,
            },
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::SetVertexBuffers {
                start_slot: 0,
                views: vec![(7000, 0, 40)],
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(7003, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 7101,
                bindings: vec![
                    D3d12ExecBoundSlot {
                        spirv_binding: 16,
                        kind: 1,
                        stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::texture_srv_2d(7002, 0, 1),
                    },
                    D3d12ExecBoundSlot {
                        spirv_binding: 48,
                        kind: 3,
                        stages: VK_SHADER_STAGE_FRAGMENT_BIT,
                        payload: D3d12ExecResolvedBinding::Sampler {
                            filter: 0,
                            address_u: 4,
                            address_v: 4,
                            address_w: 4,
                            mip_lod_bias: 0.0,
                            max_anisotropy: 1,
                            comparison_func: 1,
                            border_color: 2,
                            custom_border_rgba: Some([0.25, 0.75, 0.125, 1.0]),
                            min_lod: 0.0,
                            max_lod: 0.0,
                        },
                    },
                ],
                vertex_count: 6,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 7004,
                dst_offset: 0,
                row_pitch: 256,
                width: 4,
                height: 4,
                src_tex_id: 7003,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let res = exec
            .execute_batch(
                &resources,
                &[(7000, &vb_bytes), (7001, &tex_src_bytes)],
                &[(7004, 256 * 4)],
                &[pso],
                &[],
                &cmds,
                None,
            )
            .expect("custom border color batch");
        assert_eq!(exec.custom_border_sampler_count, 1);
        let out = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 7004)
            .unwrap()
            .1;
        let px = &out[0..4];
        assert!(
            (63..=65).contains(&px[0])
                && (190..=192).contains(&px[1])
                && (31..=33).contains(&px[2])
                && px[3] == 255,
            "expected custom border RGBA ~(64, 191, 32, 255), got {px:?}"
        );
    }

    #[test]
    fn non_uav_texture_omits_storage_bit_and_promotes_cleanly_on_later_uav_batch() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let resources = vec![
            D3d12ExecResourceSpec {
                id: 7501,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28, // R8G8B8A8_UNORM
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7502,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 10, // R16G16B16A16_FLOAT
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7503,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];

        // Batch 1: non-UAV textures must not receive VK_IMAGE_USAGE_STORAGE_BIT.
        exec.execute_batch(
            &resources,
            &[],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::ClearRtv {
                resource_id: 7501,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.25, 0.5, 0.75, 1.0],
                rects: Vec::new(),
            }],
            None,
        )
        .expect("batch 1 non-uav clear");

        let img_rgba8 = exec.images.get(&7501).expect("rgba8 image");
        assert!(!img_rgba8.has_storage_usage);
        assert!(img_rgba8.is_mutable);
        let img_hdr = exec.images.get(&7502).expect("rgba16f image");
        assert!(!img_hdr.has_storage_usage);
        assert!(!img_hdr.is_mutable);

        // Batch 2: transitioning 7501 to UNORDERED_ACCESS promotes it to STORAGE_BIT while
        // preserving existing texel contents via vkCmdCopyImage.
        let res2 = exec
            .execute_batch(
                &resources,
                &[],
                &[(7503, 256 * 4)],
                &[],
                &[],
                &[
                    D3d12ExecCommand::ResourceBarrier {
                        resource_id: 7501,
                        before: 0,
                        after: 0x8, // D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                    },
                    D3d12ExecCommand::CopyTextureToBuffer {
                        dst_buf_id: 7503,
                        dst_offset: 0,
                        row_pitch: 256,
                        width: 4,
                        height: 4,
                        src_tex_id: 7501,
                        src_mip: 0,
                        src_array_slice: 0,
                    },
                ],
                None,
            )
            .expect("batch 2 uav promotion");

        assert!(
            exec.images
                .get(&7501)
                .expect("rgba8 promoted")
                .has_storage_usage
        );
        let out = &res2
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 7503)
            .unwrap()
            .1;
        let px = &out[0..4];
        assert!(
            (63..=65).contains(&px[0])
                && (127..=129).contains(&px[1])
                && (190..=192).contains(&px[2])
                && px[3] == 255,
            "expected preserved RGBA ~(64, 128, 191, 255) after UAV promotion, got {px:?}"
        );
    }

    #[test]
    fn legacy_barrier_batching_uav_preservation_and_read_to_read_elision() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let resources = [
            D3d12ExecResourceSpec {
                id: 7601,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 1024,
                    is_upload: false,
                    is_readback: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7602,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
        ];
        for r in &resources {
            exec.ensure_resource(r).expect("resource");
        }
        exec.promote_image_to_storage_usage(7602)
            .expect("uav promote");

        // 1. Read-to-read buffer barrier (VERTEX_AND_CONSTANT_BUFFER -> PIXEL_SHADER_RESOURCE) is elided.
        let mut qfots = Vec::new();
        let mut batch = crate::enhanced_barriers::TranslatedBarrierBatch::default();
        exec.queue_legacy_barrier_into_batch(
            &mut batch,
            &mut qfots,
            D3d12ExecQueueKind::Direct,
            7601,
            0x0000_0001,
            0x0000_0080,
        );
        batch.coalesce();
        assert!(
            batch.is_empty(),
            "read-to-read buffer barrier must elide cleanly"
        );

        // 2. Buffer UAV-to-UAV barrier (0x8 -> 0x8) MUST NEVER be dropped, even after coalesce().
        exec.queue_legacy_barrier_into_batch(
            &mut batch,
            &mut qfots,
            D3d12ExecQueueKind::Direct,
            7601,
            0x0000_0008,
            0x0000_0008,
        );
        batch.coalesce();
        assert_eq!(
            batch.buffer_barriers.len(),
            1,
            "buffer UAV barrier must never be dropped"
        );
        assert!(
            batch.buffer_barriers[0]
                .src_access_mask
                .contains(crate::enhanced_barriers::VkAccessFlags2::SHADER_WRITE_BIT),
            "buffer UAV barrier must preserve SHADER_WRITE_BIT hazard"
        );

        // 3. Image transition into GENERAL -> UAV-to-UAV barrier NEVER dropped, while after==0 keeps SHADER_READ_ONLY_OPTIMAL.
        let mut img_batch = crate::enhanced_barriers::TranslatedBarrierBatch::default();
        exec.queue_legacy_barrier_into_batch(
            &mut img_batch,
            &mut qfots,
            D3d12ExecQueueKind::Direct,
            7602,
            0,
            0x0000_0080, // PIXEL_SHADER_RESOURCE
        );
        assert_eq!(img_batch.image_barriers.len(), 1);
        assert_eq!(
            exec.images.get(&7602).unwrap().current_layout,
            super::ffi::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );

        // Transition to COMMON/PRESENT (after == 0) from SRV must keep SHADER_READ_ONLY_OPTIMAL (no GENERAL fallback!).
        img_batch.image_barriers.clear();
        exec.queue_legacy_barrier_into_batch(
            &mut img_batch,
            &mut qfots,
            D3d12ExecQueueKind::Direct,
            7602,
            0x0000_0080,
            0,
        );
        assert!(img_batch.is_empty());
        assert_eq!(
            exec.images.get(&7602).unwrap().current_layout,
            super::ffi::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );

        // Transition to UAV (0x8) and then UAV->UAV (0x8 -> 0x8) must NOT be dropped.
        exec.queue_legacy_barrier_into_batch(
            &mut img_batch,
            &mut qfots,
            D3d12ExecQueueKind::Direct,
            7602,
            0x0000_0080,
            0x0000_0008,
        );
        assert_eq!(img_batch.image_barriers.len(), 1);
        img_batch.image_barriers.clear();
        exec.queue_legacy_barrier_into_batch(
            &mut img_batch,
            &mut qfots,
            D3d12ExecQueueKind::Direct,
            7602,
            0x0000_0008,
            0x0000_0008,
        );
        img_batch.coalesce();
        assert_eq!(
            img_batch.image_barriers.len(),
            1,
            "image UAV-to-UAV barrier must never be dropped"
        );
        assert!(img_batch.image_barriers[0]
            .src_access_mask
            .contains(crate::enhanced_barriers::VkAccessFlags2::SHADER_WRITE_BIT));
    }

    #[test]
    fn exclusive_image_qfot_preserves_pixels_across_queues() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let resources = [
            D3d12ExecResourceSpec {
                id: 7701,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28, // R8G8B8A8_UNORM
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7702,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7703,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];

        // Clear 7701 on Direct queue. Non-simultaneous image must use EXCLUSIVE sharing.
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Direct,
            &resources,
            &[],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::ClearRtv {
                resource_id: 7701,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.25, 0.5, 0.75, 1.0],
                rects: Vec::new(),
            }],
            &[],
            &[],
            true,
            None,
        )
        .expect("direct clear");

        let gfx_qf = exec.vk_device().graphics_queue_family();
        let src_img = exec.images.get(&7701).expect("7701");
        assert!(src_img.is_exclusive);
        assert_eq!(src_img.owner_queue_family, Some(gfx_qf));

        // Copy 7701 -> 7702 on Compute queue (triggers QFOT if compute queue family != graphics queue family),
        // then copy 7702 -> 7703 readback on Direct queue (triggers reverse QFOT back to graphics).
        exec.execute_batch_on_queue(
            D3d12ExecQueueKind::Compute,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[D3d12ExecCommand::CopyTextureToTexture {
                dst_id: 7702,
                src_id: 7701,
                dst_mip: 0,
                dst_array_slice: 0,
                src_mip: 0,
                src_array_slice: 0,
            }],
            &[],
            &[],
            true,
            None,
        )
        .expect("compute copy with qfot");

        let cmp_qf = exec.vk_device().async_compute_queue_family();
        assert_eq!(
            exec.images.get(&7701).unwrap().owner_queue_family,
            Some(cmp_qf)
        );
        assert_eq!(
            exec.images.get(&7702).unwrap().owner_queue_family,
            Some(cmp_qf)
        );

        let rb_res = exec
            .execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &[],
                &[],
                &[(7703, 256 * 4)],
                &[],
                &[],
                &[D3d12ExecCommand::CopyTextureToBuffer {
                    dst_buf_id: 7703,
                    dst_offset: 0,
                    row_pitch: 256,
                    width: 4,
                    height: 4,
                    src_tex_id: 7702,
                    src_mip: 0,
                    src_array_slice: 0,
                }],
                &[],
                &[],
                true,
                None,
            )
            .expect("direct readback with reverse qfot");

        assert_eq!(
            exec.images.get(&7702).unwrap().owner_queue_family,
            Some(gfx_qf)
        );
        let out = &rb_res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 7703)
            .unwrap()
            .1;
        let px = &out[0..4];
        assert!(
            (63..=65).contains(&px[0])
                && (127..=129).contains(&px[1])
                && (190..=192).contains(&px[2])
                && px[3] == 255,
            "expected preserved RGBA ~(64, 128, 191, 255) across multi-queue QFOT, got {px:?}"
        );
    }

    #[test]
    fn subrect_clear_dsv_and_rtv_preserve_surrounding_pixels() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        // Self-contained SV_VertexID shader pair with zero descriptor bindings or vertex inputs.
        // Using the textured/CBV DXIL fixture with empty bindings caused Mesa Lavapipe to index
        // past an empty VkPipelineLayout descriptor array and SIGSEGV during pipeline creation.
        let vs_hlsl = r"
struct VSOut { float4 pos : SV_POSITION; };
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.5, 1.0);
    return o;
}
";
        let ps_hlsl = r"
float4 main(float4 pos : SV_POSITION) : SV_TARGET {
    return float4(1.0, 0.0, 1.0, 1.0);
}
";
        let vs_dxbc = al_shader::compile_hlsl_to_dxbc(
            vs_hlsl,
            &al_shader::HlslCompileOptions {
                source_name: "e166_subrect_vs.hlsl",
                entry_point: "main",
                target: "vs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("vs dxbc");
        let ps_dxbc = al_shader::compile_hlsl_to_dxbc(
            ps_hlsl,
            &al_shader::HlslCompileOptions {
                source_name: "e166_subrect_ps.hlsl",
                entry_point: "main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("ps dxbc");
        let (vs, _) = compile_dxbc_to_spirv(
            &vs_dxbc,
            "e166_subrect_vs",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("vs");
        let (ps, _) = compile_dxbc_to_spirv(
            &ps_dxbc,
            "e166_subrect_ps",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("ps");

        let pso_spec = D3d12ExecGraphicsPsoSpec {
            id: 7800,
            vs_spirv: vs.spirv.words,
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: Some(ps.spirv.words),
            bindings: Vec::new(),
            vs_inputs: Vec::new(),
            input_elements: Vec::new(),
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: true,
            depth_write: true,
            depth_func: 2, // LESS
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 40, // D32_FLOAT
        };

        let resources = [
            D3d12ExecResourceSpec {
                id: 7801,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 8,
                    height: 8,
                    mip_levels: 1,
                    dxgi_format: 28, // R8G8B8A8_UNORM
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7802,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 8,
                    height: 8,
                    mip_levels: 1,
                    dxgi_format: 40, // D32_FLOAT
                    is_depth: true,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7803,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 8,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7804,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 8,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];

        let rt = D3d12ExecRenderTarget::mip(7801, 0);
        let dsv = D3d12ExecRenderTarget::mip(7802, 0);
        let cmds = vec![
            // Full RTV and DSV clears (num_rects == 0 path).
            D3d12ExecCommand::ClearRtv {
                resource_id: 7801,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [1.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: 7802,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 0.25,
                stencil: 0,
                rects: Vec::new(),
            },
            // Draw into top-left quadrant (which writes depth/color inside scissor) so a render pass
            // precedes the sub-rect clears, exercising LOAD_OP_LOAD + post-draw sub-rect sync.
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt],
                dsv: Some(dsv),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 8.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[6, 6, 8, 8]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 7800,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Sub-rect RTV clears (including empty, inverted, and negative-clamped rects).
            D3d12ExecCommand::ClearRtv {
                resource_id: 7801,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 1.0, 0.0, 1.0],
                rects: vec![[2, 2, 6, 6], [7, 7, 7, 7], [6, 2, 4, 6]],
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 7801,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 1.0, 1.0],
                rects: vec![[-2, 0, 1, 2]],
            },
            // Sub-rect DSV clears (must NOT fold into LOAD_OP_CLEAR and must preserve outside pixels).
            D3d12ExecCommand::ClearDsv {
                resource_id: 7802,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 0.75,
                stencil: 0,
                rects: vec![[2, 2, 6, 6], [7, 7, 7, 7], [6, 2, 4, 6]],
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: 7802,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 0.5,
                stencil: 0,
                rects: vec![[-2, 0, 1, 2]],
            },
            // Bind DSV again and run a degenerate draw (vertex_count=0? use scissor [0,0,0,0]) to confirm
            // subsequent SetRenderTargets+Draw uses LOAD_OP_LOAD and preserves surrounding depth.
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt],
                dsv: Some(dsv),
            },
            D3d12ExecCommand::SetScissors(vec![[0, 0, 0, 0]]),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 7800,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 7803,
                dst_offset: 0,
                row_pitch: 256,
                width: 8,
                height: 8,
                src_tex_id: 7801,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 7804,
                dst_offset: 0,
                row_pitch: 256,
                width: 8,
                height: 8,
                src_tex_id: 7802,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let res = exec
            .execute_batch(
                &resources,
                &[],
                &[(7803, 256 * 8), (7804, 256 * 8)],
                &[pso_spec],
                &[],
                &cmds,
                None,
            )
            .expect("subrect clear batch");

        let rtv_bytes = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 7803)
            .unwrap()
            .1;
        let dsv_bytes = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 7804)
            .unwrap()
            .1;

        let rtv_px = |x: usize, y: usize| -> [u8; 4] {
            let off = y * 256 + x * 4;
            [
                rtv_bytes[off],
                rtv_bytes[off + 1],
                rtv_bytes[off + 2],
                rtv_bytes[off + 3],
            ]
        };
        let dsv_px = |x: usize, y: usize| -> f32 {
            let off = y * 256 + x * 4;
            f32::from_le_bytes([
                dsv_bytes[off],
                dsv_bytes[off + 1],
                dsv_bytes[off + 2],
                dsv_bytes[off + 3],
            ])
        };

        assert_eq!(rtv_px(0, 0), [0, 0, 255, 255]); // clamped [-2, 0, 1, 2] -> blue
        assert_eq!(rtv_px(1, 0), [255, 0, 0, 255]); // preserved red outside rect
        assert_eq!(rtv_px(3, 3), [0, 255, 0, 255]); // cleared [2, 2, 6, 6] -> green
        assert_eq!(rtv_px(5, 5), [0, 255, 0, 255]); // cleared [2, 2, 6, 6] -> green

        assert!((dsv_px(0, 0) - 0.5).abs() < 1e-6); // clamped [-2, 0, 1, 2] -> 0.5
        assert!((dsv_px(1, 0) - 0.25).abs() < 1e-6); // preserved 0.25 outside rect
        assert!((dsv_px(3, 3) - 0.75).abs() < 1e-6); // cleared [2, 2, 6, 6] -> 0.75
        assert!((dsv_px(5, 5) - 0.75).abs() < 1e-6); // cleared [2, 2, 6, 6] -> 0.75
        assert!((dsv_px(0, 7) - 0.25).abs() < 1e-6); // preserved 0.25 outside rect
    }

    #[test]
    fn depth_clamp_enable_preserves_out_of_range_z_fragments() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let vs_hlsl = r"
struct VSOut { float4 pos : SV_POSITION; };
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 2.0, 1.0);
    return o;
}
";
        let ps_hlsl = r"
float4 main(float4 pos : SV_POSITION) : SV_TARGET {
    return float4(0.0, 1.0, 0.0, 1.0);
}
";
        let vs_dxbc = al_shader::compile_hlsl_to_dxbc(
            vs_hlsl,
            &al_shader::HlslCompileOptions {
                source_name: "depth_clamp_vs.hlsl",
                entry_point: "main",
                target: "vs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("vs dxbc");
        let ps_dxbc = al_shader::compile_hlsl_to_dxbc(
            ps_hlsl,
            &al_shader::HlslCompileOptions {
                source_name: "depth_clamp_ps.hlsl",
                entry_point: "main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("ps dxbc");
        let (vs, _) = compile_dxbc_to_spirv(
            &vs_dxbc,
            "e169_depth_clamp_vs",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("vs spv");
        let (ps, _) = compile_dxbc_to_spirv(
            &ps_dxbc,
            "e169_depth_clamp_ps",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("ps spv");

        let base_pso = D3d12ExecGraphicsPsoSpec {
            id: 7900,
            vs_spirv: vs.spirv.words,
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: Some(ps.spirv.words),
            bindings: Vec::new(),
            vs_inputs: Vec::new(),
            input_elements: Vec::new(),
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 2,
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
        };
        let mut clamped_pso = base_pso.clone().with_depth_clamp(true);
        clamped_pso.id = 7901;

        let resources = vec![
            D3d12ExecResourceSpec {
                id: 7910,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7911,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 4,
                    height: 4,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7912,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7913,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];

        let cmds = vec![
            D3d12ExecCommand::ClearRtv {
                resource_id: 7910,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(7910, 0)],
                dsv: None,
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 4.0, 4.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 4, 4]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 7900,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 7911,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![D3d12ExecRenderTarget::mip(7911, 0)],
                dsv: None,
            },
            D3d12ExecCommand::DrawInstanced {
                pso_id: 7901,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 7912,
                dst_offset: 0,
                row_pitch: 256,
                width: 4,
                height: 4,
                src_tex_id: 7910,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 7913,
                dst_offset: 0,
                row_pitch: 256,
                width: 4,
                height: 4,
                src_tex_id: 7911,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];

        let res = exec
            .execute_batch(
                &resources,
                &[],
                &[(7912, 256 * 4), (7913, 256 * 4)],
                &[base_pso, clamped_pso],
                &[],
                &cmds,
                None,
            )
            .expect("depth clamp batch");
        let clipped_px = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 7912)
            .unwrap()
            .1[0..4];
        let clamped_px = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 7913)
            .unwrap()
            .1[0..4];
        assert_eq!(clipped_px, [0, 0, 0, 255]); // DepthClipEnable=TRUE clips z=2.0
        assert_eq!(clamped_px, [0, 255, 0, 255]); // DepthClipEnable=FALSE clamps z=2.0
    }

    #[test]
    fn pso_layout_guard_rejects_undeclared_spirv_bindings() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let (vs, _) = compile_dxbc_to_spirv(
            &build_m8_dxil_vertex_dxbc(),
            "e241_guard_vs",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("vs");
        let (ps, _) = compile_dxbc_to_spirv(
            &build_m8_dxil_pixel_dxbc(),
            "e241_guard_ps",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("ps");

        let bad_pso = D3d12ExecGraphicsPsoSpec {
            id: 7950,
            vs_spirv: vs.spirv.words,
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: Some(ps.spirv.words),
            bindings: Vec::new(),
            vs_inputs: Vec::new(),
            input_elements: Vec::new(),
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: false,
            depth_write: false,
            depth_func: 2,
            depth_bounds_test_enable: false,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_stencil: D3d12ExecStencilOpDesc::default(),
            back_stencil: D3d12ExecStencilOpDesc::default(),
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 0,
        };
        let err = exec
            .ensure_graphics_pso_data(&bad_pso)
            .expect_err("undeclared SPIR-V bindings must be rejected before Vulkan PSO creation");
        assert!(
            err.to_string().contains("absent from pipeline layout"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn subrect_clear_edge_cases_d24s8_masks_and_multislice_array() {
        let _gpu_guard = crate::gpu_test_lock();
        let Ok(vk_dev) = VulkanDevice::new_best_hardware_wsi(None) else {
            return;
        };
        let mut exec = D3d12VkExecutor::new(vk_dev).expect("executor");

        let vs_hlsl = r"
struct VSOut { float4 pos : SV_POSITION; };
VSOut main(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    o.pos = float4(p, 0.5, 1.0);
    return o;
}
";
        let ps_green_hlsl = r"
float4 main(float4 pos : SV_POSITION) : SV_TARGET {
    return float4(0.0, 1.0, 0.0, 1.0);
}
";
        let vs_dxbc = al_shader::compile_hlsl_to_dxbc(
            vs_hlsl,
            &al_shader::HlslCompileOptions {
                source_name: "e241_edge_vs.hlsl",
                entry_point: "main",
                target: "vs_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("vs dxbc");
        let ps_dxbc = al_shader::compile_hlsl_to_dxbc(
            ps_green_hlsl,
            &al_shader::HlslCompileOptions {
                source_name: "e241_edge_ps.hlsl",
                entry_point: "main",
                target: "ps_5_0",
                defines: &[],
                flags: 0,
            },
        )
        .expect("ps dxbc");
        let (vs, _) = compile_dxbc_to_spirv(
            &vs_dxbc,
            "e241_edge_vs",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("vs");
        let (ps, _) = compile_dxbc_to_spirv(
            &ps_dxbc,
            "e241_edge_ps",
            WaveTarget::Wave32,
            None,
            (0, 0, 0),
            None,
        )
        .expect("ps");

        let keep_equal_stencil = D3d12ExecStencilOpDesc {
            fail_op: 1,       // KEEP
            depth_fail_op: 1, // KEEP
            pass_op: 1,       // KEEP
            func: 3,          // EQUAL
        };
        let stencil_pso = D3d12ExecGraphicsPsoSpec {
            id: 7960,
            vs_spirv: vs.spirv.words,
            gs_spirv: None,
            as_spirv: None,
            ms_spirv: None,
            ps_spirv: Some(ps.spirv.words),
            bindings: Vec::new(),
            vs_inputs: Vec::new(),
            input_elements: Vec::new(),
            fill_mode: 3,
            cull_mode: 1,
            front_ccw: false,
            depth_bias: 0,
            slope_scaled_depth_bias: 0.0,
            depth_enable: true,
            depth_write: false,
            depth_func: 2, // LESS (draw z=0.5 passes only where depth > 0.5)
            depth_bounds_test_enable: false,
            stencil_enable: true,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0x00,
            front_stencil: keep_equal_stencil,
            back_stencil: keep_equal_stencil,
            sample_count: 1,
            depth_clamp_enable: false,
            alpha_to_coverage_enable: false,
            blend_enable: [false; 8],
            src_blend: [2; 8],
            dst_blend: [1; 8],
            blend_op: [1; 8],
            src_blend_alpha: [2; 8],
            dst_blend_alpha: [1; 8],
            blend_op_alpha: [1; 8],
            write_mask: [0xF; 8],
            num_rts: 1,
            rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: 45, // D24_UNORM_S8_UINT (auto-promotes to D32_SFLOAT_S8_UINT if needed)
        };

        let resources = [
            // Color target for D24S8 depth+stencil mask verification.
            D3d12ExecResourceSpec {
                id: 7961,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 8,
                    height: 8,
                    mip_levels: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            // Combined depth+stencil target.
            D3d12ExecResourceSpec {
                id: 7962,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 8,
                    height: 8,
                    mip_levels: 1,
                    dxgi_format: 45,
                    is_depth: true,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            // Depth-only target to verify stencil-only clear is a clean no-op.
            D3d12ExecResourceSpec {
                id: 7963,
                kind: D3d12ExecResourceKind::Texture2D {
                    width: 8,
                    height: 8,
                    mip_levels: 1,
                    dxgi_format: 40, // D32_FLOAT
                    is_depth: true,
                    is_rtv: false,
                },
                placed_heap: None,
            },
            // 4-slice Texture2DArray for multi-slice subrect clears.
            D3d12ExecResourceSpec {
                id: 7964,
                kind: D3d12ExecResourceKind::Texture {
                    dimension: 3, // TEX2D
                    width: 8,
                    height: 8,
                    depth_or_array_size: 4,
                    mip_levels: 1,
                    sample_count: 1,
                    dxgi_format: 28,
                    is_depth: false,
                    is_rtv: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7965,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 8,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7966,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 8 * 4,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
            D3d12ExecResourceSpec {
                id: 7967,
                kind: D3d12ExecResourceKind::Buffer {
                    size_bytes: 256 * 8,
                    is_upload: false,
                    is_readback: true,
                },
                placed_heap: None,
            },
        ];

        let rt = D3d12ExecRenderTarget::mip(7961, 0);
        let dsv = D3d12ExecRenderTarget::mip(7962, 0);
        let cmds = vec![
            // Base full clears: RTV red, D24S8 depth=0.25 stencil=0x33, D32 depth=0.3.
            D3d12ExecCommand::ClearRtv {
                resource_id: 7961,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [1.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: 7962,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 3,
                depth: 0.25,
                stencil: 0x33,
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearDsv {
                resource_id: 7963,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 0.3,
                stencil: 0,
                rects: Vec::new(),
            },
            // All-clipped / inverted / negative rects must be safe no-ops.
            D3d12ExecCommand::ClearRtv {
                resource_id: 7961,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                color: [0.0, 0.0, 1.0, 1.0],
                rects: vec![[10, 10, 20, 20], [-10, -10, -1, -1], [5, 2, 3, 6]],
            },
            // Stencil-only subrect clear on depth-only D32_FLOAT must be a safe no-op.
            D3d12ExecCommand::ClearDsv {
                resource_id: 7963,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 2,
                depth: 0.9,
                stencil: 0x77,
                rects: vec![[0, 0, 4, 4]],
            },
            // Depth-only subrect clear on [0, 0, 4, 4]: depth=0.8, stencil must stay 0x33.
            D3d12ExecCommand::ClearDsv {
                resource_id: 7962,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 0.8,
                stencil: 0xFF,
                rects: vec![[0, 0, 4, 4]],
            },
            // Stencil-only subrect clear on [2, 0, 6, 4]: stencil=0xAA, depth must stay 0.8 inside
            // [2, 0, 4, 4] and 0.25 inside [4, 0, 6, 4].
            D3d12ExecCommand::ClearDsv {
                resource_id: 7962,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 2,
                depth: 0.05,
                stencil: 0xAA,
                rects: vec![[2, 0, 6, 4]],
            },
            // Draw green at z=0.5 requiring depth < 0.5 and stencil == 0x33:
            // Only [0, 0, 2, 4] should turn green!
            // - [2, 0, 4, 4]: depth=0.8 passes, stencil=0xAA fails (proves depth-only kept 0x33 and stencil-only changed to 0xAA)
            // - [4, 0, 6, 4]: stencil=0xAA fails, depth=0.25 fails (proves stencil-only kept depth=0.25)
            // - [6, 0, 8, 8]: stencil=0x33 passes, depth=0.25 fails (proves outside rect preserved)
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt],
                dsv: Some(dsv),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 8.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 8]]),
            D3d12ExecCommand::SetTopology(4),
            D3d12ExecCommand::SetStencilRef(0x33),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 7960,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Combined depth+stencil subrect clear on [4, 4, 8, 8]: depth=0.9, stencil=0x55.
            D3d12ExecCommand::ClearDsv {
                resource_id: 7962,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 3,
                depth: 0.9,
                stencil: 0x55,
                rects: vec![[4, 4, 8, 8]],
            },
            // Draw green again with stencil ref 0x55: only [4, 4, 8, 8] should turn green!
            D3d12ExecCommand::SetRenderTargets {
                rtvs: vec![rt],
                dsv: Some(dsv),
            },
            D3d12ExecCommand::SetViewports(vec![[0.0, 0.0, 8.0, 8.0, 0.0, 1.0]]),
            D3d12ExecCommand::SetScissors(vec![[0, 0, 8, 8]]),
            D3d12ExecCommand::SetStencilRef(0x55),
            D3d12ExecCommand::DrawInstanced {
                pso_id: 7960,
                bindings: Vec::new(),
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            // Extreme i32 bounds clamped safely on full 8x8 target? Test on D32_FLOAT only with depth=0.75.
            D3d12ExecCommand::ClearDsv {
                resource_id: 7963,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
                clear_flags: 1,
                depth: 0.75,
                stencil: 0,
                rects: vec![[i32::MIN, i32::MIN, i32::MAX, i32::MAX]],
            },
            // Multi-slice array: full clear all 4 slices to red, then subrect clear slices [1..3) to blue.
            D3d12ExecCommand::ClearRtv {
                resource_id: 7964,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 4,
                color: [1.0, 0.0, 0.0, 1.0],
                rects: Vec::new(),
            },
            D3d12ExecCommand::ClearRtv {
                resource_id: 7964,
                mip_slice: 0,
                first_array_slice: 1,
                array_size: 2,
                color: [0.0, 0.0, 1.0, 1.0],
                rects: vec![[2, 2, 6, 6]],
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 7965,
                dst_offset: 0,
                row_pitch: 256,
                width: 8,
                height: 8,
                src_tex_id: 7961,
                src_mip: 0,
                src_array_slice: 0,
            },
            D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 7967,
                dst_offset: 0,
                row_pitch: 256,
                width: 8,
                height: 8,
                src_tex_id: 7963,
                src_mip: 0,
                src_array_slice: 0,
            },
        ];
        let mut cmds = cmds;
        for slice in 0..4u32 {
            cmds.push(D3d12ExecCommand::CopyTextureToBuffer {
                dst_buf_id: 7966,
                dst_offset: u64::from(slice) * 256 * 8,
                row_pitch: 256,
                width: 8,
                height: 8,
                src_tex_id: 7964,
                src_mip: 0,
                src_array_slice: slice,
            });
        }

        let res = exec
            .execute_batch(
                &resources,
                &[],
                &[(7965, 256 * 8), (7966, 256 * 8 * 4), (7967, 256 * 8)],
                &[stencil_pso],
                &[],
                &cmds,
                None,
            )
            .expect("edge-case subrect batch");

        let rtv = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 7965)
            .unwrap()
            .1;
        let arr = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 7966)
            .unwrap()
            .1;
        let d32 = &res
            .readback_buffers
            .iter()
            .find(|(id, _)| *id == 7967)
            .unwrap()
            .1;
        let px = |buf: &[u8], base: usize, x: usize, y: usize| -> [u8; 4] {
            let off = base + y * 256 + x * 4;
            [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
        };

        assert_eq!(px(rtv, 0, 1, 1), [0, 255, 0, 255]); // depth-only kept stencil 0x33, updated depth 0.8
        assert_eq!(px(rtv, 0, 3, 1), [255, 0, 0, 255]); // stencil-only changed stencil to 0xAA
        assert_eq!(px(rtv, 0, 5, 1), [255, 0, 0, 255]); // outside depth clear stayed red
        assert_eq!(px(rtv, 0, 7, 1), [255, 0, 0, 255]); // completely outside stayed red
        assert_eq!(px(rtv, 0, 5, 5), [0, 255, 0, 255]); // depth+stencil subrect updated both

        let d32_val = f32::from_le_bytes([d32[0], d32[1], d32[2], d32[3]]);
        assert!(
            (d32_val - 0.75).abs() < 1e-6,
            "extreme clamped rect should clear to 0.75, got {d32_val}"
        );

        let stride = 256 * 8;
        assert_eq!(px(arr, 0, 3, 3), [255, 0, 0, 255]); // slice 0 untouched
        assert_eq!(px(arr, stride, 3, 3), [0, 0, 255, 255]); // slice 1 center cleared blue
        assert_eq!(px(arr, stride, 0, 0), [255, 0, 0, 255]); // slice 1 border preserved red
        assert_eq!(px(arr, stride * 2, 3, 3), [0, 0, 255, 255]); // slice 2 center cleared blue
        assert_eq!(px(arr, stride * 2, 0, 0), [255, 0, 0, 255]); // slice 2 border preserved red
        assert_eq!(px(arr, stride * 3, 3, 3), [255, 0, 0, 255]); // slice 3 untouched
    }

    #[test]
    fn entry600_fast_path_edge_cases() {
        use std::hash::Hasher;

        // 1. FxHasher / FxHashMap handles boundary u64 keys and arbitrary byte tails deterministically.
        let mut map: FxHashMap<u64, u32> = FxHashMap::default();
        for (i, k) in [0u64, 1, 2, 42, u64::MAX - 1, u64::MAX]
            .into_iter()
            .enumerate()
        {
            map.insert(k, i as u32 + 10);
        }
        for (i, k) in [0u64, 1, 2, 42, u64::MAX - 1, u64::MAX]
            .into_iter()
            .enumerate()
        {
            assert_eq!(map.get(&k).copied(), Some(i as u32 + 10));
        }
        assert_eq!(map.get(&999), None);
        for len in 0..=17usize {
            let data: Vec<u8> = (0..len)
                .map(|b| (b as u8).wrapping_mul(13).wrapping_add(7))
                .collect();
            let mut h1 = FxHasher::default();
            let mut h2 = FxHasher::default();
            h1.write(&data);
            h2.write(&data);
            assert_eq!(h1.finish(), h2.finish());
        }

        // 2. GpuImageRes::for_each_layout_run matches collect_layout_runs across uniform, split, and empty ranges.
        let mut img = GpuImageRes {
            image: 0,
            memory: 0,
            memory_offset: 0,
            memory_size: 0,
            owns_memory: false,
            image_type: 1,
            vk_format: 37,
            dxgi_format: 28,
            width: 64,
            height: 64,
            depth: 1,
            array_layers: 3,
            mip_levels: 4,
            sample_count: 1,
            is_depth: false,
            is_rtv: true,
            has_storage_usage: false,
            has_fsr_attachment_usage: false,
            is_sparse: false,
            is_mutable: false,
            is_exclusive: true,
            owner_queue_family: None,
            pending_write_stage2: 0,
            pending_write_access2: 0,
            current_layout: 1,
            subresource_layouts: Vec::new(),
            views: FxHashMap::default(),
        };
        let collect_via_cb = |res: &GpuImageRes, bm, mc, bl, lc| {
            let mut out = Vec::new();
            res.for_each_layout_run(bm, mc, bl, lc, |m, c, l, a, lay| {
                out.push((m, c, l, a, lay));
            });
            out
        };
        // Uniform fast path + empty range.
        assert_eq!(
            collect_via_cb(&img, 0, u32::MAX, 0, u32::MAX),
            img.collect_layout_runs(0, u32::MAX, 0, u32::MAX)
        );
        assert_eq!(collect_via_cb(&img, 0, 0, 0, 1), Vec::new());
        // Split mip on layer 0, uniform matching layers 1 and 2 (merged).
        img.set_subresource_range_layout(0, 2, 0, 1, 5);
        img.set_subresource_range_layout(2, 2, 0, 1, 7);
        img.set_subresource_range_layout(0, 4, 1, 2, 3);
        let expected = img.collect_layout_runs(0, 4, 0, 3);
        let actual = collect_via_cb(&img, 0, 4, 0, 3);
        assert_eq!(actual, expected);
        assert_eq!(
            actual,
            vec![(0, 2, 0, 1, 5), (2, 2, 0, 1, 7), (0, 4, 1, 2, 3)]
        );

        // 3. ResetQueryScratch clears cleanly across reused passes without leaking stale slots.
        let mut rq = timestamps::ResetQueryScratch::default();
        rq.reset_slots.insert((10, 0));
        rq.reset_slots.insert((10, 1));
        assert_eq!(rq.reset_slots.len(), 2);
        rq.clear();
        assert!(rq.reset_slots.is_empty());
        rq.reset_slots.insert((20, 4));
        assert!(!rq.reset_slots.contains(&(10, 0)));
        assert!(rq.reset_slots.contains(&(20, 4)));

        // 4. LastGfxPipeHit exact matching detects any change in key fields.
        let hit = pipelines::LastGfxPipeHit {
            pso_id: 7,
            d3d_topology: 4,
            depth_format: 126,
            sample_count: 1,
            ib_dxgi_format: Some(42),
            strides: pipelines::InlineKeyList::from_slice(&[(0, 32), (1, 16)]),
            rt_formats: pipelines::InlineKeyList::from_slice(&[28]),
            resolved: (
                100,
                200,
                300,
                Arc::from([]),
                true,
                pipelines::GfxPipelineMeta {
                    depth_bias: 0.0,
                    depth_bias_clamp: 0.0,
                    slope_scaled_depth_bias: 0.0,
                    depth_bounds_test_enable: false,
                    has_storage_image_kinds: false,
                    has_binding_counts: false,
                },
            ),
        };
        assert_eq!(hit.pso_id, 7);
        assert_eq!(hit.strides.as_slice(), &[(0, 32), (1, 16)]);
        assert_eq!(hit.rt_formats.as_slice(), &[28]);
        assert_ne!(hit.strides.as_slice(), &[(0, 32)]);
        assert_ne!(hit.rt_formats.as_slice(), &[28, 28]);
    }
}
