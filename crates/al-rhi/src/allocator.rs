//! From-scratch directional GPU memory allocator:
//! - `4 KiB` small-texture sub-allocator pool inside `64 KiB` / `2 MiB` device slabs
//! - Fence-epoch gated, LRU bounded placed-resource reuse cache driven smoothly
//!   by `AdaptiveVramController` headroom & pressure (zero hardcoded VRAM cliffs)
//! - Strict directional DMA upload (`Upload -> DeviceLocal`) and capped readback
//!   (`DeviceLocal -> Readback`, `HOST_CACHED`) enforcement with lossless `FlightRecorder` telemetry.

// Spec: https://microsoft.github.io/DirectX-Specs/d3d/D3D12SmallResources.html (4 KiB small-resource placement vs 64 KiB default)
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_EXT_memory_budget.html

use crate::{AdaptiveVramController, BudgetActuators, MemoryBudgetSnapshot};
use al_core::{
    AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use std::collections::{BTreeMap, VecDeque};

/// Standard placed-texture alignment without a `4 KiB` small-texture pool (`64 KiB`).
pub const STANDARD_TEXTURE_PLACEMENT_BYTES: u64 = 64 * 1024;

/// `4 KiB` sub-allocation block granularity for small textures.
pub const SMALL_TEX_BLOCK_BYTES: u64 = 4 * 1024;

/// Maximum texture footprint eligible for the `4 KiB` small-texture pool (`64 KiB`).
pub const SMALL_TEX_MAX_BYTES: u64 = 64 * 1024;

/// Default ceiling for the bounded placed-resource reuse cache (`32 MiB`).
pub const DEFAULT_REUSE_CACHE_CEILING_BYTES: u64 = 32 * 1024 * 1024;

/// Default per-frame readback cap (`4 MiB`).
pub const DEFAULT_PER_FRAME_READBACK_CAP_BYTES: u64 = 4 * 1024 * 1024;

/// Supported device slab sizes backing the `4 KiB` small-texture pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmallTexSlabSize {
    Slab64KiB,
    Slab2MiB,
}

impl SmallTexSlabSize {
    #[must_use]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Slab64KiB => 64 * 1024,
            Self::Slab2MiB => 2 * 1024 * 1024,
        }
    }

    #[must_use]
    pub const fn block_count(self) -> usize {
        (self.bytes() / SMALL_TEX_BLOCK_BYTES) as usize
    }
}

/// Allocator configuration parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AllocatorConfig {
    pub small_tex_slab_size: SmallTexSlabSize,
    /// Vendor alignment guard: only sub-allocate at `4 KiB` when supported by the adapter.
    pub supports_4kib_small_texture_alignment: bool,
    pub reuse_cache_ceiling_bytes: u64,
    pub per_frame_readback_cap_bytes: u64,
}

impl Default for AllocatorConfig {
    fn default() -> Self {
        Self {
            small_tex_slab_size: SmallTexSlabSize::Slab2MiB,
            supports_4kib_small_texture_alignment: true,
            reuse_cache_ceiling_bytes: DEFAULT_REUSE_CACHE_CEILING_BYTES,
            per_frame_readback_cap_bytes: DEFAULT_PER_FRAME_READBACK_CAP_BYTES,
        }
    }
}

/// Allocation handle returned by `SmallTexturePool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmallTextureAlloc {
    pub id: u64,
    pub slab_id: u64,
    pub offset_in_slab: u64,
    pub requested_bytes: u64,
    pub allocated_bytes: u64,
    pub saved_alignment_bytes: u64,
    pub pooled_4kib: bool,
}

#[derive(Debug)]
struct SmallTexSlab {
    slab_id: u64,
    size_bytes: u64,
    occupied: Vec<bool>,
    used_blocks: usize,
}

impl SmallTexSlab {
    fn new(slab_id: u64, slab_size: SmallTexSlabSize) -> Self {
        Self {
            slab_id,
            size_bytes: slab_size.bytes(),
            occupied: vec![false; slab_size.block_count()],
            used_blocks: 0,
        }
    }

    fn free_blocks_count(&self) -> usize {
        self.occupied.len().saturating_sub(self.used_blocks)
    }

    /// Finds the shortest contiguous free run of at least `count` blocks (best-fit).
    fn find_best_run_blocks(&self, count: usize) -> Option<(usize, usize)> {
        if count == 0 || count > self.free_blocks_count() {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        let mut idx = 0usize;
        let len = self.occupied.len();
        while idx < len {
            if self.occupied[idx] {
                idx += 1;
                continue;
            }
            let run_start = idx;
            while idx < len && !self.occupied[idx] {
                idx += 1;
            }
            let run_len = idx - run_start;
            if run_len >= count && best.map_or(true, |(_, best_len)| run_len < best_len) {
                best = Some((run_start, run_len));
                if run_len == count {
                    break;
                }
            }
        }
        best
    }

    fn alloc_blocks_at(&mut self, start_block: usize, count: usize) {
        for slot in &mut self.occupied[start_block..start_block + count] {
            *slot = true;
        }
        self.used_blocks = self.used_blocks.saturating_add(count);
    }

    fn try_alloc_blocks(&mut self, count: usize) -> Option<usize> {
        let (start, _) = self.find_best_run_blocks(count)?;
        self.alloc_blocks_at(start, count);
        Some(start)
    }

    fn free_blocks(&mut self, start_block: usize, count: usize) {
        let start = start_block.min(self.occupied.len());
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

/// Sub-allocates textures `<= 64 KiB` at `4 KiB` granularity inside `64 KiB` / `2 MiB` device slabs.
#[derive(Debug)]
pub struct SmallTexturePool {
    slab_size: SmallTexSlabSize,
    supports_4kib: bool,
    next_id: u64,
    next_slab_id: u64,
    slabs: Vec<SmallTexSlab>,
    live_allocs: BTreeMap<u64, SmallTextureAlloc>,
    total_hits: u64,
    total_saved_bytes: u64,
    total_committed_slab_bytes: u64,
    total_allocated_payload_bytes: u64,
}

impl SmallTexturePool {
    #[must_use]
    pub fn new(slab_size: SmallTexSlabSize, supports_4kib: bool) -> Self {
        Self {
            slab_size,
            supports_4kib,
            next_id: 1,
            next_slab_id: 1,
            slabs: Vec::new(),
            live_allocs: BTreeMap::new(),
            total_hits: 0,
            total_saved_bytes: 0,
            total_committed_slab_bytes: 0,
            total_allocated_payload_bytes: 0,
        }
    }

    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.total_hits
    }

    #[must_use]
    pub const fn saved_alignment_bytes(&self) -> u64 {
        self.total_saved_bytes
    }

    #[must_use]
    pub fn active_slab_count(&self) -> usize {
        self.slabs.len()
    }

    #[must_use]
    pub const fn committed_slab_bytes(&self) -> u64 {
        self.total_committed_slab_bytes
    }

    #[must_use]
    pub const fn allocated_payload_bytes(&self) -> u64 {
        self.total_allocated_payload_bytes
    }

    /// Allocates a small texture (`<= 64 KiB`) at `4 KiB` granularity when supported.
    pub fn alloc(
        &mut self,
        requested_bytes: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<SmallTextureAlloc, AlError> {
        if requested_bytes == 0 || requested_bytes > SMALL_TEX_MAX_BYTES {
            return Err(AlError::invalid_input(
                "rhi::allocator",
                format!(
                    "small-texture pool accepts 1..={SMALL_TEX_MAX_BYTES} bytes, got {requested_bytes}"
                ),
            ));
        }

        let gran = if self.supports_4kib {
            SMALL_TEX_BLOCK_BYTES
        } else {
            STANDARD_TEXTURE_PLACEMENT_BYTES
        };
        let aligned_bytes = align_up(requested_bytes, gran);
        let blocks_needed = (aligned_bytes / SMALL_TEX_BLOCK_BYTES) as usize;

        let mut best_hit: Option<(usize, usize, usize, u64, usize)> = None;
        for (idx, slab) in self.slabs.iter().enumerate() {
            if let Some((start_block, run_len)) = slab.find_best_run_blocks(blocks_needed) {
                let free_blocks = slab.free_blocks_count();
                let cand = (free_blocks, run_len, idx, slab.slab_id, start_block);
                if best_hit.map_or(true, |b| (cand.0, cand.1, cand.3) < (b.0, b.1, b.3)) {
                    best_hit = Some(cand);
                }
            }
        }
        let found = best_hit.map(|(_, _, idx, slab_id, start_block)| {
            self.slabs[idx].alloc_blocks_at(start_block, blocks_needed);
            (slab_id, start_block)
        });

        let (slab_id, start_block) = match found {
            Some(hit) => hit,
            None => {
                let slab_id = self.next_slab_id;
                self.next_slab_id += 1;
                let mut slab = SmallTexSlab::new(slab_id, self.slab_size);
                let start_block = slab
                    .try_alloc_blocks(blocks_needed)
                    .expect("fresh slab fits <= 64 KiB texture");
                let slab_bytes = slab.size_bytes;
                self.slabs.push(slab);
                self.total_committed_slab_bytes =
                    self.total_committed_slab_bytes.saturating_add(slab_bytes);
                if let Some(rec) = recorder {
                    rec.record_memory_alloc(TelemetryMemoryClass::DeviceLocal, slab_bytes);
                }
                (slab_id, start_block)
            }
        };

        let id = self.next_id;
        self.next_id += 1;
        let saved = if self.supports_4kib {
            STANDARD_TEXTURE_PLACEMENT_BYTES.saturating_sub(aligned_bytes)
        } else {
            0
        };
        let alloc = SmallTextureAlloc {
            id,
            slab_id,
            offset_in_slab: (start_block as u64) * SMALL_TEX_BLOCK_BYTES,
            requested_bytes,
            allocated_bytes: aligned_bytes,
            saved_alignment_bytes: saved,
            pooled_4kib: self.supports_4kib,
        };
        self.live_allocs.insert(id, alloc);
        self.total_allocated_payload_bytes = self
            .total_allocated_payload_bytes
            .saturating_add(aligned_bytes);
        if self.supports_4kib {
            self.total_hits += 1;
            self.total_saved_bytes = self.total_saved_bytes.saturating_add(saved);
            if let Some(rec) = recorder {
                rec.record_pool_reuse(1, saved, 0, 0);
            }
        }
        Ok(alloc)
    }

    /// Frees a pooled small texture back to its slab and retires completely empty slabs.
    pub fn free(
        &mut self,
        alloc_id: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(), AlError> {
        let alloc = self.live_allocs.remove(&alloc_id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::allocator",
                format!("unknown small-texture allocation id {alloc_id}"),
            )
        })?;
        self.total_allocated_payload_bytes = self
            .total_allocated_payload_bytes
            .saturating_sub(alloc.allocated_bytes);

        let start_block = (alloc.offset_in_slab / SMALL_TEX_BLOCK_BYTES) as usize;
        let block_count = (alloc.allocated_bytes / SMALL_TEX_BLOCK_BYTES) as usize;

        if let Some(pos) = self.slabs.iter().position(|s| s.slab_id == alloc.slab_id) {
            self.slabs[pos].free_blocks(start_block, block_count);
            if self.slabs[pos].is_empty() {
                let removed = self.slabs.remove(pos);
                self.total_committed_slab_bytes = self
                    .total_committed_slab_bytes
                    .saturating_sub(removed.size_bytes);
                if let Some(rec) = recorder {
                    rec.record_memory_free(TelemetryMemoryClass::DeviceLocal, removed.size_bytes);
                }
            }
        }
        Ok(())
    }
}

/// Key identifying a bucket in the bounded placed-resource reuse cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlacedReuseKey {
    pub memory_class: TelemetryMemoryClass,
    pub size_bucket: u64,
    pub alignment: u64,
}

/// Placed GPU resource handle (`DeviceLocal` or `TransientAliased`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlacedResourceHandle {
    pub id: u64,
    pub memory_class: TelemetryMemoryClass,
    pub requested_bytes: u64,
    pub size_bucket: u64,
    pub alignment: u64,
    pub reused: bool,
}

/// Staging or readback host-visible DMA buffer handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaBufferHandle {
    pub id: u64,
    pub memory_class: TelemetryMemoryClass,
    pub size_bytes: u64,
}

/// Receipt returned on accepted DMA upload/readback submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaTransferReceipt {
    pub bytes: u64,
    pub frame_readback_bytes: u64,
    pub per_frame_readback_cap_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
struct CachedPlacedEntry {
    id: u64,
    key: PlacedReuseKey,
    retired_at_fence: u64,
    lru_seq: u64,
}

/// Unified GPU resource allocator combining:
/// - `4 KiB` small-texture pool
/// - Fence-epoch gated, adaptively bounded placed-resource reuse cache
/// - Directional DMA upload & capped readback enforcement
#[derive(Debug)]
pub struct GpuResourceAllocator {
    config: AllocatorConfig,
    small_pool: SmallTexturePool,
    next_resource_id: u64,
    next_lru_seq: u64,
    completed_fence_epoch: u64,
    effective_reuse_cap_bytes: u64,
    cached_reuse_bytes: u128,
    reuse_entries: VecDeque<CachedPlacedEntry>,
    live_placed: BTreeMap<u64, PlacedResourceHandle>,
    live_dma_buffers: BTreeMap<u64, DmaBufferHandle>,
    frame_readback_bytes: u64,
    placed_reuse_hits: u64,
    placed_reuse_misses: u64,
    placed_evictions: u64,
    readback_cap_hits: u64,
}

impl GpuResourceAllocator {
    #[must_use]
    pub fn new(config: AllocatorConfig) -> Self {
        Self {
            small_pool: SmallTexturePool::new(
                config.small_tex_slab_size,
                config.supports_4kib_small_texture_alignment,
            ),
            config,
            next_resource_id: 1,
            next_lru_seq: 1,
            completed_fence_epoch: 0,
            effective_reuse_cap_bytes: config.reuse_cache_ceiling_bytes,
            cached_reuse_bytes: 0,
            reuse_entries: VecDeque::new(),
            live_placed: BTreeMap::new(),
            live_dma_buffers: BTreeMap::new(),
            frame_readback_bytes: 0,
            placed_reuse_hits: 0,
            placed_reuse_misses: 0,
            placed_evictions: 0,
            readback_cap_hits: 0,
        }
    }

    #[must_use]
    pub const fn small_pool(&self) -> &SmallTexturePool {
        &self.small_pool
    }

    #[must_use]
    pub const fn completed_fence_epoch(&self) -> u64 {
        self.completed_fence_epoch
    }

    #[must_use]
    pub const fn effective_reuse_cap_bytes(&self) -> u64 {
        self.effective_reuse_cap_bytes
    }

    #[must_use]
    pub const fn cached_reuse_bytes(&self) -> u64 {
        if self.cached_reuse_bytes > u64::MAX as u128 {
            u64::MAX
        } else {
            self.cached_reuse_bytes as u64
        }
    }

    #[must_use]
    pub fn cached_reuse_count(&self) -> usize {
        self.reuse_entries.len()
    }

    #[must_use]
    pub const fn placed_reuse_hits(&self) -> u64 {
        self.placed_reuse_hits
    }

    #[must_use]
    pub const fn placed_reuse_misses(&self) -> u64 {
        self.placed_reuse_misses
    }

    #[must_use]
    pub const fn placed_evictions(&self) -> u64 {
        self.placed_evictions
    }

    #[must_use]
    pub const fn readback_cap_hits(&self) -> u64 {
        self.readback_cap_hits
    }

    #[must_use]
    pub const fn frame_readback_bytes(&self) -> u64 {
        self.frame_readback_bytes
    }

    /// Resets per-frame readback accounting at the start of a new frame.
    pub fn begin_frame(&mut self) {
        self.frame_readback_bytes = 0;
    }

    /// Advances the completed GPU fence epoch and trims any excess fence-completed reuse entries.
    pub fn advance_fence_epoch(&mut self, completed_epoch: u64, recorder: Option<&FlightRecorder>) {
        if completed_epoch > self.completed_fence_epoch {
            self.completed_fence_epoch = completed_epoch;
        }
        self.trim_reuse_cache(recorder);
    }

    /// Updates the placed-resource reuse cache cap smoothly from `AdaptiveVramController`
    /// actuators and live memory-budget headroom (zero hardcoded VRAM-tier cliffs).
    pub fn update_adaptive_budget(
        &mut self,
        controller: &mut AdaptiveVramController,
        snapshot: &MemoryBudgetSnapshot,
        recorder: Option<&FlightRecorder>,
    ) -> Result<BudgetActuators, AlError> {
        let actuators = controller.update(snapshot)?;
        let retention_scale = if snapshot.is_oversubscribed() {
            // Return all fence-completed idle reuse allocations to the OS immediately
            // when live usage exceeds the reported budget.
            0.0
        } else {
            let headroom_ratio = f64::from(snapshot.headroom_ratio());
            let headroom_scale = smoothstep(0.05, 0.30, headroom_ratio);
            let pressure_scale =
                (1.0 - f64::from(actuators.idle_pool_retire_aggressiveness)).clamp(0.0, 1.0);
            (headroom_scale * pressure_scale).clamp(0.0, 1.0)
        };

        let scaled = ((self.config.reuse_cache_ceiling_bytes as f64) * retention_scale).round();
        self.effective_reuse_cap_bytes = if scaled.is_finite() && scaled >= 0.0 {
            (scaled as u64).min(self.config.reuse_cache_ceiling_bytes)
        } else {
            0
        };

        if let Some(rec) = recorder {
            rec.record_vram_budget_sample(
                snapshot.budget_bytes,
                snapshot.used_bytes,
                f64::from(actuators.throttle_factor),
                f64::from(actuators.reported_budget_clamp_ratio),
            );
        }

        self.trim_reuse_cache(recorder);
        Ok(actuators)
    }

    fn trim_reuse_cache(&mut self, recorder: Option<&FlightRecorder>) {
        let mut evicted_count = 0u64;
        let mut evicted_bytes = 0u64;

        while self.cached_reuse_bytes > u128::from(self.effective_reuse_cap_bytes) {
            // Find the oldest (lowest lru_seq) entry whose GPU fence has completed.
            let candidate_pos = self
                .reuse_entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.retired_at_fence <= self.completed_fence_epoch)
                .min_by_key(|(_, e)| e.lru_seq)
                .map(|(idx, _)| idx);

            let Some(pos) = candidate_pos else {
                break;
            };
            let removed = self.reuse_entries.remove(pos).expect("valid index");
            self.cached_reuse_bytes = self
                .cached_reuse_bytes
                .saturating_sub(u128::from(removed.key.size_bucket));
            self.placed_evictions = self.placed_evictions.saturating_add(1);
            evicted_count += 1;
            evicted_bytes = evicted_bytes.saturating_add(removed.key.size_bucket);
            if let Some(rec) = recorder {
                rec.record_memory_free(removed.key.memory_class, removed.key.size_bucket);
            }
        }

        if evicted_count > 0 {
            if let Some(rec) = recorder {
                let mut fields = BTreeMap::new();
                fields.insert(
                    "evicted_count".to_owned(),
                    TelemetryValue::U64(evicted_count),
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
                    "pool.reuse_trim",
                    None,
                    format!(
                        "Trimmed {evicted_count} idle placed reuse allocation(s) ({evicted_bytes} B)"
                    ),
                    fields,
                );
            }
        }
    }

    /// Allocates a small texture (`<= 64 KiB`) from the `4 KiB` sub-allocator pool.
    pub fn alloc_small_texture(
        &mut self,
        requested_bytes: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<SmallTextureAlloc, AlError> {
        self.small_pool.alloc(requested_bytes, recorder)
    }

    /// Frees a pooled small texture back to its slab.
    pub fn free_small_texture(
        &mut self,
        alloc_id: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(), AlError> {
        self.small_pool.free(alloc_id, recorder)
    }

    /// Allocates a placed `DeviceLocal` or `TransientAliased` resource, reusing a
    /// fence-completed LRU cache entry when available.
    pub fn alloc_placed(
        &mut self,
        memory_class: TelemetryMemoryClass,
        requested_bytes: u64,
        alignment: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<PlacedResourceHandle, AlError> {
        if !matches!(
            memory_class,
            TelemetryMemoryClass::DeviceLocal | TelemetryMemoryClass::TransientAliased
        ) {
            return Err(AlError::invalid_input(
                "rhi::allocator",
                format!(
                    "placed reuse pool supports DeviceLocal/TransientAliased only, got {}",
                    memory_class.as_str()
                ),
            ));
        }
        if requested_bytes == 0 {
            return Err(AlError::invalid_input(
                "rhi::allocator",
                "placed allocation size must be > 0",
            ));
        }
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(AlError::invalid_input(
                "rhi::allocator",
                "alignment must be a power of two",
            ));
        }

        let effective_align = alignment.max(STANDARD_TEXTURE_PLACEMENT_BYTES);
        let size_bucket = compute_size_bucket(requested_bytes, effective_align).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::allocator",
                format!(
                    "placed allocation size {requested_bytes} with alignment {effective_align} overflows u64"
                ),
            )
        })?;
        let key = PlacedReuseKey {
            memory_class,
            size_bucket,
            alignment: effective_align,
        };

        // Pick the most-recently-retired eligible entry whose GPU fence has completed.
        let hit_pos = self
            .reuse_entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.key == key && e.retired_at_fence <= self.completed_fence_epoch)
            .max_by_key(|(_, e)| e.lru_seq)
            .map(|(idx, _)| idx);

        let handle = if let Some(pos) = hit_pos {
            let entry = self.reuse_entries.remove(pos).expect("valid index");
            self.cached_reuse_bytes = self
                .cached_reuse_bytes
                .saturating_sub(u128::from(entry.key.size_bucket));
            self.placed_reuse_hits = self.placed_reuse_hits.saturating_add(1);
            if let Some(rec) = recorder {
                rec.record_pool_reuse(0, 0, 1, 0);
            }
            PlacedResourceHandle {
                id: entry.id,
                memory_class,
                requested_bytes,
                size_bucket,
                alignment: effective_align,
                reused: true,
            }
        } else {
            let id = self.next_resource_id;
            self.next_resource_id += 1;
            self.placed_reuse_misses = self.placed_reuse_misses.saturating_add(1);
            if let Some(rec) = recorder {
                rec.record_memory_alloc(memory_class, size_bucket);
                rec.record_pool_reuse(0, 0, 0, 1);
            }
            PlacedResourceHandle {
                id,
                memory_class,
                requested_bytes,
                size_bucket,
                alignment: effective_align,
                reused: false,
            }
        };

        self.live_placed.insert(handle.id, handle);
        Ok(handle)
    }

    /// Releases a placed resource into the bounded reuse cache, gated by `retire_fence_epoch`.
    pub fn release_placed(
        &mut self,
        handle_id: u64,
        retire_fence_epoch: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(), AlError> {
        let handle = self.live_placed.remove(&handle_id).ok_or_else(|| {
            AlError::invalid_input(
                "rhi::allocator",
                format!("unknown placed resource id {handle_id}"),
            )
        })?;

        let lru_seq = self.next_lru_seq;
        self.next_lru_seq += 1;
        let key = PlacedReuseKey {
            memory_class: handle.memory_class,
            size_bucket: handle.size_bucket,
            alignment: handle.alignment,
        };
        self.cached_reuse_bytes = self
            .cached_reuse_bytes
            .saturating_add(u128::from(key.size_bucket));
        self.reuse_entries.push_back(CachedPlacedEntry {
            id: handle.id,
            key,
            retired_at_fence: retire_fence_epoch,
            lru_seq,
        });

        self.trim_reuse_cache(recorder);
        Ok(())
    }

    /// Allocates a CPU-write-only `Upload` staging buffer.
    pub fn alloc_upload_buffer(
        &mut self,
        size_bytes: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<DmaBufferHandle, AlError> {
        self.alloc_dma_buffer(TelemetryMemoryClass::Upload, size_bytes, recorder)
    }

    /// Allocates a `HOST_CACHED` `Readback` buffer (never WC ReBAR).
    pub fn alloc_readback_buffer(
        &mut self,
        size_bytes: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<DmaBufferHandle, AlError> {
        self.alloc_dma_buffer(TelemetryMemoryClass::Readback, size_bytes, recorder)
    }

    fn alloc_dma_buffer(
        &mut self,
        memory_class: TelemetryMemoryClass,
        size_bytes: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<DmaBufferHandle, AlError> {
        if size_bytes == 0 {
            return Err(AlError::invalid_input(
                "rhi::dma",
                "DMA buffer size_bytes must be > 0",
            ));
        }
        let id = self.next_resource_id;
        self.next_resource_id += 1;
        let handle = DmaBufferHandle {
            id,
            memory_class,
            size_bytes,
        };
        self.live_dma_buffers.insert(id, handle);
        if let Some(rec) = recorder {
            rec.record_memory_alloc(memory_class, size_bytes);
        }
        Ok(handle)
    }

    /// Frees an upload or readback DMA buffer.
    pub fn free_dma_buffer(
        &mut self,
        buffer_id: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(), AlError> {
        let handle = self.live_dma_buffers.remove(&buffer_id).ok_or_else(|| {
            AlError::invalid_input("rhi::dma", format!("unknown DMA buffer id {buffer_id}"))
        })?;
        if let Some(rec) = recorder {
            rec.record_memory_free(handle.memory_class, handle.size_bytes);
        }
        Ok(())
    }

    /// Submits an explicit directional DMA upload (`Upload -> DeviceLocal/TransientAliased`).
    pub fn submit_dma_upload(
        &mut self,
        src_upload: &DmaBufferHandle,
        dst_device: &PlacedResourceHandle,
        byte_len: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<DmaTransferReceipt, AlError> {
        if !matches!(src_upload.memory_class, TelemetryMemoryClass::Upload) {
            return Err(AlError::invalid_input(
                "rhi::dma",
                format!(
                    "DMA upload source must be Upload class, got {}",
                    src_upload.memory_class.as_str()
                ),
            ));
        }
        let Some(live_src) = self.live_dma_buffers.get(&src_upload.id) else {
            return Err(AlError::invalid_input(
                "rhi::dma",
                format!("DMA upload source handle {} is not live", src_upload.id),
            ));
        };
        if live_src.memory_class != src_upload.memory_class
            || live_src.size_bytes != src_upload.size_bytes
        {
            return Err(AlError::invalid_input(
                "rhi::dma",
                format!(
                    "DMA upload source handle {} metadata mismatch",
                    src_upload.id
                ),
            ));
        }
        if !matches!(
            dst_device.memory_class,
            TelemetryMemoryClass::DeviceLocal | TelemetryMemoryClass::TransientAliased
        ) {
            return Err(AlError::invalid_input(
                "rhi::dma",
                "DMA upload destination must be DeviceLocal or TransientAliased",
            ));
        }
        let Some(live_dst) = self.live_placed.get(&dst_device.id) else {
            return Err(AlError::invalid_input(
                "rhi::dma",
                format!(
                    "DMA upload destination handle {} is not live",
                    dst_device.id
                ),
            ));
        };
        if live_dst.memory_class != dst_device.memory_class
            || live_dst.requested_bytes != dst_device.requested_bytes
        {
            return Err(AlError::invalid_input(
                "rhi::dma",
                format!(
                    "DMA upload destination handle {} metadata mismatch",
                    dst_device.id
                ),
            ));
        }
        if byte_len == 0
            || byte_len > src_upload.size_bytes
            || byte_len > dst_device.requested_bytes
        {
            return Err(AlError::invalid_input(
                "rhi::dma",
                "DMA upload byte_len out of source/destination bounds",
            ));
        }

        if let Some(rec) = recorder {
            rec.record_dma_transfer(byte_len, 0, false);
            let mut fields = BTreeMap::new();
            fields.insert("bytes".to_owned(), TelemetryValue::U64(byte_len));
            fields.insert("src_id".to_owned(), TelemetryValue::U64(src_upload.id));
            fields.insert("dst_id".to_owned(), TelemetryValue::U64(dst_device.id));
            rec.emit_event(
                SubsystemDomain::Memory,
                "dma.upload",
                None,
                format!(
                    "DMA upload {byte_len} B (Upload#{} -> {}#{})",
                    src_upload.id,
                    dst_device.memory_class.as_str(),
                    dst_device.id
                ),
                fields,
            );
        }

        Ok(DmaTransferReceipt {
            bytes: byte_len,
            frame_readback_bytes: self.frame_readback_bytes,
            per_frame_readback_cap_bytes: self.config.per_frame_readback_cap_bytes,
        })
    }

    /// Submits an explicit directional DMA readback (`DeviceLocal -> Readback HOST_CACHED`)
    /// enforcing the configured per-frame readback cap.
    pub fn submit_readback(
        &mut self,
        src_device: &PlacedResourceHandle,
        dst_readback: &DmaBufferHandle,
        byte_len: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<DmaTransferReceipt, AlError> {
        if !matches!(dst_readback.memory_class, TelemetryMemoryClass::Readback) {
            return Err(AlError::invalid_input(
                "rhi::dma",
                format!(
                    "DMA readback destination must be HOST_CACHED Readback class (never {}), got {}",
                    TelemetryMemoryClass::Upload.as_str(),
                    dst_readback.memory_class.as_str()
                ),
            ));
        }
        let Some(live_dst) = self.live_dma_buffers.get(&dst_readback.id) else {
            return Err(AlError::invalid_input(
                "rhi::dma",
                format!(
                    "DMA readback destination handle {} is not live",
                    dst_readback.id
                ),
            ));
        };
        if live_dst.memory_class != dst_readback.memory_class
            || live_dst.size_bytes != dst_readback.size_bytes
        {
            return Err(AlError::invalid_input(
                "rhi::dma",
                format!(
                    "DMA readback destination handle {} metadata mismatch",
                    dst_readback.id
                ),
            ));
        }
        if !matches!(
            src_device.memory_class,
            TelemetryMemoryClass::DeviceLocal | TelemetryMemoryClass::TransientAliased
        ) {
            return Err(AlError::invalid_input(
                "rhi::dma",
                "DMA readback source must be DeviceLocal or TransientAliased",
            ));
        }
        let Some(live_src) = self.live_placed.get(&src_device.id) else {
            return Err(AlError::invalid_input(
                "rhi::dma",
                format!("DMA readback source handle {} is not live", src_device.id),
            ));
        };
        if live_src.memory_class != src_device.memory_class
            || live_src.requested_bytes != src_device.requested_bytes
        {
            return Err(AlError::invalid_input(
                "rhi::dma",
                format!(
                    "DMA readback source handle {} metadata mismatch",
                    src_device.id
                ),
            ));
        }
        if byte_len == 0
            || byte_len > src_device.requested_bytes
            || byte_len > dst_readback.size_bytes
        {
            return Err(AlError::invalid_input(
                "rhi::dma",
                "DMA readback byte_len out of source/destination bounds",
            ));
        }

        let projected = self.frame_readback_bytes.checked_add(byte_len);
        if !matches!(projected, Some(p) if p <= self.config.per_frame_readback_cap_bytes) {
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
                        "Readback throttled: {byte_len} B exceeds per-frame cap ({}/{})",
                        self.frame_readback_bytes, self.config.per_frame_readback_cap_bytes
                    ),
                    fields,
                );
            }
            let projected_disp = projected.unwrap_or(u64::MAX);
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "rhi::dma",
                format!(
                    "per-frame readback cap exceeded ({projected_disp} > {})",
                    self.config.per_frame_readback_cap_bytes
                ),
            ));
        }

        self.frame_readback_bytes = projected.expect("checked_add succeeded");
        if let Some(rec) = recorder {
            rec.record_dma_transfer(0, byte_len, false);
            let mut fields = BTreeMap::new();
            fields.insert("bytes".to_owned(), TelemetryValue::U64(byte_len));
            fields.insert("src_id".to_owned(), TelemetryValue::U64(src_device.id));
            fields.insert("dst_id".to_owned(), TelemetryValue::U64(dst_readback.id));
            rec.emit_event(
                SubsystemDomain::Memory,
                "dma.readback",
                None,
                format!(
                    "DMA readback {byte_len} B ({}#{} -> Readback#{})",
                    src_device.memory_class.as_str(),
                    src_device.id,
                    dst_readback.id
                ),
                fields,
            );
        }

        Ok(DmaTransferReceipt {
            bytes: byte_len,
            frame_readback_bytes: self.frame_readback_bytes,
            per_frame_readback_cap_bytes: self.config.per_frame_readback_cap_bytes,
        })
    }
}

#[inline]
const fn checked_align_up(value: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        return Some(value);
    }
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

#[inline]
const fn align_up(value: u64, align: u64) -> u64 {
    match checked_align_up(value, align) {
        Some(v) => v,
        None => u64::MAX,
    }
}

fn compute_size_bucket(requested_bytes: u64, effective_align: u64) -> Option<u64> {
    let aligned = checked_align_up(requested_bytes, effective_align)?;
    if aligned <= 1024 * 1024 {
        Some(aligned)
    } else {
        aligned.checked_next_power_of_two()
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
    use crate::AdaptiveBudgetConfig;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "allocator-unit",
            "AnotherLayer",
            "local",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    fn snap(used_ratio: f64, budget_gib: u64) -> MemoryBudgetSnapshot {
        let budget_bytes = budget_gib * 1024 * 1024 * 1024;
        MemoryBudgetSnapshot {
            used_bytes: ((budget_bytes as f64) * used_ratio) as u64,
            budget_bytes,
            external_process_bytes: 0,
            timestamp_ns: 1,
        }
    }

    #[test]
    fn small_texture_pool_cuts_alignment_waste_by_over_75_percent() {
        let rec = test_recorder();
        let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());

        let mut ids = Vec::with_capacity(100);
        let mut baseline_placed_bytes = 0u64;
        for i in 0..100u64 {
            // Mix of 4 KiB .. 16 KiB textures (4096, 8192, 12288, 16384)
            let req = ((i % 4) + 1) * 4096;
            baseline_placed_bytes += STANDARD_TEXTURE_PLACEMENT_BYTES;
            let tex = alloc.alloc_small_texture(req, Some(&rec)).unwrap();
            assert!(tex.pooled_4kib);
            ids.push(tex.id);
        }

        let used_bytes = alloc.small_pool().allocated_payload_bytes();
        let saved_bytes = alloc.small_pool().saved_alignment_bytes();
        let savings_pct = (saved_bytes as f64 / baseline_placed_bytes as f64) * 100.0;
        assert_eq!(used_bytes + saved_bytes, baseline_placed_bytes);
        assert!(
            savings_pct > 75.0,
            "expected >75% savings, got {savings_pct:.2}%"
        );

        let snap = rec.snapshot(8);
        assert_eq!(snap.memory.small_tex_pool_hits, 100);
        assert_eq!(snap.memory.small_tex_saved_alignment_bytes, saved_bytes);
        assert_eq!(snap.rows_lost, 0);

        for id in ids {
            alloc.free_small_texture(id, Some(&rec)).unwrap();
        }
        assert_eq!(alloc.small_pool().active_slab_count(), 0);
        assert_eq!(alloc.small_pool().committed_slab_bytes(), 0);
    }

    #[test]
    fn small_texture_pool_packs_fullest_slab_first_and_reclaims_drained_slab() {
        let mut pool = SmallTexturePool::new(SmallTexSlabSize::Slab64KiB, true);
        // Fill Slab 1 (64 KiB) completely with 4 x 16 KiB textures.
        let a1 = pool.alloc(16 * 1024, None).unwrap();
        let a2 = pool.alloc(16 * 1024, None).unwrap();
        let a3 = pool.alloc(16 * 1024, None).unwrap();
        let a4 = pool.alloc(16 * 1024, None).unwrap();
        assert_eq!(pool.active_slab_count(), 1);

        // Open Slab 2 with 2 x 16 KiB textures (32 KiB used, 32 KiB free).
        let b1 = pool.alloc(16 * 1024, None).unwrap();
        let b2 = pool.alloc(16 * 1024, None).unwrap();
        assert_eq!(b1.slab_id, 2);
        assert_eq!(b2.slab_id, 2);

        // Drain 3 of 4 textures from Slab 1 (16 KiB used, 48 KiB free), leaving Slab 2 fuller (32 KiB used).
        pool.free(a2.id, None).unwrap();
        pool.free(a3.id, None).unwrap();
        pool.free(a4.id, None).unwrap();

        // Next 16 KiB texture MUST land in Slab 2 (fullest eligible slab), leaving Slab 1 to drain.
        let c1 = pool.alloc(16 * 1024, None).unwrap();
        assert_eq!(c1.slab_id, 2);

        pool.free(a1.id, None).unwrap();
        assert_eq!(pool.active_slab_count(), 1);
        pool.free(b1.id, None).unwrap();
        pool.free(b2.id, None).unwrap();
        pool.free(c1.id, None).unwrap();
        assert_eq!(pool.active_slab_count(), 0);
        assert_eq!(pool.committed_slab_bytes(), 0);
    }

    #[test]
    fn fence_epoch_guard_prevents_premature_reuse() {
        let rec = test_recorder();
        let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());

        let r1 = alloc
            .alloc_placed(
                TelemetryMemoryClass::DeviceLocal,
                256 * 1024,
                64 * 1024,
                Some(&rec),
            )
            .unwrap();
        assert!(!r1.reused);

        // Retired at fence epoch 5, while completed fence epoch is still 4.
        alloc.release_placed(r1.id, 5, Some(&rec)).unwrap();

        let r2 = alloc
            .alloc_placed(
                TelemetryMemoryClass::DeviceLocal,
                256 * 1024,
                64 * 1024,
                Some(&rec),
            )
            .unwrap();
        assert!(
            !r2.reused,
            "must NOT reuse resource before fence epoch 5 completes"
        );
        assert_ne!(r2.id, r1.id);

        // Advance fence epoch to 5 -> r1 is now safe to alias/reuse.
        alloc.advance_fence_epoch(5, Some(&rec));
        let r3 = alloc
            .alloc_placed(
                TelemetryMemoryClass::DeviceLocal,
                256 * 1024,
                64 * 1024,
                Some(&rec),
            )
            .unwrap();
        assert!(r3.reused);
        assert_eq!(r3.id, r1.id);

        let snap = rec.snapshot(8);
        assert_eq!(snap.memory.placed_reuse_hits, 1);
        assert_eq!(snap.memory.placed_reuse_misses, 2);
        assert_eq!(snap.rows_lost, 0);
    }

    #[test]
    fn adaptive_pressure_trims_reuse_cache_and_recovers_when_pressure_drops() {
        let rec = test_recorder();
        let cfg = AdaptiveBudgetConfig {
            ema_alpha: 0.5,
            enter_elevated_ratio: 0.82,
            exit_elevated_ratio: 0.74,
            enter_critical_ratio: 0.92,
            exit_critical_ratio: 0.85,
            hysteresis_dwell_frames: 4,
            min_reported_budget_scale: 0.65,
        };
        let mut ctrl = AdaptiveVramController::new(cfg).unwrap();
        let mut alloc = GpuResourceAllocator::new(AllocatorConfig {
            reuse_cache_ceiling_bytes: 8 * 1024 * 1024,
            ..AllocatorConfig::default()
        });

        // Establish nominal budget (~50% used -> full 8 MiB reuse cap).
        alloc
            .update_adaptive_budget(&mut ctrl, &snap(0.50, 8), Some(&rec))
            .unwrap();
        assert_eq!(alloc.effective_reuse_cap_bytes(), 8 * 1024 * 1024);

        // Allocate and retire 4 x 2 MiB transient resources (total 8 MiB cached).
        let mut ids = Vec::new();
        for _ in 0..4 {
            let h = alloc
                .alloc_placed(
                    TelemetryMemoryClass::TransientAliased,
                    2 * 1024 * 1024,
                    64 * 1024,
                    Some(&rec),
                )
                .unwrap();
            ids.push(h.id);
        }
        for id in ids {
            alloc.release_placed(id, 1, Some(&rec)).unwrap();
        }
        alloc.advance_fence_epoch(1, Some(&rec));
        assert_eq!(alloc.cached_reuse_bytes(), 8 * 1024 * 1024);

        // External pressure pushes utilization to 96% -> reuse cap shrinks and evicts idle entries.
        for _ in 0..6 {
            alloc
                .update_adaptive_budget(&mut ctrl, &snap(0.96, 8), Some(&rec))
                .unwrap();
        }
        assert!(alloc.effective_reuse_cap_bytes() < 1024 * 1024);
        assert!(alloc.cached_reuse_bytes() <= alloc.effective_reuse_cap_bytes());
        assert!(alloc.placed_evictions() >= 3);

        // Pressure subsides back to 50% -> cap recovers back to full 8 MiB.
        for _ in 0..20 {
            alloc
                .update_adaptive_budget(&mut ctrl, &snap(0.50, 8), Some(&rec))
                .unwrap();
        }
        assert_eq!(alloc.effective_reuse_cap_bytes(), 8 * 1024 * 1024);
    }

    #[test]
    fn adaptive_oversubscription_flushes_idle_reuse_immediately_and_survives_zero_budget() {
        let rec = test_recorder();
        let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default()).unwrap();
        let mut alloc = GpuResourceAllocator::new(AllocatorConfig {
            reuse_cache_ceiling_bytes: 8 * 1024 * 1024,
            ..AllocatorConfig::default()
        });

        let mut ids = Vec::new();
        for _ in 0..4 {
            let h = alloc
                .alloc_placed(
                    TelemetryMemoryClass::TransientAliased,
                    2 * 1024 * 1024,
                    64 * 1024,
                    Some(&rec),
                )
                .unwrap();
            ids.push(h.id);
        }
        for id in ids {
            alloc.release_placed(id, 1, Some(&rec)).unwrap();
        }
        alloc.advance_fence_epoch(1, Some(&rec));
        assert_eq!(alloc.cached_reuse_bytes(), 8 * 1024 * 1024);

        // Single-frame oversubscription spike (used > budget) must flush all completed entries.
        let oversub = MemoryBudgetSnapshot {
            used_bytes: 9 * 1024 * 1024 * 1024,
            budget_bytes: 8 * 1024 * 1024 * 1024,
            external_process_bytes: 4 * 1024 * 1024 * 1024,
            timestamp_ns: 100,
        };
        let act = alloc
            .update_adaptive_budget(&mut ctrl, &oversub, Some(&rec))
            .unwrap();
        assert_eq!(act.throttle_factor, 1.0);
        assert_eq!(alloc.effective_reuse_cap_bytes(), 0);
        assert_eq!(alloc.cached_reuse_bytes(), 0);
        assert_eq!(alloc.placed_evictions(), 4);

        // Zero-budget snapshot returns Err without panicking or corrupting cap.
        let zero = MemoryBudgetSnapshot {
            used_bytes: 1234,
            budget_bytes: 0,
            external_process_bytes: 0,
            timestamp_ns: 200,
        };
        assert!(alloc
            .update_adaptive_budget(&mut ctrl, &zero, Some(&rec))
            .is_err());
        assert_eq!(alloc.effective_reuse_cap_bytes(), 0);
    }

    #[test]
    fn directional_dma_and_readback_cap_rejects_excess_and_tracks_hits() {
        let rec = test_recorder();
        let mut alloc = GpuResourceAllocator::new(AllocatorConfig {
            per_frame_readback_cap_bytes: 512 * 1024,
            ..AllocatorConfig::default()
        });

        let gpu_buf = alloc
            .alloc_placed(
                TelemetryMemoryClass::DeviceLocal,
                1024 * 1024,
                64 * 1024,
                Some(&rec),
            )
            .unwrap();
        let upload_buf = alloc.alloc_upload_buffer(1024 * 1024, Some(&rec)).unwrap();
        let readback_buf = alloc
            .alloc_readback_buffer(1024 * 1024, Some(&rec))
            .unwrap();

        // Directional upload succeeds.
        alloc
            .submit_dma_upload(&upload_buf, &gpu_buf, 256 * 1024, Some(&rec))
            .unwrap();

        // Readback into Upload WC ReBAR must be rejected.
        assert!(alloc
            .submit_readback(&gpu_buf, &upload_buf, 64 * 1024, Some(&rec))
            .is_err());

        // First 384 KiB readback succeeds (within 512 KiB cap).
        alloc
            .submit_readback(&gpu_buf, &readback_buf, 384 * 1024, Some(&rec))
            .unwrap();

        // Next 256 KiB readback exceeds 512 KiB per-frame cap -> rejected + readback_cap_hits == 1.
        let err = alloc
            .submit_readback(&gpu_buf, &readback_buf, 256 * 1024, Some(&rec))
            .expect_err("excess readback must be rejected");
        assert_eq!(err.kind(), ErrorKind::BudgetExhausted);
        assert_eq!(alloc.readback_cap_hits(), 1);

        // Next frame resets per-frame budget cleanly.
        alloc.begin_frame();
        alloc
            .submit_readback(&gpu_buf, &readback_buf, 256 * 1024, Some(&rec))
            .unwrap();

        let snap = rec.snapshot(16);
        assert_eq!(snap.memory.dma_upload_bytes, 256 * 1024);
        assert_eq!(snap.memory.dma_readback_bytes, (384 + 256) * 1024);
        assert_eq!(snap.memory.readback_cap_hits, 1);
        assert_eq!(snap.rows_lost, 0);
    }
}
