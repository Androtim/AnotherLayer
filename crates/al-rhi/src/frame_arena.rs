//! Lock-Free 3-Slot Ring `FrameArena` for Zero-Allocation Hot-Path Command Recycling (`Stage 9 / M8`).
//!
//! Replaces per-frame heap allocations during guest command translation, barrier coalescing,
//! and draw-descriptor emission with a 3-slot lock-free ring buffer (`FRAME_ARENA_SLOTS = 3`)
//! whose backing scratch vectors reset in `O(1)` via `.clear()` without releasing heap capacity.

use crate::cmd_translate::{
    GuestBarrier, GuestBufferId, GuestCommand, GuestCommandList, GuestImageId, GuestPipelineId,
    GuestResourceState, GuestResourceTarget,
};
use al_core::{AlError, ErrorKind};
use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::time::Instant;

/// Number of frames-in-flight slots in [`FrameArena`].
pub const FRAME_ARENA_SLOTS: usize = 3;

/// Upper bound on guest resource IDs indexed directly into [`FrameSlotArena`] state tables.
pub const MAX_ARENA_RESOURCE_ID: usize = 65_536;

const SLOT_FREE: u8 = 0;
const SLOT_ACQUIRED: u8 = 1;

/// Compact `Copy`-only lowered command stored in [`FrameSlotArena`] (zero inner `Vec`s).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ArenaCommand {
    PipelineBarrierBatch {
        start: u32,
        len: u32,
    },
    BeginRenderPass {
        color_target: GuestImageId,
        depth_target: Option<GuestImageId>,
        clear_color: [f32; 4],
        clear_depth: f32,
        width: u32,
        height: u32,
    },
    BindGraphicsPipeline(GuestPipelineId),
    BindComputePipeline(GuestPipelineId),
    SetViewportScissor {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
        scissor_x: i32,
        scissor_y: i32,
        scissor_w: u32,
        scissor_h: u32,
    },
    DrawIndexed {
        draw_descriptor_index: u32,
    },
    DrawIndexedIndirect {
        indirect_buffer: GuestBufferId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    DispatchCompute {
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    },
    DispatchIndirect {
        indirect_buffer: GuestBufferId,
        offset: u64,
    },
    EndRenderPass,
}

/// Flattened resource binding descriptor referenced by [`ArenaDrawDescriptor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaResourceBinding {
    VertexBuffer {
        slot: u32,
        buffer: GuestBufferId,
        offset: u64,
        vertex_count: u32,
        stride_bytes: u32,
    },
    IndexBuffer {
        buffer: GuestBufferId,
        offset: u64,
        index_count: u32,
    },
    UniformBuffer {
        binding: u32,
        buffer: GuestBufferId,
        offset: u64,
        size_bytes: u64,
    },
    StorageBuffer {
        binding: u32,
        buffer: GuestBufferId,
        offset: u64,
        size_bytes: u64,
        writable: bool,
    },
    Texture2d {
        binding: u32,
        image: GuestImageId,
    },
}

/// Flattened per-draw descriptor emitted into [`FrameSlotArena::draws`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaDrawDescriptor {
    pub pipeline: GuestPipelineId,
    pub binding_start: u32,
    pub binding_len: u32,
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

/// Summary metrics for one translated frame inside a [`FrameSlotArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaTranslateReport {
    pub slot_index: usize,
    pub commands_emitted: usize,
    pub draws_emitted: usize,
    pub raw_barriers: usize,
    pub coalesced_barriers: usize,
    pub reallocations_during_frame: u64,
}

/// Microbenchmark result for zero-allocation command translation across `frames` frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameArenaBenchReport {
    pub warmup_frames: usize,
    pub measured_frames: usize,
    pub draws_per_frame: usize,
    pub total_draws_encoded: u64,
    pub total_barriers_coalesced: u64,
    pub heap_capacity_before_bytes: usize,
    pub heap_capacity_after_bytes: usize,
    pub reallocations_during_steady_state: u64,
    pub total_encode_us: u128,
    pub encode_us_per_frame: f64,
}

/// Per-slot reusable scratch buffers for command, draw, barrier, and binding translation.
#[derive(Debug)]
pub struct FrameSlotArena {
    slot_index: usize,
    pub commands: Vec<ArenaCommand>,
    pub barriers: Vec<GuestBarrier>,
    pub draws: Vec<ArenaDrawDescriptor>,
    pub bindings: Vec<ArenaResourceBinding>,
    pending_barriers: Vec<GuestBarrier>,
    buffer_states: Vec<GuestResourceState>,
    image_states: Vec<GuestResourceState>,
    raw_barrier_count: usize,
    reallocation_count: u64,
}

impl FrameSlotArena {
    fn new(slot_index: usize) -> Self {
        Self {
            slot_index,
            commands: Vec::new(),
            barriers: Vec::new(),
            draws: Vec::new(),
            bindings: Vec::new(),
            pending_barriers: Vec::new(),
            buffer_states: Vec::new(),
            image_states: Vec::new(),
            raw_barrier_count: 0,
            reallocation_count: 0,
        }
    }

    fn with_capacities(
        slot_index: usize,
        cmd_cap: usize,
        barrier_cap: usize,
        draw_cap: usize,
        binding_cap: usize,
        resource_cap: usize,
    ) -> Self {
        Self {
            slot_index,
            commands: Vec::with_capacity(cmd_cap),
            barriers: Vec::with_capacity(barrier_cap),
            draws: Vec::with_capacity(draw_cap),
            bindings: Vec::with_capacity(binding_cap),
            pending_barriers: Vec::with_capacity(barrier_cap.min(64)),
            buffer_states: Vec::with_capacity(resource_cap),
            image_states: Vec::with_capacity(resource_cap),
            raw_barrier_count: 0,
            reallocation_count: 0,
        }
    }

    /// Resets all frame scratch vectors in `O(1)` while retaining 100% of backing heap capacity.
    #[inline]
    pub fn reset(&mut self) {
        self.commands.clear();
        self.barriers.clear();
        self.draws.clear();
        self.bindings.clear();
        self.pending_barriers.clear();
        self.buffer_states.clear();
        self.image_states.clear();
        self.raw_barrier_count = 0;
    }

    /// Returns the total backing heap capacity in bytes across all reusable vectors in this slot.
    #[must_use]
    pub fn heap_capacity_bytes(&self) -> usize {
        self.commands.capacity() * std::mem::size_of::<ArenaCommand>()
            + self.barriers.capacity() * std::mem::size_of::<GuestBarrier>()
            + self.draws.capacity() * std::mem::size_of::<ArenaDrawDescriptor>()
            + self.bindings.capacity() * std::mem::size_of::<ArenaResourceBinding>()
            + self.pending_barriers.capacity() * std::mem::size_of::<GuestBarrier>()
            + self.buffer_states.capacity() * std::mem::size_of::<GuestResourceState>()
            + self.image_states.capacity() * std::mem::size_of::<GuestResourceState>()
    }

    #[must_use]
    pub const fn slot_index(&self) -> usize {
        self.slot_index
    }

    #[must_use]
    pub const fn reallocation_count(&self) -> u64 {
        self.reallocation_count
    }

    #[inline]
    fn push_command(&mut self, cmd: ArenaCommand) {
        let cap = self.commands.capacity();
        self.commands.push(cmd);
        if self.commands.capacity() != cap {
            self.reallocation_count += 1;
        }
    }

    #[inline]
    fn push_draw(&mut self, draw: ArenaDrawDescriptor) -> u32 {
        let idx = self.draws.len() as u32;
        let cap = self.draws.capacity();
        self.draws.push(draw);
        if self.draws.capacity() != cap {
            self.reallocation_count += 1;
        }
        idx
    }

    #[inline]
    fn push_binding(&mut self, binding: ArenaResourceBinding) {
        let cap = self.bindings.capacity();
        self.bindings.push(binding);
        if self.bindings.capacity() != cap {
            self.reallocation_count += 1;
        }
    }

    #[inline]
    fn push_pending_barrier(&mut self, barrier: GuestBarrier) {
        let cap = self.pending_barriers.capacity();
        self.pending_barriers.push(barrier);
        if self.pending_barriers.capacity() != cap {
            self.reallocation_count += 1;
        }
    }

    #[inline]
    fn flush_pending_barriers(&mut self) {
        if self.pending_barriers.is_empty() {
            return;
        }
        let start = self.barriers.len() as u32;
        let len = self.pending_barriers.len() as u32;
        let cap = self.barriers.capacity();
        self.barriers.extend_from_slice(&self.pending_barriers);
        if self.barriers.capacity() != cap {
            self.reallocation_count += 1;
        }
        self.pending_barriers.clear();
        self.push_command(ArenaCommand::PipelineBarrierBatch { start, len });
    }
}

#[repr(align(64))]
struct LockFreeSlotCell {
    state: AtomicU8,
    arena: UnsafeCell<FrameSlotArena>,
}

/// Lock-free 3-slot ring buffer recycling command, draw, and barrier scratch vectors per frame.
pub struct FrameArena {
    slots: [LockFreeSlotCell; FRAME_ARENA_SLOTS],
    frame_cursor: AtomicU64,
    total_reallocations: AtomicU64,
}

// SAFETY: Access to each slot's `UnsafeCell<FrameSlotArena>` is exclusively gated by
// an atomic `SLOT_FREE -> SLOT_ACQUIRED` compare-exchange inside `acquire_slot*`.
unsafe impl Sync for FrameArena {}

impl Default for FrameArena {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameArena {
    /// Creates an empty 3-slot lock-free [`FrameArena`] that warms up lazily on its first 3 frames.
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: [
                LockFreeSlotCell {
                    state: AtomicU8::new(SLOT_FREE),
                    arena: UnsafeCell::new(FrameSlotArena::new(0)),
                },
                LockFreeSlotCell {
                    state: AtomicU8::new(SLOT_FREE),
                    arena: UnsafeCell::new(FrameSlotArena::new(1)),
                },
                LockFreeSlotCell {
                    state: AtomicU8::new(SLOT_FREE),
                    arena: UnsafeCell::new(FrameSlotArena::new(2)),
                },
            ],
            frame_cursor: AtomicU64::new(0),
            total_reallocations: AtomicU64::new(0),
        }
    }

    /// Creates a pre-warmed 3-slot lock-free [`FrameArena`] with explicit initial capacities.
    #[must_use]
    pub fn with_capacities(
        cmd_cap: usize,
        barrier_cap: usize,
        draw_cap: usize,
        binding_cap: usize,
        resource_cap: usize,
    ) -> Self {
        Self {
            slots: [
                LockFreeSlotCell {
                    state: AtomicU8::new(SLOT_FREE),
                    arena: UnsafeCell::new(FrameSlotArena::with_capacities(
                        0,
                        cmd_cap,
                        barrier_cap,
                        draw_cap,
                        binding_cap,
                        resource_cap,
                    )),
                },
                LockFreeSlotCell {
                    state: AtomicU8::new(SLOT_FREE),
                    arena: UnsafeCell::new(FrameSlotArena::with_capacities(
                        1,
                        cmd_cap,
                        barrier_cap,
                        draw_cap,
                        binding_cap,
                        resource_cap,
                    )),
                },
                LockFreeSlotCell {
                    state: AtomicU8::new(SLOT_FREE),
                    arena: UnsafeCell::new(FrameSlotArena::with_capacities(
                        2,
                        cmd_cap,
                        barrier_cap,
                        draw_cap,
                        binding_cap,
                        resource_cap,
                    )),
                },
            ],
            frame_cursor: AtomicU64::new(0),
            total_reallocations: AtomicU64::new(0),
        }
    }

    /// Lock-free acquisition of the next ring slot (`cursor % 3`), resetting it in `O(1)`.
    pub fn acquire_next_slot(&self) -> Result<FrameSlotGuard<'_>, AlError> {
        let ticket = self.frame_cursor.fetch_add(1, Ordering::Relaxed);
        let slot_idx = (ticket as usize) % FRAME_ARENA_SLOTS;
        self.acquire_slot_index(slot_idx)
    }

    /// Lock-free acquisition of a specific ring slot (`0..3`), resetting it in `O(1)`.
    pub fn acquire_slot_index(&self, slot_idx: usize) -> Result<FrameSlotGuard<'_>, AlError> {
        if slot_idx >= FRAME_ARENA_SLOTS {
            return Err(AlError::invalid_input(
                "rhi::frame_arena",
                format!("slot index {slot_idx} out of bounds for {FRAME_ARENA_SLOTS} slots"),
            ));
        }
        let cell = &self.slots[slot_idx];
        if cell
            .state
            .compare_exchange(
                SLOT_FREE,
                SLOT_ACQUIRED,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return Err(AlError::new(
                ErrorKind::BudgetExhausted,
                "rhi::frame_arena",
                format!("frame arena slot {slot_idx} is currently acquired"),
            ));
        }

        // SAFETY: We hold exclusive ownership via `SLOT_FREE -> SLOT_ACQUIRED` CAS.
        let arena = unsafe { &mut *cell.arena.get() };
        let start_reallocs = arena.reallocation_count();
        arena.reset();
        Ok(FrameSlotGuard {
            parent: self,
            slot_idx,
            start_reallocs,
        })
    }

    /// Sum of backing heap capacities across all 3 ring slots (only call when slots are idle or for diagnostics).
    #[must_use]
    pub fn total_heap_capacity_bytes(&self) -> usize {
        let mut total = 0usize;
        for cell in &self.slots {
            if cell
                .state
                .compare_exchange(
                    SLOT_FREE,
                    SLOT_ACQUIRED,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                // SAFETY: Slot acquired exclusively.
                let arena = unsafe { &*cell.arena.get() };
                total += arena.heap_capacity_bytes();
                cell.state.store(SLOT_FREE, Ordering::Release);
            }
        }
        total
    }

    /// Cumulative backing-vector reallocations observed across all slots.
    #[must_use]
    pub fn total_reallocation_count(&self) -> u64 {
        self.total_reallocations.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn frames_acquired(&self) -> u64 {
        self.frame_cursor.load(Ordering::Acquire)
    }
}

/// Exclusive lock-free RAII guard for an acquired [`FrameSlotArena`].
pub struct FrameSlotGuard<'a> {
    parent: &'a FrameArena,
    slot_idx: usize,
    start_reallocs: u64,
}

impl Deref for FrameSlotGuard<'_> {
    type Target = FrameSlotArena;

    #[inline]
    fn deref(&self) -> &Self::Target {
        // SAFETY: Exclusively acquired while this guard lives.
        unsafe { &*self.parent.slots[self.slot_idx].arena.get() }
    }
}

impl DerefMut for FrameSlotGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: Exclusively acquired while this guard lives.
        unsafe { &mut *self.parent.slots[self.slot_idx].arena.get() }
    }
}

impl Drop for FrameSlotGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: Exclusively acquired while this guard lives.
        let end_reallocs =
            unsafe { (&*self.parent.slots[self.slot_idx].arena.get()).reallocation_count };
        let delta = end_reallocs.saturating_sub(self.start_reallocs);
        if delta > 0 {
            self.parent
                .total_reallocations
                .fetch_add(delta, Ordering::Relaxed);
        }
        self.parent.slots[self.slot_idx]
            .state
            .store(SLOT_FREE, Ordering::Release);
    }
}

/// Translates and barrier-coalesces a [`GuestCommandList`] directly into a reusable [`FrameSlotArena`]
/// without per-frame heap allocations once warmed.
pub fn translate_guest_commands_into_slot(
    list: &GuestCommandList,
    slot: &mut FrameSlotArena,
) -> Result<ArenaTranslateReport, AlError> {
    let reallocs_before = slot.reallocation_count();
    slot.reset();

    let max_buf_id = list
        .buffers()
        .keys()
        .map(|k| k.0 as usize)
        .max()
        .unwrap_or(0);
    let max_img_id = list
        .images()
        .keys()
        .map(|k| k.0 as usize)
        .max()
        .unwrap_or(0);

    if max_buf_id >= MAX_ARENA_RESOURCE_ID || max_img_id >= MAX_ARENA_RESOURCE_ID {
        return Err(AlError::invalid_input(
            "rhi::frame_arena",
            format!(
                "guest resource id exceeds frame arena limit {MAX_ARENA_RESOURCE_ID} (max_buf_id={max_buf_id}, max_img_id={max_img_id})"
            ),
        ));
    }

    let buf_len = max_buf_id.saturating_add(1);
    let img_len = max_img_id.saturating_add(1);
    let b_cap = slot.buffer_states.capacity();
    slot.buffer_states
        .resize(buf_len, GuestResourceState::Undefined);
    if slot.buffer_states.capacity() != b_cap {
        slot.reallocation_count += 1;
    }
    let i_cap = slot.image_states.capacity();
    slot.image_states
        .resize(img_len, GuestResourceState::Undefined);
    if slot.image_states.capacity() != i_cap {
        slot.reallocation_count += 1;
    }

    for (id, desc) in list.buffers() {
        slot.buffer_states[id.0 as usize] = desc.initial_state;
    }
    for (id, desc) in list.images() {
        slot.image_states[id.0 as usize] = desc.initial_state;
    }

    let mut in_render_pass = false;
    let mut active_gfx_pipeline: Option<GuestPipelineId> = None;
    let mut cur_binding_start = slot.bindings.len() as u32;

    for cmd in list.commands() {
        match cmd {
            GuestCommand::ResourceBarrier(barriers) => {
                for &b in barriers {
                    slot.raw_barrier_count += 1;
                    let cur_state = match b.target {
                        GuestResourceTarget::Buffer { id, .. } => slot
                            .buffer_states
                            .get(id.0 as usize)
                            .copied()
                            .unwrap_or(GuestResourceState::Undefined),
                        GuestResourceTarget::Image { id, .. } => slot
                            .image_states
                            .get(id.0 as usize)
                            .copied()
                            .unwrap_or(GuestResourceState::Undefined),
                    };
                    if cur_state == b.after {
                        continue;
                    }
                    // Coalesce consecutive barriers targeting the same resource.
                    if let Some(pos) = slot
                        .pending_barriers
                        .iter()
                        .position(|p| p.target == b.target)
                    {
                        if slot.pending_barriers[pos].before == b.after
                            && b.after != GuestResourceState::StorageReadWrite
                        {
                            slot.pending_barriers.remove(pos);
                        } else {
                            slot.pending_barriers[pos].after = b.after;
                        }
                    } else {
                        slot.push_pending_barrier(GuestBarrier {
                            target: b.target,
                            before: cur_state,
                            after: b.after,
                        });
                    }
                    match b.target {
                        GuestResourceTarget::Buffer { id, .. } => {
                            if let Some(s) = slot.buffer_states.get_mut(id.0 as usize) {
                                *s = b.after;
                            }
                        }
                        GuestResourceTarget::Image { id, .. } => {
                            if let Some(s) = slot.image_states.get_mut(id.0 as usize) {
                                *s = b.after;
                            }
                        }
                    }
                }
            }
            GuestCommand::BeginRenderPass {
                color_target,
                depth_target,
                clear_color,
                clear_depth,
                width,
                height,
            } => {
                if in_render_pass {
                    return Err(AlError::invalid_input(
                        "rhi::frame_arena",
                        "nested BeginRenderPass without EndRenderPass",
                    ));
                }
                slot.flush_pending_barriers();
                in_render_pass = true;
                slot.push_command(ArenaCommand::BeginRenderPass {
                    color_target: *color_target,
                    depth_target: *depth_target,
                    clear_color: *clear_color,
                    clear_depth: *clear_depth,
                    width: *width,
                    height: *height,
                });
            }
            GuestCommand::EndRenderPass => {
                if !in_render_pass {
                    return Err(AlError::invalid_input(
                        "rhi::frame_arena",
                        "EndRenderPass without matching BeginRenderPass",
                    ));
                }
                slot.flush_pending_barriers();
                in_render_pass = false;
                slot.push_command(ArenaCommand::EndRenderPass);
            }
            GuestCommand::BindGraphicsPipeline(pid) => {
                slot.flush_pending_barriers();
                active_gfx_pipeline = Some(*pid);
                slot.push_command(ArenaCommand::BindGraphicsPipeline(*pid));
            }
            GuestCommand::BindComputePipeline(pid) => {
                slot.flush_pending_barriers();
                slot.push_command(ArenaCommand::BindComputePipeline(*pid));
            }
            GuestCommand::BindVertexBuffer {
                slot: vb_slot,
                buffer,
                offset,
                vertex_count,
                stride_bytes,
            } => {
                slot.push_binding(ArenaResourceBinding::VertexBuffer {
                    slot: *vb_slot,
                    buffer: *buffer,
                    offset: *offset,
                    vertex_count: *vertex_count,
                    stride_bytes: *stride_bytes,
                });
            }
            GuestCommand::BindIndexBuffer {
                buffer,
                offset,
                index_count,
            } => {
                slot.push_binding(ArenaResourceBinding::IndexBuffer {
                    buffer: *buffer,
                    offset: *offset,
                    index_count: *index_count,
                });
            }
            GuestCommand::BindUniformBuffer {
                binding,
                buffer,
                offset,
                size_bytes,
            } => {
                slot.push_binding(ArenaResourceBinding::UniformBuffer {
                    binding: *binding,
                    buffer: *buffer,
                    offset: *offset,
                    size_bytes: *size_bytes,
                });
            }
            GuestCommand::BindStorageBuffer {
                binding,
                buffer,
                offset,
                size_bytes,
                writable,
            } => {
                slot.push_binding(ArenaResourceBinding::StorageBuffer {
                    binding: *binding,
                    buffer: *buffer,
                    offset: *offset,
                    size_bytes: *size_bytes,
                    writable: *writable,
                });
            }
            GuestCommand::BindTexture2d { binding, image } => {
                slot.push_binding(ArenaResourceBinding::Texture2d {
                    binding: *binding,
                    image: *image,
                });
            }
            GuestCommand::SetViewportScissor {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
                scissor_x,
                scissor_y,
                scissor_w,
                scissor_h,
            } => {
                slot.flush_pending_barriers();
                slot.push_command(ArenaCommand::SetViewportScissor {
                    x: *x,
                    y: *y,
                    width: *width,
                    height: *height,
                    min_depth: *min_depth,
                    max_depth: *max_depth,
                    scissor_x: *scissor_x,
                    scissor_y: *scissor_y,
                    scissor_w: *scissor_w,
                    scissor_h: *scissor_h,
                });
            }
            GuestCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                slot.flush_pending_barriers();
                let pid = active_gfx_pipeline.unwrap_or(GuestPipelineId(0));
                let binding_end = slot.bindings.len() as u32;
                let binding_len = binding_end.saturating_sub(cur_binding_start);
                let draw_idx = slot.push_draw(ArenaDrawDescriptor {
                    pipeline: pid,
                    binding_start: cur_binding_start,
                    binding_len,
                    index_count: *index_count,
                    instance_count: *instance_count,
                    first_index: *first_index,
                    vertex_offset: *vertex_offset,
                    first_instance: *first_instance,
                });
                cur_binding_start = binding_end;
                slot.push_command(ArenaCommand::DrawIndexed {
                    draw_descriptor_index: draw_idx,
                });
            }
            GuestCommand::DrawIndexedIndirect {
                indirect_buffer,
                offset,
                draw_count,
                stride,
            } => {
                slot.flush_pending_barriers();
                slot.push_command(ArenaCommand::DrawIndexedIndirect {
                    indirect_buffer: *indirect_buffer,
                    offset: *offset,
                    draw_count: *draw_count,
                    stride: *stride,
                });
            }
            GuestCommand::DispatchCompute {
                group_count_x,
                group_count_y,
                group_count_z,
            } => {
                slot.flush_pending_barriers();
                slot.push_command(ArenaCommand::DispatchCompute {
                    group_count_x: *group_count_x,
                    group_count_y: *group_count_y,
                    group_count_z: *group_count_z,
                });
            }
            GuestCommand::DispatchIndirect {
                indirect_buffer,
                offset,
            } => {
                slot.flush_pending_barriers();
                slot.push_command(ArenaCommand::DispatchIndirect {
                    indirect_buffer: *indirect_buffer,
                    offset: *offset,
                });
            }
        }
    }
    slot.flush_pending_barriers();

    if in_render_pass {
        return Err(AlError::invalid_input(
            "rhi::frame_arena",
            "unclosed BeginRenderPass at end of command list",
        ));
    }

    Ok(ArenaTranslateReport {
        slot_index: slot.slot_index(),
        commands_emitted: slot.commands.len(),
        draws_emitted: slot.draws.len(),
        raw_barriers: slot.raw_barrier_count,
        coalesced_barriers: slot.barriers.len(),
        reallocations_during_frame: slot.reallocation_count() - reallocs_before,
    })
}

/// Builds a synthetic [`GuestCommandList`] containing `draw_count` draws with vertex/index/UBO
/// bindings and redundant/coalesceable barriers for zero-allocation command translation testing.
#[must_use]
pub fn build_simulated_draw_command_list(draw_count: usize) -> GuestCommandList {
    use crate::cmd_translate::{
        GuestBufferDesc, GuestBufferRole, GuestImageDesc, GuestImageRole, GuestPipelineDesc,
        GuestPipelineKind,
    };

    let mut list = GuestCommandList::new();
    let vb_id = GuestBufferId(0);
    let ib_id = GuestBufferId(1);
    let ubo_id = GuestBufferId(2);
    let color_id = GuestImageId(0);
    let depth_id = GuestImageId(1);
    let tex_id = GuestImageId(2);
    let pipe_id = GuestPipelineId(0);

    list.register_buffer(
        vb_id,
        GuestBufferDesc {
            size_bytes: 1024 * 1024,
            element_count: 16_384,
            stride_bytes: 32,
            role: GuestBufferRole::Vertex,
            initial_state: GuestResourceState::VertexBuffer,
        },
    );
    list.register_buffer(
        ib_id,
        GuestBufferDesc {
            size_bytes: 512 * 1024,
            element_count: 65_536,
            stride_bytes: 2,
            role: GuestBufferRole::Index,
            initial_state: GuestResourceState::IndexBuffer,
        },
    );
    list.register_buffer(
        ubo_id,
        GuestBufferDesc {
            size_bytes: 256 * 1024,
            element_count: 1024,
            stride_bytes: 256,
            role: GuestBufferRole::Uniform,
            initial_state: GuestResourceState::UniformBuffer,
        },
    );
    list.register_image(
        color_id,
        GuestImageDesc {
            width: 1920,
            height: 1080,
            role: GuestImageRole::ColorTarget,
            initial_state: GuestResourceState::Undefined,
        },
    );
    list.register_image(
        depth_id,
        GuestImageDesc {
            width: 1920,
            height: 1080,
            role: GuestImageRole::DepthTarget,
            initial_state: GuestResourceState::Undefined,
        },
    );
    list.register_image(
        tex_id,
        GuestImageDesc {
            width: 512,
            height: 512,
            role: GuestImageRole::Sampled2d,
            initial_state: GuestResourceState::ShaderRead,
        },
    );
    list.register_pipeline(
        pipe_id,
        GuestPipelineDesc {
            kind: GuestPipelineKind::Graphics,
        },
    );

    list.push(GuestCommand::ResourceBarrier(vec![
        GuestBarrier {
            target: GuestResourceTarget::Image {
                id: color_id,
                is_depth: false,
            },
            before: GuestResourceState::Undefined,
            after: GuestResourceState::ColorAttachment,
        },
        GuestBarrier {
            target: GuestResourceTarget::Image {
                id: depth_id,
                is_depth: true,
            },
            before: GuestResourceState::Undefined,
            after: GuestResourceState::DepthAttachment,
        },
    ]));

    list.push(GuestCommand::BeginRenderPass {
        color_target: color_id,
        depth_target: Some(depth_id),
        clear_color: [0.04, 0.05, 0.08, 1.0],
        clear_depth: 1.0,
        width: 1920,
        height: 1080,
    });
    list.push(GuestCommand::BindGraphicsPipeline(pipe_id));
    list.push(GuestCommand::SetViewportScissor {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        min_depth: 0.0,
        max_depth: 1.0,
        scissor_x: 0,
        scissor_y: 0,
        scissor_w: 1920,
        scissor_h: 1080,
    });

    for i in 0..draw_count {
        // Every 64 draws, emit a redundant state barrier to verify coalescing stays zero-alloc.
        if i % 64 == 0 {
            list.push(GuestCommand::ResourceBarrier(vec![GuestBarrier {
                target: GuestResourceTarget::Image {
                    id: tex_id,
                    is_depth: false,
                },
                before: GuestResourceState::ShaderRead,
                after: GuestResourceState::ShaderRead,
            }]));
        }
        list.push(GuestCommand::BindVertexBuffer {
            slot: 0,
            buffer: vb_id,
            offset: ((i % 8) as u64) * 4096,
            vertex_count: 36,
            stride_bytes: 32,
        });
        list.push(GuestCommand::BindIndexBuffer {
            buffer: ib_id,
            offset: 0,
            index_count: 36,
        });
        list.push(GuestCommand::BindUniformBuffer {
            binding: 0,
            buffer: ubo_id,
            offset: ((i % 256) as u64) * 256,
            size_bytes: 256,
        });
        list.push(GuestCommand::DrawIndexed {
            index_count: 36,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: i as u32,
        });
    }

    list.push(GuestCommand::EndRenderPass);
    list.push(GuestCommand::ResourceBarrier(vec![GuestBarrier {
        target: GuestResourceTarget::Image {
            id: color_id,
            is_depth: false,
        },
        before: GuestResourceState::ColorAttachment,
        after: GuestResourceState::CopySrc,
    }]));

    list
}

/// Runs a deterministic warmup (`3` frames) + steady-state (`measured_frames`) CPU encode
/// microbenchmark over `draws_per_frame` draws using the 3-slot lock-free [`FrameArena`].
pub fn benchmark_frame_arena_zero_alloc(
    measured_frames: usize,
    draws_per_frame: usize,
) -> Result<FrameArenaBenchReport, AlError> {
    let list = build_simulated_draw_command_list(draws_per_frame);
    let arena = FrameArena::new();

    // Warm up all 3 ring slots.
    for _ in 0..FRAME_ARENA_SLOTS {
        let mut slot = arena.acquire_next_slot()?;
        let _ = translate_guest_commands_into_slot(&list, &mut slot)?;
    }

    let cap_before = arena.total_heap_capacity_bytes();
    let reallocs_before = arena.total_reallocation_count();
    let mut total_draws = 0u64;
    let mut total_barriers = 0u64;

    let t0 = Instant::now();
    for _ in 0..measured_frames {
        let mut slot = arena.acquire_next_slot()?;
        let rep = translate_guest_commands_into_slot(&list, &mut slot)?;
        total_draws += rep.draws_emitted as u64;
        total_barriers += rep.coalesced_barriers as u64;
    }
    let total_encode_us = t0.elapsed().as_micros();

    let cap_after = arena.total_heap_capacity_bytes();
    let reallocs_after = arena.total_reallocation_count();
    let encode_us_per_frame = if measured_frames > 0 {
        (total_encode_us as f64) / (measured_frames as f64)
    } else {
        0.0
    };

    Ok(FrameArenaBenchReport {
        warmup_frames: FRAME_ARENA_SLOTS,
        measured_frames,
        draws_per_frame,
        total_draws_encoded: total_draws,
        total_barriers_coalesced: total_barriers,
        heap_capacity_before_bytes: cap_before,
        heap_capacity_after_bytes: cap_after,
        reallocations_during_steady_state: reallocs_after.saturating_sub(reallocs_before),
        total_encode_us,
        encode_us_per_frame,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_arena_zero_reallocation_across_5000_frames_of_500_draws() {
        let rep = benchmark_frame_arena_zero_alloc(5_000, 500)
            .expect("frame arena benchmark must succeed");
        assert_eq!(rep.measured_frames, 5_000);
        assert_eq!(rep.draws_per_frame, 500);
        assert_eq!(rep.total_draws_encoded, 5_000 * 500);
        assert_eq!(rep.reallocations_during_steady_state, 0);
        assert_eq!(
            rep.heap_capacity_before_bytes,
            rep.heap_capacity_after_bytes
        );
        assert!(rep.heap_capacity_before_bytes > 0);
    }

    #[test]
    fn lock_free_ring_enforces_three_slot_exclusivity() {
        let arena = FrameArena::new();
        let g0 = arena.acquire_next_slot().expect("slot 0 acquired");
        let g1 = arena.acquire_next_slot().expect("slot 1 acquired");
        let g2 = arena.acquire_next_slot().expect("slot 2 acquired");
        assert_eq!(g0.slot_index(), 0);
        assert_eq!(g1.slot_index(), 1);
        assert_eq!(g2.slot_index(), 2);

        // Slot 0 is still held -> lock-free CAS immediately returns ResourceExhausted instead of blocking.
        let busy = arena.acquire_next_slot();
        assert!(busy.is_err());

        drop(g0);
        // Re-acquiring slot 0 directly succeeds cleanly.
        let g0_again = arena.acquire_slot_index(0).expect("slot 0 released");
        assert_eq!(g0_again.slot_index(), 0);
    }
}
