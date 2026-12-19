//! From-scratch RHI command list IR, pure-Rust deterministic software rasterizer
//! (`ReferenceRhiDevice`), deterministic FNV-1a / SHA-256 hash gates, and the
//! 3 canonical M2 `64x64 RGBA8` visual oracle scenes.

// Spec: https://csrc.nist.gov/publications/detail/fips/180/4/final (SHA-256)
// Spec: https://registry.khronos.org/vulkan/specs/1.3-extensions/html/chap27.html#primsrast (top-left rasterization & pixel centers)

use crate::allocator::{
    AllocatorConfig, GpuResourceAllocator, SmallTextureAlloc, SMALL_TEX_MAX_BYTES,
};
use crate::gpu_va::{GpuVaPageTable, PageFlags, GPU_PAGE_SIZE};
use crate::{
    BackendKind, CommandQueueDesc, CommandQueueHandle, CommandQueueKind, D3D12Capabilities,
    FenceHandle, GraphicsDevice, MemoryBudgetSnapshot, RhiCapabilities,
};
use al_core::{
    AlError, ErrorKind, FlightRecorder, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use std::collections::BTreeMap;
use std::time::Instant;

pub use al_core::{sha256, sha256_hex};

/// Canonical M2 oracle framebuffer dimension (`64x64`).
pub const ORACLE_TARGET_SIZE: u32 = 64;

/// Width and height of the canonical textured quad's RGBA8 upload.
pub const ORACLE_TEXTURE_SIZE: u32 = 16;

const SUBPIXEL_BITS: i64 = 4;
const SUBPIXEL_ONE: i64 = 1 << SUBPIXEL_BITS;
const SUBPIXEL_HALF: i64 = SUBPIXEL_ONE / 2;

/// Account for a single hardware oracle readback on either backend.
/// These handles only track the budget. The backend owns all actual GPU
/// resources and retains them separately if a submission times out.
pub(crate) fn with_readback_budget(
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
    bytes: u64,
    submit: impl FnOnce() -> Result<Vec<u8>, AlError>,
) -> Result<Vec<u8>, AlError> {
    let src = allocator.alloc_placed(
        TelemetryMemoryClass::DeviceLocal,
        bytes,
        crate::allocator::STANDARD_TEXTURE_PLACEMENT_BYTES,
        recorder,
    )?;
    let charge = allocator
        .alloc_readback_buffer(bytes, recorder)
        .and_then(|dst| {
            let result = allocator
                .submit_readback(&src, &dst, bytes, recorder)
                .and_then(|_| submit());
            allocator.free_dma_buffer(dst.id, recorder)?;
            result
        });
    // No queue references the accounting handle. Recycle it immediately
    // without advancing the fence epoch of unrelated GPU work.
    allocator.release_placed(src.id, allocator.completed_fence_epoch(), recorder)?;
    charge
}

/// Resource synchronization state used in `CommandOp::Barrier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceState {
    Undefined,
    CopyDest,
    ShaderResource,
    RenderTarget,
}

impl ResourceState {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Undefined => "Undefined",
            Self::CopyDest => "CopyDest",
            Self::ShaderResource => "ShaderResource",
            Self::RenderTarget => "RenderTarget",
        }
    }
}

/// Triangle face culling mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CullMode {
    None,
    Back,
    Front,
}

/// Front-face triangle winding order in Y-down screen space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindingOrder {
    CounterClockwise,
    Clockwise,
}

/// Integer pixel viewport rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewportRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Integer pixel scissor rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScissorRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Pipeline state bound by `CommandOp::SetPipeline`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OraclePipelineDesc {
    pub label: String,
    pub viewport: ViewportRect,
    pub scissor: Option<ScissorRect>,
    pub cull_mode: CullMode,
    pub front_face: WindingOrder,
}

/// Vertex for `CommandOp::DrawIndexedTriangle` (`position_px` in pixel coordinates).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OracleVertex {
    pub position_px: [f32; 2],
    pub color_rgba8: [u8; 4],
}

/// Opaque texture handle managed by `ReferenceRhiDevice`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OracleTextureHandle(pub u64);

/// Original RHI command list IR operations.
#[derive(Debug, Clone, PartialEq)]
pub enum CommandOp {
    ClearColor {
        rgba: [f32; 4],
    },
    SetPipeline {
        pipeline: OraclePipelineDesc,
    },
    DrawIndexedTriangle {
        vertices: Vec<OracleVertex>,
        indices: [u16; 3],
    },
    DrawTexturedQuad {
        rect: ViewportRect,
        texture: OracleTextureHandle,
        uv_min: [f32; 2],
        uv_max: [f32; 2],
        tint: [f32; 4],
    },
    Barrier {
        resource_id: u64,
        before: ResourceState,
        after: ResourceState,
    },
}

/// Ordered sequence of RHI `CommandOp`s recorded for a render pass.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CommandList {
    pub ops: Vec<CommandOp>,
}

impl CommandList {
    #[must_use]
    pub fn new() -> Self {
        Self { ops: Vec::new() }
    }

    pub fn push(&mut self, op: CommandOp) {
        self.ops.push(op);
    }
}

/// Deterministic framebuffer output and hash-gate checksums from `ReferenceRhiDevice`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OracleFrameOutput {
    pub scene: String,
    pub frame_index: u64,
    pub width: u32,
    pub height: u32,
    pub framebuffer_rgba8: Vec<u8>,
    pub fnv1a_64: u64,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub draw_calls: u64,
    pub barriers: u64,
}

#[derive(Debug, Clone)]
struct StoredTexture {
    id: u64,
    width: u32,
    height: u32,
    texels_rgba8: Vec<u8>,
    state: ResourceState,
    gpu_va: u64,
    small_alloc: Option<SmallTextureAlloc>,
}

/// Pure-Rust deterministic reference RHI device implementing `GraphicsDevice`,
/// owning a `GpuVaPageTable`, `GpuResourceAllocator`, and software rasterizer.
#[derive(Debug)]
pub struct ReferenceRhiDevice {
    caps: RhiCapabilities,
    budget: MemoryBudgetSnapshot,
    next_queue_id: u64,
    next_fence_id: u64,
    next_texture_id: u64,
    queues: BTreeMap<u64, CommandQueueDesc>,
    fences: BTreeMap<u64, u64>,
    pub va_table: GpuVaPageTable,
    pub allocator: GpuResourceAllocator,
    textures: BTreeMap<u64, StoredTexture>,
    pso_cache: Vec<String>,
}

impl ReferenceRhiDevice {
    /// Creates a deterministic D3D12-style reference oracle device with the given budget.
    #[must_use]
    pub fn new_reference_oracle(device_name: impl Into<String>, budget_bytes: u64) -> Self {
        Self {
            caps: RhiCapabilities {
                backend: BackendKind::D3D12,
                device_name: device_name.into(),
                adapter_luid: [0x52, 0x45, 0x58, 0x53, 0x00, 0x00, 0x00, 0x01],
                vulkan: None,
                d3d12: Some(D3D12Capabilities {
                    shader_model_major: 6,
                    shader_model_minor: 6,
                    resource_binding_tier: 3,
                    dxr_tier: 1,
                    enhanced_barriers: true,
                    gpu_upload_heap_supported: true,
                }),
            },
            budget: MemoryBudgetSnapshot {
                used_bytes: 0,
                budget_bytes,
                external_process_bytes: 0,
                timestamp_ns: 1,
            },
            next_queue_id: 1,
            next_fence_id: 1,
            next_texture_id: 1,
            queues: BTreeMap::new(),
            fences: BTreeMap::new(),
            va_table: GpuVaPageTable::new(),
            allocator: GpuResourceAllocator::new(AllocatorConfig::default()),
            textures: BTreeMap::new(),
            pso_cache: Vec::new(),
        }
    }

    /// Updates the live budget snapshot used by `query_memory_budget()`.
    pub fn set_memory_budget_snapshot(&mut self, snapshot: MemoryBudgetSnapshot) {
        self.budget = snapshot;
    }

    /// Creates a `DeviceLocal` texture (using the `4 KiB` small-texture pool when
    /// `<= 64 KiB`), uploads texels via explicit `Upload -> DeviceLocal` DMA, and
    /// maps the resource into the 2-level `64 KiB` GPU VA page table.
    pub fn create_pooled_texture_rgba8(
        &mut self,
        width: u32,
        height: u32,
        texels_rgba8: &[u8],
        gpu_va: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<OracleTextureHandle, AlError> {
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| AlError::invalid_input("rhi::oracle", "texture dimensions overflow"))?;
        if width == 0 || height == 0 || texels_rgba8.len() != expected_len {
            return Err(AlError::invalid_input(
                "rhi::oracle",
                format!(
                    "expected {expected_len} RGBA8 bytes for {width}x{height}, got {}",
                    texels_rgba8.len()
                ),
            ));
        }

        let byte_len = expected_len as u64;
        let small_alloc = if byte_len <= SMALL_TEX_MAX_BYTES {
            Some(self.allocator.alloc_small_texture(byte_len, recorder)?)
        } else {
            None
        };

        // Perform directional Upload -> DeviceLocal DMA transfer and map GPU VA page.
        let upload = self.allocator.alloc_upload_buffer(byte_len, recorder)?;
        let dst_placed = self.allocator.alloc_placed(
            TelemetryMemoryClass::DeviceLocal,
            byte_len,
            GPU_PAGE_SIZE,
            recorder,
        )?;
        self.allocator
            .submit_dma_upload(&upload, &dst_placed, byte_len, recorder)?;
        self.allocator.free_dma_buffer(upload.id, recorder)?;

        let tex_id = self.next_texture_id;
        self.next_texture_id += 1;

        let mapped_bytes = align_up_u64(byte_len, GPU_PAGE_SIZE);
        self.va_table.map_range(
            gpu_va,
            mapped_bytes,
            tex_id,
            TelemetryMemoryClass::DeviceLocal,
            small_alloc.map_or(0, |a| a.offset_in_slab),
            PageFlags::DEVICE_LOCAL,
            recorder,
        )?;

        // Retire the temporary tracking placed handle at fence epoch 1 so reuse pool stays clean.
        self.allocator.release_placed(dst_placed.id, 1, recorder)?;

        self.textures.insert(
            tex_id,
            StoredTexture {
                id: tex_id,
                width,
                height,
                texels_rgba8: texels_rgba8.to_vec(),
                state: ResourceState::CopyDest,
                gpu_va,
                small_alloc,
            },
        );

        Ok(OracleTextureHandle(tex_id))
    }

    /// Returns the GPU VA assigned to an oracle texture handle.
    #[must_use]
    pub fn texture_gpu_va(&self, handle: OracleTextureHandle) -> Option<u64> {
        self.textures.get(&handle.0).map(|t| t.gpu_va)
    }

    /// Returns the `SmallTextureAlloc` metadata if the texture came from the `4 KiB` pool.
    #[must_use]
    pub fn texture_small_alloc(&self, handle: OracleTextureHandle) -> Option<SmallTextureAlloc> {
        self.textures.get(&handle.0).and_then(|t| t.small_alloc)
    }

    /// Executes a `CommandList` deterministically into an `width x height` RGBA8 framebuffer
    /// and computes FNV-1a 64-bit + SHA-256 hash gates.
    pub fn execute_command_list(
        &mut self,
        scene: &str,
        frame_index: u64,
        width: u32,
        height: u32,
        list: &CommandList,
        recorder: Option<&FlightRecorder>,
    ) -> Result<OracleFrameOutput, AlError> {
        if width == 0 || height == 0 {
            return Err(AlError::invalid_input(
                "rhi::oracle",
                "framebuffer width and height must be > 0",
            ));
        }

        let start = Instant::now();
        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| AlError::invalid_input("rhi::oracle", "framebuffer overflow"))?;
        let mut fb = vec![0u8; pixel_count * 4];

        let mut active_pipeline = OraclePipelineDesc {
            label: "default".to_owned(),
            viewport: ViewportRect {
                x: 0,
                y: 0,
                width,
                height,
            },
            scissor: None,
            cull_mode: CullMode::None,
            front_face: WindingOrder::CounterClockwise,
        };
        let mut draw_calls = 0u64;
        let mut barriers = 0u64;
        let mut pso_compiles = 0u64;
        let mut pso_hits = 0u64;
        let mut pso_misses = 0u64;

        for op in &list.ops {
            match op {
                CommandOp::ClearColor { rgba } => {
                    let px = [
                        float_to_unorm8(rgba[0]),
                        float_to_unorm8(rgba[1]),
                        float_to_unorm8(rgba[2]),
                        float_to_unorm8(rgba[3]),
                    ];
                    for chunk in fb.chunks_exact_mut(4) {
                        chunk.copy_from_slice(&px);
                    }
                }
                CommandOp::SetPipeline { pipeline } => {
                    if self.pso_cache.iter().any(|p| p == &pipeline.label) {
                        pso_hits += 1;
                    } else {
                        pso_misses += 1;
                        pso_compiles += 1;
                        self.pso_cache.push(pipeline.label.clone());
                    }
                    active_pipeline = pipeline.clone();
                }
                CommandOp::Barrier {
                    resource_id,
                    before,
                    after,
                } => {
                    barriers += 1;
                    let tex = self.textures.get_mut(resource_id).ok_or_else(|| {
                        AlError::invalid_input(
                            "rhi::oracle",
                            format!("barrier references unknown texture id {resource_id}"),
                        )
                    })?;
                    if tex.state != *before {
                        return Err(AlError::invalid_input(
                            "rhi::oracle",
                            format!(
                                "barrier state mismatch on texture#{}: expected {}, actual {}",
                                tex.id,
                                before.as_str(),
                                tex.state.as_str()
                            ),
                        ));
                    }
                    tex.state = *after;
                }
                CommandOp::DrawIndexedTriangle { vertices, indices } => {
                    draw_calls += 1;
                    let v0 = *vertices.get(usize::from(indices[0])).ok_or_else(|| {
                        AlError::invalid_input("rhi::oracle", "index[0] out of bounds")
                    })?;
                    let v1 = *vertices.get(usize::from(indices[1])).ok_or_else(|| {
                        AlError::invalid_input("rhi::oracle", "index[1] out of bounds")
                    })?;
                    let v2 = *vertices.get(usize::from(indices[2])).ok_or_else(|| {
                        AlError::invalid_input("rhi::oracle", "index[2] out of bounds")
                    })?;
                    rasterize_triangle(&mut fb, width, height, &active_pipeline, [v0, v1, v2]);
                }
                CommandOp::DrawTexturedQuad {
                    rect,
                    texture,
                    uv_min,
                    uv_max,
                    tint,
                } => {
                    draw_calls += 1;
                    let tex = self.textures.get(&texture.0).ok_or_else(|| {
                        AlError::invalid_input(
                            "rhi::oracle",
                            format!("DrawTexturedQuad unknown texture id {}", texture.0),
                        )
                    })?;
                    if tex.state != ResourceState::ShaderResource {
                        return Err(AlError::invalid_input(
                            "rhi::oracle",
                            format!(
                                "texture#{} must be transitioned to ShaderResource before sampling (currently {})",
                                tex.id,
                                tex.state.as_str()
                            ),
                        ));
                    }
                    // Verify O(1) GPU VA mapping exists before sampling!
                    self.va_table.translate_or_fault(tex.gpu_va, recorder)?;
                    rasterize_textured_quad(
                        &mut fb,
                        width,
                        height,
                        &active_pipeline,
                        *rect,
                        tex,
                        *uv_min,
                        *uv_max,
                        *tint,
                    );
                }
            }
        }

        let fnv1a_64 = fnv1a_64(&fb);
        let fnv1a_64_hex = format!("0x{fnv1a_64:016x}");
        let sha256_hex = sha256_hex(&fb);

        if let Some(rec) = recorder {
            let cpu_us = start.elapsed().as_micros().max(1) as u64;
            let frame_ms = (cpu_us as f64 / 1000.0).max(0.05);
            rec.record_frame_sample(frame_ms, cpu_us, cpu_us, 1, 0);
            if pso_compiles > 0 || pso_hits > 0 || pso_misses > 0 {
                rec.record_pso_activity(pso_compiles, pso_hits, pso_misses);
            }
            rec.record_visual_hash(scene, frame_index, &fnv1a_64_hex);

            let mut fields = BTreeMap::new();
            fields.insert("scene".to_owned(), TelemetryValue::Str(scene.to_owned()));
            fields.insert("frame_index".to_owned(), TelemetryValue::U64(frame_index));
            fields.insert("width".to_owned(), TelemetryValue::U64(u64::from(width)));
            fields.insert("height".to_owned(), TelemetryValue::U64(u64::from(height)));
            fields.insert(
                "fnv1a_64_hex".to_owned(),
                TelemetryValue::Str(fnv1a_64_hex.clone()),
            );
            fields.insert(
                "sha256_hex".to_owned(),
                TelemetryValue::Str(sha256_hex.clone()),
            );
            fields.insert("draw_calls".to_owned(), TelemetryValue::U64(draw_calls));
            fields.insert("barriers".to_owned(), TelemetryValue::U64(barriers));
            rec.emit_event(
                SubsystemDomain::Rhi,
                "rhi.oracle_frame",
                Some(cpu_us),
                format!(
                    "Oracle `{scene}` ({width}x{height}) hash={fnv1a_64_hex} sha256={}",
                    &sha256_hex[..16]
                ),
                fields,
            );
        }

        Ok(OracleFrameOutput {
            scene: scene.to_owned(),
            frame_index,
            width,
            height,
            framebuffer_rgba8: fb,
            fnv1a_64,
            fnv1a_64_hex,
            sha256_hex,
            draw_calls,
            barriers,
        })
    }
}

impl GraphicsDevice for ReferenceRhiDevice {
    fn backend_kind(&self) -> BackendKind {
        self.caps.backend
    }

    fn capabilities(&self) -> &RhiCapabilities {
        &self.caps
    }

    fn query_memory_budget(&self) -> Result<MemoryBudgetSnapshot, AlError> {
        if !self.budget.is_valid() {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::oracle",
                "invalid memory budget snapshot",
            ));
        }
        Ok(self.budget)
    }

    fn create_command_queue(
        &mut self,
        desc: CommandQueueDesc,
    ) -> Result<CommandQueueHandle, AlError> {
        let id = self.next_queue_id;
        self.next_queue_id += 1;
        self.queues.insert(id, desc);
        Ok(CommandQueueHandle(id))
    }

    fn create_fence(&mut self, initial_value: u64) -> Result<FenceHandle, AlError> {
        let id = self.next_fence_id;
        self.next_fence_id += 1;
        self.fences.insert(id, initial_value);
        Ok(FenceHandle(id))
    }

    fn signal_fence(&mut self, fence: FenceHandle, value: u64) -> Result<(), AlError> {
        let slot = self.fences.get_mut(&fence.0).ok_or_else(|| {
            AlError::invalid_input("rhi::oracle", format!("unknown fence handle {}", fence.0))
        })?;
        if value > *slot {
            *slot = value;
            self.allocator.advance_fence_epoch(value, None);
        }
        Ok(())
    }
}

/// Ensures at least one Direct queue and fence exist on `device` (smoke-checking `GraphicsDevice` trait).
pub fn init_reference_queue_and_fence(
    device: &mut ReferenceRhiDevice,
) -> Result<(CommandQueueHandle, FenceHandle), AlError> {
    let q = device.create_command_queue(CommandQueueDesc {
        kind: CommandQueueKind::Direct,
        priority: 0,
        label: "m2-oracle-direct".to_owned(),
    })?;
    let f = device.create_fence(0)?;
    Ok((q, f))
}

/// Canonical Scene 1: `64x64 RGBA8` solid clear verification.
#[must_use]
pub fn build_oracle_clear_color() -> CommandList {
    let mut cmd = CommandList::new();
    cmd.push(CommandOp::SetPipeline {
        pipeline: OraclePipelineDesc {
            label: "oracle_clear_color".to_owned(),
            viewport: ViewportRect {
                x: 0,
                y: 0,
                width: ORACLE_TARGET_SIZE,
                height: ORACLE_TARGET_SIZE,
            },
            scissor: None,
            cull_mode: CullMode::None,
            front_face: WindingOrder::CounterClockwise,
        },
    });
    cmd.push(CommandOp::ClearColor {
        rgba: [0.2, 0.4, 0.8, 1.0],
    });
    cmd
}

/// Canonical Scene 2: `64x64 RGBA8` vertex color interpolation + winding cull + scissor/viewport.
#[must_use]
pub fn build_oracle_gradient_triangle() -> CommandList {
    let mut cmd = CommandList::new();
    cmd.push(CommandOp::ClearColor {
        rgba: [0.05, 0.06, 0.09, 1.0],
    });
    cmd.push(CommandOp::SetPipeline {
        pipeline: OraclePipelineDesc {
            label: "oracle_gradient_triangle".to_owned(),
            viewport: ViewportRect {
                x: 0,
                y: 0,
                width: ORACLE_TARGET_SIZE,
                height: ORACLE_TARGET_SIZE,
            },
            scissor: Some(ScissorRect {
                x: 4,
                y: 4,
                width: 56,
                height: 56,
            }),
            cull_mode: CullMode::Back,
            // In Y-down pixel coordinates: (32,6) -> (8,58) -> (56,58) has signed area < 0 (CCW).
            front_face: WindingOrder::CounterClockwise,
        },
    });
    // Front-facing CCW gradient triangle (drawn).
    cmd.push(CommandOp::DrawIndexedTriangle {
        vertices: vec![
            OracleVertex {
                position_px: [32.0, 6.0],
                color_rgba8: [255, 64, 64, 255],
            },
            OracleVertex {
                position_px: [8.0, 58.0],
                color_rgba8: [64, 255, 96, 255],
            },
            OracleVertex {
                position_px: [56.0, 58.0],
                color_rgba8: [64, 128, 255, 255],
            },
        ],
        indices: [0, 1, 2],
    });
    // Back-facing CW triangle (culled cleanly because cull_mode == Back).
    cmd.push(CommandOp::DrawIndexedTriangle {
        vertices: vec![
            OracleVertex {
                position_px: [12.0, 12.0],
                color_rgba8: [255, 255, 255, 255],
            },
            OracleVertex {
                position_px: [52.0, 12.0],
                color_rgba8: [255, 255, 255, 255],
            },
            OracleVertex {
                position_px: [32.0, 48.0],
                color_rgba8: [255, 255, 255, 255],
            },
        ],
        indices: [0, 1, 2],
    });
    cmd
}

/// Row-major, tightly packed RGBA8 texels shared by the software and GPU oracles.
#[must_use]
pub fn oracle_quad_texels() -> Vec<u8> {
    let side = ORACLE_TEXTURE_SIZE;
    let mut texels = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..side {
        for x in 0..side {
            let checker = ((x / 2 + y / 2) & 1) == 0;
            let r = (x * 16).min(255) as u8;
            let g = (y * 16).min(255) as u8;
            let b = if checker { 220 } else { 64 };
            texels.extend_from_slice(&[r, g, b, 255]);
        }
    }
    texels
}

/// Canonical Scene 3: transition the uploaded texture and draw a point-sampled quad.
#[must_use]
pub fn build_oracle_textured_quad(texture: OracleTextureHandle) -> CommandList {
    let mut cmd = CommandList::new();
    cmd.push(CommandOp::ClearColor {
        rgba: [0.08, 0.09, 0.12, 1.0],
    });
    cmd.push(CommandOp::SetPipeline {
        pipeline: OraclePipelineDesc {
            label: "oracle_textured_quad".to_owned(),
            viewport: ViewportRect {
                x: 0,
                y: 0,
                width: ORACLE_TARGET_SIZE,
                height: ORACLE_TARGET_SIZE,
            },
            scissor: Some(ScissorRect {
                x: 8,
                y: 8,
                width: 48,
                height: 48,
            }),
            cull_mode: CullMode::None,
            front_face: WindingOrder::CounterClockwise,
        },
    });
    cmd.push(CommandOp::Barrier {
        resource_id: texture.0,
        before: ResourceState::CopyDest,
        after: ResourceState::ShaderResource,
    });
    cmd.push(CommandOp::DrawTexturedQuad {
        rect: ViewportRect {
            x: 8,
            y: 8,
            width: 48,
            height: 48,
        },
        texture,
        uv_min: [0.0, 0.0],
        uv_max: [1.0, 1.0],
        tint: [1.0, 1.0, 1.0, 1.0],
    });
    cmd
}

/// Runs all 3 canonical M2 `64x64 RGBA8` visual oracle scenes on `device`
/// (`oracle_clear_color`, `oracle_gradient_triangle`, `oracle_textured_quad`).
pub fn run_all_m2_oracles(
    device: &mut ReferenceRhiDevice,
    recorder: Option<&FlightRecorder>,
) -> Result<Vec<OracleFrameOutput>, AlError> {
    let (_queue, fence) = init_reference_queue_and_fence(device)?;

    let out0 = device.execute_command_list(
        "oracle_clear_color",
        0,
        ORACLE_TARGET_SIZE,
        ORACLE_TARGET_SIZE,
        &build_oracle_clear_color(),
        recorder,
    )?;

    let out1 = device.execute_command_list(
        "oracle_gradient_triangle",
        1,
        ORACLE_TARGET_SIZE,
        ORACLE_TARGET_SIZE,
        &build_oracle_gradient_triangle(),
        recorder,
    )?;

    // Scene 3: upload via DMA into the small-texture pool and map the GPU VA.
    let tex_handle = device.create_pooled_texture_rgba8(
        ORACLE_TEXTURE_SIZE,
        ORACLE_TEXTURE_SIZE,
        &oracle_quad_texels(),
        0x0000_4000_0010_0000,
        recorder,
    )?;

    let out2 = device.execute_command_list(
        "oracle_textured_quad",
        2,
        ORACLE_TARGET_SIZE,
        ORACLE_TARGET_SIZE,
        &build_oracle_textured_quad(tex_handle),
        recorder,
    )?;

    device.signal_fence(fence, 1)?;
    Ok(vec![out0, out1, out2])
}

#[inline]
fn float_to_unorm8(v: f32) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    // Deterministic nearest integer without FMA dependence.
    ((f64::from(clamped) * 255.0) + 0.5).floor() as u8
}

#[inline]
fn to_subpixel(px: f32) -> i64 {
    (f64::from(px) * (SUBPIXEL_ONE as f64)).round() as i64
}

#[inline]
const fn edge_fn(ax: i64, ay: i64, bx: i64, by: i64, px: i64, py: i64) -> i64 {
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
}

#[inline]
fn active_clip_bounds(fb_w: u32, fb_h: u32, pipeline: &OraclePipelineDesc) -> (u32, u32, u32, u32) {
    let mut min_x = pipeline.viewport.x.min(fb_w);
    let mut min_y = pipeline.viewport.y.min(fb_h);
    let mut max_x = pipeline
        .viewport
        .x
        .saturating_add(pipeline.viewport.width)
        .min(fb_w);
    let mut max_y = pipeline
        .viewport
        .y
        .saturating_add(pipeline.viewport.height)
        .min(fb_h);
    if let Some(sc) = pipeline.scissor {
        min_x = min_x.max(sc.x);
        min_y = min_y.max(sc.y);
        max_x = max_x.min(sc.x.saturating_add(sc.width));
        max_y = max_y.min(sc.y.saturating_add(sc.height));
    }
    (min_x, min_y, max_x, max_y)
}

#[inline]
const fn is_top_left(ax: i64, ay: i64, bx: i64, by: i64) -> bool {
    (ay == by && bx > ax) || (by < ay)
}

fn rasterize_triangle(
    fb: &mut [u8],
    fb_w: u32,
    fb_h: u32,
    pipeline: &OraclePipelineDesc,
    tri: [OracleVertex; 3],
) {
    let ax = to_subpixel(tri[0].position_px[0]);
    let ay = to_subpixel(tri[0].position_px[1]);
    let bx = to_subpixel(tri[1].position_px[0]);
    let by = to_subpixel(tri[1].position_px[1]);
    let cx = to_subpixel(tri[2].position_px[0]);
    let cy = to_subpixel(tri[2].position_px[1]);

    let area = edge_fn(ax, ay, bx, by, cx, cy);
    if area == 0 {
        return;
    }

    // In Y-down coordinates, area > 0 corresponds to Clockwise, area < 0 to CounterClockwise.
    let is_front = match pipeline.front_face {
        WindingOrder::Clockwise => area > 0,
        WindingOrder::CounterClockwise => area < 0,
    };
    let culled = match pipeline.cull_mode {
        CullMode::None => false,
        CullMode::Back => !is_front,
        CullMode::Front => is_front,
    };
    if culled {
        return;
    }

    // Orient vertices canonically so inside-triangle edges are >= 0 with top-left fill bias.
    let (v0, v1, v2, x0, y0, x1, y1, x2, y2, area_pos) = if area > 0 {
        (tri[0], tri[1], tri[2], ax, ay, bx, by, cx, cy, area)
    } else {
        (tri[0], tri[2], tri[1], ax, ay, cx, cy, bx, by, -area)
    };

    let bias0 = if is_top_left(x1, y1, x2, y2) { 0 } else { -1 };
    let bias1 = if is_top_left(x2, y2, x0, y0) { 0 } else { -1 };
    let bias2 = if is_top_left(x0, y0, x1, y1) { 0 } else { -1 };

    let (clip_min_x, clip_min_y, clip_max_x, clip_max_y) = active_clip_bounds(fb_w, fb_h, pipeline);
    if clip_min_x >= clip_max_x || clip_min_y >= clip_max_y {
        return;
    }

    let min_px = ((x0.min(x1).min(x2) >> SUBPIXEL_BITS).max(i64::from(clip_min_x))) as u32;
    let min_py = ((y0.min(y1).min(y2) >> SUBPIXEL_BITS).max(i64::from(clip_min_y))) as u32;
    let max_px = (((x0.max(x1).max(x2) + SUBPIXEL_ONE - 1) >> SUBPIXEL_BITS)
        .min(i64::from(clip_max_x))) as u32;
    let max_py = (((y0.max(y1).max(y2) + SUBPIXEL_ONE - 1) >> SUBPIXEL_BITS)
        .min(i64::from(clip_max_y))) as u32;

    for py in min_py..max_py {
        let sy = i64::from(py) * SUBPIXEL_ONE + SUBPIXEL_HALF;
        for px in min_px..max_px {
            let sx = i64::from(px) * SUBPIXEL_ONE + SUBPIXEL_HALF;
            let w0 = edge_fn(x1, y1, x2, y2, sx, sy);
            let w1 = edge_fn(x2, y2, x0, y0, sx, sy);
            let w2 = edge_fn(x0, y0, x1, y1, sx, sy);
            if w0 + bias0 >= 0 && w1 + bias1 >= 0 && w2 + bias2 >= 0 {
                let dst = ((py as usize) * (fb_w as usize) + (px as usize)) * 4;
                for ch in 0..4 {
                    let c = (w0 * i64::from(v0.color_rgba8[ch])
                        + w1 * i64::from(v1.color_rgba8[ch])
                        + w2 * i64::from(v2.color_rgba8[ch])
                        + area_pos / 2)
                        / area_pos;
                    fb[dst + ch] = c.clamp(0, 255) as u8;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_textured_quad(
    fb: &mut [u8],
    fb_w: u32,
    fb_h: u32,
    pipeline: &OraclePipelineDesc,
    rect: ViewportRect,
    tex: &StoredTexture,
    uv_min: [f32; 2],
    uv_max: [f32; 2],
    tint: [f32; 4],
) {
    if rect.width == 0 || rect.height == 0 {
        return;
    }
    let (clip_min_x, clip_min_y, clip_max_x, clip_max_y) = active_clip_bounds(fb_w, fb_h, pipeline);
    let min_x = rect.x.max(clip_min_x);
    let min_y = rect.y.max(clip_min_y);
    let max_x = rect.x.saturating_add(rect.width).min(clip_max_x);
    let max_y = rect.y.saturating_add(rect.height).min(clip_max_y);
    if min_x >= max_x || min_y >= max_y {
        return;
    }

    // Fixed-point 16.16 UV bounds for cross-platform bit-exact interpolation.
    let u0_fp = (f64::from(uv_min[0]) * 65536.0).round() as i64;
    let v0_fp = (f64::from(uv_min[1]) * 65536.0).round() as i64;
    let u_span_fp = ((f64::from(uv_max[0]) - f64::from(uv_min[0])) * 65536.0).round() as i64;
    let v_span_fp = ((f64::from(uv_max[1]) - f64::from(uv_min[1])) * 65536.0).round() as i64;

    let tint_u8 = [
        i64::from(float_to_unorm8(tint[0])),
        i64::from(float_to_unorm8(tint[1])),
        i64::from(float_to_unorm8(tint[2])),
        i64::from(float_to_unorm8(tint[3])),
    ];

    let qw = i64::from(rect.width);
    let qh = i64::from(rect.height);
    let tw = i64::from(tex.width);
    let th = i64::from(tex.height);

    for py in min_y..max_y {
        let dy = i64::from(py - rect.y);
        let v_fp = v0_fp + ((2 * dy + 1) * v_span_fp) / (2 * qh);
        let ty_fp = (v_fp.clamp(0, 65535) * th) >> 16;
        let ty = ty_fp.clamp(0, th - 1) as usize;

        for px in min_x..max_x {
            let dx = i64::from(px - rect.x);
            let u_fp = u0_fp + ((2 * dx + 1) * u_span_fp) / (2 * qw);
            let tx_fp = (u_fp.clamp(0, 65535) * tw) >> 16;
            let tx = tx_fp.clamp(0, tw - 1) as usize;

            let src = (ty * (tex.width as usize) + tx) * 4;
            let dst = ((py as usize) * (fb_w as usize) + (px as usize)) * 4;
            for ch in 0..4 {
                let modulated = (i64::from(tex.texels_rgba8[src + ch]) * tint_u8[ch] + 127) / 255;
                fb[dst + ch] = modulated.clamp(0, 255) as u8;
            }
        }
    }
}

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

/// Deterministic 64-bit FNV-1a hash over framebuffer bytes.
#[must_use]
pub fn fnv1a_64(data: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &b in data {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Computes structural similarity (SSIM, `0.0..=1.0`) on BT.601 luminance
/// across `8x8` windows between two `width x height` RGBA8 framebuffers.
///
/// Uses an exact O(W*H) two-pass 8x8 rolling window sum (bounded memory, zero precision drift)
/// so both 64x64 and 4K (`3840x2160`) frames evaluate in milliseconds.
// Spec: https://ece.uwaterloo.ca/~z70wang/publications/ssim.html (Wang et al. 2004, C1=(0.01*255)^2, C2=(0.03*255)^2)
#[must_use]
pub fn compute_ssim_rgba8(a: &[u8], b: &[u8], width: u32, height: u32) -> f64 {
    let expected = (width as usize) * (height as usize) * 4;
    if width < 8 || height < 8 || a.len() != expected || b.len() != expected {
        return 0.0;
    }

    let w = width as usize;
    let h = height as usize;
    let win_w = w - 7;
    let row_stride = win_w * 5;

    // Rolling ring buffer of 8 rows of horizontal 8-tap window sums: [sx, sy, sxx, syy, sxy]
    let mut ring = vec![0.0f64; 8 * row_stride];
    let mut col_sum = vec![0.0f64; row_stride];
    let mut row_luma_a = vec![0.0f64; w];
    let mut row_luma_b = vec![0.0f64; w];

    const C1: f64 = 6.5025; // (0.01 * 255)^2
    const C2: f64 = 58.5225; // (0.03 * 255)^2
    let mut sum_ssim = 0.0f64;
    let mut windows = 0u64;

    for y in 0..h {
        let row_a = &a[y * w * 4..(y + 1) * w * 4];
        let row_b = &b[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let off = x * 4;
            row_luma_a[x] = 0.299 * f64::from(row_a[off])
                + 0.587 * f64::from(row_a[off + 1])
                + 0.114 * f64::from(row_a[off + 2]);
            row_luma_b[x] = 0.299 * f64::from(row_b[off])
                + 0.587 * f64::from(row_b[off + 1])
                + 0.114 * f64::from(row_b[off + 2]);
        }

        let slot = y % 8;
        let slot_off = slot * row_stride;

        // Subtract outgoing row from col_sum once ring is full.
        if y >= 8 {
            for i in 0..row_stride {
                col_sum[i] -= ring[slot_off + i];
            }
        }

        // Compute horizontal 8-tap rolling sums for row `y` into `ring[slot]`.
        let mut hx = 0.0f64;
        let mut hy = 0.0f64;
        let mut hxx = 0.0f64;
        let mut hyy = 0.0f64;
        let mut hxy = 0.0f64;
        for dx in 0..8 {
            let vx = row_luma_a[dx];
            let vy = row_luma_b[dx];
            hx += vx;
            hy += vy;
            hxx += vx * vx;
            hyy += vy * vy;
            hxy += vx * vy;
        }
        for wx in 0..win_w {
            if wx > 0 {
                let out_x = wx - 1;
                let in_x = wx + 7;
                let ox = row_luma_a[out_x];
                let oy = row_luma_b[out_x];
                let ix = row_luma_a[in_x];
                let iy = row_luma_b[in_x];
                hx += ix - ox;
                hy += iy - oy;
                hxx += ix * ix - ox * ox;
                hyy += iy * iy - oy * oy;
                hxy += ix * iy - ox * oy;
            }
            let base = wx * 5;
            ring[slot_off + base] = hx;
            ring[slot_off + base + 1] = hy;
            ring[slot_off + base + 2] = hxx;
            ring[slot_off + base + 3] = hyy;
            ring[slot_off + base + 4] = hxy;

            col_sum[base] += hx;
            col_sum[base + 1] += hy;
            col_sum[base + 2] += hxx;
            col_sum[base + 3] += hyy;
            col_sum[base + 4] += hxy;
        }

        if y >= 7 {
            for wx in 0..win_w {
                let base = wx * 5;
                let sx = col_sum[base];
                let sy = col_sum[base + 1];
                let sxx = col_sum[base + 2];
                let syy = col_sum[base + 3];
                let sxy = col_sum[base + 4];

                let mean_x = sx / 64.0;
                let mean_y = sy / 64.0;
                let var_x = ((sxx - 64.0 * mean_x * mean_x).max(0.0)) / 63.0;
                let var_y = ((syy - 64.0 * mean_y * mean_y).max(0.0)) / 63.0;
                let cov_xy = (sxy - 64.0 * mean_x * mean_y) / 63.0;

                let num = (2.0 * mean_x * mean_y + C1) * (2.0 * cov_xy + C2);
                let den = (mean_x * mean_x + mean_y * mean_y + C1) * (var_x + var_y + C2);
                sum_ssim += num / den;
                windows += 1;
            }
        }
    }

    if windows == 0 {
        0.0
    } else {
        (sum_ssim / (windows as f64)).clamp(0.0, 1.0)
    }
}

/// Downscales an RGBA8 image by an exact 4x4 box filter (e.g. `3840x2160` -> `960x540`).
#[must_use]
pub fn downscale_rgba8_box_4x(src: &[u8], src_w: u32, src_h: u32) -> Vec<u8> {
    let dst_w = src_w / 4;
    let dst_h = src_h / 4;
    let mut out = Vec::with_capacity((dst_w as usize) * (dst_h as usize) * 4);
    for dy in 0..dst_h {
        for dx in 0..dst_w {
            let mut acc = [0u32; 4];
            for sy in 0..4 {
                let y = (dy * 4 + sy) as usize;
                for sx in 0..4 {
                    let x = (dx * 4 + sx) as usize;
                    let off = (y * (src_w as usize) + x) * 4;
                    for c in 0..4 {
                        acc[c] += u32::from(src[off + c]);
                    }
                }
            }
            for c in acc {
                out.push(((c + 8) / 16) as u8);
            }
        }
    }
    out
}

/// Encodes an RGBA8 buffer into a valid PNG byte stream using pure-Rust PNG Sub filtering
/// and RFC 1951 Fixed-Huffman LZ77 deflate compression (zero external crate dependencies).
// Spec: https://www.w3.org/TR/png/ & RFC 1950 / RFC 1951 (BTYPE=01)
#[must_use]
pub fn encode_png_rgba8(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let row_bytes = (width as usize) * 4;
    assert_eq!(rgba.len(), row_bytes * (height as usize));

    let mut raw_scanlines = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        let row = &rgba[y * row_bytes..(y + 1) * row_bytes];
        raw_scanlines.push(1u8); // filter type 1 (Sub: x - left(x))
        for x in 0..row_bytes {
            let left = if x >= 4 { row[x - 4] } else { 0 };
            raw_scanlines.push(row[x].wrapping_sub(left));
        }
    }

    let mut zlib = Vec::with_capacity((raw_scanlines.len() / 4).max(128));
    zlib.push(0x78); // CMF: deflate, 32K window
    zlib.push(0x01); // FLG: FCHECK for 0x7801 (0x7801 % 31 == 0)
    deflate_fixed_lz77(&raw_scanlines, &mut zlib);
    let adler = adler32(&raw_scanlines);
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(64 + zlib.len());
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_png_chunk(&mut png, *b"IHDR", &ihdr);
    push_png_chunk(&mut png, *b"IDAT", &zlib);
    push_png_chunk(&mut png, *b"IEND", &[]);
    png
}

struct DeflateBitWriter<'a> {
    out: &'a mut Vec<u8>,
    bit_buf: u64,
    bit_count: u8,
}

impl<'a> DeflateBitWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn write_bits_lsb(&mut self, val: u32, nbits: u8) {
        self.bit_buf |= u64::from(val) << self.bit_count;
        self.bit_count += nbits;
        while self.bit_count >= 8 {
            self.out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
        }
    }

    fn write_huff_msb(&mut self, code: u32, nbits: u8) {
        let mut rev = 0u32;
        for i in 0..nbits {
            if ((code >> i) & 1) != 0 {
                rev |= 1u32 << (nbits - 1 - i);
            }
        }
        self.write_bits_lsb(rev, nbits);
    }

    fn write_lit_len(&mut self, sym: u16) {
        match sym {
            0..=143 => self.write_huff_msb(0x30 + u32::from(sym), 8),
            144..=255 => self.write_huff_msb(0x190 + u32::from(sym - 144), 9),
            256..=279 => self.write_huff_msb(u32::from(sym - 256), 7),
            280..=287 => self.write_huff_msb(0xC0 + u32::from(sym - 280), 8),
            _ => unreachable!("invalid deflate symbol"),
        }
    }

    fn finish(self) {
        if self.bit_count > 0 {
            self.out.push((self.bit_buf & 0xFF) as u8);
        }
    }
}

fn deflate_fixed_lz77(input: &[u8], out: &mut Vec<u8>) {
    const LEN_TABLE: [(u16, u16, u8); 29] = [
        (3, 257, 0),
        (4, 258, 0),
        (5, 259, 0),
        (6, 260, 0),
        (7, 261, 0),
        (8, 262, 0),
        (9, 263, 0),
        (10, 264, 0),
        (11, 265, 1),
        (13, 266, 1),
        (15, 267, 1),
        (17, 268, 1),
        (19, 269, 2),
        (23, 270, 2),
        (27, 271, 2),
        (31, 272, 2),
        (35, 273, 3),
        (43, 274, 3),
        (51, 275, 3),
        (59, 276, 3),
        (67, 277, 4),
        (83, 278, 4),
        (99, 279, 4),
        (115, 280, 4),
        (131, 281, 5),
        (163, 282, 5),
        (195, 283, 5),
        (227, 284, 5),
        (258, 285, 0),
    ];
    const DIST_TABLE: [(u16, u8, u8); 30] = [
        (1, 0, 0),
        (2, 1, 0),
        (3, 2, 0),
        (4, 3, 0),
        (5, 4, 1),
        (7, 5, 1),
        (9, 6, 2),
        (13, 7, 2),
        (17, 8, 3),
        (25, 9, 3),
        (33, 10, 4),
        (49, 11, 4),
        (65, 12, 5),
        (97, 13, 5),
        (129, 14, 6),
        (193, 15, 6),
        (257, 16, 7),
        (385, 17, 7),
        (513, 18, 8),
        (769, 19, 8),
        (1025, 20, 9),
        (1537, 21, 9),
        (2049, 22, 10),
        (3073, 23, 10),
        (4097, 24, 11),
        (6145, 25, 11),
        (8193, 26, 12),
        (12289, 27, 12),
        (16385, 28, 13),
        (24577, 29, 13),
    ];

    let mut bw = DeflateBitWriter::new(out);
    bw.write_bits_lsb(1, 1); // BFINAL = 1
    bw.write_bits_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)

    let n = input.len();
    let mut head = vec![-1i32; 65_536];
    let mut i = 0usize;
    while i < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if i + 4 <= n {
            let h = ((u32::from(input[i]) << 10)
                ^ (u32::from(input[i + 1]) << 5)
                ^ u32::from(input[i + 2])
                ^ (u32::from(input[i + 3]) << 8)) as usize
                & 0xFFFF;
            let cand = head[h];
            head[h] = i as i32;
            if cand >= 0 {
                let c = cand as usize;
                let dist = i - c;
                if dist <= 32_768 {
                    let max_l = (n - i).min(258);
                    let mut l = 0usize;
                    while l < max_l && input[c + l] == input[i + l] {
                        l += 1;
                    }
                    if l >= 4 {
                        best_len = l;
                        best_dist = dist;
                    }
                }
            }
            // Fast check distance == 1 or distance == 4 (long solid horizontal runs)
            if best_len < 258 {
                for probe_dist in [1usize, 4usize] {
                    if i >= probe_dist {
                        let c = i - probe_dist;
                        let max_l = (n - i).min(258);
                        let mut l = 0usize;
                        while l < max_l && input[c + l] == input[i + l] {
                            l += 1;
                        }
                        if l >= 4 && l > best_len {
                            best_len = l;
                            best_dist = probe_dist;
                        }
                    }
                }
            }
        }

        if best_len >= 4 {
            let len_u16 = best_len as u16;
            let idx = LEN_TABLE.partition_point(|&(base, _, _)| base <= len_u16) - 1;
            let (l_base, l_sym, l_extra) = LEN_TABLE[idx];
            bw.write_lit_len(l_sym);
            if l_extra > 0 {
                bw.write_bits_lsb(u32::from(len_u16 - l_base), l_extra);
            }

            let dist_u16 = best_dist as u16;
            let didx = DIST_TABLE.partition_point(|&(base, _, _)| base <= dist_u16) - 1;
            let (d_base, d_sym, d_extra) = DIST_TABLE[didx];
            bw.write_huff_msb(u32::from(d_sym), 5);
            if d_extra > 0 {
                bw.write_bits_lsb(u32::from(dist_u16 - d_base), d_extra);
            }

            i += best_len;
        } else {
            bw.write_lit_len(u16::from(input[i]));
            i += 1;
        }
    }

    bw.write_lit_len(256); // End of block
    bw.finish();
}

fn push_png_chunk(out: &mut Vec<u8>, tag: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&tag);
    out.extend_from_slice(data);
    let mut crc = !0u32;
    crc = crc32_update(crc, &tag);
    crc = crc32_update(crc, data);
    out.extend_from_slice(&(!crc).to_be_bytes());
}

fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Returns `(differing_pixel_count, max_channel_abs_diff)` between two RGBA8 buffers.
#[must_use]
pub fn diff_rgba8(a: &[u8], b: &[u8]) -> (usize, u8) {
    let mut diff_pixels = 0usize;
    let mut max_diff = 0u8;
    for (ca, cb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let mut px_diff = false;
        for i in 0..4 {
            let d = ca[i].abs_diff(cb[i]);
            if d > 0 {
                px_diff = true;
                max_diff = max_diff.max(d);
            }
        }
        if px_diff {
            diff_pixels += 1;
        }
    }
    (diff_pixels, max_diff)
}

#[cfg(test)]
mod tests {
    use super::*;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "oracle-unit",
            "AnotherLayer",
            "local",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    #[test]
    fn readback_reuses_accounting_after_success_rejection_and_failure() {
        let bytes = u64::from(ORACLE_TARGET_SIZE).pow(2) * 4;
        let mut alloc = GpuResourceAllocator::new(AllocatorConfig {
            per_frame_readback_cap_bytes: bytes,
            reuse_cache_ceiling_bytes: crate::allocator::STANDARD_TEXTURE_PLACEMENT_BYTES,
            ..AllocatorConfig::default()
        });
        with_readback_budget(&mut alloc, None, bytes, || Ok(Vec::new())).unwrap();
        let err =
            with_readback_budget(&mut alloc, None, bytes, || panic!("over budget")).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::BudgetExhausted);
        alloc.begin_frame();
        let err = with_readback_budget(&mut alloc, None, bytes, || {
            Err(AlError::invalid_input("test", "injected failure"))
        })
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert_eq!(alloc.completed_fence_epoch(), 0);
        assert_eq!(alloc.cached_reuse_count(), 1);
        assert!(alloc.cached_reuse_bytes() <= alloc.effective_reuse_cap_bytes());
        assert_eq!(alloc.placed_reuse_hits(), 2);
    }

    #[test]
    fn sha256_matches_nist_abc_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn reference_rhi_device_runs_all_three_m2_oracles_deterministically() {
        let rec_a = test_recorder();
        let rec_b = test_recorder();

        let mut dev_a = ReferenceRhiDevice::new_reference_oracle(
            "AnotherLayer Reference Software Oracle",
            8 * 1024 * 1024 * 1024,
        );
        let mut dev_b = ReferenceRhiDevice::new_reference_oracle(
            "AnotherLayer Reference Software Oracle",
            8 * 1024 * 1024 * 1024,
        );

        assert!(dev_a.capabilities().supports_baseline_bindless());

        let outs_a = run_all_m2_oracles(&mut dev_a, Some(&rec_a)).expect("oracle run A succeeds");
        let outs_b = run_all_m2_oracles(&mut dev_b, Some(&rec_b)).expect("oracle run B succeeds");

        assert_eq!(outs_a.len(), 3);
        assert_eq!(outs_b.len(), 3);

        for (a, b) in outs_a.iter().zip(outs_b.iter()) {
            assert_eq!(a.width, 64);
            assert_eq!(a.height, 64);
            assert_eq!(a.framebuffer_rgba8.len(), 64 * 64 * 4);
            assert_eq!(a.fnv1a_64, b.fnv1a_64);
            assert_eq!(a.sha256_hex, b.sha256_hex);
            assert_eq!(a.framebuffer_rgba8, b.framebuffer_rgba8);
        }

        // Verify Scene 1 (clear color) exact pixel RGBA (51, 102, 204, 255).
        assert_eq!(&outs_a[0].framebuffer_rgba8[0..4], &[51, 102, 204, 255]);

        // Verify Scene 2 (gradient triangle) keeps scissor border untouched and draws inside.
        assert_eq!(&outs_a[1].framebuffer_rgba8[0..4], &[13, 15, 23, 255]);
        let center_idx = (32 * 64 + 32) * 4;
        assert_ne!(
            &outs_a[1].framebuffer_rgba8[center_idx..center_idx + 4],
            &[13, 15, 23, 255]
        );
        // Back-facing triangle was culled, so center color reflects only the RGB gradient triangle.
        assert!(outs_a[1].framebuffer_rgba8[center_idx] < 200);

        // Verify Scene 3 (textured quad) used the 4 KiB pool and GPU VA page table.
        assert_eq!(dev_a.allocator.small_pool().hits(), 1);
        assert_eq!(dev_a.va_table.mapped_page_count(), 1);
        let quad = &outs_a[2];
        assert_eq!(
            (quad.frame_index, quad.draw_calls, quad.barriers),
            (2, 1, 1)
        );
        // Check the archived reference output in progress/traces/m2-rhi-oracle-telemetry.json.
        assert_eq!(quad.fnv1a_64, 0x2c75_4b82_4efe_2b25);
        assert_eq!(
            quad.sha256_hex,
            "90eba54c5248fb1542bc238bd3b755afa6564c6909c00c9541061e03f035f0ef"
        );
        let pixel = |x: usize, y: usize| {
            let i = (y * 64 + x) * 4;
            &quad.framebuffer_rgba8[i..i + 4]
        };
        assert_eq!(pixel(7, 8), [20, 23, 31, 255]);
        assert_eq!(pixel(8, 8), [0, 0, 220, 255]);
        assert_eq!(pixel(10, 10), [0, 0, 220, 255]);
        assert_eq!(pixel(11, 14), [16, 32, 64, 255]);
        assert_eq!(pixel(55, 55), [240, 240, 220, 255]);
        assert_eq!(pixel(55, 56), [20, 23, 31, 255]);

        let snap = rec_a.snapshot(16);
        assert_eq!(snap.rows_lost, 0);
        assert_eq!(snap.rhi.frame_count, 3);
        assert_eq!(snap.hle.visual_hash_checksums.len(), 3);
        assert_eq!(snap.memory.small_tex_pool_hits, 1);
        assert_eq!(snap.memory.small_tex_saved_alignment_bytes, 61_440);
    }

    #[test]
    fn quad_builder_transitions_and_samples_the_supplied_texture() {
        let mut dev = ReferenceRhiDevice::new_reference_oracle("Oracle", 1024 * 1024 * 1024);
        // A previous allocation prevents an accidental hard-coded first handle from working.
        let first = dev
            .create_pooled_texture_rgba8(1, 1, &[0; 4], GPU_PAGE_SIZE, None)
            .unwrap();
        let color = [13, 61, 93, 255];
        let second = dev
            .create_pooled_texture_rgba8(1, 1, &color, 2 * GPU_PAGE_SIZE, None)
            .unwrap();
        let cmd = build_oracle_textured_quad(second);
        let frame = dev
            .execute_command_list("quad", 2, 64, 64, &cmd, None)
            .unwrap();
        let center = (32 * 64 + 32) * 4;
        assert_eq!(&frame.framebuffer_rgba8[center..center + 4], color);
        assert_eq!(dev.textures[&first.0].state, ResourceState::CopyDest);
        assert_eq!(dev.textures[&second.0].state, ResourceState::ShaderResource);
        // A second transition from CopyDest would violate the texture's current state.
        assert!(dev
            .execute_command_list("quad", 2, 64, 64, &cmd, None)
            .is_err());
    }

    #[test]
    fn enforces_barrier_before_textured_quad_sampling() {
        let mut dev = ReferenceRhiDevice::new_reference_oracle("Oracle", 1024 * 1024 * 1024);
        let tex = dev
            .create_pooled_texture_rgba8(4, 4, &[255u8; 4 * 4 * 4], 0x0000_1000_0000_0000, None)
            .unwrap();

        let mut cmd = CommandList::new();
        cmd.push(CommandOp::DrawTexturedQuad {
            rect: ViewportRect {
                x: 0,
                y: 0,
                width: 8,
                height: 8,
            },
            texture: tex,
            uv_min: [0.0, 0.0],
            uv_max: [1.0, 1.0],
            tint: [1.0, 1.0, 1.0, 1.0],
        });

        // Must fail without Barrier(CopyDest -> ShaderResource).
        assert!(dev
            .execute_command_list("missing_barrier", 0, 16, 16, &cmd, None)
            .is_err());
    }

    #[test]
    fn fast_sliding_ssim_matches_bruteforce_and_png_encodes_validly() {
        let mut dev = ReferenceRhiDevice::new_reference_oracle("Oracle", 1024 * 1024 * 1024);
        let outs = run_all_m2_oracles(&mut dev, None).unwrap();
        let a = &outs[1].framebuffer_rgba8;
        let b = &outs[2].framebuffer_rgba8;

        assert!((compute_ssim_rgba8(a, a, 64, 64) - 1.0).abs() < 1e-12);
        let fast = compute_ssim_rgba8(a, b, 64, 64);
        assert!(fast > 0.0 && fast < 0.99);

        // Brute-force check on 16x16 slice
        let w = 16usize;
        let h = 16usize;
        let sa = &a[..w * h * 4];
        let mut sb = sa.to_vec();
        for p in sb.chunks_exact_mut(4) {
            p[0] = p[0].saturating_add(7);
            p[2] = p[2].saturating_sub(5);
        }
        let fast_small = compute_ssim_rgba8(sa, &sb, 16, 16);
        let luma = |buf: &[u8], x: usize, y: usize| -> f64 {
            let i = (y * w + x) * 4;
            0.299 * f64::from(buf[i])
                + 0.587 * f64::from(buf[i + 1])
                + 0.114 * f64::from(buf[i + 2])
        };
        let mut ref_sum = 0.0;
        let mut wins = 0u64;
        for wy in 0..=(h - 8) {
            for wx in 0..=(w - 8) {
                let mut mx = 0.0;
                let mut my = 0.0;
                for dy in 0..8 {
                    for dx in 0..8 {
                        mx += luma(sa, wx + dx, wy + dy);
                        my += luma(&sb, wx + dx, wy + dy);
                    }
                }
                mx /= 64.0;
                my /= 64.0;
                let (mut vx, mut vy, mut cxy) = (0.0, 0.0, 0.0);
                for dy in 0..8 {
                    for dx in 0..8 {
                        let dxa = luma(sa, wx + dx, wy + dy) - mx;
                        let dyb = luma(&sb, wx + dx, wy + dy) - my;
                        vx += dxa * dxa;
                        vy += dyb * dyb;
                        cxy += dxa * dyb;
                    }
                }
                vx /= 63.0;
                vy /= 63.0;
                cxy /= 63.0;
                ref_sum += (2.0 * mx * my + 6.5025) * (2.0 * cxy + 58.5225)
                    / ((mx * mx + my * my + 6.5025) * (vx + vy + 58.5225));
                wins += 1;
            }
        }
        let brute = ref_sum / wins as f64;
        assert!((fast_small - brute).abs() < 1e-10);

        let down = downscale_rgba8_box_4x(a, 64, 64);
        assert_eq!(down.len(), 16 * 16 * 4);
        let png = encode_png_rgba8(&down, 16, 16);
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[12..16], b"IHDR");
        assert!(png.windows(4).any(|w| w == b"IDAT"));
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }
}
