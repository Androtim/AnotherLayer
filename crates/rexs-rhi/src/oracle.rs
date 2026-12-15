//! Clean-room RHI command list IR, pure-Rust deterministic software rasterizer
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
use rexs_core::{
    ErrorKind, FlightRecorder, RexsError, SubsystemDomain, TelemetryMemoryClass, TelemetryValue,
};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Instant;

/// Canonical M2 oracle framebuffer dimension (`64x64`).
pub const ORACLE_TARGET_SIZE: u32 = 64;

const SUBPIXEL_BITS: i64 = 4;
const SUBPIXEL_ONE: i64 = 1 << SUBPIXEL_BITS;
const SUBPIXEL_HALF: i64 = SUBPIXEL_ONE / 2;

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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// Clean-room RHI command list IR operations.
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
    ) -> Result<OracleTextureHandle, RexsError> {
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| {
                RexsError::invalid_input("rhi::oracle", "texture dimensions overflow")
            })?;
        if width == 0 || height == 0 || texels_rgba8.len() != expected_len {
            return Err(RexsError::invalid_input(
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
    ) -> Result<OracleFrameOutput, RexsError> {
        if width == 0 || height == 0 {
            return Err(RexsError::invalid_input(
                "rhi::oracle",
                "framebuffer width and height must be > 0",
            ));
        }

        let start = Instant::now();
        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| RexsError::invalid_input("rhi::oracle", "framebuffer overflow"))?;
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
                        RexsError::invalid_input(
                            "rhi::oracle",
                            format!("barrier references unknown texture id {resource_id}"),
                        )
                    })?;
                    if tex.state != *before {
                        return Err(RexsError::invalid_input(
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
                        RexsError::invalid_input("rhi::oracle", "index[0] out of bounds")
                    })?;
                    let v1 = *vertices.get(usize::from(indices[1])).ok_or_else(|| {
                        RexsError::invalid_input("rhi::oracle", "index[1] out of bounds")
                    })?;
                    let v2 = *vertices.get(usize::from(indices[2])).ok_or_else(|| {
                        RexsError::invalid_input("rhi::oracle", "index[2] out of bounds")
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
                        RexsError::invalid_input(
                            "rhi::oracle",
                            format!("DrawTexturedQuad unknown texture id {}", texture.0),
                        )
                    })?;
                    if tex.state != ResourceState::ShaderResource {
                        return Err(RexsError::invalid_input(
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

    fn query_memory_budget(&self) -> Result<MemoryBudgetSnapshot, RexsError> {
        if !self.budget.is_valid() {
            return Err(RexsError::new(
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
    ) -> Result<CommandQueueHandle, RexsError> {
        let id = self.next_queue_id;
        self.next_queue_id += 1;
        self.queues.insert(id, desc);
        Ok(CommandQueueHandle(id))
    }

    fn create_fence(&mut self, initial_value: u64) -> Result<FenceHandle, RexsError> {
        let id = self.next_fence_id;
        self.next_fence_id += 1;
        self.fences.insert(id, initial_value);
        Ok(FenceHandle(id))
    }

    fn signal_fence(&mut self, fence: FenceHandle, value: u64) -> Result<(), RexsError> {
        let slot = self.fences.get_mut(&fence.0).ok_or_else(|| {
            RexsError::invalid_input("rhi::oracle", format!("unknown fence handle {}", fence.0))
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
) -> Result<(CommandQueueHandle, FenceHandle), RexsError> {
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

/// Runs all 3 canonical M2 `64x64 RGBA8` visual oracle scenes on `device`
/// (`oracle_clear_color`, `oracle_gradient_triangle`, `oracle_textured_quad`).
pub fn run_all_m2_oracles(
    device: &mut ReferenceRhiDevice,
    recorder: Option<&FlightRecorder>,
) -> Result<Vec<OracleFrameOutput>, RexsError> {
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

    // Scene 3: 16x16 RGBA8 texture (1024 B -> 4 KiB pooled!) uploaded via DMA + GPU VA mapped.
    let mut texels = Vec::with_capacity(16 * 16 * 4);
    for y in 0..16u32 {
        for x in 0..16u32 {
            let checker = ((x / 2 + y / 2) & 1) == 0;
            let r = (x * 16).min(255) as u8;
            let g = (y * 16).min(255) as u8;
            let b = if checker { 220 } else { 64 };
            texels.extend_from_slice(&[r, g, b, 255]);
        }
    }
    let tex_va = 0x0000_4000_0010_0000u64;
    let tex_handle = device.create_pooled_texture_rgba8(16, 16, &texels, tex_va, recorder)?;

    let mut cmd2 = CommandList::new();
    cmd2.push(CommandOp::ClearColor {
        rgba: [0.08, 0.09, 0.12, 1.0],
    });
    cmd2.push(CommandOp::SetPipeline {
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
    cmd2.push(CommandOp::Barrier {
        resource_id: tex_handle.0,
        before: ResourceState::CopyDest,
        after: ResourceState::ShaderResource,
    });
    cmd2.push(CommandOp::DrawTexturedQuad {
        rect: ViewportRect {
            x: 8,
            y: 8,
            width: 48,
            height: 48,
        },
        texture: tex_handle,
        uv_min: [0.0, 0.0],
        uv_max: [1.0, 1.0],
        tint: [1.0, 1.0, 1.0, 1.0],
    });

    let out2 = device.execute_command_list(
        "oracle_textured_quad",
        2,
        ORACLE_TARGET_SIZE,
        ORACLE_TARGET_SIZE,
        &cmd2,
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
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val + (align - rem)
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

/// Pure-std FIPS 180-4 SHA-256 digest over arbitrary byte slices.
// Spec: https://csrc.nist.gov/publications/detail/fips/180/4/final
#[must_use]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().enumerate().take(16) {
            let off = i * 4;
            *slot =
                u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut digest = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        digest[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

/// Formats the SHA-256 digest of `data` as 64 lowercase hexadecimal characters.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256(data);
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

/// Computes structural similarity (SSIM, `0.0..=1.0`) on BT.601 luminance
/// across `8x8` windows between two `width x height` RGBA8 framebuffers.
// Spec: https://ece.uwaterloo.ca/~z70wang/publications/ssim.html (Wang et al. 2004, C1=(0.01*255)^2, C2=(0.03*255)^2)
#[must_use]
pub fn compute_ssim_rgba8(a: &[u8], b: &[u8], width: u32, height: u32) -> f64 {
    let expected = (width as usize) * (height as usize) * 4;
    if width < 8 || height < 8 || a.len() != expected || b.len() != expected {
        return 0.0;
    }

    let w = width as usize;
    let h = height as usize;
    let luma = |buf: &[u8], x: usize, y: usize| -> f64 {
        let idx = (y * w + x) * 4;
        0.299 * f64::from(buf[idx])
            + 0.587 * f64::from(buf[idx + 1])
            + 0.114 * f64::from(buf[idx + 2])
    };

    const C1: f64 = 6.5025; // (0.01 * 255)^2
    const C2: f64 = 58.5225; // (0.03 * 255)^2
    let mut sum_ssim = 0.0;
    let mut windows = 0u64;

    for wy in 0..=(h - 8) {
        for wx in 0..=(w - 8) {
            let mut mean_x = 0.0;
            let mut mean_y = 0.0;
            for dy in 0..8 {
                for dx in 0..8 {
                    mean_x += luma(a, wx + dx, wy + dy);
                    mean_y += luma(b, wx + dx, wy + dy);
                }
            }
            mean_x /= 64.0;
            mean_y /= 64.0;

            let mut var_x = 0.0;
            let mut var_y = 0.0;
            let mut cov_xy = 0.0;
            for dy in 0..8 {
                for dx in 0..8 {
                    let dx_val = luma(a, wx + dx, wy + dy) - mean_x;
                    let dy_val = luma(b, wx + dx, wy + dy) - mean_y;
                    var_x += dx_val * dx_val;
                    var_y += dy_val * dy_val;
                    cov_xy += dx_val * dy_val;
                }
            }
            var_x /= 63.0;
            var_y /= 63.0;
            cov_xy /= 63.0;

            let num = (2.0 * mean_x * mean_y + C1) * (2.0 * cov_xy + C2);
            let den = (mean_x * mean_x + mean_y * mean_y + C1) * (var_x + var_y + C2);
            sum_ssim += num / den;
            windows += 1;
        }
    }

    if windows == 0 {
        0.0
    } else {
        (sum_ssim / (windows as f64)).clamp(0.0, 1.0)
    }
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
    use rexs_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "oracle-unit",
            "ReXS",
            "local",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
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
            "ReXS Reference Software Oracle",
            8 * 1024 * 1024 * 1024,
        );
        let mut dev_b = ReferenceRhiDevice::new_reference_oracle(
            "ReXS Reference Software Oracle",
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
        let tex_center = (32 * 64 + 32) * 4;
        assert_ne!(
            &outs_a[2].framebuffer_rgba8[tex_center..tex_center + 4],
            &[20, 23, 31, 255]
        );

        let snap = rec_a.snapshot(16);
        assert_eq!(snap.rows_lost, 0);
        assert_eq!(snap.rhi.frame_count, 3);
        assert_eq!(snap.hle.visual_hash_checksums.len(), 3);
        assert_eq!(snap.memory.small_tex_pool_hits, 1);
        assert_eq!(snap.memory.small_tex_saved_alignment_bytes, 61_440);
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
}
