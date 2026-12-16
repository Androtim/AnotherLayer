//! Resources owned by one synchronous M2 submission, including partial setup.
use super::oracle_texture::Texture;
use super::*;
use crate::oracle::{
    build_oracle_gradient_triangle, build_oracle_textured_quad, CommandOp, CullMode,
    OracleTextureHandle, ResourceState, ViewportRect, WindingOrder,
};

// Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkResult.html
const VK_ERROR_DEVICE_LOST: VkResult = -4;
const FRAME_BYTES: u64 = ORACLE_TARGET_SIZE as u64 * ORACLE_TARGET_SIZE as u64 * 4;
const DRAW_TIMEOUT_NS: u64 = 10_000_000_000;

#[derive(Default, Clone, Copy)]
pub(super) struct OracleStats {
    upload_bytes: u64,
}

impl OracleStats {
    fn stage(&mut self, size: u64) {
        self.upload_bytes += size;
    }

    pub(super) fn record(self, rec: &FlightRecorder, wall_us: u64) {
        if self.upload_bytes != 0 {
            rec.record_dma_transfer(self.upload_bytes, 0, false);
        }
        let frame_ms = (wall_us as f64 / 1000.0).max(0.05);
        // M2 measures host latency including the fence wait. Zero means no GPU timestamp.
        rec.record_frame_sample(frame_ms, wall_us, 0, 1, 0);
    }
}

#[derive(Default)]
pub(super) struct OracleDraw {
    stats: OracleStats,
    buffers: Vec<(VkBuffer, VkDeviceMemory)>,
    images: Vec<(VkImage, VkDeviceMemory)>,
    views: Vec<VkImageView>,
    pub(super) texture: Option<Texture>,
    shaders: Vec<VkShaderModule>,
    pub(super) layout: VkPipelineLayout,
    pub(super) pipeline: VkPipeline,
    cmd: VkCommandBuffer,
    pending: VkFence,
}

pub(super) fn check(op: &str, result: VkResult) -> Result<(), AlError> {
    if result == VK_SUCCESS {
        Ok(())
    } else {
        Err(AlError::new(
            ErrorKind::BackendFailure,
            "rhi::vulkan",
            format!("{op} failed: {result}"),
        ))
    }
}

impl OracleDraw {
    pub(super) fn image(
        &mut self,
        dev: &VulkanDevice,
        side: u32,
        usage: VkFlags,
    ) -> Result<VkImage, AlError> {
        let pair = dev.create_image_2d_with_memory(side, side, usage)?;
        self.images.push(pair);
        Ok(pair.0)
    }

    pub(super) fn view(
        &mut self,
        dev: &VulkanDevice,
        image: VkImage,
    ) -> Result<VkImageView, AlError> {
        let info = VkImageViewCreateInfo {
            s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            image,
            view_type: VK_IMAGE_VIEW_TYPE_2D,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            components: [0; 4],
            subresource_range: VkImageSubresourceRange {
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
        };
        let mut view = VK_NULL_HANDLE;
        // SAFETY: single-mip RGBA8 image from image(), owned until after view destruction.
        check("vkCreateImageView", unsafe {
            (dev.device_fns.create_image_view)(dev.device, &info, ptr::null(), &mut view)
        })?;
        self.views.push(view);
        Ok(view)
    }

    pub(super) fn buffer(
        &mut self,
        dev: &VulkanDevice,
        bytes: u64,
        usage: VkFlags,
        flags: VkFlags,
    ) -> Result<(VkBuffer, VkDeviceMemory), AlError> {
        let pair = dev.create_buffer_with_memory(bytes, usage, flags, flags)?;
        self.buffers.push(pair);
        Ok(pair)
    }

    pub(super) fn upload(&mut self, dev: &VulkanDevice, bytes: &[u8]) -> Result<VkBuffer, AlError> {
        let size = bytes.len() as u64;
        let (buffer, memory) = self.buffer(
            dev,
            size,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let mut ptr = ptr::null_mut();
        // SAFETY: a private coherent mapping sized to this slice, before queue submission.
        unsafe {
            check(
                "vkMapMemory(upload)",
                (dev.device_fns.map_memory)(dev.device, memory, 0, size, 0, &mut ptr),
            )?;
            if !ptr.is_null() {
                ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast(), bytes.len());
            }
            (dev.device_fns.unmap_memory)(dev.device, memory);
        }
        if ptr.is_null() {
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                "null upload mapping",
            ));
        }
        // Each M2 staging slice is copied in full. Publish only after successful readback.
        self.stats.stage(size);
        Ok(buffer)
    }

    pub(super) fn shader(
        &mut self,
        dev: &VulkanDevice,
        words: &[u32],
    ) -> Result<VkShaderModule, AlError> {
        let info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: std::mem::size_of_val(words),
            p_code: words.as_ptr(),
        };
        let mut shader = VK_NULL_HANDLE;
        // SAFETY: aligned SPIR-V generated by this backend remains live for creation.
        check("vkCreateShaderModule", unsafe {
            (dev.device_fns.create_shader_module)(dev.device, &info, ptr::null(), &mut shader)
        })?;
        self.shaders.push(shader);
        Ok(shader)
    }

    pub(super) fn begin(&mut self, dev: &VulkanDevice) -> Result<VkCommandBuffer, AlError> {
        self.cmd = dev.alloc_and_begin_cmd()?;
        Ok(self.cmd)
    }

    pub(super) fn readback(
        &mut self,
        dev: &VulkanDevice,
        image: VkImage,
        allocator: &mut GpuResourceAllocator,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, AlError> {
        // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkMemoryPropertyFlagBits.html
        let cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        let (buffer, memory) = dev.create_buffer_with_memory(
            FRAME_BYTES,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            cached | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            cached,
        )?;
        self.buffers.push((buffer, memory));
        let copy = copy_region(ORACLE_TARGET_SIZE);
        let to_host = VkBufferMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_HOST_READ_BIT,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            buffer,
            offset: 0,
            size: VK_WHOLE_SIZE,
        };
        // SAFETY: recording on the graphics queue after the render target was
        // transitioned to TRANSFER_SRC. The copy fills exactly FRAME_BYTES.
        unsafe {
            (dev.device_fns.cmd_copy_image_to_buffer)(
                self.cmd,
                image,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                buffer,
                1,
                &copy,
            );
            (dev.device_fns.cmd_pipeline_barrier)(
                self.cmd,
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
        with_readback_budget(allocator, recorder, || {
            self.pending = dev.submit_with_fence(self.cmd)?;
            // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/vkWaitForFences.html
            // SAFETY: pending refers to the fence from this command's submission.
            let result = unsafe {
                (dev.device_fns.wait_for_fences)(
                    dev.device,
                    1,
                    &self.pending,
                    VK_TRUE,
                    DRAW_TIMEOUT_NS,
                )
            };
            if result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST {
                self.retire_fence(dev);
            }
            check("vkWaitForFences(oracle)", result)?;

            let mut ptr = ptr::null_mut();
            // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkStructureType.html
            const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: u32 = 6;
            // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkMappedMemoryRange.html
            // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/vkInvalidateMappedMemoryRanges.html
            // Map the whole dedicated allocation so the invalidate range ends at
            // the allocation boundary even for a non-coherent atom larger than a frame.
            let range = VkMappedMemoryRange {
                s_type: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                p_next: ptr::null(),
                memory,
                offset: 0,
                size: VK_WHOLE_SIZE,
            };
            // SAFETY: transfer-to-host barrier and fence completed. No CPU writes.
            // Invalidation is redundant on coherent memory. Only the copied pixels
            // are read, and the mapping is released even on invalidation failure.
            unsafe {
                check(
                    "vkMapMemory(readback)",
                    (dev.device_fns.map_memory)(dev.device, memory, 0, VK_WHOLE_SIZE, 0, &mut ptr),
                )?;
                let ready = check(
                    "vkInvalidateMappedMemoryRanges",
                    (dev.device_fns.invalidate_mapped_memory_ranges)(dev.device, 1, &range),
                );
                let bytes = if let Err(err) = ready {
                    Err(err)
                } else if ptr.is_null() {
                    Err(AlError::new(
                        ErrorKind::BackendFailure,
                        "rhi::vulkan",
                        "null readback mapping",
                    ))
                } else {
                    Ok(std::slice::from_raw_parts(ptr.cast::<u8>(), FRAME_BYTES as usize).to_vec())
                };
                (dev.device_fns.unmap_memory)(dev.device, memory);
                bytes
            }
        })
    }

    fn retire_fence(&mut self, dev: &VulkanDevice) {
        // Spec: https://docs.vulkan.org/spec/latest/chapters/devsandqueues.html#devsandqueues-lost-device
        // SAFETY: only called on completion or device loss (equivalent for retirement).
        unsafe { (dev.device_fns.destroy_fence)(dev.device, self.pending, ptr::null()) };
        self.pending = VK_NULL_HANDLE;
    }

    pub(super) fn finish(self, dev: &mut VulkanDevice) -> OracleStats {
        let stats = self.stats;
        if self.pending != VK_NULL_HANDLE {
            dev.pending_draw = Some(self);
        } else {
            self.destroy(dev);
        }
        stats
    }

    fn destroy(self, dev: &VulkanDevice) {
        let f = &dev.device_fns;
        let d = dev.device;
        // SAFETY: no pending submission uses these objects. Only successfully
        // created handles are registered. Null pipeline/layout are legal.
        unsafe {
            if !self.cmd.is_null() {
                (f.free_command_buffers)(d, dev.command_pool, 1, &self.cmd);
            }
            (f.destroy_pipeline)(d, self.pipeline, ptr::null());
            (f.destroy_pipeline_layout)(d, self.layout, ptr::null());
            if let Some(texture) = self.texture {
                texture.destroy(d);
            }
            for shader in self.shaders {
                (f.destroy_shader_module)(d, shader, ptr::null());
            }
            for view in self.views {
                (f.destroy_image_view)(d, view, ptr::null());
            }
            for (image, memory) in self.images {
                (f.destroy_image)(d, image, ptr::null());
                (f.free_memory)(d, memory, ptr::null());
            }
            for (buffer, memory) in self.buffers {
                (f.destroy_buffer)(d, buffer, ptr::null());
                (f.free_memory)(d, memory, ptr::null());
            }
        }
    }
}

impl VulkanDevice {
    // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/vkQueueSubmit.html
    // The draw retains the submitted fence until its bounded wait confirms retirement.
    fn submit_with_fence(&self, cmd: VkCommandBuffer) -> Result<VkFence, AlError> {
        // SAFETY: cmd is recording outside rendering and belongs to this queue family.
        let res = unsafe { (self.device_fns.end_command_buffer)(cmd) };
        check("vkEndCommandBuffer(oracle)", res)?;
        let fence_info = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = VK_NULL_HANDLE;
        // SAFETY: valid unsignaled fence description and writable output.
        let res = unsafe {
            (self.device_fns.create_fence)(self.device, &fence_info, ptr::null(), &mut fence)
        };
        check("vkCreateFence(oracle)", res)?;

        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        // SAFETY: one executable buffer, an unused fence and serialized queue access.
        let sub_res =
            unsafe { (self.device_fns.queue_submit)(self.graphics_queue, 1, &submit, fence) };
        if sub_res != VK_SUCCESS {
            // SAFETY: submission failed, so the fence is not in use.
            unsafe { (self.device_fns.destroy_fence)(self.device, fence, ptr::null()) };
            return Err(AlError::new(
                ErrorKind::BackendFailure,
                "rhi::vulkan",
                format!("vkQueueSubmit failed: {sub_res}"),
            ));
        }
        Ok(fence)
    }

    pub(super) fn retire_pending_draw(&mut self) -> Result<(), AlError> {
        if let Some(mut draw) = self.pending_draw.take() {
            // SAFETY: this fence and all submitted resources were retained on timeout.
            let result = unsafe {
                (self.device_fns.wait_for_fences)(self.device, 1, &draw.pending, VK_TRUE, 0)
            };
            if result != VK_SUCCESS && result != VK_ERROR_DEVICE_LOST {
                self.pending_draw = Some(draw);
                return check("oracle still pending", result);
            }
            draw.retire_fence(self);
            draw.destroy(self);
        }
        Ok(())
    }
}

// Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkBufferImageCopy.html
// Zero pitches specify tightly packed texel rows for upload and readback.
pub(super) fn copy_region(side: u32) -> VkBufferImageCopy {
    VkBufferImageCopy {
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: VkImageSubresourceLayers {
            aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        image_offset: [0, 0, 0],
        image_extent: [side, side, 1],
    }
}

// The allocator's accounting handles are independent of the Vulkan objects.
// Release them after each attempt, including cap, submit and mapping failures.
fn with_readback_budget(
    allocator: &mut GpuResourceAllocator,
    recorder: Option<&FlightRecorder>,
    submit: impl FnOnce() -> Result<Vec<u8>, AlError>,
) -> Result<Vec<u8>, AlError> {
    let src = allocator.alloc_placed(
        TelemetryMemoryClass::DeviceLocal,
        FRAME_BYTES,
        64 * 1024,
        recorder,
    )?;
    let charge = allocator
        .alloc_readback_buffer(FRAME_BYTES, recorder)
        .and_then(|dst| {
            let result = allocator
                .submit_readback(&src, &dst, FRAME_BYTES, recorder)
                .and_then(|_| submit());
            allocator.free_dma_buffer(dst.id, recorder)?;
            result
        });
    allocator.release_placed(src.id, 1, recorder)?;
    charge
}

// Spec: https://docs.vulkan.org/refpages/latest/refpages/source/VkVertexInputAttributeDescription.html
// vec2 and vec4 fetched at byte offsets 0 and 8 with stride 24.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GpuVertex {
    pos_ndc: [f32; 2],
    varying: [f32; 4],
}

impl GpuVertex {
    fn new(pos: [f32; 2], varying: [f32; 4]) -> Self {
        Self {
            pos_ndc: pos.map(|v| 2.0 * v / ORACLE_TARGET_SIZE as f32 - 1.0),
            varying,
        }
    }
}

pub(super) struct Geometry {
    pub clear: [f32; 4],
    pub scissor: VkRect2D,
    pub vertices: [GpuVertex; 6],
}

impl Geometry {
    // Spec: https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdBindIndexBuffer.html
    // Memory is bound at zero. The six vertices end on a UINT16 boundary.
    pub(super) const INDEX_OFFSET: usize = size_of::<[GpuVertex; 6]>();

    const BYTES: usize = Self::INDEX_OFFSET + size_of::<[u16; 6]>();

    pub(super) fn packed(&self) -> [u8; Self::BYTES] {
        const _: () = assert!(size_of::<GpuVertex>() == 24);
        const _: () = assert!(Geometry::INDEX_OFFSET % size_of::<u16>() == 0);
        let mut bytes = [0; Self::BYTES];
        let (vertices, indices) = bytes.split_at_mut(Self::INDEX_OFFSET);
        for (dst, v) in vertices.chunks_exact_mut(24).zip(self.vertices) {
            let values = v.pos_ndc.into_iter().chain(v.varying);
            for (field, value) in dst.chunks_exact_mut(4).zip(values) {
                field.copy_from_slice(&value.to_ne_bytes());
            }
        }
        for (dst, i) in indices.chunks_exact_mut(2).zip(0_u16..6) {
            dst.copy_from_slice(&i.to_ne_bytes());
        }
        bytes
    }
}

// Expand the two canonical triangles in index order. Reject unsupported
// scene changes instead of silently drawing obsolete hard-coded values.
pub(super) fn geometry(texture: Option<VkImage>) -> Result<Geometry, AlError> {
    let list = match texture {
        Some(image) => build_oracle_textured_quad(OracleTextureHandle(image)),
        None => build_oracle_gradient_triangle(),
    };
    let invalid = || AlError::invalid_input("rhi::vulkan", "unsupported oracle geometry");
    let [CommandOp::ClearColor { rgba }, CommandOp::SetPipeline { pipeline }, first, second] =
        list.ops.as_slice()
    else {
        return Err(invalid());
    };
    let viewport = ViewportRect {
        x: 0,
        y: 0,
        width: ORACLE_TARGET_SIZE,
        height: ORACLE_TARGET_SIZE,
    };
    let cull_mode = if texture.is_some() {
        CullMode::None
    } else {
        CullMode::Back
    };
    if pipeline.viewport != viewport
        || pipeline.front_face != WindingOrder::CounterClockwise
        || pipeline.cull_mode != cull_mode
    {
        return Err(invalid());
    }
    let clip = pipeline.scissor.ok_or_else(invalid)?;
    let mut vertices = [GpuVertex::new([0.0; 2], [0.0; 4]); 6];
    if let Some(image) = texture {
        let CommandOp::Barrier {
            resource_id,
            before: ResourceState::CopyDest,
            after: ResourceState::ShaderResource,
        } = first
        else {
            return Err(invalid());
        };
        let CommandOp::DrawTexturedQuad {
            rect,
            texture,
            uv_min,
            uv_max,
            tint,
        } = second
        else {
            return Err(invalid());
        };
        if *resource_id != image || texture.0 != image || *tint != [1.0; 4] {
            return Err(invalid());
        }
        let x = [rect.x, rect.x + rect.width];
        let y = [rect.y, rect.y + rect.height];
        let u = [uv_min[0], uv_max[0]];
        let v = [uv_min[1], uv_max[1]];
        // The triangle vertex shader passes location 1 through unchanged.
        // For this scene the first two lanes carry normalized UVs.
        vertices = [(0, 0), (0, 1), (1, 0), (1, 0), (0, 1), (1, 1)]
            .map(|(i, j)| GpuVertex::new([x[i] as f32, y[j] as f32], [u[i], v[j], 0.0, 1.0]));
    } else {
        for (op, triangle) in [first, second]
            .into_iter()
            .zip(vertices.chunks_exact_mut(3))
        {
            let CommandOp::DrawIndexedTriangle {
                vertices: source,
                indices,
            } = op
            else {
                return Err(invalid());
            };
            for (out, &index) in triangle.iter_mut().zip(indices) {
                let v = source.get(index as usize).ok_or_else(invalid)?;
                *out = GpuVertex::new(v.position_px, v.color_rgba8.map(|b| f32::from(b) / 255.0));
            }
        }
    }
    Ok(Geometry {
        clear: *rgba,
        scissor: VkRect2D {
            offset: [clip.x as i32, clip.y as i32],
            extent: [clip.width, clip.height],
        },
        vertices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocator::AllocatorConfig;

    #[test]
    fn m2_records_clear_triangle_and_quad_uploads_and_host_latency() {
        use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};

        let rec = FlightRecorder::new(ProvenanceMetadata::new(
            "m2-oracle-unit",
            "AnotherLayer",
            "local",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ));
        let mut total = 0;
        for (frame, expected) in [(0, 0), (1, 156), (2, 1180)] {
            let mut stats = OracleStats::default();
            if frame != 0 {
                let scene = geometry((frame == 2).then_some(42)).unwrap();
                stats.stage(scene.packed().len() as u64);
                if frame == 2 {
                    stats.stage(crate::oracle::oracle_quad_texels().len() as u64);
                }
            }
            stats.record(&rec, 1250);
            total += expected;
            let snap = rec.snapshot(0);
            assert_eq!(snap.memory.dma_upload_bytes, total);
            assert_eq!(snap.memory.dma_readback_bytes, 0);
            assert_eq!(snap.rhi.frame_count, frame + 1);
            assert_eq!(snap.rhi.command_submissions, frame + 1);
            assert_eq!(snap.rhi.mean_ms, 1.25);
            assert_eq!(snap.rhi.cpu_time_us, 1250 * (frame + 1));
            assert_eq!(snap.rhi.gpu_time_us, 0);
        }
    }

    #[test]
    fn packed_geometry_preserves_vertex_attributes_and_index_order() {
        assert_eq!(Geometry::INDEX_OFFSET, 144);
        for texture in [None, Some(42)] {
            let scene = geometry(texture).unwrap();
            let packed = scene.packed();
            let (vertices, indices) = packed.split_at(Geometry::INDEX_OFFSET);
            for (record, vertex) in vertices.chunks_exact(24).zip(scene.vertices) {
                assert_eq!(record[..8], vertex.pos_ndc.map(f32::to_ne_bytes).concat());
                assert_eq!(record[8..], vertex.varying.map(f32::to_ne_bytes).concat());
            }
            let expected = [0u16, 1, 2, 3, 4, 5].map(u16::to_ne_bytes);
            assert_eq!(indices, expected.concat());
        }
    }

    #[test]
    fn quad_maps_normalized_uv_to_the_scissored_rectangle() {
        let scene = geometry(Some(42)).unwrap();
        assert_eq!(scene.scissor.offset, [8, 8]);
        assert_eq!(scene.scissor.extent, [48, 48]);
        for v in scene.vertices {
            for axis in 0..2 {
                let t = v.varying[axis];
                assert!(t == 0.0 || t == 1.0);
                assert_eq!(v.pos_ndc[axis], t * 1.5 - 0.75);
            }
        }
    }

    #[test]
    fn gradient_preserves_screen_space_winding_and_scissor() {
        let scene = geometry(None).unwrap();
        assert_eq!(scene.scissor.offset, [4, 4]);
        assert_eq!(scene.scissor.extent, [56, 56]);
        let v = scene.vertices;
        assert_eq!(v[0].pos_ndc, [0.0, -0.8125]);
        assert_eq!(v[1].pos_ndc, [-0.75, 0.8125]);
        assert_eq!(v[2].pos_ndc, [0.75, 0.8125]);
        assert_eq!(v[3].varying, [1.0; 4]);
    }

    #[test]
    fn readback_charges_one_tight_frame_and_rejects_excess_before_submit() {
        let mut alloc = GpuResourceAllocator::new(AllocatorConfig {
            per_frame_readback_cap_bytes: FRAME_BYTES,
            ..AllocatorConfig::default()
        });
        let copy = copy_region(ORACLE_TARGET_SIZE);
        assert_eq!(copy.image_extent, [64, 64, 1]);
        assert_eq!((copy.buffer_row_length, copy.buffer_image_height), (0, 0));
        with_readback_budget(&mut alloc, None, || Ok(Vec::new())).unwrap();
        assert_eq!(alloc.frame_readback_bytes(), 64 * 64 * 4);
        let err =
            with_readback_budget(&mut alloc, None, || panic!("submitted over budget")).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::BudgetExhausted);
        assert_eq!(alloc.readback_cap_hits(), 1);
    }
}
