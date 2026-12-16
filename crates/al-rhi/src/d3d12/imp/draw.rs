//! Shared offscreen target, submission and readback for the D3D12 oracles.
//! Ordinals count inherited methods before each interface's own declarations.
// Spec: https://learn.microsoft.com/en-us/dotnet/standard/native-interop/qualify-net-types-for-interoperation#define-com-interfaces-in-net
// Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3425-L3577

use super::super::OracleFence;
use super::*;
use crate::oracle::{
    build_oracle_clear_color, build_oracle_gradient_triangle, CommandList, CommandOp,
};
use std::time::Duration;

mod graphics;
mod pso;
mod shader;
mod texture;

fn failure(message: impl Into<String>) -> AlError {
    AlError::new(ErrorKind::BackendFailure, "rhi::d3d12", message)
}

fn check(hr: Hresult, call: &str) -> Result<(), AlError> {
    if hr != S_OK {
        return Err(failure(format!("{call} failed: 0x{hr:08x}")));
    }
    Ok(())
}

/// Owns successful creation results through completion, including descriptor heaps.
#[derive(Default)]
struct Objects(Vec<*mut ComObj>);

impl Drop for Objects {
    fn drop(&mut self) {
        for obj in self.0.drain(..).rev() {
            // SAFETY: Each element represents one owned COM reference from create().
            unsafe { com_release(obj) };
        }
    }
}

impl Objects {
    fn create(
        &mut self,
        call: &str,
        create: impl FnOnce(*mut *mut ComObj) -> Hresult,
    ) -> Result<*mut ComObj, AlError> {
        let mut object = ptr::null_mut();
        check(create(&mut object), call)?;
        if object.is_null() {
            return Err(failure(format!("{call} returned a null object")));
        }
        self.0.push(object);
        Ok(object)
    }

    fn resource(
        &mut self,
        device: *mut ComObj,
        heap: u32,
        desc: &D3d12ResourceDesc,
        state: u32,
    ) -> Result<*mut ComObj, AlError> {
        let props = D3d12HeapProperties {
            kind: heap,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-createcommittedresource
        // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L4049-L4171
        self.create("CreateCommittedResource", |out| {
            // SAFETY: Live ID3D12Device, synchronous input descriptors, valid resource IID and storage.
            unsafe {
                let create: unsafe extern "system" fn(
                    *mut ComObj,
                    *const D3d12HeapProperties,
                    u32,
                    *const D3d12ResourceDesc,
                    u32,
                    *const c_void,
                    *const Guid,
                    *mut *mut ComObj,
                ) -> Hresult = vtbl_slot(device, 27);
                create(
                    device,
                    &props,
                    0,
                    desc,
                    state,
                    ptr::null(),
                    &IID_ID3D12RESOURCE,
                    out,
                )
            }
        })
    }

    fn descriptor(
        &mut self,
        device: *mut ComObj,
        kind: u32,
        flags: u32,
    ) -> Result<(*mut ComObj, D3d12CpuDescriptorHandle), AlError> {
        let desc = D3d12DescriptorHeapDesc {
            kind,
            num_descriptors: 1,
            flags,
            node_mask: 0,
        };
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-createdescriptorheap
        // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L4049-L4098
        let heap = self.create("CreateDescriptorHeap", |out| {
            // SAFETY: The device and descriptor live through this call. The heap is retained.
            unsafe {
                let create: unsafe extern "system" fn(
                    *mut ComObj,
                    *const D3d12DescriptorHeapDesc,
                    *const Guid,
                    *mut *mut ComObj,
                ) -> Hresult = vtbl_slot(device, 14);
                create(device, &desc, &IID_ID3D12DESCRIPTORHEAP, out)
            }
        })?;
        let mut handle = D3d12CpuDescriptorHandle { ptr: 0 };
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12descriptorheap-getcpudescriptorhandleforheapstart
        // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3543-L3550
        // Spec: https://learn.microsoft.com/en-us/windows/win32/midl/-cstruct-out
        // SAFETY: Win64 COM struct return uses hidden result storage after 'this'.
        unsafe {
            let start: unsafe extern "system" fn(
                *mut ComObj,
                *mut D3d12CpuDescriptorHandle,
            ) -> *mut D3d12CpuDescriptorHandle = vtbl_slot(heap, 9);
            start(heap, &mut handle);
        }
        if handle.ptr == 0 {
            return Err(failure("Null CPU descriptor"));
        }
        Ok((heap, handle))
    }

    fn direct_list(&mut self, device: *mut ComObj) -> Result<*mut ComObj, AlError> {
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-createcommandallocator
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-createcommandlist
        // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L4049-L4087
        let alloc = self.create("CreateCommandAllocator", |out| {
            // SAFETY: Live device with a direct queue and matching allocator IID.
            unsafe {
                let create: unsafe extern "system" fn(
                    *mut ComObj,
                    u32,
                    *const Guid,
                    *mut *mut ComObj,
                ) -> Hresult = vtbl_slot(device, 9);
                create(
                    device,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &IID_ID3D12COMMANDALLOCATOR,
                    out,
                )
            }
        })?;
        self.create("CreateCommandList", |out| {
            // SAFETY: Fresh matching allocator retained until the submitted list retires.
            unsafe {
                let create: unsafe extern "system" fn(
                    *mut ComObj,
                    u32,
                    u32,
                    *mut ComObj,
                    *mut ComObj,
                    *const Guid,
                    *mut *mut ComObj,
                ) -> Hresult = vtbl_slot(device, 12);
                create(
                    device,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc,
                    ptr::null_mut(),
                    &IID_ID3D12GRAPHICSCOMMANDLIST,
                    out,
                )
            }
        })
    }
}

pub(super) struct Submission {
    status: OracleFence,
    fence: *mut ComObj,
    _objects: Objects,
}

impl Submission {
    fn completed(&self) -> u64 {
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12fence-getcompletedvalue
        // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3509-L3515
        // SAFETY: This submission owns a non-null ID3D12Fence through _objects.
        unsafe {
            let value: unsafe extern "system" fn(*mut ComObj) -> u64 = vtbl_slot(self.fence, 8);
            value(self.fence)
        }
    }

    fn poll(&mut self) -> OracleFence {
        let value = self.completed();
        self.status.observe(value)
    }

    pub(super) fn retired(&mut self) -> bool {
        // Device removal (UINT64_MAX) ends GPU access too, but never allows a read.
        matches!(self.poll(), OracleFence::Complete | OracleFence::Removed)
    }
}

fn texture_desc(size: u32, flags: u32) -> D3d12ResourceDesc {
    D3d12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: size.into(),
        height: size,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags,
    }
}

fn buffer_desc(bytes: u64) -> D3d12ResourceDesc {
    D3d12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: bytes,
        format: DXGI_FORMAT_UNKNOWN,
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..texture_desc(1, 0)
    }
}

fn transition(list: *mut ComObj, resource: *mut ComObj, before: u32, after: u32) {
    let barrier = D3d12ResourceBarrier {
        kind: 0,
        flags: 0,
        transition: D3d12ResourceTransitionBarrier {
            p_resource: resource,
            subresource: u32::MAX,
            state_before: before,
            state_after: after,
        },
    };
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-resourcebarrier
    // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3573-L3676
    // SAFETY: Open direct list and retained single-subresource texture in the stated initial state.
    unsafe {
        let record: unsafe extern "system" fn(*mut ComObj, u32, *const D3d12ResourceBarrier) =
            vtbl_slot(list, 26);
        record(list, 1, &barrier);
    }
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_subresource_footprint
fn pitch(size: u32) -> u32 {
    (size * 4).div_ceil(256) * 256
}

fn footprint(buffer: *mut ComObj, size: u32) -> D3d12TextureCopyLocation {
    D3d12TextureCopyLocation {
        p_resource: buffer,
        kind: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyUnion {
            placed_footprint: D3d12PlacedSubresourceFootprint {
                offset: 0,
                footprint: D3d12SubresourceFootprint {
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    width: size,
                    height: size,
                    depth: 1,
                    row_pitch: pitch(size),
                },
            },
        },
    }
}

fn subresource(texture: *mut ComObj) -> D3d12TextureCopyLocation {
    D3d12TextureCopyLocation {
        p_resource: texture,
        kind: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyUnion {
            subresource_index: 0,
        },
    }
}

fn copy(list: *mut ComObj, dst: D3d12TextureCopyLocation, src: D3d12TextureCopyLocation) {
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-copytextureregion
    // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3573-L3623
    // SAFETY: Matching RGBA8 dimensions and retained copy resources. Null box copies all texels.
    unsafe {
        let record: unsafe extern "system" fn(
            *mut ComObj,
            *const D3d12TextureCopyLocation,
            u32,
            u32,
            u32,
            *const D3d12TextureCopyLocation,
            *const c_void,
        ) = vtbl_slot(list, 16);
        record(list, &dst, 0, 0, 0, &src, ptr::null());
    }
}

fn readback(buffer: *mut ComObj, size: u32) -> Result<Vec<u8>, AlError> {
    let bytes = (pitch(size) * size) as usize;
    let range = D3d12Range {
        begin: 0,
        end: bytes,
    };
    let mut mapped = ptr::null_mut();
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12resource-map
    // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12resource-unmap
    // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3467-L3476
    // SAFETY: Queue completion precedes mapping. The dedicated READBACK buffer spans
    // exactly this range. No borrowed data escapes the matching unmap.
    unsafe {
        let map: unsafe extern "system" fn(
            *mut ComObj,
            u32,
            *const D3d12Range,
            *mut *mut c_void,
        ) -> Hresult = vtbl_slot(buffer, 8);
        let unmap: unsafe extern "system" fn(*mut ComObj, u32, *const D3d12Range) =
            vtbl_slot(buffer, 9);
        check(map(buffer, 0, &range, &mut mapped), "Map(READBACK)")?;
        let pixels = if mapped.is_null() {
            None
        } else {
            super::super::unpack_rgba8(
                std::slice::from_raw_parts(mapped.cast::<u8>(), bytes),
                size as usize,
                size as usize,
                pitch(size) as usize,
            )
        };
        unmap(buffer, 0, &D3d12Range { begin: 0, end: 0 });
        pixels.ok_or_else(|| failure("Invalid READBACK mapping or row pitch"))
    }
}

impl D3D12Device {
    fn submit(&mut self, mut objects: Objects, list: *mut ComObj) -> Result<Submission, AlError> {
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-createfence
        // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L4049-L4223
        let fence = objects.create("CreateFence", |out| {
            // SAFETY: Live device, matching fence IID and writable output pointer.
            unsafe {
                let create: unsafe extern "system" fn(
                    *mut ComObj,
                    u64,
                    u32,
                    *const Guid,
                    *mut *mut ComObj,
                ) -> Hresult = vtbl_slot(self.device, 36);
                create(self.device, 0, 0, &IID_ID3D12FENCE, out)
            }
        })?;
        let queue = self.direct_queue;
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12commandqueue-executecommandlists
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12commandqueue-signal
        // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3946-L3980
        let pending = self.pending.insert(Submission {
            status: OracleFence::Unsignaled,
            fence,
            _objects: objects,
        });
        // SAFETY: One closed direct list. Even if Signal fails, pending retains every
        // reference used by the GPU. New submissions are blocked while pending.
        unsafe {
            let execute: unsafe extern "system" fn(*mut ComObj, u32, *const *mut ComObj) =
                vtbl_slot(queue, 10);
            let signal: unsafe extern "system" fn(*mut ComObj, *mut ComObj, u64) -> Hresult =
                vtbl_slot(queue, 14);
            execute(queue, 1, &list);
            check(signal(queue, fence, 1), "CommandQueue::Signal")?;
        }
        pending.status = OracleFence::Queued;
        let start = Instant::now();
        loop {
            match pending.poll() {
                OracleFence::Complete => {
                    return Ok(self.pending.take().expect("completed submission"))
                }
                OracleFence::Removed => return Err(failure("Device removed during oracle draw")),
                _ if start.elapsed() >= Duration::from_secs(10) => {
                    return Err(failure("Timed out waiting for D3D12 oracle fence"))
                }
                _ => std::thread::sleep(Duration::from_millis(1)),
            }
        }
    }

    pub fn execute_oracle_clear_color(
        &mut self,
        allocator: &mut GpuResourceAllocator,
        recorder: Option<&FlightRecorder>,
    ) -> Result<OracleFrameOutput, AlError> {
        self.oracle(allocator, recorder, build_oracle_clear_color(), 0)
    }

    /// Records both the front and back triangles in a single hardware draw.
    pub fn execute_oracle_gradient_triangle(
        &mut self,
        allocator: &mut GpuResourceAllocator,
        recorder: Option<&FlightRecorder>,
    ) -> Result<OracleFrameOutput, AlError> {
        self.oracle(allocator, recorder, build_oracle_gradient_triangle(), 1)
    }

    /// Uploads the shared RGBA8 fixture and samples it through a shader-visible SRV.
    pub fn execute_oracle_textured_quad(
        &mut self,
        allocator: &mut GpuResourceAllocator,
        recorder: Option<&FlightRecorder>,
    ) -> Result<OracleFrameOutput, AlError> {
        let commands = crate::oracle::build_oracle_textured_quad(texture::HANDLE);
        self.oracle(allocator, recorder, commands, 2)
    }

    fn oracle(
        &mut self,
        allocator: &mut GpuResourceAllocator,
        recorder: Option<&FlightRecorder>,
        commands: CommandList,
        frame_index: u64,
    ) -> Result<OracleFrameOutput, AlError> {
        if let Some(previous) = &mut self.pending {
            if previous.status == OracleFence::Queued {
                previous.poll();
            }
            match previous.status {
                // Release a late completion without reading the abandoned frame.
                OracleFence::Complete => self.pending = None,
                OracleFence::Queued => {
                    return Err(failure("Previous oracle submission still pending"))
                }
                OracleFence::Removed => return Err(failure("Device removed during oracle draw")),
                OracleFence::Unsignaled => {
                    return Err(failure("Previous oracle signal failed; recreate device"))
                }
            }
        }
        let start = Instant::now();
        let w = ORACLE_TARGET_SIZE;
        let h = w;
        let bytes = u64::from(pitch(w)) * u64::from(h);
        let mut objects = Objects::default();
        let device = self.device;
        let target = objects.resource(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            &texture_desc(w, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
            D3D12_RESOURCE_STATE_COMMON,
        )?;
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_heap_type
        let buffer = objects.resource(
            device,
            D3D12_HEAP_TYPE_READBACK,
            &buffer_desc(bytes),
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        let (_, rtv) = objects.descriptor(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 0)?;
        let list = objects.direct_list(device)?;
        transition(
            list,
            target,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let (clear_rgba, pipeline, draws) = match commands.ops.as_slice() {
            [CommandOp::SetPipeline { pipeline }, CommandOp::ClearColor { rgba }] => {
                (rgba, pipeline, &[][..])
            }
            [CommandOp::ClearColor { rgba }, CommandOp::SetPipeline { pipeline }, draws @ ..]
                if !draws.is_empty() =>
            {
                (rgba, pipeline, draws)
            }
            _ => return Err(failure("Unexpected oracle command sequence")),
        };
        let scene = &pipeline.label;
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-createrendertargetview
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-clearrendertargetview
        // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L4049-L4128
        // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3573-L3803
        // SAFETY: Typed single-mip texture supports a default RTV. Its heap and
        // resource stay alive through execution. Four floats cover the full clear.
        unsafe {
            let view: unsafe extern "system" fn(
                *mut ComObj,
                *mut ComObj,
                *const c_void,
                D3d12CpuDescriptorHandle,
            ) = vtbl_slot(device, 20);
            let clear: unsafe extern "system" fn(
                *mut ComObj,
                D3d12CpuDescriptorHandle,
                *const f32,
                u32,
                *const c_void,
            ) = vtbl_slot(list, 48);
            view(device, target, ptr::null(), rtv);
            clear(list, rtv, clear_rgba.as_ptr(), 0, ptr::null());
        }
        if !draws.is_empty() {
            graphics::record(&mut objects, device, list, rtv, pipeline, draws)?;
        }
        transition(
            list,
            target,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        copy(list, footprint(buffer, w), subresource(target));
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-close
        // Spec: https://github.com/microsoft/DirectX-Headers/blob/bd514ce9b0c3504610e27a5d51a2f9c31063c281/include/directx/d3d12.idl#L3573-L3577
        // SAFETY: List from direct_list is open and closed exactly once.
        unsafe {
            let close: unsafe extern "system" fn(*mut ComObj) -> Hresult = vtbl_slot(list, 9);
            check(close(list), "CommandList::Close")?;
        }

        // Bookkeeping handles are distinct from the committed D3D12 resources above.
        let placed = allocator.alloc_placed(
            TelemetryMemoryClass::DeviceLocal,
            bytes,
            64 * 1024,
            recorder,
        )?;
        let result = (|| {
            let staging = allocator.alloc_readback_buffer(bytes, recorder)?;
            let result = allocator
                .submit_readback(&placed, &staging, bytes, recorder)
                .and_then(|_| self.submit(objects, list))
                .and_then(|_submission| readback(buffer, w));
            allocator.free_dma_buffer(staging.id, recorder)?;
            result
        })();
        allocator.release_placed(placed.id, 1, recorder)?;
        let fb = result?;
        let hash = fnv1a_64(&fb);
        let hash_hex = format!("0x{hash:016x}");
        let sha_hex = sha256_hex(&fb);

        let textured = matches!(draws.first(), Some(CommandOp::Barrier { .. }));
        if let Some(rec) = recorder {
            if !draws.is_empty() {
                rec.record_pso_activity(1, 0, 1);
            }
            if textured {
                let side = u64::from(crate::oracle::ORACLE_TEXTURE_SIZE);
                rec.record_dma_transfer(side * side * 4, 0, false);
            }
            let wall_us = start.elapsed().as_micros().max(1) as u64;
            let frame_ms = (wall_us as f64 / 1000.0).max(0.05);
            // M2 measures host latency including the fence wait. Zero means no GPU timestamp.
            rec.record_frame_sample(frame_ms, wall_us, 0, 1, 0);
            rec.record_visual_hash(&format!("d3d12_{scene}"), frame_index, &hash_hex);
            let mut fields = BTreeMap::new();
            fields.insert(
                "backend".to_owned(),
                TelemetryValue::Str("d3d12".to_owned()),
            );
            fields.insert(
                "fnv1a_64_hex".to_owned(),
                TelemetryValue::Str(hash_hex.clone()),
            );
            fields.insert(
                "sha256_hex".to_owned(),
                TelemetryValue::Str(sha_hex.clone()),
            );
            rec.emit_event(
                SubsystemDomain::Rhi,
                "d3d12.oracle_frame",
                Some(wall_us),
                format!(
                    "Live D3D12 GPU `{scene}` (64x64) hash={hash_hex} sha256={}",
                    &sha_hex[..16]
                ),
                fields,
            );
        }

        Ok(OracleFrameOutput {
            scene: scene.clone(),
            frame_index,
            width: w,
            height: h,
            framebuffer_rgba8: fb,
            fnv1a_64: hash,
            fnv1a_64_hex: hash_hex,
            sha256_hex: sha_hex,
            draw_calls: u64::from(!draws.is_empty()),
            barriers: 2 + u64::from(textured),
        })
    }
}
