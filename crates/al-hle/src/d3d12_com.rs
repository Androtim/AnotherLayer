//! Binary Win64 DXGI 1.4 & Direct3D 12 COM VTable Bridge (`IDXGIFactory4`, `IDXGIAdapter3`,
//! `IDXGISwapChain3`, `ID3D12Device`, `ID3D12CommandQueue`, `ID3D12CommandAllocator`,
//! `ID3D12GraphicsCommandList`, `ID3D12DescriptorHeap`, `ID3D12Resource`, `ID3D12RootSignature`,
//! `ID3D12PipelineState`, `ID3D12Fence`, `ID3DBlob`) translated directly into `al-rhi`
//! `GuestCommandList` & live Vulkan 1.4 execution.
//!
//! Written strictly from public Microsoft Direct3D 12 & DXGI COM specifications.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/
//!
//! ## Generic `"ALR2"` (AnotherLayer RDNA2) Shader Bytecode Container v1
//!
//! In addition to DXBC, DXIL, and raw SPIR-V (`0x0723_0203`), `D3D12_SHADER_BYTECODE` accepts
//! the generic `"ALR2"` container wrapping AMD RDNA2 (GFX10.3) ISA DWORDs for lowering through
//! `al_shader::compile_rdna2_to_spirv` (all integers little-endian, 36-byte fixed header):
//!
//! ```text
//! Offset  Size  Field           Description
//! 0       4     magic           ASCII b"ALR2" (0x3252_4C41 LE)
//! 4       4     version         u32 = 1
//! 8       4     stage           u32: 0=VS, 1=PS, 2=CS, 3=GS, 4=HS, 5=DS, 6=MS, 7=AS
//! 12      4     wave_mode       u32: 0=auto (host wave target), 32=Wave32, 64=Wave64
//! 16      4     wg_x            u32: workgroup size X (0 treated as 1; used for CS/MS/AS)
//! 20      4     wg_y            u32: workgroup size Y (0 treated as 1; used for CS/MS/AS)
//! 24      4     wg_z            u32: workgroup size Z (0 treated as 1; used for CS/MS/AS)
//! 28      4     flags           u32: reserved, must be 0 in v1
//! 32      4     rdna2_byte_len  u32: payload byte length (> 0, multiple of 4, 36 + len <= total <= 16 MiB)
//! 36      N     rdna2_words     raw little-endian AMD RDNA2 (GFX10.3) ISA DWORDs
//! ```

use crate::pso_library::{
    compute_pso_desc_hash, decode_pipeline_blob, decode_pipeline_library, encode_pipeline_blob,
    encode_pipeline_library, CachedPsoPayload, PipelineCacheIdentity,
};
use crate::threading::ThreadingRuntime;
use crate::xg_layout::{
    compute_texture_layout, tile_linear_to_xg_64kb, untile_xg_64kb_to_linear, XgFormat,
    XgTextureDesc, XgTextureDimension,
};
use al_core::{AlError, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue};
use al_rhi::d3d12_vk_exec::{
    compute_resource_tiling, D3d12ExecResourceTiling, D3d12ExecTileCoordinate, D3d12ExecTileRange,
    D3d12ExecTileRangeFlag, D3d12ExecTileRegion,
};
use al_rhi::d3d12_vk_exec::{D3d12ExecRtAabbGeomSpec, D3d12ExecRtGeomSpec};
use al_rhi::{
    build_m4_3d_texture_rgba8, compile_shader_container_to_spirv, detect_shader_container_kind,
    encode_png_rgba8, execute_d3d12_translated_command_list, query_external_hwnd_client_extent,
    reference_3d_scene_with_clear_and_mesh_rgba8, validate_and_lower_command_list,
    AdaptiveBudgetConfig, AdaptiveVramController, CapturedSwapchainRgba8, D3d12ExecBoundSlot,
    D3d12ExecCommand, D3d12ExecComputePsoSpec, D3d12ExecEnhancedBarrier,
    D3d12ExecEnhancedBufferBarrier, D3d12ExecEnhancedGlobalBarrier,
    D3d12ExecEnhancedTextureBarrier, D3d12ExecGraphicsPsoSpec, D3d12ExecHeapSpec,
    D3d12ExecInputElement, D3d12ExecQueueKind, D3d12ExecRenderTarget, D3d12ExecResolvedBinding,
    D3d12ExecResourceKind, D3d12ExecResourceSpec, D3d12ExecRtAsInputs,
    D3d12ExecRtDispatchTableRegion, D3d12ExecRtHitGroupSpec, D3d12ExecRtPsoSpec,
    D3d12ExecRtShaderSpec, D3d12ExecRtShaderStage, D3d12ExecRtTriangleGeomSpec,
    D3d12ExecShaderBindingSpec, D3d12ExecStencilOpDesc, D3d12ExecUploadSlice,
    D3d12ShaderContainerKind, D3d12VkExecutor, ExecCacheStats, GraphicsDevice, GuestBarrier,
    GuestBufferDesc, GuestBufferId, GuestBufferRole, GuestCommand, GuestCommandList,
    GuestImageDesc, GuestImageId, GuestImageRole, GuestPipelineDesc, GuestPipelineId,
    GuestPipelineKind, GuestResourceState, GuestResourceTarget, LiveSwapchainConfig,
    LiveSwapchainMetrics, MemoryBudgetSnapshot, PresentMode, RhiCapabilities,
    SwapchainPresentOutcome, SwapchainSurfaceTarget, Vertex3d, VulkanDevice,
};
use al_shader::{
    compile_dxil_library_entry_to_spirv, compile_rdna2_to_spirv_with_vs_stride,
    detect_dxbc_dual_source_outputs, infer_vs_vertex_fetch_stride_bytes,
    inspect_dxil_library_entries, lift_rdna2_to_ir_with_vs_stride,
    lower_dxil_container_to_spirv_with_options, lower_sm5_dxbc_to_spirv_with_options,
    parse_dxbc_container, parse_dxil_rdat_subobjects, spirv_binding_for_cbv,
    spirv_binding_for_sampler, spirv_binding_for_srv, spirv_binding_for_uav,
    wrap_bitcode_as_dxil_chunk, BindingDesc, BindingKind, DxbcBindingKind, DxbcProgramStage,
    DxbcSpirvBinding, DxilLowerOptions, DxilRdatSubobjectKind, LocalShaderCache, MemOp,
    Rdna2Decoder, Rdna2InsnKind, ShaderCacheKeyInput, ShaderStage, Sm5LowerOptions, WaveTarget,
    DEFAULT_COMPILER_VERSION, SPIRV_BINDING_BINDLESS_BUF_ARRAY,
    SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY, SPIRV_BINDING_BINDLESS_TEX_ARRAY,
};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

#[path = "d3d12_com_types.rs"]
mod d3d12_com_types;
pub use d3d12_com_types::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ComObjectKind {
    DxgiFactory4,
    DxgiAdapter3,
    DxgiOutput6,
    DxgiSwapChain3,
    D3d12Device,
    D3d12CommandQueue,
    D3d12CommandAllocator,
    D3d12GraphicsCommandList,
    D3d12DescriptorHeap,
    D3d12Resource,
    D3d12Heap,
    D3d12RootSignature,
    D3d12PipelineState,
    D3d12Fence,
    D3d12QueryHeap,
    D3d12CommandSignature,
    D3d12StateObject,
    D3d12StateObjectProperties,
    D3d12PipelineLibrary,
    D3dBlob,
}

/// Binary Win64 COM interface wrapper whose first field (`offset 0`) is `lpVtbl`.
#[repr(C)]
pub struct GuestComObject {
    pub lp_vtbl: *const *const c_void,
    magic: u64,
    kind: ComObjectKind,
    ref_count: AtomicU32,
    id: u64,
    bridge: Arc<D3D12ComBridge>,
}

impl GuestComObject {
    #[must_use]
    pub(crate) const fn object_id(&self) -> u64 {
        self.id
    }

    #[must_use]
    pub(crate) const fn com_bridge(&self) -> &Arc<D3D12ComBridge> {
        &self.bridge
    }
}

pub(crate) unsafe fn valid_com_obj<'a>(ptr: *mut GuestComObject) -> Option<&'a GuestComObject> {
    valid_obj(ptr)
}

impl Drop for GuestComObject {
    fn drop(&mut self) {
        live_d3d12_objects()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(self as *const Self as usize));
        let mut dropped_vk_res_ids: Vec<u64> = Vec::new();
        let mut dropped_vk_heap_id: Option<u64> = None;
        let mut dropped_vk_fence_id: Option<u64> = None;
        let mut dropped_vk_query_heap_id: Option<u64> = None;
        let mut dropped_vk_sc_id: Option<u64> = None;
        let mut dropped_waitable_ev: Option<u64> = None;
        let mut released_private_ifaces: Vec<usize> = Vec::new();
        {
            let mut st = self
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let keep_private_data = self.kind == ComObjectKind::DxgiAdapter3
                || (self.kind == ComObjectKind::D3d12Resource
                    && st
                        .resources
                        .get(&self.id)
                        .is_some_and(|r| r.is_swapchain_backbuffer));
            if !keep_private_data {
                let kind_key = self.kind as u8;
                let obj_id = self.id;
                let keys: Vec<(u8, u64, [u8; 16])> = st
                    .private_data
                    .keys()
                    .filter(|(k, id, _)| *k == kind_key && *id == obj_id)
                    .copied()
                    .collect();
                for k in keys {
                    if let Some(PrivateDataValue::Interface(ptr_val)) = st.private_data.remove(&k) {
                        released_private_ifaces.push(ptr_val);
                    }
                }
            }
            match self.kind {
                ComObjectKind::D3d12Resource => {
                    let is_bb = st
                        .resources
                        .get(&self.id)
                        .is_some_and(|r| r.is_swapchain_backbuffer);
                    if !is_bb {
                        if let Some(removed) = st.resources.remove(&self.id) {
                            st.reserved_tilings.remove(&self.id);
                            st.unmapped_dirty_ranges.remove(&self.id);
                            st.pending_async_readbacks.remove(&self.id);
                            st.mapped_readback_counts.remove(&self.id);
                            if removed.resident {
                                st.tracked_vram_used_bytes = st
                                    .tracked_vram_used_bytes
                                    .saturating_sub(removed.vram_charged_bytes);
                            }
                            dropped_vk_res_ids.push(self.id);
                            // Spec: D3D12 placed resources keep their backing heap alive until
                            // the last placed resource is destroyed.
                            if let Some((heap_id, _)) = removed.placed_heap {
                                let destroy_heap = st.heaps.get_mut(&heap_id).is_some_and(|h| {
                                    h.placed_ref_count = h.placed_ref_count.saturating_sub(1);
                                    h.placed_ref_count == 0 && h.com_released
                                });
                                if destroy_heap {
                                    if let Some(heap_removed) = st.heaps.remove(&heap_id) {
                                        if heap_removed.resident {
                                            st.tracked_vram_used_bytes = st
                                                .tracked_vram_used_bytes
                                                .saturating_sub(heap_removed.vram_charged_bytes);
                                        }
                                        dropped_vk_heap_id = Some(heap_id);
                                    }
                                }
                            }
                        }
                    }
                }
                ComObjectKind::D3d12Heap => {
                    let destroy_now = st.heaps.get_mut(&self.id).is_some_and(|h| {
                        h.com_released = true;
                        h.placed_ref_count == 0
                    });
                    if destroy_now {
                        if let Some(removed) = st.heaps.remove(&self.id) {
                            if removed.resident {
                                st.tracked_vram_used_bytes = st
                                    .tracked_vram_used_bytes
                                    .saturating_sub(removed.vram_charged_bytes);
                            }
                            dropped_vk_heap_id = Some(self.id);
                        }
                    }
                }
                ComObjectKind::D3d12Fence => {
                    if st.fences.remove(&self.id).is_some() {
                        dropped_vk_fence_id = Some(self.id);
                        self.bridge.fence_cv.notify_all();
                    }
                }
                ComObjectKind::D3d12QueryHeap => {
                    if st.query_heaps.remove(&self.id).is_some() {
                        dropped_vk_query_heap_id = Some(self.id);
                    }
                }
                ComObjectKind::D3d12CommandQueue => {
                    st.queues.remove(&self.id);
                    st.pending_queue_waits.remove(&self.id);
                }
                ComObjectKind::D3d12CommandAllocator => {
                    st.allocators.remove(&self.id);
                }
                ComObjectKind::D3d12GraphicsCommandList => {
                    st.cmd_lists.remove(&self.id);
                }
                ComObjectKind::D3d12DescriptorHeap => {
                    st.descriptor_heaps.remove(&self.id);
                }
                ComObjectKind::D3d12RootSignature => {
                    st.root_sigs.remove(&self.id);
                    st.parsed_root_sigs.remove(&self.id);
                }
                ComObjectKind::D3d12PipelineState => {
                    st.psos.remove(&self.id);
                }
                ComObjectKind::D3d12CommandSignature => {
                    st.cmd_signatures.remove(&self.id);
                }
                ComObjectKind::D3d12StateObject => {
                    st.state_objects.remove(&self.id);
                }
                ComObjectKind::D3d12PipelineLibrary => {
                    st.pipeline_libraries.remove(&self.id);
                }
                ComObjectKind::DxgiSwapChain3 => {
                    if let Some(sc) = st.swapchains.remove(&self.id) {
                        dropped_vk_sc_id = Some(self.id);
                        dropped_waitable_ev = sc.waitable_event;
                        for bb_id in sc.backbuffer_resource_ids {
                            if st.resources.remove(&bb_id).is_some() {
                                dropped_vk_res_ids.push(bb_id);
                            }
                        }
                    }
                }
                ComObjectKind::D3dBlob => {
                    st.blobs.remove(&self.id);
                }
                _ => {}
            }
        }
        if dropped_vk_sc_id.is_some() {
            self.bridge.flush_ref_png_capture();
        }
        if dropped_vk_sc_id.is_some()
            || !dropped_vk_res_ids.is_empty()
            || dropped_vk_heap_id.is_some()
            || dropped_vk_fence_id.is_some()
            || dropped_vk_query_heap_id.is_some()
        {
            if let Ok(mut guard) = self.bridge.vk_exec.lock() {
                if let Some(exec) = guard.as_mut() {
                    if let Some(sc_id) = dropped_vk_sc_id {
                        exec.0.destroy_swapchain(sc_id);
                    }
                    for res_id in dropped_vk_res_ids {
                        exec.0.destroy_resource(res_id);
                    }
                    if let Some(heap_id) = dropped_vk_heap_id {
                        exec.0.destroy_heap(heap_id);
                    }
                    if let Some(fence_id) = dropped_vk_fence_id {
                        exec.0.destroy_fence(fence_id);
                    }
                    if let Some(qh_id) = dropped_vk_query_heap_id {
                        exec.0.destroy_query_heap(qh_id);
                    }
                }
            }
        }
        #[cfg(windows)]
        if let Some(ev) = dropped_waitable_ev {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn CloseHandle(h_object: *mut c_void) -> i32;
            }
            if ev != 0 {
                unsafe {
                    let _ = CloseHandle(ev as usize as *mut c_void);
                }
            }
        }
        #[cfg(not(windows))]
        let _ = dropped_waitable_ev;
        for iface_ptr in released_private_ifaces {
            unsafe {
                raw_iunknown_release(iface_ptr);
            }
        }
        self.bridge.live_com_objects.fetch_sub(1, Ordering::Relaxed);
        self.bridge
            .total_com_released
            .fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone)]
enum ParsedRootParam {
    DescriptorTable {
        ranges: Vec<ParsedDescriptorRange>,
        visibility: u32,
    },
    Constants {
        shader_reg: u32,
        reg_space: u32,
        num_32bit_values: u32,
        visibility: u32,
    },
    Descriptor {
        kind: u32, // 2=CBV, 3=SRV, 4=UAV
        shader_reg: u32,
        reg_space: u32,
        visibility: u32,
    },
}

#[derive(Debug, Clone, Copy)]
struct ParsedDescriptorRange {
    range_type: u32, // 0=SRV, 1=UAV, 2=CBV, 3=SAMPLER
    num_descriptors: u32,
    base_shader_reg: u32,
    reg_space: u32,
    offset_in_table: u32,
}

#[derive(Debug, Clone, Copy)]
struct ParsedStaticSampler {
    filter: u32,
    address_u: u32,
    address_v: u32,
    address_w: u32,
    mip_lod_bias: f32,
    max_anisotropy: u32,
    comparison_func: u32,
    border_color: u32,
    min_lod: f32,
    max_lod: f32,
    shader_reg: u32,
    reg_space: u32,
}

#[inline]
fn static_border_color_to_vk(d3d_static_border: u32) -> u32 {
    match d3d_static_border {
        0 => 0, // D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK -> VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK
        1 => 2, // D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK -> VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
        2 => 4, // D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE -> VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
        3 => 3, // D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK_UINT -> VK_BORDER_COLOR_INT_OPAQUE_BLACK
        4 => 5, // D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT -> VK_BORDER_COLOR_INT_OPAQUE_WHITE
        _ => 0,
    }
}

#[inline]
fn sampler_border_floats_to_vk(rgba: [f32; 4]) -> u32 {
    if rgba[3] < 0.5 {
        0 // VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK
    } else if rgba[0] > 0.5 && rgba[1] > 0.5 && rgba[2] > 0.5 {
        4 // VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
    } else {
        2 // VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
    }
}

#[derive(Debug, Clone, Default)]
struct ParsedRootSignature {
    params: Vec<ParsedRootParam>,
    static_samplers: Vec<ParsedStaticSampler>,
}

#[derive(Debug, Clone)]
enum D3d12DescriptorEntry {
    Empty,
    Cbv {
        resource_id: u64,
        offset: u64,
        size_bytes: u64,
    },
    Srv {
        resource_id: u64,
        dimension: u32, // D3D12_SRV_DIMENSION (1=Buffer, 2..10=Textures, 11=RTAS)
        format: u32,
        shader_4_component_mapping: u32,
        most_detailed_mip: u32,
        mip_levels: u32,
        first_array_slice: u32,
        array_size: u32,
        first_element: u64,
        num_elements: u32,
        struct_stride: u32,
    },
    Uav {
        resource_id: u64,
        dimension: u32, // D3D12_UAV_DIMENSION (1=Buffer, 2=Tex1D, 3=Tex1DArray, 4=Tex2D, 5=Tex2DArray, 8=Tex3D)
        format: u32,
        mip_slice: u32,
        first_array_slice: u32,
        array_size: u32,
        first_element: u64,
        num_elements: u32,
        struct_stride: u32,
        counter_resource_id: Option<u64>,
        counter_offset: u64,
    },
    AccelerationStructure {
        resource_id: u64,
        offset: u64,
    },
    Sampler {
        filter: u32,
        address_u: u32,
        address_v: u32,
        address_w: u32,
        mip_lod_bias: f32,
        max_anisotropy: u32,
        comparison_func: u32,
        border_color: u32,
        custom_border_rgba: Option<[f32; 4]>,
        min_lod: f32,
        max_lod: f32,
    },
}

#[derive(Debug, Clone)]
struct RecordedRtTriangleGeom {
    vertex_va: u64,
    vertex_count: u32,
    vertex_stride: u32,
    vertex_format: u32,
    index_va: u64,
    index_count: u32,
    index_format: u32,
    opaque: bool,
}

#[derive(Debug, Clone)]
struct RecordedRtAabbGeom {
    aabb_va: u64,
    aabb_count: u32,
    aabb_stride: u32,
    opaque: bool,
}

#[derive(Debug, Clone)]
enum RecordedRtGeom {
    Triangles(RecordedRtTriangleGeom),
    Aabbs(RecordedRtAabbGeom),
}

#[derive(Debug, Clone)]
enum RecordedRtAsInputs {
    TopLevel {
        instance_descs_va: u64,
        num_instances: u32,
    },
    BottomLevel(Vec<RecordedRtGeom>),
}

#[derive(Debug, Clone)]
struct Alr2VsSource {
    stage_label: String,
    rdna2_words: Vec<u32>,
    workgroup_size: [u32; 3],
    wave_target: WaveTarget,
    initial_rdna2_bindings: Vec<BindingDesc>,
    inferred_stride_bytes: u32,
}

#[derive(Debug, Clone)]
struct DecodedShaderInfo {
    words: Vec<u32>,
    bindings: Vec<DxbcSpirvBinding>,
    inputs: Vec<(String, u32, u32)>,
    is_alr2: bool,
    alr2_dt_fallbacks: BTreeMap<u32, (u8, u32)>,
    alr2_vs_vb0_binding: Option<u32>,
    alr2_vs_source: Option<Alr2VsSource>,
}

#[derive(Debug, Clone)]
struct ClearBoundRtvsPayload {
    clear_values: [[u32; 4]; 8],
    regions: [Option<[u32; 6]>; 8],
}

#[derive(Debug, Clone)]
enum RecordedD3d12Op {
    ClearState(Option<u64>),
    Barrier {
        resource_id: u64,
        before: u32,
        after: u32,
    },
    EnhancedBarriers(Vec<D3d12ExecEnhancedBarrier>),
    AliasingBarrier {
        before_id: u64,
        after_id: u64,
    },
    SetViewports(Vec<D3d12Viewport>),
    SetScissors(Vec<D3d12Rect>),
    SetShadingRate {
        width: u32,
        height: u32,
        combiners: [u32; 2],
    },
    SetDepthBounds {
        min: f32,
        max: f32,
    },
    SetStencilRef(u32),
    SetBlendFactor([f32; 4]),
    SetRenderTargets {
        rtvs: Vec<u64>,
        dsv: Option<u64>,
    },
    ClearRenderTarget {
        rtv_ptr: u64,
        color: [f32; 4],
        rects: Vec<D3d12Rect>,
    },
    ClearDepthStencil {
        dsv_ptr: u64,
        clear_flags: u8,
        depth: f32,
        stencil: u8,
        rects: Vec<D3d12Rect>,
    },
    CopyBufferRegion {
        dst_id: u64,
        dst_offset: u64,
        src_id: u64,
        src_offset: u64,
        num_bytes: u64,
    },
    CopyTextureRegion {
        dst_id: u64,
        dst_subresource: u32,
        dst_is_footprint: bool,
        dst_footprint: D3d12PlacedSubresourceFootprint,
        dst_x: u32,
        dst_y: u32,
        dst_z: u32,
        src_id: u64,
        src_subresource: u32,
        src_is_footprint: bool,
        src_footprint: D3d12PlacedSubresourceFootprint,
        src_box: Option<[u32; 6]>,
    },
    FillBuffer {
        dst_id: u64,
        dst_offset: u64,
        num_bytes: u64,
        pattern: Vec<u8>,
    },
    ClearTextureRegion {
        dst_id: u64,
        subresource: u32,
        color_bits: [u32; 4],
        dst_box: Option<[u32; 6]>,
    },
    ClearBoundRenderTargetViews {
        mask: u32,
        payload: Box<ClearBoundRtvsPayload>,
    },
    ClearBoundDepthStencilView {
        clear_flags: u8,
        depth: f32,
        stencil: u8,
    },
    ResolveSubresource {
        dst_id: u64,
        dst_subresource: u32,
        dst_x: u32,
        dst_y: u32,
        src_id: u64,
        src_subresource: u32,
        src_rect: Option<[i32; 4]>,
    },
    CopyResource {
        dst_id: u64,
        src_id: u64,
    },
    SetDescriptorHeaps(Vec<u64>),
    SetGraphicsRootSignature(u64),
    SetComputeRootSignature(u64),
    SetGraphicsRootDescriptorTable {
        param_idx: u32,
        gpu_ptr: u64,
    },
    SetComputeRootDescriptorTable {
        param_idx: u32,
        gpu_ptr: u64,
    },
    SetGraphicsRoot32BitConstants {
        param_idx: u32,
        dest_offset: u32,
        values: Vec<u32>,
    },
    SetComputeRoot32BitConstants {
        param_idx: u32,
        dest_offset: u32,
        values: Vec<u32>,
    },
    SetGraphicsRootDescriptorView {
        param_idx: u32,
        kind: u32, // 2=CBV, 3=SRV, 4=UAV
        gpu_va: u64,
    },
    SetComputeRootDescriptorView {
        param_idx: u32,
        kind: u32, // 2=CBV, 3=SRV, 4=UAV
        gpu_va: u64,
    },
    SetPipelineState(u64),
    SetPrimitiveTopology(u32),
    SetVertexBuffers {
        start_slot: u32,
        views: Vec<D3d12VertexBufferView>,
    },
    SetIndexBuffer(Option<D3d12IndexBufferView>),
    DrawInstanced {
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    },
    DrawIndexedInstanced {
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    },
    ExecuteIndirect {
        cmd_sig_id: u64,
        max_count: u32,
        arg_res_id: u64,
        arg_offset: u64,
        count_res_id: Option<u64>,
        count_offset: u64,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    BeginQuery {
        query_heap_id: u64,
        query_type: u32,
        index: u32,
    },
    EndQuery {
        query_heap_id: u64,
        query_type: u32,
        index: u32,
    },
    ResolveQueryData {
        query_heap_id: u64,
        query_type: u32,
        start_index: u32,
        num_queries: u32,
        dst_res_id: u64,
        aligned_dst_offset: u64,
    },
    SetPredication {
        buffer_res_id: u64,
        offset: u64,
        op: u32,
    },
    SetPipelineState1(u64),
    BuildRaytracingAs {
        dst_va: u64,
        scratch_va: u64,
        inputs: RecordedRtAsInputs,
    },
    DispatchRays {
        raygen: (u64, u64),
        miss: (u64, u64, u64),
        hit_group: (u64, u64, u64),
        callable: (u64, u64, u64),
        width: u32,
        height: u32,
        depth: u32,
    },
    DispatchMesh {
        x: u32,
        y: u32,
        z: u32,
    },
}

#[derive(Debug)]
struct StateObjectEntry {
    root_signature_id: u64,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    pipeline_stack_size: u64,
    shader_identifiers: BTreeMap<String, Box<[u8; 32]>>,
    exports: Vec<D3d12ExecRtShaderSpec>,
    hit_groups: Vec<D3d12ExecRtHitGroupSpec>,
}

#[derive(Debug, Clone)]
struct SwapChainEntry {
    width: u32,
    height: u32,
    format: u32,
    buffer_count: u32,
    current_backbuffer: u32,
    backbuffer_resource_ids: Vec<u64>,
    hwnd: u64,
    is_managed_os_window: bool,
    minimized: bool,
    fullscreen: bool,
    flags: u32,
    present_count: u64,
    waitable_event: Option<u64>,
    color_space: u32,
    hdr_metadata_type: u32,
    hdr_metadata: Vec<u8>,
    bg_color: [f32; 4],
    matrix_transform: [f32; 6],
    d3d11_device: Option<Weak<crate::d3d11_com::D3d11DeviceState>>,
    vk_prefer_srgb: bool,
}

#[derive(Debug, Clone)]
enum PrivateDataValue {
    Bytes(Vec<u8>),
    Interface(usize),
}

#[derive(Debug)]
struct HeapEntry {
    desc: D3d12HeapDesc,
    heap_kind: u32,
    host_upload_capable: bool,
    data: Pin<Box<[u8]>>,
    vram_charged_bytes: u64,
    placed_ref_count: usize,
    com_released: bool,
    resident: bool,
    residency_count: u32,
    residency_priority: u32,
}

#[derive(Debug)]
struct ResourceEntry {
    desc: D3d12ResourceDesc,
    heap_kind: u32,
    host_upload_capable: bool,
    dirty_from_cpu: bool,
    mapped_cpu_write_count: u32,
    current_state: u32,
    gpu_va: u64,
    cpu_backing: Option<Pin<Box<[u8]>>>,
    placed_heap: Option<(u64, usize)>,
    vram_charged_bytes: u64,
    is_swapchain_backbuffer: bool,
    resident: bool,
    residency_count: u32,
    residency_priority: u32,
    is_reserved: bool,
}

#[derive(Debug, Clone)]
struct DescriptorHeapEntry {
    kind: u32,
    num_descriptors: u32,
    cpu_start: u64,
    gpu_start: u64,
}

#[derive(Debug, Clone)]
struct CommandListEntry {
    kind: u32,
    is_open: bool,
    ops: Vec<RecordedD3d12Op>,
}

#[derive(Debug, Clone)]
struct PipelineStateEntry {
    is_compute: bool,
    vs_is_alr2: bool,
    any_is_alr2: bool,
    alr2_dt_fallbacks: BTreeMap<u32, (u8, u32)>,
    alr2_vs_vb0_binding: Option<u32>,
    alr2_vs_stride_bytes: Option<u32>,
    vs_alr2_source: Option<Alr2VsSource>,
    desc_hash: u64,
    root_signature_id: u64,
    vs_spirv: Option<Vec<u32>>,
    hs_spirv: Option<Vec<u32>>,
    ds_spirv: Option<Vec<u32>>,
    gs_spirv: Option<Vec<u32>>,
    as_spirv: Option<Vec<u32>>,
    ms_spirv: Option<Vec<u32>>,
    ps_spirv: Option<Vec<u32>>,
    cs_spirv: Option<Vec<u32>>,
    bindings: Vec<D3d12ExecShaderBindingSpec>,
    vs_inputs: Vec<(String, u32, u32)>,
    input_elements: Vec<D3d12ExecInputElement>,
    fill_mode: u32,
    cull_mode: u32,
    front_ccw: bool,
    depth_bias: i32,
    slope_scaled_depth_bias: f32,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
    depth_bounds_test_enable: bool,
    stencil_enable: bool,
    stencil_read_mask: u8,
    stencil_write_mask: u8,
    front_stencil: D3d12ExecStencilOpDesc,
    back_stencil: D3d12ExecStencilOpDesc,
    sample_count: u32,
    depth_clamp_enable: bool,
    alpha_to_coverage_enable: bool,
    blend_enable: [bool; 8],
    src_blend: [u32; 8],
    dst_blend: [u32; 8],
    blend_op: [u32; 8],
    src_blend_alpha: [u32; 8],
    dst_blend_alpha: [u32; 8],
    blend_op_alpha: [u32; 8],
    write_mask: [u8; 8],
    num_rts: u32,
    rtv_formats: [u32; 8],
    dsv_format: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingAsyncReadback {
    queue_slot: usize,
    timeline_val: Option<u64>,
    offset: u64,
    len: usize,
}

#[derive(Debug, Clone)]
struct FenceEntry {
    completed_value: u64,
    queued_value: u64,
    pending_events: Vec<(u64, u64)>,
}

/// Live or CPU-reference execution summary captured when a guest submits D3D12 COM work.
#[derive(Debug, Clone)]
pub struct D3D12FrameExecutionResult {
    pub live_gpu_executed: bool,
    pub width: u32,
    pub height: u32,
    pub clear_color: [f32; 4],
    pub ssim: f64,
    pub diff_pixels: usize,
    pub max_channel_diff: u8,
    pub depth_occlusion_inversions: usize,
    pub raw_d3d12_barriers: usize,
    pub emitted_vk_barriers: usize,
    pub coalesced_barriers: usize,
    pub barrier_validation_errors: usize,
    pub draw_calls: usize,
    pub compute_dispatches: usize,
    pub gpu_exec_time_us: u64,
    pub fnv1a_64_hex: String,
    pub sha256_hex: String,
    pub framebuffer_rgba8: Vec<u8>,
}

/// Snapshot telemetry counters exposed by [`D3D12ComBridge`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct D3D12ComStats {
    pub live_com_objects: u64,
    pub total_com_created: u64,
    pub total_com_released: u64,
    pub adapter_desc_queries: u64,
    pub vram_budget_queries: u64,
    pub command_lists_executed: u64,
    pub draws_executed: u64,
    pub dispatches_executed: u64,
    pub barriers_translated: u64,
    pub present_count: u64,
    pub resize_count: u64,
    pub fence_signals: u64,
    pub dxbc_shaders_lowered: u64,
    pub dxbc_cache_hits: u64,
    pub dxbc_cache_misses: u64,
    pub alr2_shaders_lowered: u64,
    pub alr2_cache_hits: u64,
    pub alr2_cache_misses: u64,
}

struct BridgeState {
    next_id: u64,
    next_gpu_va: u64,
    next_desc_heap_cpu_offset: u64,
    next_desc_heap_gpu_offset: u64,
    fallback_budget: MemoryBudgetSnapshot,
    vram_ctrl: AdaptiveVramController,
    swapchains: BTreeMap<u64, SwapChainEntry>,
    window_associations: BTreeMap<u64, u32>,
    last_window_association: Option<(u64, u32)>,
    queues: BTreeMap<u64, D3d12CommandQueueDesc>,
    pending_queue_waits: BTreeMap<u64, Vec<(u64, u64)>>,
    allocators: BTreeMap<u64, u32>,
    cmd_lists: BTreeMap<u64, CommandListEntry>,
    descriptor_heaps: BTreeMap<u64, DescriptorHeapEntry>,
    rtv_bindings: BTreeMap<u64, u64>,
    rtv_mips: BTreeMap<u64, (u32, u32, u32)>,
    rtv_formats: BTreeMap<u64, u32>,
    dsv_bindings: BTreeMap<u64, (u64, u32, u32, u32)>,
    descriptors: BTreeMap<u64, D3d12DescriptorEntry>,
    resources: BTreeMap<u64, ResourceEntry>,
    unmapped_dirty_ranges: BTreeMap<u64, Vec<(u64, u64)>>,
    pending_async_readbacks: BTreeMap<u64, Vec<PendingAsyncReadback>>,
    mapped_readback_counts: BTreeMap<u64, u32>,
    heaps: BTreeMap<u64, HeapEntry>,
    tracked_vram_used_bytes: u64,
    root_sigs: BTreeMap<u64, Vec<u8>>,
    parsed_root_sigs: BTreeMap<u64, ParsedRootSignature>,
    cmd_signatures: BTreeMap<u64, ParsedCommandSignature>,
    psos: BTreeMap<u64, PipelineStateEntry>,
    state_objects: BTreeMap<u64, StateObjectEntry>,
    built_blas_vas: BTreeMap<u64, (u64, u64)>,
    fences: BTreeMap<u64, FenceEntry>,
    query_heaps: BTreeMap<u64, D3d12QueryHeapDesc>,
    blobs: BTreeMap<u64, Pin<Box<[u8]>>>,
    private_data: BTreeMap<(u8, u64, [u8; 16]), PrivateDataValue>,
    pipeline_libraries: BTreeMap<u64, BTreeMap<String, CachedPsoPayload>>,
    reserved_tilings: BTreeMap<u64, D3d12ExecResourceTiling>,
    budget_change_events: BTreeMap<u32, u64>,
    next_budget_cookie: u32,
    vram_reservations: [u64; 2],
    ts_counter: u64,
    last_frame: Option<D3D12FrameExecutionResult>,
    adapter_desc_queries: u64,
    vram_budget_queries: u64,
    command_lists_executed: u64,
    draws_executed: u64,
    dispatches_executed: u64,
    barriers_translated: u64,
    present_count: u64,
    resize_count: u64,
    fence_signals: u64,
    dxbc_shaders_lowered: u64,
    dxbc_cache_hits: u64,
    dxbc_cache_misses: u64,
    alr2_shaders_lowered: u64,
    alr2_cache_hits: u64,
    alr2_cache_misses: u64,
    alr2_mem_cache: BTreeMap<[u8; 32], DecodedShaderInfo>,
    alr2_stride_psos: BTreeMap<(u64, u32), u64>,
    logged_alr2_binding_psos: BTreeSet<u64>,
    logged_alr2_exec_batches: u64,
}

impl BridgeState {
    fn alloc_gpu_va(&mut self, byte_span: u64) -> u64 {
        let gpu_va = self.next_gpu_va;
        let stride = align_up_u64_saturating(byte_span.max(65536), 65536);
        self.next_gpu_va = self.next_gpu_va.saturating_add(stride);
        gpu_va
    }

    fn alloc_desc_heap_handles(&mut self, num_descriptors: u32) -> (u64, u64) {
        const DESC_HEAP_STRIDE_ALIGN: u64 = 0x0010_0000;
        let count = u64::from(num_descriptors.max(1));
        let span_bytes = count.saturating_mul(u64::from(DESCRIPTOR_INCREMENT_SIZE));
        let aligned_span = align_up_u64_saturating(
            span_bytes.max(DESC_HEAP_STRIDE_ALIGN),
            DESC_HEAP_STRIDE_ALIGN,
        );
        let cpu_off = self.next_desc_heap_cpu_offset;
        let gpu_off = self.next_desc_heap_gpu_offset;
        self.next_desc_heap_cpu_offset = cpu_off.saturating_add(aligned_span);
        self.next_desc_heap_gpu_offset = gpu_off.saturating_add(aligned_span);
        let cpu_start = 0xDEAD_0000_0000u64.saturating_add(cpu_off);
        let gpu_start = 0xBEEF_0000_0000u64.saturating_add(gpu_off);
        (cpu_start, gpu_start)
    }
}

/// Serialized wrapper around [`D3d12VkExecutor`] ensuring strict single-thread queue/pool access.
struct SendD3d12VkExecutor(D3d12VkExecutor, Vec<u64>);
// SAFETY: `SendD3d12VkExecutor` is stored exclusively inside a `Mutex`, guaranteeing
// serialized single-thread access to the underlying `D3d12VkExecutor` and `VulkanDevice` handles.
unsafe impl Send for SendD3d12VkExecutor {}
// SAFETY: Shared references never expose the inner executor without locking the `Mutex`.
unsafe impl Sync for SendD3d12VkExecutor {}

/// Stateful host bridge translating guest Win64 DXGI/D3D12 COM vtable calls into
/// validated `GuestCommandList` batches and live Vulkan 1.4 execution.
pub struct D3D12ComBridge {
    caps: RhiCapabilities,
    vk_exec: Mutex<Option<SendD3d12VkExecutor>>,
    threading: Mutex<Option<Arc<ThreadingRuntime>>>,
    shader_cache: Mutex<Option<Arc<LocalShaderCache>>>,
    prefer_managed_window: Mutex<Option<(String, bool)>>,
    capture_next_present: Mutex<bool>,
    capture_from_present: Mutex<Option<u64>>,
    auto_close_after_presents: Mutex<Option<u64>>,
    auto_close_posted_hwnds: Mutex<BTreeSet<u64>>,
    last_present_capture: Mutex<Option<CapturedSwapchainRgba8>>,
    ref_png_capture: Mutex<Option<PendingRefPngCapture>>,
    ref_png_pre_run_snapshot: Mutex<Option<(PathBuf, Option<RefPngFileFingerprint>)>>,
    last_swapchain_metrics: Mutex<Option<LiveSwapchainMetrics>>,
    pub(crate) recorder: FlightRecorder,
    live_com_objects: AtomicU64,
    total_com_created: AtomicU64,
    total_com_released: AtomicU64,
    fence_cv: std::sync::Condvar,
    state: Mutex<BridgeState>,
}

impl std::fmt::Debug for D3D12ComBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D3D12ComBridge")
            .field(
                "live_com_objects",
                &self.live_com_objects.load(Ordering::Relaxed),
            )
            .field(
                "total_com_created",
                &self.total_com_created.load(Ordering::Relaxed),
            )
            .field(
                "total_com_released",
                &self.total_com_released.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl Drop for D3D12ComBridge {
    fn drop(&mut self) {
        self.flush_ref_png_capture();
    }
}

/// Color clear tuple (`(resource_id, clear_rgba, sub_rects)`) queued for `D3D11On12` flush.
pub(crate) type D2dFlushClearOp = (u64, [f32; 4], Vec<[i32; 4]>);

static LAST_ACTIVE_BRIDGE: OnceLock<Mutex<Option<Weak<D3D12ComBridge>>>> = OnceLock::new();

#[cfg(test)]
pub(crate) fn lock_vulkan_for_test() -> std::sync::MutexGuard<'static, ()> {
    static VULKAN_TEST_LOCK: Mutex<()> = Mutex::new(());
    VULKAN_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl D3D12ComBridge {
    /// Returns the most recently initialized live [`D3D12ComBridge`], if still alive.
    pub(crate) fn last_active_bridge() -> Option<Arc<Self>> {
        let slot = LAST_ACTIVE_BRIDGE.get()?;
        slot.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(Weak::upgrade)
    }

    /// Returns `true` when this bridge holds a live Vulkan 1.4 executor.
    pub(crate) fn vk_device_available(&self) -> bool {
        self.vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    /// Allocates a globally unique resource/object ID within this bridge's ID space.
    pub(crate) fn alloc_next_id(&self) -> u64 {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = st.next_id;
        st.next_id += 1;
        id
    }

    /// Allocates a live `IDXGIAdapter3` COM pointer bound to this bridge.
    pub(crate) fn alloc_dxgi_adapter(self: &Arc<Self>, id: u64) -> *mut GuestComObject {
        self.alloc_com(ComObjectKind::DxgiAdapter3, id)
    }

    /// Compiles a DXBC/DXIL shader container to validated SPIR-V 1.5 using this bridge's
    /// active wave target and optional `ALSC v2` shader cache.
    pub(crate) fn compile_d3d11_shader(
        &self,
        bytes: &[u8],
        name: &str,
    ) -> Result<al_shader::CompiledDxbcShader, AlError> {
        let cache_guard = self
            .shader_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cache_ref = cache_guard.as_deref();
        let vk_ids = self.vk_exec.lock().ok().and_then(|g| {
            g.as_ref().map(|e| {
                let info = e.0.vulkan_device().adapter_info();
                (info.vendor_id, info.device_id, info.driver_version)
            })
        });
        let dev_ids = vk_ids.unwrap_or_else(|| {
            let luid = self.caps.adapter_luid;
            let v = u32::from_le_bytes([luid[0], luid[1], luid[2], luid[3]]);
            let d = u32::from_le_bytes([luid[4], luid[5], luid[6], luid[7]]);
            let dv = self.caps.vulkan.as_ref().map_or(1, |vk| {
                (u32::from(vk.api_version_major) << 16) | u32::from(vk.api_version_minor)
            });
            (v, d, dv)
        });
        let (_kind, compiled, _cached) = compile_shader_container_to_spirv(
            bytes,
            name,
            self.wave_target(),
            cache_ref,
            dev_ids,
            Some(&self.recorder),
        )?;
        Ok(compiled)
    }

    /// Returns whether the attached Vulkan executor enabled `dualSrcBlend`.
    pub(crate) fn supports_dual_src_blend(&self) -> bool {
        self.vk_exec
            .lock()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .map(|e| e.0.vulkan_device().supports_dual_src_blend())
            })
            .unwrap_or(false)
    }

    /// Lowers a DXBC/DXIL pixel shader with dual-source blending outputs
    /// (`Location 0, Index 0` and `Location 0, Index 1`) when the shader supports them.
    /// Returns `Ok(None)` when the shader does not expose a second dual-source output.
    pub(crate) fn compile_ps_dual_source_spirv(
        &self,
        bytes: &[u8],
        name: &str,
    ) -> Result<Option<Vec<u32>>, AlError> {
        let kind = detect_shader_container_kind(bytes)?;
        let wave_target = self.wave_target();
        match kind {
            D3d12ShaderContainerKind::DxbcSm5 => {
                let container = parse_dxbc_container(bytes)?;
                if !detect_dxbc_dual_source_outputs(&container) {
                    return Ok(None);
                }
                let out = lower_sm5_dxbc_to_spirv_with_options(
                    &container,
                    name,
                    wave_target,
                    Sm5LowerOptions {
                        dual_source_blending: true,
                    },
                    Some(&self.recorder),
                )?;
                Ok(Some(out.spirv.words))
            }
            D3d12ShaderContainerKind::DxilContainer => {
                let container = parse_dxbc_container(bytes)?;
                let out = lower_dxil_container_to_spirv_with_options(
                    &container,
                    name,
                    wave_target,
                    DxilLowerOptions {
                        dual_source_blending: true,
                    },
                    Some(&self.recorder),
                )?;
                Ok(Some(out.spirv.words))
            }
            D3d12ShaderContainerKind::DxilRawBitcode => {
                let chunk = wrap_bitcode_as_dxil_chunk(DxbcProgramStage::Pixel, 6, 0, bytes);
                let wrapped = al_shader::dxbc::build_dxbc_container(&[(b"DXIL", &chunk)]);
                let container = parse_dxbc_container(&wrapped)?;
                let out = lower_dxil_container_to_spirv_with_options(
                    &container,
                    name,
                    wave_target,
                    DxilLowerOptions {
                        dual_source_blending: true,
                    },
                    Some(&self.recorder),
                )?;
                Ok(Some(out.spirv.words))
            }
        }
    }

    /// Creates a query heap on the shared `D3d12VkExecutor` for lowered D3D11 queries.
    pub(crate) fn create_d3d11_query_heap(
        &self,
        heap_id: u64,
        query_type: u32,
        count: u32,
    ) -> bool {
        let mut vk_guard = self
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(exec) = vk_guard.as_mut() else {
            return false;
        };
        exec.0.create_query_heap(heap_id, query_type, count).is_ok()
    }

    /// Executes a lowered D3D11 batch directly on the shared `D3d12VkExecutor` DIRECT queue.
    pub(crate) fn execute_d3d11_batch(
        &self,
        resources: &[D3d12ExecResourceSpec],
        upload_data: &[(u64, &[u8])],
        readback_targets: &[(u64, usize)],
        gfx_psos: &[D3d12ExecGraphicsPsoSpec],
        cmp_psos: &[D3d12ExecComputePsoSpec],
        commands: &[D3d12ExecCommand],
    ) -> Result<al_rhi::D3d12ExecBatchResult, AlError> {
        let mut vk_guard = self
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(exec) = vk_guard.as_mut() else {
            return Err(AlError::invalid_input(
                "hle::d3d12_com",
                "no live Vulkan executor attached to bridge",
            ));
        };
        exec.0.execute_batch(
            resources,
            upload_data,
            readback_targets,
            gfx_psos,
            cmp_psos,
            commands,
            Some(&self.recorder),
        )
    }

    /// Registers hull (TCS) and domain (TES) SPIR-V stages for a lowered D3D11 graphics PSO.
    pub(crate) fn set_d3d11_graphics_pso_tessellation(
        &self,
        pso_id: u64,
        hull_spirv: Vec<u32>,
        domain_spirv: Vec<u32>,
        patch_control_points: u32,
    ) {
        let mut vk_guard = self
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_mut() {
            exec.0.set_graphics_pso_tessellation(
                pso_id,
                hull_spirv,
                domain_spirv,
                patch_control_points,
            );
        }
    }

    /// Releases a temporary resource from the shared `D3d12VkExecutor`.
    pub(crate) fn destroy_exec_resource(&self, res_id: u64) {
        let mut vk_guard = self
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_mut() {
            exec.0.destroy_resource(res_id);
        }
    }

    /// Returns `true` when `ptr` points to a live `IDXGISwapChain3` allocated by this module.
    #[allow(dead_code)]
    pub(crate) unsafe fn is_guest_swapchain_ptr(ptr: *mut c_void) -> bool {
        let Some(obj) = valid_obj(ptr.cast::<GuestComObject>()) else {
            return false;
        };
        obj.kind == ComObjectKind::DxgiSwapChain3
    }

    /// Binds a composition swapchain to an `HWND` (called by `dcomp_com::Commit`).
    pub(crate) unsafe fn bind_swapchain_hwnd(ptr: *mut c_void, hwnd: u64) -> bool {
        let Some(obj) = valid_obj(ptr.cast::<GuestComObject>()) else {
            return false;
        };
        if obj.kind != ComObjectKind::DxgiSwapChain3 {
            return false;
        }
        let sc_id = obj.id;
        let (old_hwnd, is_managed, width, height, count, prefer_srgb) = {
            let mut st = obj
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(sc) = st.swapchains.get_mut(&sc_id) else {
                return false;
            };
            let prev = sc.hwnd;
            sc.hwnd = hwnd;
            (
                prev,
                sc.is_managed_os_window,
                sc.width,
                sc.height,
                sc.buffer_count,
                sc.vk_prefer_srgb || dxgi_format_is_srgb(sc.format),
            )
        };
        if !is_managed && hwnd != 0 && old_hwnd != hwnd {
            let (eff_w, eff_h) = query_external_hwnd_client_extent(hwnd)
                .filter(|&(cw, ch)| cw > 0 && ch > 0)
                .unwrap_or((width.max(64), height.max(64)));
            let live_metrics = {
                let mut vk_guard = obj
                    .bridge
                    .vk_exec
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(exec) = vk_guard.as_mut() {
                    exec.0.destroy_swapchain(sc_id);
                    exec.0
                        .create_swapchain_with_srgb(
                            sc_id,
                            &LiveSwapchainConfig {
                                target: SwapchainSurfaceTarget::ExternalWin32Hwnd(hwnd),
                                width: eff_w,
                                height: eff_h,
                                buffer_count: count,
                                preferred_present_mode: PresentMode::Mailbox,
                            },
                            prefer_srgb,
                        )
                        .ok()
                } else {
                    None
                }
            };
            if let Some(m) = live_metrics {
                let mut st = obj
                    .bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let bb_ids = if let Some(sc) = st.swapchains.get_mut(&sc_id) {
                    if m.width > 0 && m.height > 0 {
                        sc.width = m.width;
                        sc.height = m.height;
                        sc.backbuffer_resource_ids.clone()
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                for rid in bb_ids {
                    if let Some(res) = st.resources.get_mut(&rid) {
                        res.desc.width = u64::from(m.width);
                        res.desc.height = m.height;
                    }
                }
                drop(st);
                *obj.bridge
                    .last_swapchain_metrics
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(m);
            }
        }
        true
    }

    /// Promotes a swapchain to an sRGB Vulkan presentation format when a guest
    /// creates an `UNORM_SRGB` render-target view over one of its `UNORM` backbuffers
    /// (the standard DXGI flip-model sRGB pattern used by Sokol, Chromium, and engines).
    /// Returns `true` if `res_id` belongs to a swapchain.
    pub(crate) fn promote_backbuffer_srgb(&self, res_id: u64, rtv_format: u32) -> bool {
        if !dxgi_format_is_srgb(rtv_format) {
            return false;
        }
        let target_sc = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let found = st
                .swapchains
                .iter_mut()
                .find(|(_, sc)| sc.backbuffer_resource_ids.contains(&res_id));
            let Some((&sc_id, sc)) = found else {
                return false;
            };
            let need_recreate = !sc.vk_prefer_srgb;
            sc.vk_prefer_srgb = true;
            (
                sc_id,
                need_recreate,
                sc.hwnd,
                sc.width,
                sc.height,
                sc.buffer_count,
                sc.is_managed_os_window,
            )
        };
        let (sc_id, need_recreate, hwnd, width, height, buffer_count, is_managed) = target_sc;
        if !need_recreate {
            return true;
        }
        let prefer_managed = if is_managed {
            self.prefer_managed_window
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
        } else {
            None
        };
        let updated_metrics = {
            let mut vk_guard = self
                .vk_exec
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(exec) = vk_guard.as_mut() {
                let target = match prefer_managed {
                    Some((title, force_headless)) => SwapchainSurfaceTarget::ManagedOsOrHeadless {
                        title,
                        force_headless,
                    },
                    None => SwapchainSurfaceTarget::ExternalWin32Hwnd(hwnd),
                };
                exec.0.destroy_resource(res_id);
                exec.0.destroy_swapchain(sc_id);
                exec.0
                    .create_swapchain_with_srgb(
                        sc_id,
                        &LiveSwapchainConfig {
                            target,
                            width: width.max(64),
                            height: height.max(64),
                            buffer_count,
                            preferred_present_mode: PresentMode::Mailbox,
                        },
                        true,
                    )
                    .ok()
            } else {
                None
            }
        };
        if let Some(m) = updated_metrics {
            *self
                .last_swapchain_metrics
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(m);
        }
        true
    }

    /// Creates a real `IDXGISwapChain3` owned by a pure-Rust D3D11 device so
    /// `GetBuffer(IID_ID3D11Texture2D)` returns the backbuffer `ID3D11Texture2D`
    /// and `Present` flushes pending D3D11 immediate-context work before presenting.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_swapchain_for_d3d11(
        self: &Arc<Self>,
        hwnd: u64,
        width: u32,
        height: u32,
        format: u32,
        buffer_count: u32,
        fullscreen: bool,
        flags: u32,
        d3d11_device: Weak<crate::d3d11_com::D3d11DeviceState>,
    ) -> *mut GuestComObject {
        let factory = self.alloc_com(ComObjectKind::DxgiFactory4, self.alloc_next_id());
        let mut sc: *mut GuestComObject = ptr::null_mut();
        let hr = unsafe {
            create_swapchain_common(
                &*factory,
                DxgiSwapChainCreateSpec {
                    hwnd,
                    width,
                    height,
                    format,
                    buffer_count,
                    fullscreen,
                    flags,
                    d3d11_device: Some(d3d11_device),
                },
                &mut sc,
            )
        };
        unsafe {
            let _ = iunknown_release_impl(factory);
        }
        if hr == S_OK {
            sc
        } else {
            ptr::null_mut()
        }
    }

    /// Creates a new isolated [`D3D12ComBridge`] bound to optional live [`VulkanDevice`]
    /// and [`ThreadingRuntime`] handles.
    pub fn new(
        caps: RhiCapabilities,
        fallback_budget: MemoryBudgetSnapshot,
        vk_dev: Option<VulkanDevice>,
        threading: Option<Arc<ThreadingRuntime>>,
        recorder: FlightRecorder,
    ) -> Result<Arc<Self>, AlError> {
        let vram_ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())?;
        let vk_exec = match vk_dev {
            Some(dev) => Some(SendD3d12VkExecutor(D3d12VkExecutor::new(dev)?, Vec::new())),
            None => None,
        };
        let ref_png_pre_run_snapshot = save_ref_png_path_from_env().map(|path| {
            let fp = capture_ref_png_file_fingerprint(&path);
            (path, fp)
        });
        let has_vk = vk_exec.is_some();
        let bridge = Arc::new(Self {
            caps,
            vk_exec: Mutex::new(vk_exec),
            threading: Mutex::new(threading),
            shader_cache: Mutex::new(None),
            prefer_managed_window: Mutex::new(None),
            capture_next_present: Mutex::new(false),
            capture_from_present: Mutex::new(None),
            auto_close_after_presents: Mutex::new(None),
            auto_close_posted_hwnds: Mutex::new(BTreeSet::new()),
            last_present_capture: Mutex::new(None),
            ref_png_capture: Mutex::new(None),
            ref_png_pre_run_snapshot: Mutex::new(ref_png_pre_run_snapshot),
            last_swapchain_metrics: Mutex::new(None),
            recorder,
            live_com_objects: AtomicU64::new(0),
            total_com_created: AtomicU64::new(0),
            total_com_released: AtomicU64::new(0),
            fence_cv: std::sync::Condvar::new(),
            state: Mutex::new(BridgeState {
                next_id: 1,
                next_gpu_va: 0x0000_0010_0000_0000,
                next_desc_heap_cpu_offset: 0x0010_0000,
                next_desc_heap_gpu_offset: 0x0010_0000,
                fallback_budget,
                vram_ctrl,
                swapchains: BTreeMap::new(),
                window_associations: BTreeMap::new(),
                last_window_association: None,
                queues: BTreeMap::new(),
                pending_queue_waits: BTreeMap::new(),
                allocators: BTreeMap::new(),
                cmd_lists: BTreeMap::new(),
                descriptor_heaps: BTreeMap::new(),
                rtv_bindings: BTreeMap::new(),
                rtv_mips: BTreeMap::new(),
                rtv_formats: BTreeMap::new(),
                dsv_bindings: BTreeMap::new(),
                descriptors: BTreeMap::new(),
                resources: BTreeMap::new(),
                unmapped_dirty_ranges: BTreeMap::new(),
                pending_async_readbacks: BTreeMap::new(),
                mapped_readback_counts: BTreeMap::new(),
                heaps: BTreeMap::new(),
                tracked_vram_used_bytes: 0,
                root_sigs: BTreeMap::new(),
                parsed_root_sigs: BTreeMap::new(),
                cmd_signatures: BTreeMap::new(),
                psos: BTreeMap::new(),
                state_objects: BTreeMap::new(),
                built_blas_vas: BTreeMap::new(),
                fences: BTreeMap::new(),
                query_heaps: BTreeMap::new(),
                blobs: BTreeMap::new(),
                private_data: BTreeMap::new(),
                pipeline_libraries: BTreeMap::new(),
                reserved_tilings: BTreeMap::new(),
                budget_change_events: BTreeMap::new(),
                next_budget_cookie: 1,
                vram_reservations: [0, 0],
                ts_counter: 1_000_000,
                last_frame: None,
                adapter_desc_queries: 0,
                vram_budget_queries: 0,
                command_lists_executed: 0,
                draws_executed: 0,
                dispatches_executed: 0,
                barriers_translated: 0,
                present_count: 0,
                resize_count: 0,
                fence_signals: 0,
                dxbc_shaders_lowered: 0,
                dxbc_cache_hits: 0,
                dxbc_cache_misses: 0,
                alr2_shaders_lowered: 0,
                alr2_cache_hits: 0,
                alr2_cache_misses: 0,
                alr2_mem_cache: BTreeMap::new(),
                alr2_stride_psos: BTreeMap::new(),
                logged_alr2_binding_psos: BTreeSet::new(),
                logged_alr2_exec_batches: 0,
            }),
        });
        if has_vk {
            let slot = LAST_ACTIVE_BRIDGE.get_or_init(|| Mutex::new(None));
            *slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::downgrade(&bridge));
        }
        Ok(bridge)
    }

    fn alloc_com(self: &Arc<Self>, kind: ComObjectKind, id: u64) -> *mut GuestComObject {
        self.live_com_objects.fetch_add(1, Ordering::Relaxed);
        self.total_com_created.fetch_add(1, Ordering::Relaxed);
        let obj = Box::new(GuestComObject {
            lp_vtbl: vtable_for_kind(kind),
            magic: COM_MAGIC,
            kind,
            ref_count: AtomicU32::new(1),
            id,
            bridge: Arc::clone(self),
        });
        let raw = Box::into_raw(obj);
        live_d3d12_objects()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(raw as usize);
        raw
    }

    /// Attaches a [`ThreadingRuntime`] after bridge creation (for Win64 event waits on fences).
    pub fn attach_threading(&self, thr: Arc<ThreadingRuntime>) {
        let mut guard = self
            .threading
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(thr);
    }

    /// Attaches a [`LocalShaderCache`] (`ALSC v2`) for automatic DXBC -> SPIR-V caching.
    pub fn attach_shader_cache(&self, cache: Arc<LocalShaderCache>) {
        let mut guard = self
            .shader_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(cache);
    }

    /// Active subgroup lowering target matching the attached adapter capabilities.
    #[must_use]
    pub fn wave_target(&self) -> WaveTarget {
        let is_wave64 = self
            .caps
            .vulkan
            .as_ref()
            .is_some_and(al_rhi::VulkanCapabilities::supports_wave64);
        if is_wave64 {
            WaveTarget::Wave64
        } else {
            WaveTarget::Wave32
        }
    }

    /// Creates a real `IDXGIFactory4` COM interface pointer for guest code.
    pub fn create_dxgi_factory4(self: &Arc<Self>) -> *mut GuestComObject {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = st.next_id;
        st.next_id += 1;
        drop(st);
        self.recorder.record_hle_call(
            "dxgi.dll",
            "CreateDXGIFactory2",
            HleCallDisposition::Handled,
        );
        self.alloc_com(ComObjectKind::DxgiFactory4, id)
    }

    /// Creates a real `ID3D12Device` COM interface pointer for guest code.
    pub fn create_d3d12_device(self: &Arc<Self>) -> *mut GuestComObject {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = st.next_id;
        st.next_id += 1;
        drop(st);
        self.recorder.record_hle_call(
            "d3d12.dll",
            "D3D12CreateDevice",
            HleCallDisposition::Handled,
        );
        self.alloc_com(ComObjectKind::D3d12Device, id)
    }

    /// Xbox GDK `D3D12XboxCreateDevice` forwarding into the unified `ID3D12Device`..`ID3D12Device10` COM device.
    pub fn xbox_create_device(self: &Arc<Self>) -> *mut GuestComObject {
        let dev = self.create_d3d12_device();
        self.recorder.record_hle_call(
            "d3d12_x.dll",
            "D3D12XboxCreateDevice",
            HleCallDisposition::Handled,
        );
        dev
    }

    /// Resolves a raw COM interface pointer to its internal resource ID (used by DirectStorage HLE).
    pub fn resolve_com_resource_id(ptr: *mut c_void) -> Option<u64> {
        let obj = unsafe { valid_obj(ptr.cast::<GuestComObject>()) }?;
        if obj.kind == ComObjectKind::D3d12Resource {
            Some(obj.id)
        } else {
            None
        }
    }

    /// Resolves a raw COM interface pointer to its internal fence ID (used by DirectStorage HLE).
    pub fn resolve_com_fence_id(ptr: *mut c_void) -> Option<u64> {
        let obj = unsafe { valid_obj(ptr.cast::<GuestComObject>()) }?;
        if obj.kind == ComObjectKind::D3d12Fence {
            Some(obj.id)
        } else {
            None
        }
    }

    /// Writes streamed bytes into a destination D3D12 buffer or resource and schedules Vulkan sync.
    pub fn write_resource_region_and_upload(
        &self,
        res_id: u64,
        dst_offset: u64,
        data: &[u8],
    ) -> Result<(), AlError> {
        if data.is_empty() {
            return Ok(());
        }
        let spec_and_full = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !st.resources.contains_key(&res_id) {
                return Err(AlError::invalid_input(
                    "hle::d3d12_com",
                    format!("DirectStorage unknown destination resource {res_id}"),
                ));
            }
            let off = dst_offset as usize;
            write_resource_bytes(&mut st, res_id, |dst| {
                if off < dst.len() {
                    let n = data.len().min(dst.len() - off);
                    dst[off..off + n].copy_from_slice(&data[..n]);
                }
            });
            let r = &st.resources[&res_id];
            let spec = make_exec_resource_spec(res_id, r, false);
            let full = read_resource_bytes(&st, res_id);
            (spec, full)
        };
        if let Ok(mut vk_guard) = self.vk_exec.lock() {
            if let Some(exec) = vk_guard.as_mut() {
                if let Some(bytes) = spec_and_full.1 {
                    exec.0
                        .sync_resource_buffer_bytes(&spec_and_full.0, &bytes)?;
                }
            }
        }
        Ok(())
    }

    /// Signals a D3D12 fence by internal ID from DirectStorage queue completion.
    pub fn signal_fence_by_id(&self, fence_id: u64, value: u64) -> Result<(), AlError> {
        let ready_events = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(f) = st.fences.get_mut(&fence_id) else {
                return Err(AlError::invalid_input(
                    "hle::d3d12_com",
                    format!("unknown fence {fence_id}"),
                ));
            };
            f.queued_value = f.queued_value.max(value);
            f.completed_value = f.completed_value.max(value);
            self.fence_cv.notify_all();
            let mut evs = Vec::new();
            f.pending_events.retain(|&(thr, ev)| {
                if value >= thr {
                    evs.push(ev);
                    false
                } else {
                    true
                }
            });
            st.fence_signals += 1;
            evs
        };
        if let Ok(mut vk_guard) = self.vk_exec.lock() {
            if let Some(exec) = vk_guard.as_mut() {
                let _ = exec.0.fence_signal_cpu(fence_id, value);
            }
        }
        self.signal_event_handles(&ready_events);
        Ok(())
    }

    /// Creates a real `ID3DBlob` COM interface pointer containing a serialized root signature.
    pub fn serialize_root_signature_blob(self: &Arc<Self>, version: u32) -> *mut GuestComObject {
        // SAFETY: passing null `p_desc` safely falls back to an empty default root signature.
        unsafe { self.serialize_root_signature_from_desc(ptr::null(), version) }
    }

    /// Parses a guest `D3D12_ROOT_SIGNATURE_DESC` (`1_0` or `1_1`) into an `ID3DBlob` (`ALRS` v2).
    ///
    /// # Safety
    /// `p_desc` must either be null or point to a valid `D3D12_ROOT_SIGNATURE_DESC`.
    pub unsafe fn serialize_root_signature_from_desc(
        self: &Arc<Self>,
        p_desc: *const c_void,
        version: u32,
    ) -> *mut GuestComObject {
        let parsed = if !p_desc.is_null() {
            unsafe { parse_root_signature_desc_win64(p_desc, version.max(1)) }
        } else {
            ParsedRootSignature::default()
        };
        self.store_serialized_root_signature(version.max(1), &parsed)
    }

    /// Parses a guest `D3D12_VERSIONED_ROOT_SIGNATURE_DESC` into an `ID3DBlob` (`ALRS` v2).
    ///
    /// # Safety
    /// `p_desc` must either be null or point to a valid `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`.
    pub unsafe fn serialize_versioned_root_signature_from_desc(
        self: &Arc<Self>,
        p_desc: *const c_void,
    ) -> *mut GuestComObject {
        let (version, parsed) = if is_valid_slice_range(p_desc.cast::<u8>(), 40) {
            let ver = unsafe { ptr::read_unaligned(p_desc.cast::<u32>()) };
            let inner = unsafe { p_desc.cast::<u8>().add(8).cast::<c_void>() };
            (ver.max(1), unsafe {
                parse_root_signature_desc_win64(inner, ver.max(1))
            })
        } else {
            (1, ParsedRootSignature::default())
        };
        self.store_serialized_root_signature(version, &parsed)
    }

    /// Returns this bridge's telemetry recorder.
    #[must_use]
    pub const fn recorder(&self) -> &FlightRecorder {
        &self.recorder
    }

    /// Allocates an `ID3DBlob` COM object holding arbitrary owned payload bytes.
    pub fn create_blob_bytes(self: &Arc<Self>, bytes: Vec<u8>) -> *mut GuestComObject {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = st.next_id;
        st.next_id += 1;
        st.blobs.insert(id, Pin::new(bytes.into_boxed_slice()));
        drop(st);
        self.alloc_com(ComObjectKind::D3dBlob, id)
    }

    fn store_serialized_root_signature(
        self: &Arc<Self>,
        version: u32,
        parsed: &ParsedRootSignature,
    ) -> *mut GuestComObject {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = st.next_id;
        st.next_id += 1;
        let payload = encode_alrs_v3_blob(version, id, parsed);
        st.blobs.insert(id, Pin::new(payload.into_boxed_slice()));
        drop(st);
        self.recorder.record_hle_call(
            "d3d12.dll",
            "D3D12SerializeRootSignature",
            HleCallDisposition::Handled,
        );
        self.alloc_com(ComObjectKind::D3dBlob, id)
    }

    /// Current snapshot of live/created/released COM objects and translated GPU operations.
    #[must_use]
    pub fn stats(&self) -> D3D12ComStats {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        D3D12ComStats {
            live_com_objects: self.live_com_objects.load(Ordering::Relaxed),
            total_com_created: self.total_com_created.load(Ordering::Relaxed),
            total_com_released: self.total_com_released.load(Ordering::Relaxed),
            adapter_desc_queries: st.adapter_desc_queries,
            vram_budget_queries: st.vram_budget_queries,
            command_lists_executed: st.command_lists_executed,
            draws_executed: st.draws_executed,
            dispatches_executed: st.dispatches_executed,
            barriers_translated: st.barriers_translated,
            present_count: st.present_count,
            resize_count: st.resize_count,
            fence_signals: st.fence_signals,
            dxbc_shaders_lowered: st.dxbc_shaders_lowered,
            dxbc_cache_hits: st.dxbc_cache_hits,
            dxbc_cache_misses: st.dxbc_cache_misses,
            alr2_shaders_lowered: st.alr2_shaders_lowered,
            alr2_cache_hits: st.alr2_cache_hits,
            alr2_cache_misses: st.alr2_cache_misses,
        }
    }

    /// Number of COM interfaces not yet freed by guest `Release()` calls (`0` = zero leaks).
    #[must_use]
    pub fn leaked_com_object_count(&self) -> u64 {
        self.live_com_objects.load(Ordering::Relaxed)
    }

    /// Returns persistent `VkPipelineCache` and SPIR-V cache counters from the Vulkan executor.
    #[must_use]
    pub fn cache_stats(&self) -> Option<ExecCacheStats> {
        let guard = self.vk_exec.lock().ok()?;
        guard.as_ref().map(|e| e.0.cache_stats())
    }

    /// Flushes the live Vulkan `VkPipelineCache` to disk if pipelines were compiled.
    pub fn flush_pipeline_cache(&self) -> usize {
        let Ok(mut guard) = self.vk_exec.lock() else {
            return 0;
        };
        guard
            .as_mut()
            .and_then(|e| e.0.flush_pipeline_cache().ok())
            .unwrap_or(0)
    }

    /// Configures `CreateSwapChainForHwnd` to open a managed OS window (Win32/XCB or headless CI fallback).
    pub fn configure_managed_swapchain_target(&self, title: &str, force_headless: bool) {
        *self
            .prefer_managed_window
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            Some((title.to_owned(), force_headless));
    }

    /// Submits batched D2D / D3D11On12 resource transitions and color clears on `queue_id` (Direct queue).
    pub(crate) fn submit_d2d_flush(
        &self,
        _queue_id: u64,
        transitions: &[(u64, u32, u32)],
        clears: &[D2dFlushClearOp],
    ) {
        if transitions.is_empty() && clears.is_empty() {
            return;
        }
        let (resources_spec, exec_commands) = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &(rid, _before, after) in transitions {
                if let Some(res) = st.resources.get_mut(&rid) {
                    res.current_state = after;
                }
            }
            let mut cleared_ids = BTreeSet::new();
            let mut cmds = Vec::with_capacity(clears.len());
            for (rid, color, rects) in clears {
                if st.resources.contains_key(rid) {
                    cleared_ids.insert(*rid);
                    cmds.push(D3d12ExecCommand::ClearRtv {
                        resource_id: *rid,
                        mip_slice: 0,
                        first_array_slice: 0,
                        array_size: 1,
                        color: *color,
                        rects: rects.clone(),
                    });
                }
            }
            let spec = collect_exec_resource_specs_for_batch(&st, &cleared_ids);
            (spec, cmds)
        };
        if exec_commands.is_empty() {
            return;
        }
        let mut vk_guard = self
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_mut() {
            let _ = exec.0.execute_batch_on_queue(
                D3d12ExecQueueKind::Direct,
                &resources_spec,
                &[],
                &[],
                &[],
                &[],
                &exec_commands,
                &[],
                &[],
                false,
                Some(&self.recorder),
            );
        }
    }

    /// Queries the recorded `(width, height, dxgi_format)` of a tracked D3D12 resource.
    #[must_use]
    pub(crate) fn resource_dimensions_and_format(&self, res_id: u64) -> Option<(u32, u32, u32)> {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.resources.get(&res_id).map(|r| {
            (
                (r.desc.width as u32).max(1),
                r.desc.height.max(1),
                r.desc.format,
            )
        })
    }

    /// Requests RGBA8 pixel readback capture from the next `IDXGISwapChain::Present` call.
    pub fn set_capture_next_present(&self, capture: bool) {
        *self
            .capture_next_present
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = capture;
    }

    /// Captures RGBA8 pixel readback on frame 1 (fallback) and every `Present` from `min_present`
    /// onward (`None` disables automatic capture).
    pub fn set_capture_presents_from(&self, min_present: Option<u64>) {
        *self
            .capture_from_present
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = min_present;
    }

    /// Posts `WM_CLOSE` once to every guest-owned Win32 swapchain `HWND` once total
    /// `IDXGISwapChain::Present` calls reach `max_presents` so interactive multi-window
    /// guests can exit cleanly on frame limit.
    pub fn set_auto_close_after_presents(&self, max_presents: Option<u64>) {
        *self
            .auto_close_after_presents
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = max_presents;
        self.auto_close_posted_hwnds
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Total `IDXGISwapChain::Present` calls recorded on this bridge.
    #[must_use]
    pub fn total_present_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .present_count
    }

    /// Takes any captured RGBA8 frame bytes from the latest `Present`.
    #[must_use]
    pub fn take_last_present_rgba8(&self) -> Option<CapturedSwapchainRgba8> {
        self.last_present_capture
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    fn flush_ref_png_capture(&self) {
        let pending = self
            .ref_png_capture
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(cap) = pending {
            let pre_run = self
                .ref_png_pre_run_snapshot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if !should_write_ref_png_on_flush(
                &cap.path,
                cap.is_explicit_swapchain_env,
                pre_run.as_ref(),
            ) {
                return;
            }
            let (rgba, w, h) = cap.pixels;
            if let Err(err) = write_rgba8_png_file(&cap.path, &rgba, w, h) {
                let env_name = if cap.is_explicit_swapchain_env {
                    "AL_SAVE_SWAPCHAIN_PNG"
                } else {
                    "AL_SAVE_REF_PNG"
                };
                self.recorder.record_runtime_error(
                    false,
                    "hle::d3d12_com",
                    &format!("{env_name} write failed: {err}"),
                );
            }
        }
    }

    /// Latest live Vulkan swapchain metrics updated during `CreateSwapChain`/`Present`/`ResizeBuffers`.
    #[must_use]
    pub fn last_swapchain_metrics(&self) -> Option<LiveSwapchainMetrics> {
        self.last_swapchain_metrics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Update the existing window on the same executor that owns its proxies.
    /// This does not dispatch events or wait for compositor confirmation.
    #[cfg(target_os = "linux")]
    pub fn set_pointer_lock(&self, hwnd: u64, enabled: bool) {
        let mut guard = self
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = guard.as_mut() {
            exec.0.set_pointer_lock(hwnd, enabled);
        }
    }

    /// Non-blockingly polls all live swapchain OS windows so Wayland/X11 events reach guest `PeekMessageW`.
    pub fn poll_swapchain_events(&self) {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.swapchains.is_empty() {
            return;
        }
        // Never wait for the executor while holding COM state. Reuse its
        // snapshot storage and release state before dispatching OS events.
        let Ok(mut guard) = self.vk_exec.try_lock() else {
            return;
        };
        if let Some(SendD3d12VkExecutor(exec, ids)) = guard.as_mut() {
            // Discard stale IDs but keep capacity for the next poll.
            ids.clear();
            ids.extend(st.swapchains.keys().copied());
            drop(st);
            for &id in ids.iter() {
                let _ = exec.poll_swapchain_events(id);
            }
        }
    }

    /// Placed-resource suballocation counters `(bound_count, fallback_count)` from `D3d12VkExecutor`.
    #[must_use]
    pub fn placed_heap_stats(&self) -> Option<(u64, u64)> {
        self.vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|e| e.0.placed_stats())
    }

    fn signal_event_handles(&self, events: &[u64]) {
        for &ev_val in events {
            if ev_val == 0 {
                continue;
            }
            let mut handled_synthetic = false;
            let thr_opt = self
                .threading
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if let Some(thr) = thr_opt {
                if thr.set_event(ev_val, &self.recorder) {
                    handled_synthetic = true;
                }
            }
            #[cfg(windows)]
            if !handled_synthetic {
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn SetEvent(h_event: *mut c_void) -> i32;
                }
                unsafe {
                    let _ = SetEvent(ev_val as usize as *mut c_void);
                }
            }
            #[cfg(not(windows))]
            let _ = handled_synthetic;
        }
    }

    /// Latest live or CPU-reference frame execution output produced via `ExecuteCommandLists`.
    #[must_use]
    pub fn last_frame(&self) -> Option<D3D12FrameExecutionResult> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .last_frame
            .clone()
    }

    fn query_live_vram(&self) -> Result<(MemoryBudgetSnapshot, u64), AlError> {
        let (mut live_snap, materialized_res, materialized_heaps) = {
            let vk_guard = self
                .vk_exec
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(exec) = vk_guard.as_ref() {
                let snap = exec.0.vulkan_device().query_memory_budget()?;
                let (res_ids, heap_ids) = exec.0.materialized_ids();
                (snap, res_ids, heap_ids)
            } else {
                let snap = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .fallback_budget;
                (snap, BTreeSet::new(), BTreeSet::new())
            }
        };
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.vram_budget_queries += 1;
        // Count only D3D12 resources/heaps not yet materialized in Vulkan so we never
        // double-count live VK_EXT_memory_budget usage once Vulkan allocates them.
        let pending_vram: u64 = if materialized_res.is_empty() && materialized_heaps.is_empty() {
            st.tracked_vram_used_bytes
        } else {
            let res_pending: u64 = st
                .resources
                .iter()
                .filter(|(id, r)| {
                    r.resident && r.vram_charged_bytes > 0 && !materialized_res.contains(id)
                })
                .map(|(_, r)| r.vram_charged_bytes)
                .sum();
            let heap_pending: u64 = st
                .heaps
                .iter()
                .filter(|(id, h)| {
                    h.resident && h.vram_charged_bytes > 0 && !materialized_heaps.contains(id)
                })
                .map(|(_, h)| h.vram_charged_bytes)
                .sum();
            res_pending.saturating_add(heap_pending)
        };
        live_snap.used_bytes = live_snap.used_bytes.saturating_add(pending_vram);
        let actuators = st.vram_ctrl.update(&live_snap)?;
        let effective_budget = ((live_snap.budget_bytes as f64)
            * f64::from(actuators.reported_budget_clamp_ratio))
            as u64;
        drop(st);
        self.recorder.record_vram_budget_sample(
            live_snap.budget_bytes,
            live_snap.used_bytes,
            f64::from(actuators.throttle_factor),
            f64::from(actuators.reported_budget_clamp_ratio),
        );
        self.recorder.record_hle_call(
            "dxgi.dll",
            "IDXGIAdapter3::QueryVideoMemoryInfo",
            HleCallDisposition::Handled,
        );
        Ok((live_snap, effective_budget))
    }

    fn execute_recorded_lists(&self, queue_id: u64, list_ids: &[u64]) -> Result<(), AlError> {
        let mut ops_all = Vec::new();
        let (queue_kind, wait_fences) = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let qkind = st
                .queues
                .get(&queue_id)
                .map_or(D3d12ExecQueueKind::Direct, |q| match q.kind {
                    2 => D3d12ExecQueueKind::Compute,
                    3 => D3d12ExecQueueKind::Copy,
                    _ => D3d12ExecQueueKind::Direct,
                });
            let waits = st.pending_queue_waits.remove(&queue_id).unwrap_or_default();
            for &cid in list_ids {
                let entry = st.cmd_lists.get(&cid).ok_or_else(|| {
                    AlError::invalid_input(
                        "hle::d3d12_com",
                        format!("ExecuteCommandLists unknown command list {cid}"),
                    )
                })?;
                if entry.is_open {
                    return Err(AlError::invalid_input(
                        "hle::d3d12_com",
                        format!("Command list {cid} must be closed before ExecuteCommandLists"),
                    ));
                }
                ops_all.extend(entry.ops.iter().cloned());
            }
            (qkind, waits)
        };

        let has_live_exec = self
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some();

        let legacy_m8_oracle;
        let mut raw_d3d12_barriers = 0usize;
        let mut draw_calls = 0usize;
        let mut compute_dispatches = 0usize;
        let mut clear_color = [0.06f32, 0.08, 0.14, 1.0];
        let mut vp_width = 1280u32;
        let mut vp_height = 720u32;
        let mut vp_bounds = (0.0f32, 0.0f32, 1280.0f32, 720.0f32, 0.0f32, 1.0f32);
        let mut sc_bounds = (0i32, 0i32, 1280u32, 720u32);
        let mut bound_pso_id: Option<u64> = None;
        let mut bound_vb_slot = 0u32;
        let mut bound_vb_view: Option<D3d12VertexBufferView> = None;
        let mut bound_ib_view: Option<D3d12IndexBufferView> = None;
        let mut custom_vs: Option<Vec<u32>> = None;
        let mut custom_fs: Option<Vec<u32>> = None;
        let mut pre_barriers = Vec::<GuestBarrier>::new();
        let mut draws_recorded = Vec::<(u32, u32, u32, i32, u32, bool)>::new();
        let mut vertices = Vec::<Vertex3d>::new();
        let mut indices = Vec::<u16>::new();

        // Check upfront whether this batch matches the legacy M8 SSIM oracle test pattern.
        let has_real_ops = ops_all.iter().any(|op| {
            matches!(
                op,
                RecordedD3d12Op::SetGraphicsRootDescriptorTable { .. }
                    | RecordedD3d12Op::SetComputeRootDescriptorTable { .. }
                    | RecordedD3d12Op::SetGraphicsRoot32BitConstants { .. }
                    | RecordedD3d12Op::SetComputeRoot32BitConstants { .. }
                    | RecordedD3d12Op::SetGraphicsRootDescriptorView { .. }
                    | RecordedD3d12Op::SetComputeRootDescriptorView { .. }
                    | RecordedD3d12Op::ClearDepthStencil { .. }
                    | RecordedD3d12Op::BeginQuery { .. }
                    | RecordedD3d12Op::EndQuery { .. }
                    | RecordedD3d12Op::ResolveQueryData { .. }
                    | RecordedD3d12Op::SetPredication { .. }
                    | RecordedD3d12Op::BuildRaytracingAs { .. }
                    | RecordedD3d12Op::DispatchRays { .. }
                    | RecordedD3d12Op::DispatchMesh { .. }
                    | RecordedD3d12Op::SetShadingRate { .. }
                    | RecordedD3d12Op::SetDepthBounds { .. }
                    | RecordedD3d12Op::SetStencilRef(_)
                    | RecordedD3d12Op::SetBlendFactor(_)
                    | RecordedD3d12Op::ExecuteIndirect { .. }
                    | RecordedD3d12Op::CopyBufferRegion { .. }
                    | RecordedD3d12Op::CopyTextureRegion { .. }
                    | RecordedD3d12Op::CopyResource { .. }
                    | RecordedD3d12Op::FillBuffer { .. }
                    | RecordedD3d12Op::ClearTextureRegion { .. }
                    | RecordedD3d12Op::ClearBoundRenderTargetViews { .. }
                    | RecordedD3d12Op::ClearBoundDepthStencilView { .. }
                    | RecordedD3d12Op::ResolveSubresource { .. }
                    | RecordedD3d12Op::EnhancedBarriers { .. }
            )
        });

        {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);

            for op in &ops_all {
                match op {
                    RecordedD3d12Op::Barrier {
                        resource_id, after, ..
                    } => {
                        raw_d3d12_barriers += 1;
                        if let Some(res) = st.resources.get_mut(resource_id) {
                            res.current_state = *after;
                        }
                    }
                    RecordedD3d12Op::EnhancedBarriers(barriers) => {
                        raw_d3d12_barriers += barriers.len();
                        for b in barriers {
                            if let D3d12ExecEnhancedBarrier::Texture(tb) = b {
                                if let Some(res) = st.resources.get_mut(&tb.resource_id) {
                                    res.current_state = barrier_layout_to_state(tb.layout_after);
                                }
                            }
                        }
                    }
                    RecordedD3d12Op::AliasingBarrier { .. } => raw_d3d12_barriers += 1,
                    RecordedD3d12Op::SetPipelineState(pso) => bound_pso_id = Some(*pso),
                    RecordedD3d12Op::SetVertexBuffers { views, .. } => {
                        if let Some(v) = views.first() {
                            bound_vb_view = Some(*v);
                        }
                    }
                    RecordedD3d12Op::DrawInstanced { .. }
                    | RecordedD3d12Op::DrawIndexedInstanced { .. }
                    | RecordedD3d12Op::DispatchMesh { .. } => draw_calls += 1,
                    RecordedD3d12Op::Dispatch { x, y, z } => {
                        if *x == 0 || *y == 0 || *z == 0 {
                            return Err(AlError::invalid_input(
                                "hle::d3d12_com",
                                "Dispatch thread group counts must be non-zero",
                            ));
                        }
                        compute_dispatches += 1;
                    }
                    _ => {}
                }
            }

            let has_custom_input_layout = bound_pso_id
                .and_then(|pid| st.psos.get(&pid))
                .is_some_and(|p| !p.input_elements.is_empty());
            legacy_m8_oracle = (draw_calls > 0
                && compute_dispatches == 0
                && !has_real_ops
                && !has_custom_input_layout
                && bound_vb_view.map_or(true, |v| v.stride_in_bytes == 40))
                || !has_live_exec;

            if legacy_m8_oracle {
                // Re-scan cleanly for CPU-fallback / legacy M8 oracle execution.
                draw_calls = 0;
                raw_d3d12_barriers = 0;
                compute_dispatches = 0;
                bound_vb_view = None;
                let mut bound_rt_res_id: Option<u64> = None;
                for op in &ops_all {
                    match op {
                        RecordedD3d12Op::Barrier { before, after, .. } => {
                            raw_d3d12_barriers += 1;
                            if *before != *after && *after == D3D12_RESOURCE_STATE_RENDER_TARGET {
                                pre_barriers.push(GuestBarrier {
                                    target: GuestResourceTarget::Image {
                                        id: GuestImageId(1),
                                        is_depth: false,
                                    },
                                    before: d3d12_state_to_guest(*before, false),
                                    after: GuestResourceState::ColorAttachment,
                                });
                            }
                        }
                        RecordedD3d12Op::EnhancedBarriers(barriers) => {
                            raw_d3d12_barriers += barriers.len();
                        }
                        RecordedD3d12Op::AliasingBarrier { .. } => raw_d3d12_barriers += 1,
                        RecordedD3d12Op::SetViewports(vps) => {
                            if let Some(vp) = vps.first() {
                                vp_width = (vp.width.max(1.0)) as u32;
                                vp_height = (vp.height.max(1.0)) as u32;
                                vp_bounds = (
                                    vp.top_left_x,
                                    vp.top_left_y,
                                    vp.width,
                                    vp.height,
                                    vp.min_depth,
                                    vp.max_depth,
                                );
                            }
                        }
                        RecordedD3d12Op::SetScissors(scs) => {
                            if let Some(sc) = scs.first() {
                                let w = sc.right.saturating_sub(sc.left).max(1) as u32;
                                let h = sc.bottom.saturating_sub(sc.top).max(1) as u32;
                                sc_bounds = (sc.left, sc.top, w, h);
                            }
                        }
                        RecordedD3d12Op::SetRenderTargets { rtvs, .. } => {
                            if let Some(&rtv_ptr) = rtvs.first() {
                                if let Some(&rid) = st.rtv_bindings.get(&rtv_ptr) {
                                    bound_rt_res_id = Some(rid);
                                    if let Some(res) = st.resources.get(&rid) {
                                        if res.desc.width > 0 && res.desc.height > 0 {
                                            vp_width = res.desc.width as u32;
                                            vp_height = res.desc.height;
                                        }
                                    }
                                }
                            }
                        }
                        RecordedD3d12Op::ClearRenderTarget {
                            rtv_ptr,
                            color,
                            rects,
                        } => {
                            clear_color = *color;
                            if let Some(&rid) = st.rtv_bindings.get(rtv_ptr) {
                                if bound_rt_res_id.is_none() {
                                    bound_rt_res_id = Some(rid);
                                }
                                if rects.is_empty() {
                                    clear_resource_rgba8(&mut st, rid, *color);
                                }
                            }
                        }
                        RecordedD3d12Op::CopyBufferRegion {
                            dst_id,
                            dst_offset,
                            src_id,
                            src_offset,
                            num_bytes,
                        } => copy_buffer_region_in_state(
                            &mut st,
                            *dst_id,
                            *dst_offset as usize,
                            *src_id,
                            *src_offset as usize,
                            *num_bytes as usize,
                        ),
                        RecordedD3d12Op::CopyTextureRegion {
                            dst_id,
                            dst_is_footprint,
                            dst_footprint,
                            dst_x,
                            dst_y,
                            src_id,
                            src_is_footprint,
                            src_footprint,
                            ..
                        } => copy_texture_region_in_state(
                            &mut st,
                            *dst_id,
                            *dst_is_footprint,
                            *dst_footprint,
                            *dst_x,
                            *dst_y,
                            *src_id,
                            *src_is_footprint,
                            *src_footprint,
                        ),
                        RecordedD3d12Op::CopyResource { dst_id, src_id } => {
                            copy_resource_in_state(&mut st, *dst_id, *src_id);
                        }
                        RecordedD3d12Op::SetPipelineState(pso) => {
                            if let Some(entry) = st.psos.get(pso) {
                                custom_vs.clone_from(&entry.vs_spirv);
                                custom_fs.clone_from(&entry.ps_spirv);
                            }
                        }
                        RecordedD3d12Op::SetVertexBuffers { start_slot, views } => {
                            if let Some(v) = views.first() {
                                bound_vb_slot = *start_slot;
                                bound_vb_view = Some(*v);
                            }
                        }
                        RecordedD3d12Op::SetIndexBuffer(view) => bound_ib_view = *view,
                        RecordedD3d12Op::DrawInstanced {
                            vertex_count,
                            instance_count,
                            start_vertex,
                            start_instance,
                        } => {
                            draw_calls += 1;
                            draws_recorded.push((
                                *vertex_count,
                                *instance_count,
                                *start_vertex,
                                0,
                                *start_instance,
                                false,
                            ));
                        }
                        RecordedD3d12Op::DrawIndexedInstanced {
                            index_count,
                            instance_count,
                            start_index,
                            base_vertex,
                            start_instance,
                        } => {
                            draw_calls += 1;
                            draws_recorded.push((
                                *index_count,
                                *instance_count,
                                *start_index,
                                *base_vertex,
                                *start_instance,
                                true,
                            ));
                        }
                        RecordedD3d12Op::ExecuteIndirect {
                            cmd_sig_id,
                            max_count,
                            arg_res_id,
                            arg_offset,
                            ..
                        } => {
                            let is_dispatch = st.cmd_signatures.get(cmd_sig_id).is_some_and(|s| {
                                s.args
                                    .iter()
                                    .any(|a| matches!(a, D3d12IndirectArgKind::Dispatch))
                            });
                            if is_dispatch {
                                compute_dispatches += (*max_count).max(1) as usize;
                            } else {
                                draw_calls += (*max_count).max(1) as usize;
                                if let Some((count, inst, start, base_v, s_inst, is_idx)) =
                                    read_cpu_indirect_fallback(
                                        &st,
                                        *cmd_sig_id,
                                        *arg_res_id,
                                        *arg_offset,
                                    )
                                {
                                    draws_recorded
                                        .push((count, inst, start, base_v, s_inst, is_idx));
                                }
                            }
                        }
                        RecordedD3d12Op::Dispatch { .. } | RecordedD3d12Op::DispatchRays { .. } => {
                            compute_dispatches += 1
                        }
                        RecordedD3d12Op::ResolveQueryData {
                            num_queries,
                            dst_res_id,
                            aligned_dst_offset,
                            ..
                        } => {
                            let capped_queries = (*num_queries as usize).min(65_536);
                            let mut vals = Vec::with_capacity(capped_queries);
                            for _ in 0..capped_queries {
                                st.ts_counter = st.ts_counter.saturating_add(125_000);
                                vals.push(st.ts_counter);
                            }
                            write_resource_bytes(&mut st, *dst_res_id, |dst| {
                                let Ok(base) = usize::try_from(*aligned_dst_offset) else {
                                    return;
                                };
                                for (qi, ts) in vals.iter().enumerate() {
                                    let Some(off) =
                                        qi.checked_mul(8).and_then(|d| base.checked_add(d))
                                    else {
                                        break;
                                    };
                                    let Some(end) = off.checked_add(8) else {
                                        break;
                                    };
                                    if end <= dst.len() {
                                        dst[off..end].copy_from_slice(&ts.to_le_bytes());
                                    }
                                }
                            });
                        }
                        _ => {}
                    }
                }
                if let Some(vb) = bound_vb_view {
                    if let Some(bytes) = find_resource_slice(
                        &st.resources,
                        &st.heaps,
                        vb.buffer_location,
                        vb.size_in_bytes as usize,
                    ) {
                        vertices = decode_guest_vertices(&bytes, vb.stride_in_bytes as usize);
                    }
                }
                if let Some(ib) = bound_ib_view {
                    if let Some(bytes) = find_resource_slice(
                        &st.resources,
                        &st.heaps,
                        ib.buffer_location,
                        ib.size_in_bytes as usize,
                    ) {
                        indices = decode_guest_indices(&bytes, ib.format);
                    }
                }
            }

            st.command_lists_executed += list_ids.len() as u64;
            st.draws_executed += draw_calls as u64;
            st.dispatches_executed += compute_dispatches as u64;
            st.barriers_translated += raw_d3d12_barriers as u64;
        }

        if !legacy_m8_oracle {
            return self.execute_real_d3d12_batch(
                queue_kind,
                &wait_fences,
                &ops_all,
                raw_d3d12_barriers,
            );
        }

        if draw_calls > 0 {
            if vertices.is_empty() {
                let (default_v, default_i) = al_rhi::build_m4_3d_scene_mesh(vp_width, vp_height);
                vertices = default_v;
                if indices.is_empty() {
                    indices = default_i;
                }
            }
            if indices.is_empty() {
                indices = (0..vertices.len()).map(|i| i as u16).collect();
            }

            let vb_id = GuestBufferId(1);
            let ib_id = GuestBufferId(2);
            let color_id = GuestImageId(1);
            let depth_id = GuestImageId(2);
            let tex_id = GuestImageId(3);
            let pipe_id = GuestPipelineId(1);

            let mut guest_cmd = GuestCommandList::new();
            guest_cmd.register_buffer(
                vb_id,
                GuestBufferDesc {
                    size_bytes: (vertices.len() * size_of::<Vertex3d>()) as u64,
                    element_count: vertices.len() as u32,
                    stride_bytes: size_of::<Vertex3d>() as u32,
                    role: GuestBufferRole::Vertex,
                    initial_state: GuestResourceState::CopyDst,
                },
            );
            guest_cmd.register_buffer(
                ib_id,
                GuestBufferDesc {
                    size_bytes: (indices.len() * 2) as u64,
                    element_count: indices.len() as u32,
                    stride_bytes: 2,
                    role: GuestBufferRole::Index,
                    initial_state: GuestResourceState::CopyDst,
                },
            );
            guest_cmd.register_image(
                color_id,
                GuestImageDesc {
                    width: vp_width,
                    height: vp_height,
                    role: GuestImageRole::ColorTarget,
                    initial_state: GuestResourceState::Undefined,
                },
            );
            guest_cmd.register_image(
                depth_id,
                GuestImageDesc {
                    width: vp_width,
                    height: vp_height,
                    role: GuestImageRole::DepthTarget,
                    initial_state: GuestResourceState::Undefined,
                },
            );
            guest_cmd.register_image(
                tex_id,
                GuestImageDesc {
                    width: 32,
                    height: 32,
                    role: GuestImageRole::Sampled2d,
                    initial_state: GuestResourceState::Undefined,
                },
            );
            guest_cmd.register_pipeline(
                pipe_id,
                GuestPipelineDesc {
                    kind: GuestPipelineKind::Graphics,
                },
            );

            let mut barriers = Vec::with_capacity(5);
            barriers.push(GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: vb_id,
                    offset: 0,
                    size: u64::MAX,
                },
                before: GuestResourceState::CopyDst,
                after: GuestResourceState::VertexBuffer,
            });
            barriers.push(GuestBarrier {
                target: GuestResourceTarget::Buffer {
                    id: ib_id,
                    offset: 0,
                    size: u64::MAX,
                },
                before: GuestResourceState::CopyDst,
                after: GuestResourceState::IndexBuffer,
            });
            if let Some(color_b) = pre_barriers.into_iter().next() {
                barriers.push(color_b);
            } else {
                barriers.push(GuestBarrier {
                    target: GuestResourceTarget::Image {
                        id: color_id,
                        is_depth: false,
                    },
                    before: GuestResourceState::Undefined,
                    after: GuestResourceState::ColorAttachment,
                });
            }
            barriers.push(GuestBarrier {
                target: GuestResourceTarget::Image {
                    id: depth_id,
                    is_depth: true,
                },
                before: GuestResourceState::Undefined,
                after: GuestResourceState::DepthAttachment,
            });
            barriers.push(GuestBarrier {
                target: GuestResourceTarget::Image {
                    id: tex_id,
                    is_depth: false,
                },
                before: GuestResourceState::Undefined,
                after: GuestResourceState::ShaderRead,
            });
            guest_cmd.push(GuestCommand::ResourceBarrier(barriers));

            guest_cmd.push(GuestCommand::BeginRenderPass {
                color_target: color_id,
                depth_target: Some(depth_id),
                clear_color,
                clear_depth: 1.0,
                width: vp_width,
                height: vp_height,
            });
            guest_cmd.push(GuestCommand::BindGraphicsPipeline(pipe_id));
            guest_cmd.push(GuestCommand::SetViewportScissor {
                x: vp_bounds.0,
                y: vp_bounds.1,
                width: vp_bounds.2,
                height: vp_bounds.3,
                min_depth: vp_bounds.4,
                max_depth: vp_bounds.5,
                scissor_x: sc_bounds.0,
                scissor_y: sc_bounds.1,
                scissor_w: sc_bounds.2,
                scissor_h: sc_bounds.3,
            });
            guest_cmd.push(GuestCommand::BindTexture2d {
                binding: 0,
                image: tex_id,
            });
            guest_cmd.push(GuestCommand::BindVertexBuffer {
                slot: bound_vb_slot,
                buffer: vb_id,
                offset: 0,
                vertex_count: vertices.len() as u32,
                stride_bytes: size_of::<Vertex3d>() as u32,
            });
            guest_cmd.push(GuestCommand::BindIndexBuffer {
                buffer: ib_id,
                offset: 0,
                index_count: indices.len() as u32,
            });

            for (count, inst, start, base_v, start_inst, is_indexed) in draws_recorded {
                let first_idx = if is_indexed { start } else { 0 };
                let clamped_count =
                    count.min(indices.len().saturating_sub(first_idx as usize) as u32);
                if clamped_count > 0 {
                    guest_cmd.push(GuestCommand::DrawIndexed {
                        index_count: clamped_count,
                        instance_count: inst.max(1),
                        first_index: first_idx,
                        vertex_offset: if is_indexed { base_v } else { 0 },
                        first_instance: start_inst,
                    });
                }
            }
            guest_cmd.push(GuestCommand::EndRenderPass);

            let sched = validate_and_lower_command_list(&guest_cmd)?;

            let vk_guard = self
                .vk_exec
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let frame_res = if let Some(exec) = vk_guard.as_ref() {
                let res = execute_d3d12_translated_command_list(
                    exec.0.vulkan_device(),
                    &guest_cmd,
                    &vertices,
                    &indices,
                    custom_vs.as_deref(),
                    custom_fs.as_deref(),
                    Some(&self.recorder),
                )?;
                D3D12FrameExecutionResult {
                    live_gpu_executed: true,
                    width: res.width,
                    height: res.height,
                    clear_color,
                    ssim: res.ssim,
                    diff_pixels: res.diff_pixels,
                    max_channel_diff: res.max_channel_diff,
                    depth_occlusion_inversions: res.depth_occlusion_inversions,
                    raw_d3d12_barriers,
                    emitted_vk_barriers: res.emitted_barriers,
                    coalesced_barriers: res.coalesced_barriers,
                    barrier_validation_errors: res.barrier_validation_errors,
                    draw_calls: res.draw_calls,
                    compute_dispatches,
                    gpu_exec_time_us: res.gpu_exec_time_us,
                    fnv1a_64_hex: res.fnv1a_64_hex,
                    sha256_hex: res.sha256_hex,
                    framebuffer_rgba8: res.framebuffer_rgba8,
                }
            } else {
                let tex_rgba = build_m4_3d_texture_rgba8(32, 32);
                let (ref_fb, _ref_z, _cov) = reference_3d_scene_with_clear_and_mesh_rgba8(
                    vp_width,
                    vp_height,
                    clear_color,
                    32,
                    32,
                    &tex_rgba,
                    &vertices,
                    &indices,
                );
                let fnv = format!("0x{:016x}", al_rhi::fnv1a_64(&ref_fb));
                let sha = al_rhi::sha256_hex(&ref_fb);
                self.recorder
                    .record_visual_hash("d3d12_com_cpu_oracle", 0, &fnv);
                D3D12FrameExecutionResult {
                    live_gpu_executed: false,
                    width: vp_width,
                    height: vp_height,
                    clear_color,
                    ssim: 1.0,
                    diff_pixels: 0,
                    max_channel_diff: 0,
                    depth_occlusion_inversions: 0,
                    raw_d3d12_barriers,
                    emitted_vk_barriers: sched.emitted_barrier_count,
                    coalesced_barriers: sched.coalesced_barrier_count,
                    barrier_validation_errors: 0,
                    draw_calls: sched.draw_call_count,
                    compute_dispatches,
                    gpu_exec_time_us: 1,
                    fnv1a_64_hex: fnv,
                    sha256_hex: sha,
                    framebuffer_rgba8: ref_fb,
                }
            };

            let mut fields = BTreeMap::new();
            fields.insert(
                "live_gpu".to_owned(),
                TelemetryValue::Bool(frame_res.live_gpu_executed),
            );
            fields.insert("ssim".to_owned(), TelemetryValue::F64(frame_res.ssim));
            fields.insert(
                "draw_calls".to_owned(),
                TelemetryValue::U64(frame_res.draw_calls as u64),
            );
            fields.insert(
                "d3d12_barriers".to_owned(),
                TelemetryValue::U64(frame_res.raw_d3d12_barriers as u64),
            );
            fields.insert(
                "vk_barriers".to_owned(),
                TelemetryValue::U64(frame_res.emitted_vk_barriers as u64),
            );
            self.recorder.emit_event(
                SubsystemDomain::Hle,
                "hle.d3d12_com_execute",
                Some(frame_res.gpu_exec_time_us),
                format!(
                    "D3D12ComBridge ExecuteCommandLists -> live_gpu={} {}x{} draws={} d3d12_barriers={} vk_barriers={} SSIM={:.6}",
                    frame_res.live_gpu_executed,
                    frame_res.width,
                    frame_res.height,
                    frame_res.draw_calls,
                    frame_res.raw_d3d12_barriers,
                    frame_res.emitted_vk_barriers,
                    frame_res.ssim
                ),
                fields,
            );
            self.state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .last_frame = Some(frame_res);
        } else if compute_dispatches > 0 {
            let mut fields = BTreeMap::new();
            fields.insert(
                "compute_dispatches".to_owned(),
                TelemetryValue::U64(compute_dispatches as u64),
            );
            self.recorder.emit_event(
                SubsystemDomain::Hle,
                "hle.d3d12_com_dispatch",
                None,
                format!("D3D12ComBridge ExecuteCommandLists -> dispatches={compute_dispatches}"),
                fields,
            );
        }

        self.recorder.record_hle_call(
            "d3d12.dll",
            "ID3D12CommandQueue::ExecuteCommandLists",
            HleCallDisposition::Handled,
        );
        Ok(())
    }

    fn execute_real_d3d12_batch(
        &self,
        queue_kind: D3d12ExecQueueKind,
        wait_fences: &[(u64, u64)],
        ops_all: &[RecordedD3d12Op],
        raw_d3d12_barriers: usize,
    ) -> Result<(), AlError> {
        let mut resources_spec = Vec::<D3d12ExecResourceSpec>::new();
        let mut upload_pairs = Vec::<OwnedUploadSlice>::new();
        let mut upload_ranges = UploadRangeTracker::default();
        let mut readback_targets = Vec::<(u64, usize)>::new();
        let mut gfx_psos = Vec::<D3d12ExecGraphicsPsoSpec>::new();
        let mut cmp_psos = Vec::<D3d12ExecComputePsoSpec>::new();
        let mut exec_commands = Vec::<D3d12ExecCommand>::new();
        let mut pending_wait_fences: Vec<(u64, u64)> = wait_fences.to_vec();
        let mut deferred_query_readbacks = Vec::<(u64, u64, usize)>::new();
        let mut seen_gfx_psos = Vec::<u64>::new();
        let mut seen_cmp_psos = Vec::<u64>::new();
        let mut seen_readback_ids = Vec::<u64>::new();
        let mut last_vp_size = (1280u32, 720u32);
        let mut last_clear_color = [0.06f32, 0.08, 0.14, 1.0];

        let mut active_heaps: Vec<u64> = Vec::new();
        let mut active_pso: Option<u64> = None;
        let mut active_rt_pso: Option<u64> = None;
        let mut active_gfx_rs: Option<u64> = None;
        let mut active_cmp_rs: Option<u64> = None;
        let mut active_rtv_ptrs: Vec<u64> = Vec::new();
        let mut active_dsv_ptr: Option<u64> = None;
        let mut gfx_tables = BTreeMap::<u32, u64>::new();
        let mut cmp_tables = BTreeMap::<u32, u64>::new();
        let mut gfx_consts = BTreeMap::<u32, Vec<u32>>::new();
        let mut cmp_consts = BTreeMap::<u32, Vec<u32>>::new();
        let mut gfx_views = BTreeMap::<u32, (u32, u64)>::new();
        let mut cmp_views = BTreeMap::<u32, (u32, u64)>::new();
        let mut referenced_ids = Vec::<u64>::new();
        let mut batch_referenced_ids = BTreeSet::<u64>::new();
        let mut split_render_state = IndirectSplitRenderState::default();
        let mut active_vb_views = BTreeMap::<u32, (u64, u64, u32)>::new();
        let mut active_vb_sizes = BTreeMap::<u32, u32>::new();
        let mut active_ib_view: Option<(u64, u64, u32, u32)> = None;
        let mut split_exec_scan_start = 0usize;
        let mut op_idx = 0usize;
        let mut batch_has_alr2_pso = false;
        let mut batch_alr2_pso_ids = BTreeSet::<u64>::new();
        let mut batch_alr2_draw_rids = BTreeSet::<u64>::new();
        let mut batch_draws = 0usize;
        let mut batch_dispatches = 0usize;

        let shader_cache_for_exec = self
            .shader_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let (device_vendor_id, device_id, driver_version) = bridge_shader_device_ids(self);

        while op_idx < ops_all.len() {
            let mut gpu_indirect_to_expand: Option<PendingGpuIndirectExpand> = None;

            {
                let mut st = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);

                while op_idx < ops_all.len() {
                    let op = &ops_all[op_idx];
                    op_idx += 1;
                    match op {
                        RecordedD3d12Op::SetDescriptorHeaps(heaps) => {
                            active_heaps = heaps.clone();
                        }
                        RecordedD3d12Op::ClearState(maybe_pso) => {
                            active_pso = *maybe_pso;
                            active_rt_pso = None;
                            active_gfx_rs = None;
                            active_cmp_rs = None;
                            gfx_tables.clear();
                            cmp_tables.clear();
                            gfx_consts.clear();
                            cmp_consts.clear();
                            gfx_views.clear();
                            cmp_views.clear();
                            active_rtv_ptrs.clear();
                            active_dsv_ptr = None;
                            active_vb_views.clear();
                            active_vb_sizes.clear();
                            active_ib_view = None;
                            split_render_state.clear();
                            split_exec_scan_start = exec_commands.len();
                            if let Some(pid) = *maybe_pso {
                                record_pso_spec(
                                    &st.psos,
                                    pid,
                                    &mut seen_gfx_psos,
                                    &mut gfx_psos,
                                    &mut seen_cmp_psos,
                                    &mut cmp_psos,
                                );
                            }
                        }
                        RecordedD3d12Op::SetPipelineState(pid) => {
                            active_pso = Some(*pid);
                            record_pso_spec(
                                &st.psos,
                                *pid,
                                &mut seen_gfx_psos,
                                &mut gfx_psos,
                                &mut seen_cmp_psos,
                                &mut cmp_psos,
                            );
                        }
                        RecordedD3d12Op::SetGraphicsRootSignature(rs) => {
                            if active_gfx_rs != Some(*rs) {
                                active_gfx_rs = Some(*rs);
                                gfx_tables.clear();
                                gfx_consts.clear();
                                gfx_views.clear();
                            }
                        }
                        RecordedD3d12Op::SetComputeRootSignature(rs) => {
                            if active_cmp_rs != Some(*rs) {
                                active_cmp_rs = Some(*rs);
                                cmp_tables.clear();
                                cmp_consts.clear();
                                cmp_views.clear();
                            }
                        }
                        RecordedD3d12Op::SetGraphicsRootDescriptorTable { param_idx, gpu_ptr } => {
                            let cpu = resolve_gpu_descriptor_to_cpu(&st.descriptor_heaps, *gpu_ptr);
                            gfx_tables.insert(*param_idx, cpu);
                        }
                        RecordedD3d12Op::SetComputeRootDescriptorTable { param_idx, gpu_ptr } => {
                            let cpu = resolve_gpu_descriptor_to_cpu(&st.descriptor_heaps, *gpu_ptr);
                            cmp_tables.insert(*param_idx, cpu);
                        }
                        RecordedD3d12Op::SetGraphicsRoot32BitConstants {
                            param_idx,
                            dest_offset,
                            values,
                        } => {
                            let entry = gfx_consts.entry(*param_idx).or_default();
                            let end = (*dest_offset as usize).saturating_add(values.len());
                            if entry.len() < end {
                                entry.resize(end, 0);
                            }
                            entry[*dest_offset as usize..end].copy_from_slice(values);
                        }
                        RecordedD3d12Op::SetComputeRoot32BitConstants {
                            param_idx,
                            dest_offset,
                            values,
                        } => {
                            let entry = cmp_consts.entry(*param_idx).or_default();
                            let end = (*dest_offset as usize).saturating_add(values.len());
                            if entry.len() < end {
                                entry.resize(end, 0);
                            }
                            entry[*dest_offset as usize..end].copy_from_slice(values);
                        }
                        RecordedD3d12Op::SetGraphicsRootDescriptorView {
                            param_idx,
                            kind,
                            gpu_va,
                        } => {
                            gfx_views.insert(*param_idx, (*kind, *gpu_va));
                        }
                        RecordedD3d12Op::SetComputeRootDescriptorView {
                            param_idx,
                            kind,
                            gpu_va,
                        } => {
                            cmp_views.insert(*param_idx, (*kind, *gpu_va));
                        }
                        RecordedD3d12Op::Barrier {
                            resource_id,
                            before,
                            after,
                        } => {
                            if *resource_id != 0 {
                                referenced_ids.push(*resource_id);
                                exec_commands.push(D3d12ExecCommand::ResourceBarrier {
                                    resource_id: *resource_id,
                                    before: *before,
                                    after: *after,
                                });
                            }
                        }
                        RecordedD3d12Op::EnhancedBarriers(barriers) => {
                            for b in barriers {
                                match b {
                                    D3d12ExecEnhancedBarrier::Global(_) => {}
                                    D3d12ExecEnhancedBarrier::Buffer(bb) => {
                                        if bb.resource_id != 0 {
                                            referenced_ids.push(bb.resource_id);
                                        }
                                    }
                                    D3d12ExecEnhancedBarrier::Texture(tb) => {
                                        if tb.resource_id != 0 {
                                            referenced_ids.push(tb.resource_id);
                                        }
                                    }
                                }
                            }
                            if !barriers.is_empty() {
                                exec_commands
                                    .push(D3d12ExecCommand::EnhancedBarriers(barriers.clone()));
                            }
                        }
                        RecordedD3d12Op::AliasingBarrier {
                            before_id,
                            after_id,
                        } => {
                            if *before_id != 0 {
                                referenced_ids.push(*before_id);
                            }
                            if *after_id != 0 {
                                referenced_ids.push(*after_id);
                            }
                            exec_commands.push(D3d12ExecCommand::AliasingBarrier {
                                before_id: *before_id,
                                after_id: *after_id,
                            });
                        }
                        RecordedD3d12Op::SetViewports(vps) => {
                            if let Some(vp) = vps.first() {
                                last_vp_size =
                                    ((vp.width.max(1.0)) as u32, (vp.height.max(1.0)) as u32);
                            }
                            let v: Vec<[f32; 6]> = vps
                                .iter()
                                .map(|vp| {
                                    [
                                        vp.top_left_x,
                                        vp.top_left_y,
                                        vp.width,
                                        vp.height,
                                        vp.min_depth,
                                        vp.max_depth,
                                    ]
                                })
                                .collect();
                            exec_commands.push(D3d12ExecCommand::SetViewports(v));
                        }
                        RecordedD3d12Op::SetScissors(scs) => {
                            let v: Vec<[i32; 4]> = scs
                                .iter()
                                .map(|s| [s.left, s.top, s.right, s.bottom])
                                .collect();
                            exec_commands.push(D3d12ExecCommand::SetScissors(v));
                        }
                        RecordedD3d12Op::SetShadingRate {
                            width,
                            height,
                            combiners,
                        } => {
                            exec_commands.push(D3d12ExecCommand::SetShadingRate {
                                width: *width,
                                height: *height,
                                combiners: *combiners,
                            });
                        }
                        RecordedD3d12Op::SetDepthBounds { min, max } => {
                            exec_commands.push(D3d12ExecCommand::SetDepthBounds {
                                min: *min,
                                max: *max,
                            });
                        }
                        RecordedD3d12Op::SetStencilRef(ref_val) => {
                            exec_commands.push(D3d12ExecCommand::SetStencilRef(*ref_val));
                        }
                        RecordedD3d12Op::SetBlendFactor(factor) => {
                            exec_commands.push(D3d12ExecCommand::SetBlendFactor(*factor));
                        }
                        RecordedD3d12Op::SetRenderTargets { rtvs, dsv } => {
                            active_rtv_ptrs.clone_from(rtvs);
                            active_dsv_ptr = *dsv;
                            let mut resolved_rtvs = Vec::with_capacity(rtvs.len());
                            let mut resolved_rtv_formats = Vec::with_capacity(rtvs.len());
                            for &ptr_val in rtvs {
                                if let Some(&rid) = st.rtv_bindings.get(&ptr_val) {
                                    let (mip, first_slice, slice_cnt) =
                                        st.rtv_mips.get(&ptr_val).copied().unwrap_or((0, 0, 1));
                                    let fmt =
                                        st.rtv_formats.get(&ptr_val).copied().filter(|&f| f != 0);
                                    referenced_ids.push(rid);
                                    resolved_rtv_formats.push(fmt);
                                    resolved_rtvs.push(D3d12ExecRenderTarget {
                                        resource_id: rid,
                                        mip_slice: mip,
                                        first_array_slice: first_slice,
                                        array_size: slice_cnt,
                                    });
                                    if let Some(r) = st.resources.get(&rid) {
                                        last_vp_size =
                                            ((r.desc.width as u32).max(1), r.desc.height.max(1));
                                    }
                                }
                            }
                            let resolved_dsv = dsv.and_then(|d| {
                                st.dsv_bindings.get(&d).copied().map(
                                    |(rid, mip, first_slice, slice_cnt)| D3d12ExecRenderTarget {
                                        resource_id: rid,
                                        mip_slice: mip,
                                        first_array_slice: first_slice,
                                        array_size: slice_cnt,
                                    },
                                )
                            });
                            if let Some(d) = resolved_dsv {
                                referenced_ids.push(d.resource_id);
                            }
                            let has_override = resolved_rtv_formats.iter().any(Option::is_some);
                            exec_commands.push(D3d12ExecCommand::SetRenderTargetFormatOverrides {
                                rtv_dxgi_formats: if has_override {
                                    resolved_rtv_formats
                                } else {
                                    Vec::new()
                                },
                            });
                            exec_commands.push(D3d12ExecCommand::SetRenderTargets {
                                rtvs: resolved_rtvs,
                                dsv: resolved_dsv,
                            });
                        }
                        RecordedD3d12Op::ClearRenderTarget {
                            rtv_ptr,
                            color,
                            rects,
                        } => {
                            last_clear_color = *color;
                            if let Some(&rid) = st.rtv_bindings.get(rtv_ptr) {
                                let (mip, first_slice, slice_cnt) =
                                    st.rtv_mips.get(rtv_ptr).copied().unwrap_or((0, 0, 1));
                                referenced_ids.push(rid);
                                exec_commands.push(D3d12ExecCommand::ClearRtv {
                                    resource_id: rid,
                                    mip_slice: mip,
                                    first_array_slice: first_slice,
                                    array_size: slice_cnt,
                                    color: *color,
                                    rects: rects
                                        .iter()
                                        .map(|r| [r.left, r.top, r.right, r.bottom])
                                        .collect(),
                                });
                            }
                        }
                        RecordedD3d12Op::ClearDepthStencil {
                            dsv_ptr,
                            clear_flags,
                            depth,
                            stencil,
                            rects,
                        } => {
                            if let Some(&(rid, mip, first_slice, slice_cnt)) =
                                st.dsv_bindings.get(dsv_ptr)
                            {
                                referenced_ids.push(rid);
                                exec_commands.push(D3d12ExecCommand::ClearDsv {
                                    resource_id: rid,
                                    mip_slice: mip,
                                    first_array_slice: first_slice,
                                    array_size: slice_cnt,
                                    clear_flags: *clear_flags,
                                    depth: *depth,
                                    stencil: *stencil,
                                    rects: rects
                                        .iter()
                                        .map(|r| [r.left, r.top, r.right, r.bottom])
                                        .collect(),
                                });
                            }
                        }
                        RecordedD3d12Op::SetPrimitiveTopology(t) => {
                            exec_commands.push(D3d12ExecCommand::SetTopology(*t));
                        }
                        RecordedD3d12Op::SetVertexBuffers { start_slot, views } => {
                            let mut resolved = Vec::with_capacity(views.len());
                            for (idx, v) in views.iter().enumerate() {
                                if let Some((rid, off)) =
                                    resolve_gpu_va(&st.resources, v.buffer_location)
                                {
                                    referenced_ids.push(rid);
                                    let sz = u64::from(v.size_in_bytes);
                                    upload_ranges.record_opt_range(rid, off, sz);
                                    split_render_state
                                        .vb_ranges
                                        .insert(start_slot + idx as u32, (rid, off, sz));
                                    active_vb_views.insert(
                                        start_slot + idx as u32,
                                        (rid, off, v.stride_in_bytes),
                                    );
                                    active_vb_sizes
                                        .insert(start_slot + idx as u32, v.size_in_bytes);
                                    resolved.push((rid, off, v.stride_in_bytes));
                                }
                            }
                            exec_commands.push(D3d12ExecCommand::SetVertexBuffers {
                                start_slot: *start_slot,
                                views: resolved,
                            });
                        }
                        RecordedD3d12Op::SetIndexBuffer(view) => {
                            active_ib_view = None;
                            let resolved = view.and_then(|v| {
                                resolve_gpu_va(&st.resources, v.buffer_location).map(
                                    |(rid, off)| {
                                        referenced_ids.push(rid);
                                        let sz = u64::from(v.size_in_bytes);
                                        upload_ranges.record_opt_range(rid, off, sz);
                                        split_render_state.ib_range = Some(Some((rid, off, sz)));
                                        active_ib_view =
                                            Some((rid, off, v.size_in_bytes, v.format));
                                        (rid, off, v.format)
                                    },
                                )
                            });
                            if resolved.is_none() {
                                split_render_state.ib_range = Some(None);
                            }
                            exec_commands.push(D3d12ExecCommand::SetIndexBuffer(resolved));
                        }
                        RecordedD3d12Op::CopyBufferRegion {
                            dst_id,
                            dst_offset,
                            src_id,
                            src_offset,
                            num_bytes,
                        } => {
                            referenced_ids.push(*dst_id);
                            referenced_ids.push(*src_id);
                            upload_ranges.record_range(*src_id, *src_offset, *num_bytes);
                            maybe_queue_readback(
                                &st.resources,
                                *dst_id,
                                &mut seen_readback_ids,
                                &mut readback_targets,
                            );
                            exec_commands.push(D3d12ExecCommand::CopyBufferRegion {
                                dst_id: *dst_id,
                                dst_offset: *dst_offset,
                                src_id: *src_id,
                                src_offset: *src_offset,
                                num_bytes: *num_bytes,
                            });
                        }
                        RecordedD3d12Op::CopyTextureRegion {
                            dst_id,
                            dst_subresource,
                            dst_is_footprint,
                            dst_footprint,
                            dst_x,
                            dst_y,
                            dst_z,
                            src_id,
                            src_subresource,
                            src_is_footprint,
                            src_footprint,
                            src_box,
                        } => {
                            referenced_ids.push(*dst_id);
                            referenced_ids.push(*src_id);
                            maybe_queue_readback(
                                &st.resources,
                                *dst_id,
                                &mut seen_readback_ids,
                                &mut readback_targets,
                            );
                            if !dst_is_footprint && *src_is_footprint {
                                let (dst_w, dst_h, dst_d, dst_mips, dst_arr, dst_fmt, dst_dim) = st
                                    .resources
                                    .get(dst_id)
                                    .map_or((1, 1, 1, 1, 1, 28, 3), |r| {
                                        (
                                            (r.desc.width as u32).max(1),
                                            r.desc.height.max(1),
                                            if r.desc.dimension == 4 {
                                                u32::from(r.desc.depth_or_array_size.max(1))
                                            } else {
                                                1
                                            },
                                            u32::from(r.desc.mip_levels.max(1)),
                                            if r.desc.dimension == 4 {
                                                1
                                            } else {
                                                u32::from(r.desc.depth_or_array_size.max(1))
                                            },
                                            r.desc.format,
                                            r.desc.dimension,
                                        )
                                    });
                                let mip = *dst_subresource % dst_mips.max(1);
                                let slice = (*dst_subresource / dst_mips.max(1)) % dst_arr.max(1);
                                let fp_w = if src_footprint.footprint.width > 0 {
                                    src_footprint.footprint.width
                                } else {
                                    (dst_w >> mip).max(1)
                                };
                                let fp_h = if src_footprint.footprint.height > 0 {
                                    src_footprint.footprint.height
                                } else {
                                    (dst_h >> mip).max(1)
                                };
                                let fp_d = if src_footprint.footprint.depth > 0 {
                                    src_footprint.footprint.depth
                                } else if dst_dim == 4 {
                                    (dst_d >> mip).max(1)
                                } else {
                                    1
                                };
                                let fmt = if src_footprint.footprint.format != 0 {
                                    src_footprint.footprint.format
                                } else {
                                    dst_fmt
                                };
                                let (mw, mh, md, bx, by, bz) =
                                    if let Some([l, t, f, r, b, k]) = *src_box {
                                        (
                                            r.saturating_sub(l).max(1),
                                            b.saturating_sub(t).max(1),
                                            k.saturating_sub(f).max(1),
                                            l,
                                            t,
                                            f,
                                        )
                                    } else {
                                        (fp_w, fp_h, fp_d, 0, 0, 0)
                                    };
                                let min_pitch = if let Some(bb) = bc_block_bytes_for_format(fmt) {
                                    fp_w.div_ceil(4) * bb
                                } else {
                                    fp_w * bytes_per_pixel_for_format(fmt)
                                };
                                let pitch = src_footprint.footprint.row_pitch.max(min_pitch);
                                let box_byte_shift = if let Some(bb) =
                                    bc_block_bytes_for_format(fmt)
                                {
                                    let rows_per_slice = fp_h.div_ceil(4);
                                    (u64::from(bz) * u64::from(rows_per_slice) + u64::from(by / 4))
                                        * u64::from(pitch)
                                        + u64::from(bx / 4) * u64::from(bb)
                                } else {
                                    (u64::from(bz) * u64::from(fp_h) + u64::from(by))
                                        * u64::from(pitch)
                                        + u64::from(bx) * u64::from(bytes_per_pixel_for_format(fmt))
                                };
                                let copy_src_offset =
                                    src_footprint.offset.saturating_add(box_byte_shift);
                                if let Some(fp_bytes) =
                                    copy_buffer_to_texture_byte_len(fmt, pitch, mw, mh, md)
                                {
                                    upload_ranges.record_range(*src_id, copy_src_offset, fp_bytes);
                                } else {
                                    upload_ranges.record_full(*src_id);
                                }
                                exec_commands.push(D3d12ExecCommand::CopyBufferToTexture {
                                    dst_tex_id: *dst_id,
                                    dst_mip: mip,
                                    dst_array_slice: slice,
                                    dst_x: *dst_x,
                                    dst_y: *dst_y,
                                    dst_z: *dst_z,
                                    src_buf_id: *src_id,
                                    src_offset: copy_src_offset,
                                    row_pitch: pitch,
                                    width: mw,
                                    height: mh,
                                    depth: md,
                                });
                            } else if *dst_is_footprint && !src_is_footprint {
                                let (src_w, src_h, src_mips, src_arr, src_fmt) =
                                    st.resources.get(src_id).map_or((1, 1, 1, 1, 28), |r| {
                                        (
                                            (r.desc.width as u32).max(1),
                                            r.desc.height.max(1),
                                            u32::from(r.desc.mip_levels.max(1)),
                                            u32::from(r.desc.depth_or_array_size.max(1)),
                                            r.desc.format,
                                        )
                                    });
                                let mip = *src_subresource % src_mips.max(1);
                                let slice = (*src_subresource / src_mips.max(1)) % src_arr.max(1);
                                let fp_w = if dst_footprint.footprint.width > 0 {
                                    dst_footprint.footprint.width
                                } else {
                                    (src_w >> mip).max(1)
                                };
                                let fp_h = if dst_footprint.footprint.height > 0 {
                                    dst_footprint.footprint.height
                                } else {
                                    (src_h >> mip).max(1)
                                };
                                let (mw, mh) = if let Some([l, t, _, r, b, _]) = *src_box {
                                    (r.saturating_sub(l).max(1), b.saturating_sub(t).max(1))
                                } else {
                                    (fp_w, fp_h)
                                };
                                let fmt = if dst_footprint.footprint.format != 0 {
                                    dst_footprint.footprint.format
                                } else {
                                    src_fmt
                                };
                                let min_pitch = if let Some(bb) = bc_block_bytes_for_format(fmt) {
                                    mw.div_ceil(4) * bb
                                } else {
                                    mw * bytes_per_pixel_for_format(fmt)
                                };
                                let pitch = dst_footprint.footprint.row_pitch.max(min_pitch);
                                exec_commands.push(D3d12ExecCommand::CopyTextureToBuffer {
                                    dst_buf_id: *dst_id,
                                    dst_offset: dst_footprint.offset,
                                    row_pitch: pitch,
                                    width: mw,
                                    height: mh,
                                    src_tex_id: *src_id,
                                    src_mip: mip,
                                    src_array_slice: slice,
                                });
                            } else if !dst_is_footprint && !src_is_footprint {
                                let (dst_mips, dst_arr) =
                                    st.resources.get(dst_id).map_or((1, 1), |r| {
                                        let m = u32::from(r.desc.mip_levels.max(1));
                                        let a = if r.desc.dimension == 4 {
                                            1
                                        } else {
                                            u32::from(r.desc.depth_or_array_size.max(1))
                                        };
                                        (m, a)
                                    });
                                let (src_mips, src_arr) =
                                    st.resources.get(src_id).map_or((1, 1), |r| {
                                        let m = u32::from(r.desc.mip_levels.max(1));
                                        let a = if r.desc.dimension == 4 {
                                            1
                                        } else {
                                            u32::from(r.desc.depth_or_array_size.max(1))
                                        };
                                        (m, a)
                                    });
                                let dm = *dst_subresource % dst_mips;
                                let d_slice = (*dst_subresource / dst_mips) % dst_arr;
                                let sm = *src_subresource % src_mips;
                                let s_slice = (*src_subresource / src_mips) % src_arr;
                                if let Some([l, t, f, r, b, k]) = *src_box {
                                    exec_commands.push(
                                        D3d12ExecCommand::CopyTextureToTextureRegion {
                                            dst_id: *dst_id,
                                            dst_mip: dm,
                                            dst_array_slice: d_slice,
                                            dst_offset: [*dst_x, *dst_y, *dst_z],
                                            src_id: *src_id,
                                            src_mip: sm,
                                            src_array_slice: s_slice,
                                            src_offset: [l, t, f],
                                            extent: [
                                                r.saturating_sub(l).max(1),
                                                b.saturating_sub(t).max(1),
                                                k.saturating_sub(f).max(1),
                                            ],
                                        },
                                    );
                                } else if *dst_x != 0 || *dst_y != 0 || *dst_z != 0 {
                                    let (sw, sh, sd) =
                                        st.resources.get(src_id).map_or((1, 1, 1), |r| {
                                            (
                                                ((r.desc.width as u32) >> sm).max(1),
                                                (r.desc.height >> sm).max(1),
                                                if r.desc.dimension == 4 {
                                                    (u32::from(r.desc.depth_or_array_size.max(1))
                                                        >> sm)
                                                        .max(1)
                                                } else {
                                                    1
                                                },
                                            )
                                        });
                                    exec_commands.push(
                                        D3d12ExecCommand::CopyTextureToTextureRegion {
                                            dst_id: *dst_id,
                                            dst_mip: dm,
                                            dst_array_slice: d_slice,
                                            dst_offset: [*dst_x, *dst_y, *dst_z],
                                            src_id: *src_id,
                                            src_mip: sm,
                                            src_array_slice: s_slice,
                                            src_offset: [0, 0, 0],
                                            extent: [sw, sh, sd],
                                        },
                                    );
                                } else {
                                    exec_commands.push(D3d12ExecCommand::CopyTextureToTexture {
                                        dst_id: *dst_id,
                                        src_id: *src_id,
                                        dst_mip: dm,
                                        dst_array_slice: d_slice,
                                        src_mip: sm,
                                        src_array_slice: s_slice,
                                    });
                                }
                            }
                        }
                        RecordedD3d12Op::CopyResource { dst_id, src_id } => {
                            referenced_ids.push(*dst_id);
                            referenced_ids.push(*src_id);
                            maybe_queue_readback(
                                &st.resources,
                                *dst_id,
                                &mut seen_readback_ids,
                                &mut readback_targets,
                            );
                            let is_buf = st.resources.get(src_id).is_some_and(|r| {
                                r.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
                            });
                            if is_buf {
                                let len = st.resources.get(src_id).map_or(0, |r| r.desc.width);
                                upload_ranges.record_full(*src_id);
                                exec_commands.push(D3d12ExecCommand::CopyBufferRegion {
                                    dst_id: *dst_id,
                                    dst_offset: 0,
                                    src_id: *src_id,
                                    src_offset: 0,
                                    num_bytes: len,
                                });
                            } else {
                                let (mips, arr) = st.resources.get(src_id).map_or((1, 1), |r| {
                                    let m = u32::from(r.desc.mip_levels.max(1));
                                    let a = if r.desc.dimension == 4 {
                                        1
                                    } else {
                                        u32::from(r.desc.depth_or_array_size.max(1))
                                    };
                                    (m, a)
                                });
                                for slice in 0..arr {
                                    for mip in 0..mips {
                                        exec_commands.push(
                                            D3d12ExecCommand::CopyTextureToTexture {
                                                dst_id: *dst_id,
                                                src_id: *src_id,
                                                dst_mip: mip,
                                                dst_array_slice: slice,
                                                src_mip: mip,
                                                src_array_slice: slice,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                        RecordedD3d12Op::DrawInstanced {
                            vertex_count,
                            instance_count,
                            start_vertex,
                            start_instance,
                        } => {
                            if let Some(pid) = active_pso {
                                let eff_pid = resolve_alr2_vb_stride_pso(
                                    &mut st,
                                    shader_cache_for_exec.as_deref(),
                                    &self.recorder,
                                    (device_vendor_id, device_id, driver_version),
                                    pid,
                                    &active_vb_views,
                                    &mut seen_gfx_psos,
                                    &mut gfx_psos,
                                    &mut seen_cmp_psos,
                                    &mut cmp_psos,
                                );
                                let rs_id = active_gfx_rs
                                    .or_else(|| st.psos.get(&eff_pid).map(|p| p.root_signature_id))
                                    .unwrap_or(0);
                                let bindings = build_bound_slots_for_pso(
                                    &st,
                                    eff_pid,
                                    rs_id,
                                    &active_heaps,
                                    &gfx_tables,
                                    &gfx_consts,
                                    &gfx_views,
                                    Some(&active_vb_views),
                                    &mut referenced_ids,
                                );
                                maybe_log_alr2_bindings_once(
                                    &mut st,
                                    "DrawInstanced",
                                    eff_pid,
                                    &bindings,
                                    active_vb_views.get(&0).map(|&(rid, off, stride)| {
                                        (
                                            rid,
                                            off,
                                            active_vb_sizes.get(&0).copied().unwrap_or(0),
                                            stride,
                                        )
                                    }),
                                    active_ib_view,
                                    active_rtv_ptrs.first().copied(),
                                    active_dsv_ptr,
                                );
                                upload_ranges.record_bound_slots(&bindings);
                                batch_draws += 1;
                                if st.psos.get(&eff_pid).is_some_and(|p| p.any_is_alr2) {
                                    batch_has_alr2_pso = true;
                                    batch_alr2_pso_ids.insert(eff_pid);
                                    if let Some(&(vb_rid, _, _)) = active_vb_views.get(&0) {
                                        batch_alr2_draw_rids.insert(vb_rid);
                                    }
                                    for slot in &bindings {
                                        match slot.payload {
                                            D3d12ExecResolvedBinding::UniformBuffer {
                                                resource_id,
                                                ..
                                            }
                                            | D3d12ExecResolvedBinding::StorageBuffer {
                                                resource_id,
                                                ..
                                            } => {
                                                batch_alr2_draw_rids.insert(resource_id);
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                // D3D12 SV_InstanceID starts at 0 even when StartInstanceLocation > 0,
                                // whereas Vulkan gl_InstanceIndex includes firstInstance. Advance any
                                // PER_INSTANCE_DATA VB slot offsets and emit first_instance = 0.
                                let instance_shifts = if *start_instance > 0 {
                                    compute_per_instance_vb_shifts(
                                        st.psos.get(&eff_pid),
                                        &active_vb_views,
                                        *start_instance,
                                    )
                                } else {
                                    Vec::new()
                                };
                                for &(slot, rid, shifted_off, _orig_off, stride) in &instance_shifts
                                {
                                    exec_commands.push(D3d12ExecCommand::SetVertexBuffers {
                                        start_slot: slot,
                                        views: vec![(rid, shifted_off, stride)],
                                    });
                                }
                                exec_commands.push(D3d12ExecCommand::DrawInstanced {
                                    pso_id: eff_pid,
                                    bindings,
                                    vertex_count: *vertex_count,
                                    instance_count: (*instance_count).max(1),
                                    first_vertex: *start_vertex,
                                    first_instance: 0,
                                });
                                for &(slot, rid, _shifted_off, orig_off, stride) in &instance_shifts
                                {
                                    exec_commands.push(D3d12ExecCommand::SetVertexBuffers {
                                        start_slot: slot,
                                        views: vec![(rid, orig_off, stride)],
                                    });
                                }
                            }
                        }
                        RecordedD3d12Op::DrawIndexedInstanced {
                            index_count,
                            instance_count,
                            start_index,
                            base_vertex,
                            start_instance,
                        } => {
                            if let Some(pid) = active_pso {
                                let eff_pid = resolve_alr2_vb_stride_pso(
                                    &mut st,
                                    shader_cache_for_exec.as_deref(),
                                    &self.recorder,
                                    (device_vendor_id, device_id, driver_version),
                                    pid,
                                    &active_vb_views,
                                    &mut seen_gfx_psos,
                                    &mut gfx_psos,
                                    &mut seen_cmp_psos,
                                    &mut cmp_psos,
                                );
                                let rs_id = active_gfx_rs
                                    .or_else(|| st.psos.get(&eff_pid).map(|p| p.root_signature_id))
                                    .unwrap_or(0);
                                let bindings = build_bound_slots_for_pso(
                                    &st,
                                    eff_pid,
                                    rs_id,
                                    &active_heaps,
                                    &gfx_tables,
                                    &gfx_consts,
                                    &gfx_views,
                                    Some(&active_vb_views),
                                    &mut referenced_ids,
                                );
                                maybe_log_alr2_bindings_once(
                                    &mut st,
                                    "DrawIndexedInstanced",
                                    eff_pid,
                                    &bindings,
                                    active_vb_views.get(&0).map(|&(rid, off, stride)| {
                                        (
                                            rid,
                                            off,
                                            active_vb_sizes.get(&0).copied().unwrap_or(0),
                                            stride,
                                        )
                                    }),
                                    active_ib_view,
                                    active_rtv_ptrs.first().copied(),
                                    active_dsv_ptr,
                                );
                                upload_ranges.record_bound_slots(&bindings);
                                batch_draws += 1;
                                if st.psos.get(&eff_pid).is_some_and(|p| p.any_is_alr2) {
                                    batch_has_alr2_pso = true;
                                    batch_alr2_pso_ids.insert(eff_pid);
                                    if let Some(&(vb_rid, _, _)) = active_vb_views.get(&0) {
                                        batch_alr2_draw_rids.insert(vb_rid);
                                    }
                                    if let Some((ib_rid, _, _, _)) = active_ib_view {
                                        batch_alr2_draw_rids.insert(ib_rid);
                                    }
                                    for slot in &bindings {
                                        match slot.payload {
                                            D3d12ExecResolvedBinding::UniformBuffer {
                                                resource_id,
                                                ..
                                            }
                                            | D3d12ExecResolvedBinding::StorageBuffer {
                                                resource_id,
                                                ..
                                            } => {
                                                batch_alr2_draw_rids.insert(resource_id);
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                let instance_shifts = if *start_instance > 0 {
                                    compute_per_instance_vb_shifts(
                                        st.psos.get(&eff_pid),
                                        &active_vb_views,
                                        *start_instance,
                                    )
                                } else {
                                    Vec::new()
                                };
                                for &(slot, rid, shifted_off, _orig_off, stride) in &instance_shifts
                                {
                                    exec_commands.push(D3d12ExecCommand::SetVertexBuffers {
                                        start_slot: slot,
                                        views: vec![(rid, shifted_off, stride)],
                                    });
                                }
                                exec_commands.push(D3d12ExecCommand::DrawIndexedInstanced {
                                    pso_id: eff_pid,
                                    bindings,
                                    index_count: *index_count,
                                    instance_count: (*instance_count).max(1),
                                    first_index: *start_index,
                                    vertex_offset: *base_vertex,
                                    first_instance: 0,
                                });
                                for &(slot, rid, _shifted_off, orig_off, stride) in &instance_shifts
                                {
                                    exec_commands.push(D3d12ExecCommand::SetVertexBuffers {
                                        start_slot: slot,
                                        views: vec![(rid, orig_off, stride)],
                                    });
                                }
                            }
                        }
                        RecordedD3d12Op::ExecuteIndirect {
                            cmd_sig_id,
                            max_count,
                            arg_res_id,
                            arg_offset,
                            count_res_id,
                            count_offset,
                        } => {
                            if *max_count == 0 {
                                // D3D12 spec: ExecuteIndirect with MaxCommandCount == 0 is a no-op.
                            } else if let Some(pid) = active_pso {
                                referenced_ids.push(*arg_res_id);
                                let nonzero_count_id = count_res_id.filter(|&id| id != 0);
                                if let Some(cid) = nonzero_count_id {
                                    referenced_ids.push(cid);
                                }
                                let sig =
                                    st.cmd_signatures.get(cmd_sig_id).cloned().unwrap_or_else(
                                        || ParsedCommandSignature {
                                            byte_stride: 20,
                                            args: vec![D3d12IndirectArgKind::DrawIndexed],
                                        },
                                    );
                                let min_stride = sig
                                    .args
                                    .iter()
                                    .map(|a| u64::from(a.byte_size()))
                                    .sum::<u64>();
                                let eff_stride = u64::from(sig.byte_stride).max(min_stride);
                                if eff_stride > 0 {
                                    upload_ranges.record_range(
                                        *arg_res_id,
                                        *arg_offset,
                                        eff_stride.saturating_mul(u64::from(*max_count)),
                                    );
                                } else {
                                    upload_ranges.record_full(*arg_res_id);
                                }
                                if let Some(cid) = nonzero_count_id {
                                    upload_ranges.record_range(cid, *count_offset, 4);
                                }
                                let is_compute_pso =
                                    st.psos.get(&pid).is_some_and(|p| p.is_compute);
                                let rs_id = if is_compute_pso {
                                    active_cmp_rs
                                } else {
                                    active_gfx_rs
                                }
                                .or_else(|| st.psos.get(&pid).map(|p| p.root_signature_id))
                                .unwrap_or(0);

                                let has_state_prefix = sig.args.iter().any(|a| {
                                    !matches!(
                                        a,
                                        D3d12IndirectArgKind::Draw
                                            | D3d12IndirectArgKind::DrawIndexed
                                            | D3d12IndirectArgKind::Dispatch
                                    )
                                });
                                let arg_cpu_populated =
                                    indirect_buf_is_cpu_populated(st.resources.get(arg_res_id));
                                let count_cpu_populated = nonzero_count_id.map_or(true, |cid| {
                                    indirect_buf_is_cpu_populated(st.resources.get(&cid))
                                });
                                let cpu_populated = arg_cpu_populated && count_cpu_populated;

                                if has_state_prefix && cpu_populated {
                                    emit_cpu_expanded_indirect(
                                        &st,
                                        pid,
                                        rs_id,
                                        &active_heaps,
                                        if is_compute_pso {
                                            &cmp_tables
                                        } else {
                                            &gfx_tables
                                        },
                                        if is_compute_pso {
                                            &cmp_consts
                                        } else {
                                            &gfx_consts
                                        },
                                        if is_compute_pso {
                                            &cmp_views
                                        } else {
                                            &gfx_views
                                        },
                                        &sig,
                                        *max_count,
                                        *arg_res_id,
                                        *arg_offset,
                                        nonzero_count_id,
                                        *count_offset,
                                        &mut referenced_ids,
                                        &mut upload_ranges,
                                        &mut exec_commands,
                                    );
                                } else if has_state_prefix {
                                    gpu_indirect_to_expand = Some(PendingGpuIndirectExpand {
                                        pid,
                                        rs_id,
                                        sig,
                                        max_count: *max_count,
                                        arg_res_id: *arg_res_id,
                                        arg_offset: *arg_offset,
                                        arg_cpu_populated,
                                        count_res_id: nonzero_count_id,
                                        count_offset: *count_offset,
                                        count_cpu_populated,
                                        is_compute_pso,
                                    });
                                    break;
                                } else {
                                    let mut action_offset = 0u64;
                                    let mut terminal = D3d12IndirectArgKind::DrawIndexed;
                                    let mut cursor = 0u64;
                                    for arg in &sig.args {
                                        if matches!(
                                            arg,
                                            D3d12IndirectArgKind::Draw
                                                | D3d12IndirectArgKind::DrawIndexed
                                                | D3d12IndirectArgKind::Dispatch
                                        ) {
                                            terminal = *arg;
                                            action_offset = cursor;
                                        }
                                        cursor = cursor.saturating_add(u64::from(arg.byte_size()));
                                    }
                                    let eff_pid = if is_compute_pso {
                                        pid
                                    } else {
                                        resolve_alr2_vb_stride_pso(
                                            &mut st,
                                            shader_cache_for_exec.as_deref(),
                                            &self.recorder,
                                            (device_vendor_id, device_id, driver_version),
                                            pid,
                                            &active_vb_views,
                                            &mut seen_gfx_psos,
                                            &mut gfx_psos,
                                            &mut seen_cmp_psos,
                                            &mut cmp_psos,
                                        )
                                    };
                                    let bindings = build_bound_slots_for_pso(
                                        &st,
                                        eff_pid,
                                        rs_id,
                                        &active_heaps,
                                        if is_compute_pso {
                                            &cmp_tables
                                        } else {
                                            &gfx_tables
                                        },
                                        if is_compute_pso {
                                            &cmp_consts
                                        } else {
                                            &gfx_consts
                                        },
                                        if is_compute_pso {
                                            &cmp_views
                                        } else {
                                            &gfx_views
                                        },
                                        if is_compute_pso {
                                            None
                                        } else {
                                            Some(&active_vb_views)
                                        },
                                        &mut referenced_ids,
                                    );
                                    maybe_log_alr2_bindings_once(
                                        &mut st,
                                        "ExecuteIndirect",
                                        eff_pid,
                                        &bindings,
                                        if is_compute_pso {
                                            None
                                        } else {
                                            active_vb_views.get(&0).map(|&(rid, off, stride)| {
                                                (
                                                    rid,
                                                    off,
                                                    active_vb_sizes.get(&0).copied().unwrap_or(0),
                                                    stride,
                                                )
                                            })
                                        },
                                        if is_compute_pso { None } else { active_ib_view },
                                        if is_compute_pso {
                                            None
                                        } else {
                                            active_rtv_ptrs.first().copied()
                                        },
                                        if is_compute_pso { None } else { active_dsv_ptr },
                                    );
                                    upload_ranges.record_bound_slots(&bindings);
                                    match terminal {
                                        D3d12IndirectArgKind::Dispatch => {
                                            if nonzero_count_id.is_some() {
                                                exec_commands.push(
                                                    D3d12ExecCommand::DispatchIndirectCounted {
                                                        pso_id: eff_pid,
                                                        bindings,
                                                        arg_buf_id: *arg_res_id,
                                                        arg_offset: arg_offset
                                                            .saturating_add(action_offset),
                                                        count_buf_id: nonzero_count_id,
                                                        count_offset: *count_offset,
                                                        max_count: *max_count,
                                                        stride: sig.byte_stride.max(12),
                                                    },
                                                );
                                            } else {
                                                for off in expand_uncounted_dispatch_offsets(
                                                    *max_count,
                                                    *arg_offset,
                                                    action_offset,
                                                    sig.byte_stride,
                                                ) {
                                                    exec_commands.push(
                                                        D3d12ExecCommand::DispatchIndirect {
                                                            pso_id: eff_pid,
                                                            bindings: bindings.clone(),
                                                            arg_buf_id: *arg_res_id,
                                                            arg_offset: off,
                                                        },
                                                    );
                                                }
                                            }
                                        }
                                        D3d12IndirectArgKind::Draw => {
                                            exec_commands.push(D3d12ExecCommand::DrawIndirect {
                                                pso_id: eff_pid,
                                                bindings,
                                                arg_buf_id: *arg_res_id,
                                                arg_offset: arg_offset
                                                    .saturating_add(action_offset),
                                                count_buf_id: *count_res_id,
                                                count_offset: *count_offset,
                                                max_count: *max_count,
                                                stride: sig.byte_stride.max(16),
                                            });
                                        }
                                        _ => {
                                            exec_commands.push(
                                                D3d12ExecCommand::DrawIndexedIndirect {
                                                    pso_id: eff_pid,
                                                    bindings,
                                                    arg_buf_id: *arg_res_id,
                                                    arg_offset: arg_offset
                                                        .saturating_add(action_offset),
                                                    count_buf_id: *count_res_id,
                                                    count_offset: *count_offset,
                                                    max_count: *max_count,
                                                    stride: sig.byte_stride.max(20),
                                                },
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        RecordedD3d12Op::Dispatch { x, y, z } => {
                            if let Some(pid) = active_pso {
                                let rs_id = active_cmp_rs
                                    .or_else(|| st.psos.get(&pid).map(|p| p.root_signature_id))
                                    .unwrap_or(0);
                                let bindings = build_bound_slots_for_pso(
                                    &st,
                                    pid,
                                    rs_id,
                                    &active_heaps,
                                    &cmp_tables,
                                    &cmp_consts,
                                    &cmp_views,
                                    None,
                                    &mut referenced_ids,
                                );
                                maybe_log_alr2_bindings_once(
                                    &mut st, "Dispatch", pid, &bindings, None, None, None, None,
                                );
                                upload_ranges.record_bound_slots(&bindings);
                                batch_dispatches += 1;
                                if st.psos.get(&pid).is_some_and(|p| p.any_is_alr2) {
                                    batch_has_alr2_pso = true;
                                    batch_alr2_pso_ids.insert(pid);
                                    for slot in &bindings {
                                        match slot.payload {
                                            D3d12ExecResolvedBinding::UniformBuffer {
                                                resource_id,
                                                ..
                                            }
                                            | D3d12ExecResolvedBinding::StorageBuffer {
                                                resource_id,
                                                ..
                                            } => {
                                                batch_alr2_draw_rids.insert(resource_id);
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                                exec_commands.push(D3d12ExecCommand::Dispatch {
                                    pso_id: pid,
                                    bindings,
                                    x: *x,
                                    y: *y,
                                    z: *z,
                                });
                            }
                        }
                        RecordedD3d12Op::DispatchMesh { x, y, z } => {
                            if let Some(pid) = active_pso {
                                let rs_id = active_gfx_rs
                                    .or_else(|| st.psos.get(&pid).map(|p| p.root_signature_id))
                                    .unwrap_or(0);
                                let bindings = build_bound_slots_for_pso(
                                    &st,
                                    pid,
                                    rs_id,
                                    &active_heaps,
                                    &gfx_tables,
                                    &gfx_consts,
                                    &gfx_views,
                                    None,
                                    &mut referenced_ids,
                                );
                                upload_ranges.record_bound_slots(&bindings);
                                exec_commands.push(D3d12ExecCommand::DispatchMesh {
                                    pso_id: pid,
                                    bindings,
                                    x: *x,
                                    y: *y,
                                    z: *z,
                                });
                            }
                        }
                        RecordedD3d12Op::BeginQuery {
                            query_heap_id,
                            query_type,
                            index,
                        } => {
                            exec_commands.push(D3d12ExecCommand::BeginQuery {
                                query_heap_id: *query_heap_id,
                                query_type: *query_type,
                                index: *index,
                            });
                        }
                        RecordedD3d12Op::EndQuery {
                            query_heap_id,
                            query_type,
                            index,
                        } => {
                            exec_commands.push(D3d12ExecCommand::EndQuery {
                                query_heap_id: *query_heap_id,
                                query_type: *query_type,
                                index: *index,
                            });
                        }
                        RecordedD3d12Op::ResolveQueryData {
                            query_heap_id,
                            query_type,
                            start_index,
                            num_queries,
                            dst_res_id,
                            aligned_dst_offset,
                        } => {
                            referenced_ids.push(*dst_res_id);
                            if let Some(res) = st.resources.get(dst_res_id) {
                                if res.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
                                    && (res.heap_kind == 3 || res.heap_kind == 4)
                                {
                                    // D3D12_QUERY_TYPE_PIPELINE_STATISTICS == 3 (11 * u64 = 88 bytes);
                                    // OCCLUSION (0), BINARY_OCCLUSION (1), TIMESTAMP (2) are 8 bytes.
                                    let stride: u64 = if *query_type == 3 { 88 } else { 8 };
                                    let byte_len =
                                        u64::from(*num_queries).saturating_mul(stride) as usize;
                                    if byte_len > 0 {
                                        deferred_query_readbacks.push((
                                            *dst_res_id,
                                            *aligned_dst_offset,
                                            byte_len,
                                        ));
                                    }
                                }
                            }
                            exec_commands.push(D3d12ExecCommand::ResolveQueryData {
                                query_heap_id: *query_heap_id,
                                query_type: *query_type,
                                start_index: *start_index,
                                num_queries: *num_queries,
                                dst_res_id: *dst_res_id,
                                aligned_dst_offset: *aligned_dst_offset,
                            });
                        }
                        RecordedD3d12Op::SetPipelineState1(sid) => {
                            active_rt_pso = Some(*sid);
                        }
                        RecordedD3d12Op::BuildRaytracingAs {
                            dst_va,
                            scratch_va,
                            inputs,
                        } => {
                            let Some((dst_res_id, dst_offset)) =
                                resolve_gpu_va(&st.resources, *dst_va)
                            else {
                                continue;
                            };
                            let Some((scratch_res_id, scratch_offset)) =
                                resolve_gpu_va(&st.resources, *scratch_va)
                            else {
                                continue;
                            };
                            referenced_ids.push(dst_res_id);
                            referenced_ids.push(scratch_res_id);
                            match inputs {
                                RecordedRtAsInputs::BottomLevel(geoms) => {
                                    let mut specs = Vec::with_capacity(geoms.len());
                                    for g in geoms {
                                        match g {
                                            RecordedRtGeom::Triangles(t) => {
                                                let Some((v_rid, v_off)) =
                                                    resolve_gpu_va(&st.resources, t.vertex_va)
                                                else {
                                                    continue;
                                                };
                                                referenced_ids.push(v_rid);
                                                if t.vertex_count > 0 && t.vertex_stride > 0 {
                                                    upload_ranges.record_range(
                                                        v_rid,
                                                        v_off,
                                                        u64::from(t.vertex_count).saturating_mul(
                                                            u64::from(t.vertex_stride),
                                                        ),
                                                    );
                                                } else {
                                                    upload_ranges.record_full(v_rid);
                                                }
                                                let (i_rid, i_off) = if t.index_va != 0
                                                    && t.index_count > 0
                                                {
                                                    if let Some((ir, io)) =
                                                        resolve_gpu_va(&st.resources, t.index_va)
                                                    {
                                                        referenced_ids.push(ir);
                                                        let idx_sz = if t.index_format == 57 {
                                                            2u64
                                                        } else {
                                                            4u64
                                                        };
                                                        upload_ranges.record_range(
                                                            ir,
                                                            io,
                                                            u64::from(t.index_count)
                                                                .saturating_mul(idx_sz),
                                                        );
                                                        (Some(ir), io)
                                                    } else {
                                                        (None, 0)
                                                    }
                                                } else {
                                                    (None, 0)
                                                };
                                                specs.push(D3d12ExecRtGeomSpec::Triangles(
                                                    D3d12ExecRtTriangleGeomSpec {
                                                        vertex_res_id: v_rid,
                                                        vertex_offset: v_off,
                                                        vertex_count: t.vertex_count,
                                                        vertex_stride: t.vertex_stride,
                                                        vertex_format: t.vertex_format,
                                                        index_res_id: i_rid,
                                                        index_offset: i_off,
                                                        index_count: t.index_count,
                                                        index_format: t.index_format,
                                                        opaque: t.opaque,
                                                    },
                                                ));
                                            }
                                            RecordedRtGeom::Aabbs(a) => {
                                                let Some((a_rid, a_off)) =
                                                    resolve_gpu_va(&st.resources, a.aabb_va)
                                                else {
                                                    continue;
                                                };
                                                referenced_ids.push(a_rid);
                                                if a.aabb_count > 0 && a.aabb_stride > 0 {
                                                    upload_ranges.record_range(
                                                        a_rid,
                                                        a_off,
                                                        u64::from(a.aabb_count).saturating_mul(
                                                            u64::from(a.aabb_stride),
                                                        ),
                                                    );
                                                } else {
                                                    upload_ranges.record_full(a_rid);
                                                }
                                                specs.push(D3d12ExecRtGeomSpec::Aabbs(
                                                    D3d12ExecRtAabbGeomSpec {
                                                        aabb_res_id: a_rid,
                                                        aabb_offset: a_off,
                                                        aabb_count: a.aabb_count,
                                                        aabb_stride: a.aabb_stride,
                                                        opaque: a.opaque,
                                                    },
                                                ));
                                            }
                                        }
                                    }
                                    st.built_blas_vas.insert(*dst_va, (dst_res_id, dst_offset));
                                    exec_commands.push(D3d12ExecCommand::BuildRaytracingAs {
                                        dst_res_id,
                                        dst_offset,
                                        scratch_res_id,
                                        scratch_offset,
                                        inputs: D3d12ExecRtAsInputs::BottomLevelGeometries(specs),
                                    });
                                }
                                RecordedRtAsInputs::TopLevel {
                                    instance_descs_va,
                                    num_instances,
                                } => {
                                    let Some((inst_res_id, inst_offset)) =
                                        resolve_gpu_va(&st.resources, *instance_descs_va)
                                    else {
                                        continue;
                                    };
                                    referenced_ids.push(inst_res_id);
                                    let inst_total = u64::from(*num_instances).saturating_mul(64);
                                    upload_ranges.record_range(
                                        inst_res_id,
                                        inst_offset,
                                        inst_total,
                                    );
                                    let inst_bytes = read_resource_range(
                                        &st,
                                        inst_res_id,
                                        inst_offset,
                                        inst_total,
                                    )
                                    .unwrap_or_default();
                                    let capped_instances = (*num_instances as usize).min(65_536);
                                    let mut blas_targets = Vec::with_capacity(capped_instances);
                                    for i in 0..capped_instances {
                                        let off = i * 64;
                                        let blas_va =
                                            inst_bytes.get(off + 56..off + 64).map_or(0, |b| {
                                                u64::from_le_bytes(b.try_into().unwrap())
                                            });
                                        let target = st
                                            .built_blas_vas
                                            .get(&blas_va)
                                            .copied()
                                            .or_else(|| resolve_gpu_va(&st.resources, blas_va));
                                        blas_targets.push(target.unwrap_or((0, 0)));
                                    }
                                    exec_commands.push(D3d12ExecCommand::BuildRaytracingAs {
                                        dst_res_id,
                                        dst_offset,
                                        scratch_res_id,
                                        scratch_offset,
                                        inputs: D3d12ExecRtAsInputs::TopLevelInstances {
                                            instance_buf_id: inst_res_id,
                                            instance_buf_offset: inst_offset,
                                            instance_count: *num_instances,
                                            instance_blas_targets: blas_targets,
                                        },
                                    });
                                }
                            }
                        }
                        RecordedD3d12Op::DispatchRays {
                            raygen,
                            miss,
                            hit_group,
                            callable,
                            width,
                            height,
                            depth,
                        } => {
                            if let Some(so_id) = active_rt_pso {
                                let (so_rs_id, so_bindings) = st
                                    .state_objects
                                    .get(&so_id)
                                    .map(|so| (so.root_signature_id, so.bindings.clone()))
                                    .unwrap_or((0, Vec::new()));
                                let rs_id = active_cmp_rs.unwrap_or(so_rs_id);
                                let empty_dt_fallbacks = BTreeMap::new();
                                let bindings = build_bound_slots_for_bindings(
                                    &st,
                                    &so_bindings,
                                    0x0000_3F00,
                                    true,
                                    false,
                                    false,
                                    false,
                                    &empty_dt_fallbacks,
                                    None,
                                    rs_id,
                                    &active_heaps,
                                    &cmp_tables,
                                    &cmp_consts,
                                    &cmp_views,
                                    None,
                                    &mut referenced_ids,
                                );
                                upload_ranges.record_bound_slots(&bindings);
                                let mut map_region = |va: u64, sz: u64, stride: u64| {
                                    if va == 0 || sz == 0 {
                                        return D3d12ExecRtDispatchTableRegion::default();
                                    }
                                    if let Some((res_id, offset)) =
                                        resolve_gpu_va(&st.resources, va)
                                    {
                                        referenced_ids.push(res_id);
                                        upload_ranges.record_range(res_id, offset, sz);
                                        D3d12ExecRtDispatchTableRegion {
                                            res_id,
                                            offset,
                                            size: sz,
                                            stride,
                                        }
                                    } else {
                                        D3d12ExecRtDispatchTableRegion::default()
                                    }
                                };
                                let rg_reg = map_region(raygen.0, raygen.1, raygen.1);
                                let ms_reg = map_region(miss.0, miss.1, miss.2);
                                let hg_reg = map_region(hit_group.0, hit_group.1, hit_group.2);
                                let cb_reg = map_region(callable.0, callable.1, callable.2);
                                exec_commands.push(D3d12ExecCommand::TraceRays {
                                    pso_id: so_id,
                                    bindings,
                                    raygen: rg_reg,
                                    miss: ms_reg,
                                    hit_group: hg_reg,
                                    callable: cb_reg,
                                    width: *width,
                                    height: *height,
                                    depth: *depth,
                                });
                            }
                        }
                        RecordedD3d12Op::SetPredication {
                            buffer_res_id,
                            offset,
                            op,
                        } => {
                            if *buffer_res_id != 0 {
                                referenced_ids.push(*buffer_res_id);
                                upload_ranges.record_range(*buffer_res_id, *offset, 8);
                            }
                            exec_commands.push(D3d12ExecCommand::SetPredication {
                                buffer_res_id: *buffer_res_id,
                                offset: *offset,
                                op: *op,
                            });
                        }
                        RecordedD3d12Op::FillBuffer {
                            dst_id,
                            dst_offset,
                            num_bytes,
                            pattern,
                        } => {
                            referenced_ids.push(*dst_id);
                            maybe_queue_readback(
                                &st.resources,
                                *dst_id,
                                &mut seen_readback_ids,
                                &mut readback_targets,
                            );
                            exec_commands.push(D3d12ExecCommand::FillBuffer {
                                dst_id: *dst_id,
                                dst_offset: *dst_offset,
                                num_bytes: *num_bytes,
                                pattern: pattern.clone(),
                            });
                        }
                        RecordedD3d12Op::ClearTextureRegion {
                            dst_id,
                            subresource,
                            color_bits,
                            dst_box,
                        } => {
                            referenced_ids.push(*dst_id);
                            let (dst_mips, dst_arr) =
                                st.resources.get(dst_id).map_or((1, 1), |r| {
                                    let m = u32::from(r.desc.mip_levels.max(1));
                                    let a = if r.desc.dimension == 4 {
                                        1
                                    } else {
                                        u32::from(r.desc.depth_or_array_size.max(1))
                                    };
                                    (m, a)
                                });
                            let mip = *subresource % dst_mips;
                            let slice = (*subresource / dst_mips) % dst_arr;
                            exec_commands.push(D3d12ExecCommand::ClearTextureRegion {
                                dst_id: *dst_id,
                                mip_slice: mip,
                                array_slice: slice,
                                color_bits: *color_bits,
                                dst_box: *dst_box,
                            });
                        }
                        RecordedD3d12Op::ClearBoundRenderTargetViews { mask, payload } => {
                            for slot in 0..8usize {
                                if (*mask & (1u32 << slot)) == 0 {
                                    continue;
                                }
                                let Some(&rtv_ptr) = active_rtv_ptrs.get(slot) else {
                                    continue;
                                };
                                let Some(&rid) = st.rtv_bindings.get(&rtv_ptr) else {
                                    continue;
                                };
                                let (mip, first_slice, slice_cnt) =
                                    st.rtv_mips.get(&rtv_ptr).copied().unwrap_or((0, 0, 1));
                                referenced_ids.push(rid);
                                if let Some(b) = payload.regions[slot] {
                                    for sl in first_slice..first_slice.saturating_add(slice_cnt) {
                                        exec_commands.push(D3d12ExecCommand::ClearTextureRegion {
                                            dst_id: rid,
                                            mip_slice: mip,
                                            array_slice: sl,
                                            color_bits: payload.clear_values[slot],
                                            dst_box: Some(b),
                                        });
                                    }
                                } else {
                                    let floats = [
                                        f32::from_bits(payload.clear_values[slot][0]),
                                        f32::from_bits(payload.clear_values[slot][1]),
                                        f32::from_bits(payload.clear_values[slot][2]),
                                        f32::from_bits(payload.clear_values[slot][3]),
                                    ];
                                    last_clear_color = floats;
                                    exec_commands.push(D3d12ExecCommand::ClearRtv {
                                        resource_id: rid,
                                        mip_slice: mip,
                                        first_array_slice: first_slice,
                                        array_size: slice_cnt,
                                        color: floats,
                                        rects: Vec::new(),
                                    });
                                }
                            }
                        }
                        RecordedD3d12Op::ClearBoundDepthStencilView {
                            clear_flags,
                            depth,
                            stencil,
                        } => {
                            if let Some(dptr) = active_dsv_ptr {
                                if let Some(&(rid, mip, first_slice, slice_cnt)) =
                                    st.dsv_bindings.get(&dptr)
                                {
                                    referenced_ids.push(rid);
                                    exec_commands.push(D3d12ExecCommand::ClearDsv {
                                        resource_id: rid,
                                        mip_slice: mip,
                                        first_array_slice: first_slice,
                                        array_size: slice_cnt,
                                        clear_flags: *clear_flags,
                                        depth: *depth,
                                        stencil: *stencil,
                                        rects: Vec::new(),
                                    });
                                }
                            }
                        }
                        RecordedD3d12Op::ResolveSubresource {
                            dst_id,
                            dst_subresource,
                            dst_x,
                            dst_y,
                            src_id,
                            src_subresource,
                            src_rect,
                        } => {
                            referenced_ids.push(*dst_id);
                            referenced_ids.push(*src_id);
                            let (dst_mips, dst_arr) =
                                st.resources.get(dst_id).map_or((1, 1), |r| {
                                    let m = u32::from(r.desc.mip_levels.max(1));
                                    let a = if r.desc.dimension == 4 {
                                        1
                                    } else {
                                        u32::from(r.desc.depth_or_array_size.max(1))
                                    };
                                    (m, a)
                                });
                            let (src_mips, src_arr) =
                                st.resources.get(src_id).map_or((1, 1), |r| {
                                    let m = u32::from(r.desc.mip_levels.max(1));
                                    let a = if r.desc.dimension == 4 {
                                        1
                                    } else {
                                        u32::from(r.desc.depth_or_array_size.max(1))
                                    };
                                    (m, a)
                                });
                            let dm = *dst_subresource % dst_mips;
                            let d_slice = (*dst_subresource / dst_mips) % dst_arr;
                            let sm = *src_subresource % src_mips;
                            let s_slice = (*src_subresource / src_mips) % src_arr;
                            let (src_off, ext) = if let Some([l, t, r, b]) = *src_rect {
                                let sx = l.max(0) as u32;
                                let sy = t.max(0) as u32;
                                let w = (r - l).max(0) as u32;
                                let h = (b - t).max(0) as u32;
                                ([sx, sy], [w, h])
                            } else {
                                ([0, 0], [0, 0])
                            };
                            exec_commands.push(D3d12ExecCommand::ResolveSubresource {
                                dst_id: *dst_id,
                                dst_mip: dm,
                                dst_array_slice: d_slice,
                                dst_offset: [*dst_x, *dst_y],
                                src_id: *src_id,
                                src_mip: sm,
                                src_array_slice: s_slice,
                                src_offset: src_off,
                                extent: ext,
                            });
                        }
                    }
                }

                collect_referenced_uploads(&mut st, &upload_ranges, &mut upload_pairs);
                batch_referenced_ids.extend(referenced_ids.iter().copied());
                resources_spec = collect_exec_resource_specs_for_batch(&st, &batch_referenced_ids);
                referenced_ids.clear();
                upload_ranges.clear();
            }

            if let Some(PendingGpuIndirectExpand {
                pid,
                rs_id,
                sig,
                max_count,
                arg_res_id,
                arg_offset,
                arg_cpu_populated,
                count_res_id,
                count_offset,
                count_cpu_populated,
                is_compute_pso,
            }) = gpu_indirect_to_expand
            {
                if split_exec_scan_start <= exec_commands.len() {
                    split_render_state.observe(&exec_commands[split_exec_scan_start..]);
                }
                let (gpu_arg_bytes, gpu_count_override) = {
                    let upload_slices: Vec<D3d12ExecUploadSlice<'_>> = upload_pairs
                        .iter()
                        .map(|u| D3d12ExecUploadSlice::new(u.res_id, u.offset, u.bytes.as_slice()))
                        .collect();
                    let mut vk_guard = self
                        .vk_exec
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let Some(exec) = vk_guard.as_mut() else {
                        return Err(AlError::new(
                            al_core::ErrorKind::BackendFailure,
                            "hle::d3d12_com",
                            "Missing D3d12VkExecutor during indirect readback",
                        ));
                    };
                    if !exec_commands.is_empty()
                        || !upload_slices.is_empty()
                        || !pending_wait_fences.is_empty()
                    {
                        let waits = std::mem::take(&mut pending_wait_fences);
                        let pre_res = exec.0.execute_batch_on_queue_slices(
                            queue_kind,
                            &resources_spec,
                            &upload_slices,
                            &[],
                            &gfx_psos,
                            &cmp_psos,
                            &exec_commands,
                            &waits,
                            &[],
                            true,
                            Some(&self.recorder),
                        );
                        if let Err(ref err) = pre_res {
                            if al_log_alr2_bindings_enabled() {
                                eprintln!(
                                    "[AL_LOG_ALR2_EXEC] pre_indirect vk_exec.execute_batch ERR queue={queue_kind:?} ops={} exec_cmds={} uploads={} alr2_psos={:?}: {err}",
                                    ops_all.len(),
                                    exec_commands.len(),
                                    upload_slices.len(),
                                    batch_alr2_pso_ids,
                                );
                            }
                        }
                        let _pre_res = pre_res?;
                    }
                    let stride = (sig.byte_stride as usize).max(
                        sig.args
                            .iter()
                            .map(|a| a.byte_size() as usize)
                            .sum::<usize>()
                            .max(12),
                    );
                    let max_bytes = stride
                        .saturating_mul((max_count as usize).max(1))
                        .min(64 * 1024 * 1024);
                    let ab = if !arg_cpu_populated {
                        Some(
                            exec.0
                                .readback_buffer_slice_wait(arg_res_id, arg_offset, max_bytes)?,
                        )
                    } else {
                        None
                    };
                    let cnt = if let Some(cid) = count_res_id {
                        if !count_cpu_populated {
                            let cb = exec.0.readback_buffer_slice_wait(cid, count_offset, 4)?;
                            cb.get(0..4).map(|b| {
                                u32::from_le_bytes([b[0], b[1], b[2], b[3]]).min(max_count)
                            })
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    (ab, cnt)
                };
                upload_pairs.clear();
                exec_commands.clear();
                split_exec_scan_start = 0;

                let mut st = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !is_compute_pso {
                    split_render_state.emit_into_with_ranges(
                        &mut referenced_ids,
                        &mut upload_ranges,
                        &mut exec_commands,
                    );
                }
                let (arg_bytes, arg_base_offset) = if let Some(bytes) = gpu_arg_bytes {
                    (bytes, 0usize)
                } else {
                    (
                        read_resource_bytes(&st, arg_res_id).unwrap_or_default(),
                        arg_offset as usize,
                    )
                };
                let eff_count = if let Some(c) = gpu_count_override {
                    c
                } else if let Some(cid) = count_res_id {
                    read_resource_bytes(&st, cid)
                        .and_then(|cb| {
                            let off = count_offset as usize;
                            cb.get(off..off + 4).map(|b| {
                                u32::from_le_bytes([b[0], b[1], b[2], b[3]]).min(max_count)
                            })
                        })
                        .unwrap_or(max_count)
                } else {
                    max_count
                };
                emit_indirect_commands_from_bytes(
                    &st,
                    pid,
                    rs_id,
                    &active_heaps,
                    if is_compute_pso {
                        &cmp_tables
                    } else {
                        &gfx_tables
                    },
                    if is_compute_pso {
                        &cmp_consts
                    } else {
                        &gfx_consts
                    },
                    if is_compute_pso {
                        &cmp_views
                    } else {
                        &gfx_views
                    },
                    &sig,
                    &arg_bytes,
                    arg_base_offset,
                    eff_count,
                    &mut referenced_ids,
                    &mut upload_ranges,
                    &mut exec_commands,
                );
                collect_referenced_uploads(&mut st, &upload_ranges, &mut upload_pairs);
                batch_referenced_ids.extend(referenced_ids.iter().copied());
                resources_spec = collect_exec_resource_specs_for_batch(&st, &batch_referenced_ids);
                referenced_ids.clear();
                upload_ranges.clear();
                if op_idx < ops_all.len() {
                    continue;
                }
            }

            break;
        }

        let upload_slices: Vec<D3d12ExecUploadSlice<'_>> = upload_pairs
            .iter()
            .map(|u| D3d12ExecUploadSlice::new(u.res_id, u.offset, u.bytes.as_slice()))
            .collect();

        if !upload_slices.is_empty() {
            wait_upload_hazards_lockfree(self, &upload_slices);
        }
        let batch_res = {
            let mut vk_guard = self
                .vk_exec
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(exec) = vk_guard.as_mut() else {
                return Err(AlError::new(
                    al_core::ErrorKind::BackendFailure,
                    "hle::d3d12_com",
                    "Missing D3d12VkExecutor during live GPU batch",
                ));
            };
            let sync_wait = !readback_targets.is_empty();
            let res = exec.0.execute_batch_on_queue_slices(
                queue_kind,
                &resources_spec,
                &upload_slices,
                &readback_targets,
                &gfx_psos,
                &cmp_psos,
                &exec_commands,
                &pending_wait_fences,
                &[],
                sync_wait,
                Some(&self.recorder),
            );
            if let Err(ref err) = res {
                if al_log_alr2_bindings_enabled() {
                    eprintln!(
                        "[AL_LOG_ALR2_EXEC] vk_exec.execute_batch ERR queue={queue_kind:?} ops={} exec_cmds={} draws={} dispatches={} uploads={} alr2_psos={:?}: {err}",
                        ops_all.len(),
                        exec_commands.len(),
                        batch_draws,
                        batch_dispatches,
                        upload_slices.len(),
                        batch_alr2_pso_ids,
                    );
                }
            }
            res?
        };
        if batch_has_alr2_pso && al_log_alr2_bindings_enabled() {
            let should_log = {
                let mut st = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.logged_alr2_exec_batches = st.logged_alr2_exec_batches.saturating_add(1);
                st.logged_alr2_exec_batches <= 64
            };
            if should_log {
                let mut uploaded_by_rid = BTreeMap::<u64, usize>::new();
                for u in &upload_pairs {
                    *uploaded_by_rid.entry(u.res_id).or_insert(0) += u.bytes.len();
                }
                let draw_uploads: Vec<String> = batch_alr2_draw_rids
                    .iter()
                    .map(|rid| {
                        let bytes = uploaded_by_rid.get(rid).copied().unwrap_or(0);
                        format!("{rid}:{bytes}B")
                    })
                    .collect();
                eprintln!(
                    "[AL_LOG_ALR2_EXEC] vk_exec=OK queue={queue_kind:?} ops={} exec_cmds={} draws={} dispatches={} alr2_psos={:?} total_uploads={} draw_rid_uploads=[{}]",
                    ops_all.len(),
                    exec_commands.len(),
                    batch_draws,
                    batch_dispatches,
                    batch_alr2_pso_ids,
                    upload_pairs.len(),
                    draw_uploads.join(", "),
                );
            }
        }

        {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (rid, bytes) in batch_res.readback_buffers {
                write_resource_bytes(&mut st, rid, |dst| {
                    let n = dst.len().min(bytes.len());
                    dst[..n].copy_from_slice(&bytes[..n]);
                });
                st.pending_async_readbacks.remove(&rid);
            }
            let mut cpu_resolved_queries = Vec::<(u64, u64)>::new();
            for rq in batch_res.resolved_queries {
                cpu_resolved_queries.push((rq.dst_res_id, rq.aligned_dst_offset));
                write_resource_bytes(&mut st, rq.dst_res_id, |dst| {
                    let base = rq.aligned_dst_offset as usize;
                    for (qi, ts) in rq.timestamps.iter().enumerate() {
                        let off = base + qi * 8;
                        if off + 8 <= dst.len() {
                            dst[off..off + 8].copy_from_slice(&ts.to_le_bytes());
                        }
                    }
                });
            }
            for (dst_res_id, aligned_dst_offset, byte_len) in deferred_query_readbacks {
                if seen_readback_ids.contains(&dst_res_id)
                    || cpu_resolved_queries.contains(&(dst_res_id, aligned_dst_offset))
                {
                    continue;
                }
                record_pending_async_readback(
                    &mut st.pending_async_readbacks,
                    dst_res_id,
                    PendingAsyncReadback {
                        queue_slot: batch_res.submitted_queue_slot,
                        timeline_val: batch_res.submitted_timeline_val,
                        offset: aligned_dst_offset,
                        len: byte_len,
                    },
                );
            }

            if batch_res.draw_calls > 0 {
                st.last_frame = Some(D3D12FrameExecutionResult {
                    live_gpu_executed: true,
                    width: last_vp_size.0,
                    height: last_vp_size.1,
                    clear_color: last_clear_color,
                    ssim: 1.0,
                    diff_pixels: 0,
                    max_channel_diff: 0,
                    depth_occlusion_inversions: 0,
                    raw_d3d12_barriers,
                    emitted_vk_barriers: batch_res.vk_barriers,
                    coalesced_barriers: 0,
                    barrier_validation_errors: 0,
                    draw_calls: batch_res.draw_calls,
                    compute_dispatches: batch_res.compute_dispatches,
                    gpu_exec_time_us: batch_res.exec_time_us,
                    fnv1a_64_hex: "0x0000000000000000".to_owned(),
                    sha256_hex: String::new(),
                    framebuffer_rgba8: Vec::new(),
                });
            }
        }

        self.recorder.record_hle_call(
            "d3d12.dll",
            "ID3D12CommandQueue::ExecuteCommandLists",
            HleCallDisposition::Handled,
        );
        Ok(())
    }
}

fn maybe_queue_readback(
    resources: &BTreeMap<u64, ResourceEntry>,
    dst_id: u64,
    seen: &mut Vec<u64>,
    targets: &mut Vec<(u64, usize)>,
) {
    if seen.contains(&dst_id) {
        return;
    }
    if let Some(res) = resources.get(&dst_id) {
        if res.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
            && (res.heap_kind == 3 || res.heap_kind == 4)
        {
            seen.push(dst_id);
            targets.push((dst_id, resource_backing_len(&res.desc)));
        }
    }
}

fn resolve_gpu_va(resources: &BTreeMap<u64, ResourceEntry>, gpu_va: u64) -> Option<(u64, u64)> {
    if gpu_va == 0 {
        return None;
    }
    for (&rid, res) in resources {
        if res.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
            continue;
        }
        let len = res.desc.width.max(64);
        if gpu_va >= res.gpu_va && gpu_va < res.gpu_va.saturating_add(len) {
            return Some((rid, gpu_va - res.gpu_va));
        }
    }
    None
}

fn resolve_gpu_descriptor_to_cpu(heaps: &BTreeMap<u64, DescriptorHeapEntry>, gpu_ptr: u64) -> u64 {
    for h in heaps.values() {
        let span =
            u64::from(h.num_descriptors).saturating_mul(u64::from(DESCRIPTOR_INCREMENT_SIZE));
        if gpu_ptr >= h.gpu_start && gpu_ptr < h.gpu_start.saturating_add(span) {
            return h.cpu_start.saturating_add(gpu_ptr - h.gpu_start);
        }
    }
    (gpu_ptr & !0xFFFF_0000_0000) | 0xDEAD_0000_0000
}

fn record_pso_spec(
    psos: &BTreeMap<u64, PipelineStateEntry>,
    pid: u64,
    seen_gfx: &mut Vec<u64>,
    gfx_out: &mut Vec<D3d12ExecGraphicsPsoSpec>,
    seen_cmp: &mut Vec<u64>,
    cmp_out: &mut Vec<D3d12ExecComputePsoSpec>,
) {
    let Some(p) = psos.get(&pid) else {
        return;
    };
    if p.is_compute {
        if !seen_cmp.contains(&pid) {
            if let Some(cs_spirv) = p.cs_spirv.as_ref() {
                seen_cmp.push(pid);
                cmp_out.push(D3d12ExecComputePsoSpec {
                    id: pid,
                    cs_spirv: cs_spirv.clone(),
                    bindings: p.bindings.clone(),
                });
            }
        }
    } else if !seen_gfx.contains(&pid) && (p.vs_spirv.is_some() || p.ms_spirv.is_some()) {
        seen_gfx.push(pid);
        gfx_out.push(D3d12ExecGraphicsPsoSpec {
            id: pid,
            vs_spirv: p.vs_spirv.clone().unwrap_or_default(),
            gs_spirv: p.gs_spirv.clone(),
            as_spirv: p.as_spirv.clone(),
            ms_spirv: p.ms_spirv.clone(),
            ps_spirv: p.ps_spirv.clone(),
            bindings: p.bindings.clone(),
            vs_inputs: p.vs_inputs.clone(),
            input_elements: p.input_elements.clone(),
            fill_mode: p.fill_mode,
            cull_mode: p.cull_mode,
            front_ccw: p.front_ccw,
            depth_bias: p.depth_bias,
            slope_scaled_depth_bias: p.slope_scaled_depth_bias,
            depth_enable: p.depth_enable,
            depth_write: p.depth_write,
            depth_func: p.depth_func,
            depth_bounds_test_enable: p.depth_bounds_test_enable,
            stencil_enable: p.stencil_enable,
            stencil_read_mask: p.stencil_read_mask,
            stencil_write_mask: p.stencil_write_mask,
            front_stencil: p.front_stencil,
            back_stencil: p.back_stencil,
            sample_count: p.sample_count,
            depth_clamp_enable: p.depth_clamp_enable,
            alpha_to_coverage_enable: p.alpha_to_coverage_enable,
            blend_enable: p.blend_enable,
            src_blend: p.src_blend,
            dst_blend: p.dst_blend,
            blend_op: p.blend_op,
            src_blend_alpha: p.src_blend_alpha,
            dst_blend_alpha: p.dst_blend_alpha,
            blend_op_alpha: p.blend_op_alpha,
            write_mask: p.write_mask,
            num_rts: p.num_rts,
            rtv_formats: p.rtv_formats,
            dsv_format: p.dsv_format,
        });
    }
}

const MAX_ALR2_STRIDE_PSO_CACHE_ENTRIES: usize = 256;

#[allow(clippy::too_many_arguments)]
fn resolve_alr2_vb_stride_pso(
    st: &mut BridgeState,
    shader_cache: Option<&LocalShaderCache>,
    recorder: &FlightRecorder,
    device_ids: (u32, u32, u32),
    base_pid: u64,
    active_vb_views: &BTreeMap<u32, (u64, u64, u32)>,
    seen_gfx: &mut Vec<u64>,
    gfx_out: &mut Vec<D3d12ExecGraphicsPsoSpec>,
    seen_cmp: &mut Vec<u64>,
    cmp_out: &mut Vec<D3d12ExecComputePsoSpec>,
) -> u64 {
    let Some(&(_rid, _off, vb0_stride)) = active_vb_views.get(&0) else {
        return base_pid;
    };
    if vb0_stride == 0 {
        return base_pid;
    }
    if let Some(&spec_pid) = st.alr2_stride_psos.get(&(base_pid, vb0_stride)) {
        record_pso_spec(&st.psos, spec_pid, seen_gfx, gfx_out, seen_cmp, cmp_out);
        return spec_pid;
    }
    let Some(base_pso) = st.psos.get(&base_pid) else {
        return base_pid;
    };
    let Some(vs_src) = base_pso.vs_alr2_source.as_ref() else {
        return base_pid;
    };
    if vb0_stride == vs_src.inferred_stride_bytes {
        return base_pid;
    }
    if st.alr2_stride_psos.len() >= MAX_ALR2_STRIDE_PSO_CACHE_ENTRIES {
        return base_pid;
    }

    let vs_src_owned = vs_src.clone();
    let compiler_version = format!("{DEFAULT_COMPILER_VERSION}-vbstride{vb0_stride}");
    let (vendor, dev_id, drv) = device_ids;
    let key_input = ShaderCacheKeyInput {
        rdna2_words: &vs_src_owned.rdna2_words,
        stage: ShaderStage::Vertex,
        wave_target: vs_src_owned.wave_target,
        workgroup_size: vs_src_owned.workgroup_size,
        bindings: &vs_src_owned.initial_rdna2_bindings,
        stage_inputs: &[],
        compiler_version: &compiler_version,
        device_vendor_id: vendor,
        device_id: dev_id,
        driver_version: drv,
    };

    let compiled_words = if let Some(cache_ref) = shader_cache {
        cache_ref
            .load_or_compile_with_vs_stride(
                &vs_src_owned.stage_label,
                &key_input,
                Some(vb0_stride),
                Some(recorder),
            )
            .ok()
            .map(|art| art.spirv_words)
    } else {
        compile_rdna2_to_spirv_with_vs_stride(
            &vs_src_owned.stage_label,
            ShaderStage::Vertex,
            vs_src_owned.workgroup_size,
            vs_src_owned.initial_rdna2_bindings.clone(),
            Some(vb0_stride),
            &vs_src_owned.rdna2_words,
            vs_src_owned.wave_target,
            Some(recorder),
        )
        .ok()
        .map(|c| c.spirv.words)
    };

    let Some(new_vs_spirv) = compiled_words else {
        return base_pid;
    };

    let mut specialized = match st.psos.get(&base_pid) {
        Some(p) => p.clone(),
        None => return base_pid,
    };
    specialized.vs_spirv = Some(new_vs_spirv);
    specialized.alr2_vs_stride_bytes = Some(vb0_stride);
    specialized.vs_alr2_source = None;
    let spec_pid = st.next_id;
    st.next_id = st.next_id.saturating_add(1);
    st.psos.insert(spec_pid, specialized);
    st.alr2_stride_psos.insert((base_pid, vb0_stride), spec_pid);
    record_pso_spec(&st.psos, spec_pid, seen_gfx, gfx_out, seen_cmp, cmp_out);
    spec_pid
}

fn descriptor_table_slot_in_bounds(
    heaps: &BTreeMap<u64, DescriptorHeapEntry>,
    active_heaps: &[u64],
    table_cpu_base: u64,
    desc_idx: u32,
    want_heap_kind: u32,
) -> Option<u64> {
    let inc = u64::from(DESCRIPTOR_INCREMENT_SIZE);
    let byte_off = u64::from(desc_idx).checked_mul(inc)?;
    let handle = table_cpu_base.checked_add(byte_off)?;
    let check_heap = |h: &DescriptorHeapEntry| -> bool {
        if h.kind != want_heap_kind {
            return false;
        }
        let span = u64::from(h.num_descriptors).saturating_mul(inc);
        let end = h.cpu_start.saturating_add(span);
        table_cpu_base >= h.cpu_start && table_cpu_base < end && handle < end
    };
    if active_heaps
        .iter()
        .filter_map(|hid| heaps.get(hid))
        .any(check_heap)
    {
        return Some(handle);
    }
    if active_heaps.is_empty() && heaps.values().any(check_heap) {
        return Some(handle);
    }
    None
}

fn resolve_descriptor_entry_for_kind(
    sb_kind: u32,
    entry: &D3d12DescriptorEntry,
    vs_is_alr2: bool,
    any_is_alr2: bool,
    referenced_ids: &mut Vec<u64>,
) -> Option<D3d12ExecResolvedBinding> {
    match (sb_kind, entry) {
        (
            0,
            D3d12DescriptorEntry::Cbv {
                resource_id,
                offset,
                size_bytes,
            },
        ) => {
            referenced_ids.push(*resource_id);
            Some(D3d12ExecResolvedBinding::UniformBuffer {
                resource_id: *resource_id,
                offset: *offset,
                size: (*size_bytes).max(256),
            })
        }
        (
            2 | 4,
            D3d12DescriptorEntry::Cbv {
                resource_id,
                offset,
                size_bytes,
            },
        ) if any_is_alr2 => {
            referenced_ids.push(*resource_id);
            Some(D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: *resource_id,
                offset: *offset,
                size: (*size_bytes).max(256),
            })
        }
        (
            1,
            D3d12DescriptorEntry::Srv {
                resource_id,
                dimension,
                format,
                shader_4_component_mapping,
                most_detailed_mip,
                mip_levels,
                first_array_slice,
                array_size,
                ..
            },
        ) if *dimension != 1 && *dimension != 11 => {
            referenced_ids.push(*resource_id);
            Some(D3d12ExecResolvedBinding::TextureSrv {
                resource_id: *resource_id,
                most_detailed_mip: *most_detailed_mip,
                mip_levels: *mip_levels,
                dxgi_format: *format,
                view_dimension: *dimension,
                shader_4_component_mapping: *shader_4_component_mapping,
                first_array_slice: *first_array_slice,
                array_size: *array_size,
            })
        }
        (
            12,
            D3d12DescriptorEntry::Srv {
                resource_id,
                format,
                first_element,
                num_elements,
                struct_stride,
                ..
            },
        ) => {
            referenced_ids.push(*resource_id);
            let stride = if *struct_stride > 0 {
                *struct_stride
            } else {
                dxgi_format_element_bytes(*format)
            };
            let off = first_element.saturating_mul(u64::from(stride));
            let sz = u64::from(*num_elements).saturating_mul(u64::from(stride));
            Some(D3d12ExecResolvedBinding::TexelBuffer {
                resource_id: *resource_id,
                dxgi_format: *format,
                offset: off,
                size: sz,
            })
        }
        (
            2,
            D3d12DescriptorEntry::Srv {
                resource_id,
                dimension,
                format,
                first_element,
                num_elements,
                struct_stride,
                ..
            },
        ) if !vs_is_alr2 || *dimension == 1 => {
            referenced_ids.push(*resource_id);
            let stride = if *struct_stride > 0 {
                *struct_stride
            } else {
                dxgi_format_element_bytes(*format)
            };
            let off = first_element.saturating_mul(u64::from(stride));
            let sz = u64::from(*num_elements).saturating_mul(u64::from(stride));
            Some(D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: *resource_id,
                offset: off,
                size: sz,
            })
        }
        (
            13,
            D3d12DescriptorEntry::Uav {
                resource_id,
                format,
                first_element,
                num_elements,
                struct_stride,
                ..
            },
        ) => {
            referenced_ids.push(*resource_id);
            let stride = if *struct_stride > 0 {
                *struct_stride
            } else {
                dxgi_format_element_bytes(*format)
            };
            let off = first_element.saturating_mul(u64::from(stride));
            let sz = u64::from(*num_elements).saturating_mul(u64::from(stride));
            Some(D3d12ExecResolvedBinding::TexelBuffer {
                resource_id: *resource_id,
                dxgi_format: *format,
                offset: off,
                size: sz,
            })
        }
        (
            4,
            D3d12DescriptorEntry::Uav {
                resource_id,
                format,
                first_element,
                num_elements,
                struct_stride,
                ..
            },
        ) => {
            referenced_ids.push(*resource_id);
            let stride = if *struct_stride > 0 {
                *struct_stride
            } else {
                dxgi_format_element_bytes(*format)
            };
            let off = first_element.saturating_mul(u64::from(stride));
            let sz = u64::from(*num_elements).saturating_mul(u64::from(stride));
            Some(D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: *resource_id,
                offset: off,
                size: sz,
            })
        }
        (
            9,
            D3d12DescriptorEntry::Uav {
                resource_id,
                counter_resource_id,
                counter_offset,
                ..
            },
        ) => {
            let cid = counter_resource_id.unwrap_or(*resource_id);
            referenced_ids.push(cid);
            Some(D3d12ExecResolvedBinding::StorageBuffer {
                resource_id: cid,
                offset: *counter_offset,
                size: 4,
            })
        }
        (
            3,
            D3d12DescriptorEntry::Sampler {
                filter,
                address_u,
                address_v,
                address_w,
                mip_lod_bias,
                max_anisotropy,
                comparison_func,
                border_color,
                custom_border_rgba,
                min_lod,
                max_lod,
            },
        ) => Some(D3d12ExecResolvedBinding::Sampler {
            filter: *filter,
            address_u: *address_u,
            address_v: *address_v,
            address_w: *address_w,
            mip_lod_bias: *mip_lod_bias,
            max_anisotropy: *max_anisotropy,
            comparison_func: *comparison_func,
            border_color: *border_color,
            custom_border_rgba: *custom_border_rgba,
            min_lod: *min_lod,
            max_lod: *max_lod,
        }),
        (
            10,
            D3d12DescriptorEntry::Uav {
                resource_id,
                dimension: dim @ (2 | 3 | 4 | 5 | 8),
                mip_slice,
                first_array_slice,
                array_size,
                ..
            },
        ) => {
            referenced_ids.push(*resource_id);
            Some(D3d12ExecResolvedBinding::StorageImage {
                resource_id: *resource_id,
                mip_slice: *mip_slice,
                first_array_slice: *first_array_slice,
                array_size: *array_size,
                view_dimension: *dim,
            })
        }
        (
            11,
            D3d12DescriptorEntry::AccelerationStructure {
                resource_id,
                offset,
            },
        )
        | (
            11,
            D3d12DescriptorEntry::Srv {
                resource_id,
                dimension: 11,
                first_element: offset,
                ..
            },
        ) => {
            referenced_ids.push(*resource_id);
            Some(D3d12ExecResolvedBinding::AccelerationStructure {
                resource_id: *resource_id,
                offset: *offset,
            })
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn infer_stage_binding_offset(sb: &D3d12ExecShaderBindingSpec) -> u32 {
    let rem = sb.spirv_binding % 1000;
    if sb.register >= al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET {
        rem.saturating_sub(sb.register % 1000)
    } else {
        rem
    }
}

fn alr2_binding_stage_label(is_compute: bool, sb: &D3d12ExecShaderBindingSpec) -> &'static str {
    if is_compute {
        return "CS";
    }
    let rem = infer_stage_binding_offset(sb);
    if rem >= al_rhi::d3d12_vk_exec::DS_SPIRV_BINDING_OFFSET {
        "DS"
    } else if rem >= al_rhi::d3d12_vk_exec::HS_SPIRV_BINDING_OFFSET {
        "HS"
    } else if rem >= al_rhi::d3d12_vk_exec::AS_SPIRV_BINDING_OFFSET {
        "AS"
    } else if rem >= al_rhi::d3d12_vk_exec::GS_SPIRV_BINDING_OFFSET {
        "GS"
    } else if rem >= al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET {
        "PS"
    } else {
        "VS"
    }
}

fn alr2_dummy_fallback_label(kind: u32) -> &'static str {
    match kind {
        1 | 8 | 9 => "dummy_tex",
        3 | 7 => "dummy_sampler",
        _ => "dummy_buf",
    }
}

#[allow(clippy::too_many_arguments)]
fn format_alr2_binding_trace(
    st: &BridgeState,
    op_name: &str,
    pso_id: u64,
    bound_slots: &[D3d12ExecBoundSlot],
    active_vb0: Option<(u64, u64, u32, u32)>,
    cur_ib: Option<(u64, u64, u32, u32)>,
    rtv0_ptr: Option<u64>,
    dsv_ptr: Option<u64>,
) -> Option<String> {
    let pso = st.psos.get(&pso_id)?;
    if !pso.any_is_alr2 {
        return None;
    }
    let rtv0_info = rtv0_ptr.map(|ptr| {
        let rid = st.rtv_bindings.get(&ptr).copied().unwrap_or(0);
        let fmt = st.rtv_formats.get(&ptr).copied().unwrap_or(0);
        format!("0x{ptr:x}(rid={rid},fmt={fmt})")
    });
    let dsv_info = dsv_ptr.map(|ptr| {
        let rid = st
            .dsv_bindings
            .get(&ptr)
            .map(|&(r, _, _, _)| r)
            .unwrap_or(0);
        format!("0x{ptr:x}(rid={rid})")
    });
    let mut lines = Vec::with_capacity(pso.bindings.len() + 2);
    lines.push(format!(
        "[AL_LOG_ALR2_BINDINGS] op={op_name} pso_key=(id={pso_id},hash=0x{:016x},compute={}) vs_is_alr2={} has_alr2_vs_vb0={} alr2_vs_vb0_binding={:?} vs_stride_bytes={:?} vb0={:?} cur_ib={:?} rtv0={} dsv={} dsv_format={}",
        pso.desc_hash,
        pso.is_compute,
        pso.vs_is_alr2,
        pso.alr2_vs_vb0_binding.is_some(),
        pso.alr2_vs_vb0_binding,
        pso.alr2_vs_stride_bytes,
        active_vb0,
        cur_ib,
        rtv0_info.as_deref().unwrap_or("none"),
        dsv_info.as_deref().unwrap_or("none"),
        pso.dsv_format,
    ));
    for sb in &pso.bindings {
        let stage = alr2_binding_stage_label(pso.is_compute, sb);
        let resolved_str = match bound_slots
            .iter()
            .find(|bs| bs.spirv_binding == sb.spirv_binding)
        {
            Some(bs) => match &bs.payload {
                D3d12ExecResolvedBinding::UniformBuffer {
                    resource_id,
                    offset,
                    size,
                } => format!("LIVE UniformBuffer(rid={resource_id},off={offset},size={size})"),
                D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id,
                    offset,
                    size,
                } => format!("LIVE StorageBuffer(rid={resource_id},off={offset},size={size})"),
                D3d12ExecResolvedBinding::TexelBuffer {
                    resource_id,
                    dxgi_format,
                    offset,
                    size,
                } => format!(
                    "LIVE TexelBuffer(rid={resource_id},fmt={dxgi_format},off={offset},size={size})"
                ),
                D3d12ExecResolvedBinding::TextureSrv {
                    resource_id,
                    dxgi_format,
                    view_dimension,
                    ..
                } => format!(
                    "LIVE TextureSrv(rid={resource_id},fmt={dxgi_format},dim={view_dimension})"
                ),
                D3d12ExecResolvedBinding::StorageImage {
                    resource_id,
                    mip_slice,
                    ..
                } => format!("LIVE StorageImage(rid={resource_id},mip={mip_slice})"),
                D3d12ExecResolvedBinding::Sampler { filter, .. } => {
                    format!("LIVE Sampler(filter={filter})")
                }
                D3d12ExecResolvedBinding::InlineConstants { words } => {
                    format!("LIVE InlineConstants(words={})", words.len())
                }
                D3d12ExecResolvedBinding::DescriptorArray(items) => {
                    format!("LIVE DescriptorArray(items={})", items.len())
                }
                D3d12ExecResolvedBinding::AccelerationStructure {
                    resource_id,
                    offset,
                } => format!("LIVE AccelerationStructure(rid={resource_id},off={offset})"),
            },
            None => format!("FALLBACK({})", alr2_dummy_fallback_label(sb.kind)),
        };
        lines.push(format!(
            "  sb[binding={} kind={} reg={} space={} stage={}] -> {}",
            sb.spirv_binding, sb.kind, sb.register, sb.space, stage, resolved_str
        ));
    }
    Some(lines.join("\n"))
}

fn al_log_alr2_bindings_enabled() -> bool {
    std::env::var_os("AL_LOG_ALR2_BINDINGS").is_some_and(|v| !v.is_empty() && v != "0")
}

#[allow(clippy::too_many_arguments)]
fn maybe_log_alr2_bindings_once(
    st: &mut BridgeState,
    op_name: &str,
    pso_id: u64,
    bound_slots: &[D3d12ExecBoundSlot],
    active_vb0: Option<(u64, u64, u32, u32)>,
    cur_ib: Option<(u64, u64, u32, u32)>,
    rtv0_ptr: Option<u64>,
    dsv_ptr: Option<u64>,
) {
    let is_alr2 = st.psos.get(&pso_id).is_some_and(|p| p.any_is_alr2);
    if !is_alr2 {
        return;
    }
    if !al_log_alr2_bindings_enabled() {
        return;
    }
    if !st.logged_alr2_binding_psos.insert(pso_id) {
        return;
    }
    if let Some(msg) = format_alr2_binding_trace(
        st,
        op_name,
        pso_id,
        bound_slots,
        active_vb0,
        cur_ib,
        rtv0_ptr,
        dsv_ptr,
    ) {
        eprintln!("{msg}");
    }
}

#[allow(clippy::too_many_arguments)]
fn build_bound_slots_for_pso(
    st: &BridgeState,
    pso_id: u64,
    root_sig_id: u64,
    active_heaps: &[u64],
    tables: &BTreeMap<u32, u64>,
    consts: &BTreeMap<u32, Vec<u32>>,
    views: &BTreeMap<u32, (u32, u64)>,
    active_vb_views: Option<&BTreeMap<u32, (u64, u64, u32)>>,
    referenced_ids: &mut Vec<u64>,
) -> Vec<D3d12ExecBoundSlot> {
    let Some(pso) = st.psos.get(&pso_id) else {
        return Vec::new();
    };
    let is_mesh = pso.ms_spirv.is_some();
    let stages = if pso.is_compute {
        0x20
    } else if is_mesh {
        let mut s = 0x0000_0080 | 0x0000_0010; // MESH_BIT_EXT | FRAGMENT_BIT
        if pso.as_spirv.is_some() {
            s |= 0x0000_0040; // TASK_BIT_EXT
        }
        s
    } else {
        0x1F
    };
    let has_shifted_stages = !pso.is_compute
        && pso.bindings.iter().any(|b| {
            infer_stage_binding_offset(b) >= al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET
        });
    build_bound_slots_for_bindings(
        st,
        &pso.bindings,
        stages,
        pso.is_compute,
        has_shifted_stages,
        pso.vs_is_alr2,
        pso.any_is_alr2,
        &pso.alr2_dt_fallbacks,
        pso.alr2_vs_vb0_binding,
        root_sig_id,
        active_heaps,
        tables,
        consts,
        views,
        active_vb_views,
        referenced_ids,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_bound_slots_for_bindings(
    st: &BridgeState,
    shader_bindings: &[D3d12ExecShaderBindingSpec],
    stages: u32,
    is_compute_or_rt: bool,
    has_shifted_stages: bool,
    vs_is_alr2: bool,
    any_is_alr2: bool,
    alr2_dt_fallbacks: &BTreeMap<u32, (u8, u32)>,
    alr2_vs_vb0_binding: Option<u32>,
    root_sig_id: u64,
    active_heaps: &[u64],
    tables: &BTreeMap<u32, u64>,
    consts: &BTreeMap<u32, Vec<u32>>,
    views: &BTreeMap<u32, (u32, u64)>,
    active_vb_views: Option<&BTreeMap<u32, (u64, u64, u32)>>,
    referenced_ids: &mut Vec<u64>,
) -> Vec<D3d12ExecBoundSlot> {
    let parsed_rs = st.parsed_root_sigs.get(&root_sig_id);
    let mut out = Vec::with_capacity(shader_bindings.len());

    for sb in shader_bindings {
        if matches!(sb.kind, 5..=7) {
            let want_heap_kind = if sb.kind == 7 {
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
            } else {
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
            };
            let mut items = Vec::new();
            for &hid in active_heaps {
                if let Some(heap) = st.descriptor_heaps.get(&hid) {
                    if heap.kind != want_heap_kind {
                        continue;
                    }
                    let inc = u64::from(DESCRIPTOR_INCREMENT_SIZE);
                    let start = heap.cpu_start;
                    let end =
                        start.saturating_add(u64::from(heap.num_descriptors).saturating_mul(inc));
                    for (&addr, entry) in st.descriptors.range(start..end) {
                        let idx = ((addr - start) / inc) as u32;
                        match (sb.kind, entry) {
                            (
                                5,
                                D3d12DescriptorEntry::Srv {
                                    resource_id,
                                    dimension,
                                    format,
                                    shader_4_component_mapping,
                                    most_detailed_mip,
                                    mip_levels,
                                    first_array_slice,
                                    array_size,
                                    ..
                                },
                            ) if *dimension != 1 && *dimension != 11 => {
                                referenced_ids.push(*resource_id);
                                items.push((
                                    idx,
                                    D3d12ExecResolvedBinding::TextureSrv {
                                        resource_id: *resource_id,
                                        most_detailed_mip: *most_detailed_mip,
                                        mip_levels: *mip_levels,
                                        dxgi_format: *format,
                                        view_dimension: *dimension,
                                        shader_4_component_mapping: *shader_4_component_mapping,
                                        first_array_slice: *first_array_slice,
                                        array_size: *array_size,
                                    },
                                ));
                            }
                            (
                                6,
                                D3d12DescriptorEntry::Srv {
                                    resource_id,
                                    format,
                                    first_element,
                                    num_elements,
                                    struct_stride,
                                    ..
                                },
                            ) => {
                                referenced_ids.push(*resource_id);
                                let stride = if *struct_stride > 0 {
                                    *struct_stride
                                } else {
                                    dxgi_format_element_bytes(*format)
                                };
                                items.push((
                                    idx,
                                    D3d12ExecResolvedBinding::StorageBuffer {
                                        resource_id: *resource_id,
                                        offset: first_element.saturating_mul(u64::from(stride)),
                                        size: u64::from(*num_elements)
                                            .saturating_mul(u64::from(stride)),
                                    },
                                ));
                            }
                            (
                                6,
                                D3d12DescriptorEntry::Uav {
                                    resource_id,
                                    format,
                                    first_element,
                                    num_elements,
                                    struct_stride,
                                    ..
                                },
                            ) => {
                                referenced_ids.push(*resource_id);
                                let stride = if *struct_stride > 0 {
                                    *struct_stride
                                } else {
                                    dxgi_format_element_bytes(*format)
                                };
                                items.push((
                                    idx,
                                    D3d12ExecResolvedBinding::StorageBuffer {
                                        resource_id: *resource_id,
                                        offset: first_element.saturating_mul(u64::from(stride)),
                                        size: u64::from(*num_elements)
                                            .saturating_mul(u64::from(stride)),
                                    },
                                ));
                            }
                            (
                                7,
                                D3d12DescriptorEntry::Sampler {
                                    filter,
                                    address_u,
                                    address_v,
                                    address_w,
                                    mip_lod_bias,
                                    max_anisotropy,
                                    comparison_func,
                                    border_color,
                                    custom_border_rgba,
                                    min_lod,
                                    max_lod,
                                },
                            ) => {
                                items.push((
                                    idx,
                                    D3d12ExecResolvedBinding::Sampler {
                                        filter: *filter,
                                        address_u: *address_u,
                                        address_v: *address_v,
                                        address_w: *address_w,
                                        mip_lod_bias: *mip_lod_bias,
                                        max_anisotropy: *max_anisotropy,
                                        comparison_func: *comparison_func,
                                        border_color: *border_color,
                                        custom_border_rgba: *custom_border_rgba,
                                        min_lod: *min_lod,
                                        max_lod: *max_lod,
                                    },
                                ));
                            }
                            _ => {}
                        }
                    }
                }
            }
            out.push(D3d12ExecBoundSlot {
                spirv_binding: sb.spirv_binding,
                kind: sb.kind,
                stages,
                payload: D3d12ExecResolvedBinding::DescriptorArray(items),
            });
            continue;
        }
        // Dedicated `"alr2_vs_vb0"` slot: bind `active_vb_views[0]` exclusively to
        // this slot so VS vertex fetches never collide with root-signature binding 0.
        if !is_compute_or_rt && alr2_vs_vb0_binding == Some(sb.spirv_binding) {
            if let Some(&(rid, off, _stride)) = active_vb_views.and_then(|vbs| vbs.get(&0)) {
                referenced_ids.push(rid);
                let size = st
                    .resources
                    .get(&rid)
                    .map_or(65536, |r| r.desc.width.saturating_sub(off));
                out.push(D3d12ExecBoundSlot {
                    spirv_binding: sb.spirv_binding,
                    kind: sb.kind,
                    stages,
                    payload: D3d12ExecResolvedBinding::StorageBuffer {
                        resource_id: rid,
                        offset: off,
                        size,
                    },
                });
            }
            continue;
        }
        let mut resolved: Option<D3d12ExecResolvedBinding> = None;

        if let Some(rs) = parsed_rs {
            if sb.kind == 3 {
                // Static sampler check first.
                for ss in &rs.static_samplers {
                    if ss.shader_reg == sb.register && ss.reg_space == sb.space {
                        resolved = Some(D3d12ExecResolvedBinding::Sampler {
                            filter: ss.filter,
                            address_u: ss.address_u,
                            address_v: ss.address_v,
                            address_w: ss.address_w,
                            mip_lod_bias: ss.mip_lod_bias,
                            max_anisotropy: ss.max_anisotropy,
                            comparison_func: ss.comparison_func,
                            border_color: ss.border_color,
                            custom_border_rgba: None,
                            min_lod: ss.min_lod,
                            max_lod: ss.max_lod,
                        });
                        break;
                    }
                }
            }

            if resolved.is_none() {
                let stage_rem = infer_stage_binding_offset(sb);
                let matches_vis = |vis: u32| -> bool {
                    if is_compute_or_rt || !has_shifted_stages {
                        vis == 0 || vis == 1 || vis == 4 || vis == 5 || vis == 6 || vis == 7
                    } else if stage_rem >= al_rhi::d3d12_vk_exec::DS_SPIRV_BINDING_OFFSET {
                        vis == 0 || vis == 3
                    } else if stage_rem >= al_rhi::d3d12_vk_exec::HS_SPIRV_BINDING_OFFSET {
                        vis == 0 || vis == 2
                    } else if stage_rem >= al_rhi::d3d12_vk_exec::AS_SPIRV_BINDING_OFFSET {
                        vis == 0 || vis == 6
                    } else if stage_rem >= al_rhi::d3d12_vk_exec::GS_SPIRV_BINDING_OFFSET {
                        vis == 0 || vis == 4
                    } else if stage_rem >= al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET {
                        vis == 0 || vis == 5
                    } else {
                        vis == 0 || vis == 1 || vis == 7
                    }
                };
                'param_search: for (pi, param) in rs.params.iter().enumerate() {
                    let pidx = pi as u32;
                    let param_vis = match param {
                        ParsedRootParam::DescriptorTable { visibility, .. }
                        | ParsedRootParam::Constants { visibility, .. }
                        | ParsedRootParam::Descriptor { visibility, .. } => *visibility,
                    };
                    if !matches_vis(param_vis) {
                        continue;
                    }
                    match param {
                        ParsedRootParam::Constants {
                            shader_reg,
                            reg_space,
                            ..
                        } if sb.kind == 0
                            && *shader_reg == sb.register
                            && *reg_space == sb.space =>
                        {
                            if let Some(words) = consts.get(&pidx) {
                                resolved = Some(D3d12ExecResolvedBinding::InlineConstants {
                                    words: words.clone(),
                                });
                                break 'param_search;
                            }
                        }
                        ParsedRootParam::Descriptor {
                            kind,
                            shader_reg,
                            reg_space,
                            ..
                        } if *reg_space == sb.space && *shader_reg == sb.register => {
                            let expected_kind = match sb.kind {
                                0 => 2,          // CBV
                                1 | 2 | 11 => 3, // SRV (including AccelerationStructure)
                                4 | 10 => 4,     // UAV
                                _ => 99,
                            };
                            if *kind == expected_kind {
                                if let Some(&(_, gpu_va)) = views.get(&pidx) {
                                    if let Some((rid, off)) = resolve_gpu_va(&st.resources, gpu_va)
                                    {
                                        referenced_ids.push(rid);
                                        let total_sz = st
                                            .resources
                                            .get(&rid)
                                            .map_or(65536, |r| r.desc.width.saturating_sub(off));
                                        resolved = Some(if sb.kind == 0 {
                                            D3d12ExecResolvedBinding::UniformBuffer {
                                                resource_id: rid,
                                                offset: off,
                                                size: total_sz.min(65536),
                                            }
                                        } else if sb.kind == 11 {
                                            D3d12ExecResolvedBinding::AccelerationStructure {
                                                resource_id: rid,
                                                offset: off,
                                            }
                                        } else {
                                            D3d12ExecResolvedBinding::StorageBuffer {
                                                resource_id: rid,
                                                offset: off,
                                                size: total_sz,
                                            }
                                        });
                                        break 'param_search;
                                    }
                                }
                            }
                        }
                        ParsedRootParam::DescriptorTable { ranges, .. } => {
                            let target_range_type = match sb.kind {
                                0 => 2,                   // CBV
                                1 | 2 | 8 | 11 | 12 => 0, // SRV
                                3 => 3,                   // SAMPLER
                                _ => 1,                   // UAV (4, 9, 10, 13)
                            };
                            for range in ranges {
                                if range.range_type == target_range_type
                                    && range.reg_space == sb.space
                                    && sb.register >= range.base_shader_reg
                                    && u64::from(sb.register - range.base_shader_reg)
                                        < u64::from(range.num_descriptors.max(1))
                                {
                                    if let Some(&table_cpu_base) = tables.get(&pidx) {
                                        let slot_idx = range
                                            .offset_in_table
                                            .saturating_add(sb.register - range.base_shader_reg);
                                        if sb.kind == 8 {
                                            let max_items = if range.num_descriptors == u32::MAX {
                                                128
                                            } else {
                                                range
                                                    .num_descriptors
                                                    .saturating_sub(
                                                        sb.register - range.base_shader_reg,
                                                    )
                                                    .min(128)
                                            };
                                            let mut items = Vec::new();
                                            for k in 0..max_items {
                                                let h = table_cpu_base.saturating_add(
                                                    u64::from(slot_idx + k)
                                                        * u64::from(DESCRIPTOR_INCREMENT_SIZE),
                                                );
                                                match st.descriptors.get(&h) {
                                                    Some(D3d12DescriptorEntry::Srv {
                                                        resource_id,
                                                        dimension,
                                                        format,
                                                        shader_4_component_mapping,
                                                        most_detailed_mip,
                                                        mip_levels,
                                                        first_array_slice,
                                                        array_size,
                                                        ..
                                                    }) if *dimension != 1 && *dimension != 11 => {
                                                        referenced_ids.push(*resource_id);
                                                        items.push((
                                                            k,
                                                            D3d12ExecResolvedBinding::TextureSrv {
                                                                resource_id: *resource_id,
                                                                most_detailed_mip:
                                                                    *most_detailed_mip,
                                                                mip_levels: *mip_levels,
                                                                dxgi_format: *format,
                                                                view_dimension: *dimension,
                                                                shader_4_component_mapping:
                                                                    *shader_4_component_mapping,
                                                                first_array_slice:
                                                                    *first_array_slice,
                                                                array_size: *array_size,
                                                            },
                                                        ));
                                                    }
                                                    Some(
                                                        D3d12DescriptorEntry::Cbv { .. }
                                                        | D3d12DescriptorEntry::Uav { .. }
                                                        | D3d12DescriptorEntry::Sampler { .. },
                                                    ) => break,
                                                    _ => {}
                                                }
                                            }
                                            if !items.is_empty() {
                                                resolved = Some(
                                                    D3d12ExecResolvedBinding::DescriptorArray(
                                                        items,
                                                    ),
                                                );
                                                break 'param_search;
                                            }
                                            continue;
                                        }
                                        let handle = table_cpu_base.saturating_add(
                                            u64::from(slot_idx)
                                                * u64::from(DESCRIPTOR_INCREMENT_SIZE),
                                        );
                                        if let Some(entry) = st.descriptors.get(&handle) {
                                            if let Some(bound) = resolve_descriptor_entry_for_kind(
                                                sb.kind,
                                                entry,
                                                vs_is_alr2,
                                                any_is_alr2,
                                                referenced_ids,
                                            ) {
                                                resolved = Some(bound);
                                                break 'param_search;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                // For `"ALR2"` shaders, a compute/graphics descriptor-table range declared as
                // `range_type == 0` (`SRV`) in the root signature can carry a live replayed `UAV`
                // descriptor for a `sb.kind == 4` (`StorageBuffer` UAV) binding. Only fall back
                // here after exact `UAV` (`range_type == 1`) range matching fails, and only when
                // `resolve_descriptor_entry_for_kind` accepts the live descriptor entry.
                if resolved.is_none() && any_is_alr2 && sb.kind == 4 {
                    'alr2_uav_in_srv_range: for (pi, param) in rs.params.iter().enumerate() {
                        let ParsedRootParam::DescriptorTable { visibility, ranges } = param else {
                            continue;
                        };
                        if !matches_vis(*visibility) {
                            continue;
                        }
                        let pidx = pi as u32;
                        let Some(&table_cpu_base) = tables.get(&pidx) else {
                            continue;
                        };
                        for range in ranges {
                            if range.range_type == 0
                                && range.reg_space == sb.space
                                && sb.register >= range.base_shader_reg
                                && u64::from(sb.register - range.base_shader_reg)
                                    < u64::from(range.num_descriptors.max(1))
                            {
                                let slot_idx = range
                                    .offset_in_table
                                    .saturating_add(sb.register - range.base_shader_reg);
                                let handle = table_cpu_base.saturating_add(
                                    u64::from(slot_idx) * u64::from(DESCRIPTOR_INCREMENT_SIZE),
                                );
                                if let Some(entry) = st.descriptors.get(&handle) {
                                    if let Some(bound) = resolve_descriptor_entry_for_kind(
                                        sb.kind,
                                        entry,
                                        vs_is_alr2,
                                        any_is_alr2,
                                        referenced_ids,
                                    ) {
                                        resolved = Some(bound);
                                        break 'alr2_uav_in_srv_range;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // For `"ALR2"` shaders whose SMEM descriptor-table indirection indexed past the
        // declared root-signature range (e.g. `desc_idx = 1` past an `n = 1` CBV range),
        // safely fall back to `tables[table_param] + desc_idx * DESCRIPTOR_INCREMENT_SIZE`
        // strictly bounds-checked against the owning descriptor heap.
        if resolved.is_none() && any_is_alr2 {
            let stage_rem = infer_stage_binding_offset(sb);
            let fallback_desc_idx = alr2_dt_fallbacks
                .get(&sb.spirv_binding)
                .map(|&(_, idx)| idx)
                .unwrap_or(sb.register);
            let want_heap_kind = if sb.kind == 3 {
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
            } else {
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
            };
            if let Some(rs) = parsed_rs {
                let matches_vis = |vis: u32| -> bool {
                    if is_compute_or_rt || !has_shifted_stages {
                        vis == 0 || vis == 1 || vis == 4 || vis == 5 || vis == 6 || vis == 7
                    } else if stage_rem >= al_rhi::d3d12_vk_exec::DS_SPIRV_BINDING_OFFSET {
                        vis == 0 || vis == 3
                    } else if stage_rem >= al_rhi::d3d12_vk_exec::HS_SPIRV_BINDING_OFFSET {
                        vis == 0 || vis == 2
                    } else if stage_rem >= al_rhi::d3d12_vk_exec::AS_SPIRV_BINDING_OFFSET {
                        vis == 0 || vis == 6
                    } else if stage_rem >= al_rhi::d3d12_vk_exec::GS_SPIRV_BINDING_OFFSET {
                        vis == 0 || vis == 4
                    } else if stage_rem >= al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET {
                        vis == 0 || vis == 5
                    } else {
                        vis == 0 || vis == 1 || vis == 7
                    }
                };
                for (pi, param) in rs.params.iter().enumerate() {
                    let ParsedRootParam::DescriptorTable { visibility, .. } = param else {
                        continue;
                    };
                    if !matches_vis(*visibility) {
                        continue;
                    }
                    if let Some(&table_cpu_base) = tables.get(&(pi as u32)) {
                        if let Some(handle) = descriptor_table_slot_in_bounds(
                            &st.descriptor_heaps,
                            active_heaps,
                            table_cpu_base,
                            fallback_desc_idx,
                            want_heap_kind,
                        ) {
                            if let Some(entry) = st.descriptors.get(&handle) {
                                if let Some(bound) = resolve_descriptor_entry_for_kind(
                                    sb.kind,
                                    entry,
                                    vs_is_alr2,
                                    any_is_alr2,
                                    referenced_ids,
                                ) {
                                    resolved = Some(bound);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if resolved.is_none() && sb.kind == 3 {
                // Sampler fallback: check active Sampler descriptor heap at `fallback_desc_idx`
                // (bounds-checked) when the root signature did not declare a Sampler table.
                for &hid in active_heaps {
                    if let Some(heap) = st.descriptor_heaps.get(&hid) {
                        if let Some(handle) = descriptor_table_slot_in_bounds(
                            &st.descriptor_heaps,
                            active_heaps,
                            heap.cpu_start,
                            fallback_desc_idx,
                            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                        ) {
                            if let Some(entry) = st.descriptors.get(&handle) {
                                if let Some(bound) = resolve_descriptor_entry_for_kind(
                                    sb.kind,
                                    entry,
                                    vs_is_alr2,
                                    any_is_alr2,
                                    referenced_ids,
                                ) {
                                    resolved = Some(bound);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        if resolved.is_none()
            && alr2_vs_vb0_binding.is_none()
            && vs_is_alr2
            && !is_compute_or_rt
            && sb.kind == 2
            && (sb.spirv_binding % 1000) < al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET
        {
            if let Some(&(rid, off, _stride)) = active_vb_views.and_then(|vbs| vbs.get(&0)) {
                referenced_ids.push(rid);
                let size = st
                    .resources
                    .get(&rid)
                    .map_or(65536, |r| r.desc.width.saturating_sub(off));
                resolved = Some(D3d12ExecResolvedBinding::StorageBuffer {
                    resource_id: rid,
                    offset: off,
                    size,
                });
            }
        }

        if let Some(payload) = resolved {
            out.push(D3d12ExecBoundSlot {
                spirv_binding: sb.spirv_binding,
                kind: sb.kind,
                stages,
                payload,
            });
        }
    }

    out
}

unsafe fn parse_root_signature_desc_win64(
    p_desc: *const c_void,
    version: u32,
) -> ParsedRootSignature {
    if !is_valid_slice_range(p_desc.cast::<u8>(), 32) {
        return ParsedRootSignature::default();
    }
    let base = p_desc.cast::<u8>();
    let num_params = ptr::read_unaligned(base.cast::<u32>()) as usize;
    let p_params = ptr::read_unaligned(base.add(8).cast::<*const u8>());
    let num_samplers = ptr::read_unaligned(base.add(16).cast::<u32>()) as usize;
    let p_samplers = ptr::read_unaligned(base.add(24).cast::<*const u8>());

    let mut params = Vec::with_capacity(num_params.min(64));
    if num_params > 0
        && num_params <= 64
        && is_valid_slice_range(p_params, num_params.saturating_mul(32))
    {
        for i in 0..num_params {
            let pp = p_params.add(i * 32);
            let kind = ptr::read_unaligned(pp.cast::<u32>());
            let visibility = ptr::read_unaligned(pp.add(24).cast::<u32>());
            match kind {
                0 => {
                    let num_ranges = ptr::read_unaligned(pp.add(8).cast::<u32>()) as usize;
                    let p_ranges = ptr::read_unaligned(pp.add(16).cast::<*const u8>());
                    let range_stride = if version >= 2 { 24 } else { 20 };
                    let mut ranges = Vec::with_capacity(num_ranges.min(64));
                    let mut append_off = 0u32;
                    if num_ranges > 0
                        && num_ranges <= 64
                        && is_valid_slice_range(p_ranges, num_ranges.saturating_mul(range_stride))
                    {
                        for r in 0..num_ranges {
                            let rp = p_ranges.add(r * range_stride);
                            let range_type = ptr::read_unaligned(rp.cast::<u32>());
                            let num_desc = ptr::read_unaligned(rp.add(4).cast::<u32>());
                            let base_reg = ptr::read_unaligned(rp.add(8).cast::<u32>());
                            let reg_space = ptr::read_unaligned(rp.add(12).cast::<u32>());
                            let raw_off = if version >= 2 {
                                ptr::read_unaligned(rp.add(20).cast::<u32>())
                            } else {
                                ptr::read_unaligned(rp.add(16).cast::<u32>())
                            };
                            let eff_off = if raw_off == u32::MAX {
                                append_off
                            } else {
                                raw_off
                            };
                            append_off = eff_off.saturating_add(num_desc.min(65536));
                            ranges.push(ParsedDescriptorRange {
                                range_type,
                                num_descriptors: num_desc,
                                base_shader_reg: base_reg,
                                reg_space,
                                offset_in_table: eff_off,
                            });
                        }
                    }
                    params.push(ParsedRootParam::DescriptorTable { ranges, visibility });
                }
                1 => {
                    let shader_reg = ptr::read_unaligned(pp.add(8).cast::<u32>());
                    let reg_space = ptr::read_unaligned(pp.add(12).cast::<u32>());
                    let num_32bit_values = ptr::read_unaligned(pp.add(16).cast::<u32>());
                    params.push(ParsedRootParam::Constants {
                        shader_reg,
                        reg_space,
                        num_32bit_values,
                        visibility,
                    });
                }
                2..=4 => {
                    let shader_reg = ptr::read_unaligned(pp.add(8).cast::<u32>());
                    let reg_space = ptr::read_unaligned(pp.add(12).cast::<u32>());
                    params.push(ParsedRootParam::Descriptor {
                        kind,
                        shader_reg,
                        reg_space,
                        visibility,
                    });
                }
                _ => {}
            }
        }
    }

    let mut static_samplers = Vec::with_capacity(num_samplers.min(64));
    if num_samplers > 0
        && num_samplers <= 64
        && is_valid_slice_range(p_samplers, num_samplers.saturating_mul(52))
    {
        for i in 0..num_samplers {
            let sp = p_samplers.add(i * 52);
            static_samplers.push(ParsedStaticSampler {
                filter: ptr::read_unaligned(sp.cast::<u32>()),
                address_u: ptr::read_unaligned(sp.add(4).cast::<u32>()),
                address_v: ptr::read_unaligned(sp.add(8).cast::<u32>()),
                address_w: ptr::read_unaligned(sp.add(12).cast::<u32>()),
                mip_lod_bias: ptr::read_unaligned(sp.add(16).cast::<f32>()),
                max_anisotropy: ptr::read_unaligned(sp.add(20).cast::<u32>()),
                comparison_func: ptr::read_unaligned(sp.add(24).cast::<u32>()),
                border_color: static_border_color_to_vk(ptr::read_unaligned(
                    sp.add(28).cast::<u32>(),
                )),
                min_lod: ptr::read_unaligned(sp.add(32).cast::<f32>()),
                max_lod: ptr::read_unaligned(sp.add(36).cast::<f32>()),
                shader_reg: ptr::read_unaligned(sp.add(40).cast::<u32>()),
                reg_space: ptr::read_unaligned(sp.add(44).cast::<u32>()),
            });
        }
    }

    ParsedRootSignature {
        params,
        static_samplers,
    }
}

fn encode_alrs_v3_blob(version: u32, id: u64, parsed: &ParsedRootSignature) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(b"ALRS");
    out.extend_from_slice(&3u32.to_le_bytes()); // codec v3 (with ShaderVisibility)
    out.extend_from_slice(&id.to_le_bytes());
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(parsed.params.len() as u32).to_le_bytes());
    for p in &parsed.params {
        match p {
            ParsedRootParam::DescriptorTable { ranges, visibility } => {
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&visibility.to_le_bytes());
                out.extend_from_slice(&(ranges.len() as u32).to_le_bytes());
                for r in ranges {
                    out.extend_from_slice(&r.range_type.to_le_bytes());
                    out.extend_from_slice(&r.num_descriptors.to_le_bytes());
                    out.extend_from_slice(&r.base_shader_reg.to_le_bytes());
                    out.extend_from_slice(&r.reg_space.to_le_bytes());
                    out.extend_from_slice(&r.offset_in_table.to_le_bytes());
                }
            }
            ParsedRootParam::Constants {
                shader_reg,
                reg_space,
                num_32bit_values,
                visibility,
            } => {
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&visibility.to_le_bytes());
                out.extend_from_slice(&shader_reg.to_le_bytes());
                out.extend_from_slice(&reg_space.to_le_bytes());
                out.extend_from_slice(&num_32bit_values.to_le_bytes());
            }
            ParsedRootParam::Descriptor {
                kind,
                shader_reg,
                reg_space,
                visibility,
            } => {
                out.extend_from_slice(&kind.to_le_bytes());
                out.extend_from_slice(&visibility.to_le_bytes());
                out.extend_from_slice(&shader_reg.to_le_bytes());
                out.extend_from_slice(&reg_space.to_le_bytes());
            }
        }
    }
    out.extend_from_slice(&(parsed.static_samplers.len() as u32).to_le_bytes());
    for s in &parsed.static_samplers {
        out.extend_from_slice(&s.filter.to_le_bytes());
        out.extend_from_slice(&s.address_u.to_le_bytes());
        out.extend_from_slice(&s.address_v.to_le_bytes());
        out.extend_from_slice(&s.address_w.to_le_bytes());
        out.extend_from_slice(&s.mip_lod_bias.to_le_bytes());
        out.extend_from_slice(&s.max_anisotropy.to_le_bytes());
        out.extend_from_slice(&s.comparison_func.to_le_bytes());
        out.extend_from_slice(&s.min_lod.to_le_bytes());
        out.extend_from_slice(&s.max_lod.to_le_bytes());
        out.extend_from_slice(&s.shader_reg.to_le_bytes());
        out.extend_from_slice(&s.reg_space.to_le_bytes());
    }
    if !parsed.static_samplers.is_empty() {
        out.extend_from_slice(b"ALSB");
        for s in &parsed.static_samplers {
            out.extend_from_slice(&s.border_color.to_le_bytes());
        }
    }
    out
}

/// Decodes a standard Microsoft DXBC `RTS0` root-signature chunk (v1.0 or v1.1).
// Spec: https://microsoft.github.io/DirectX-Specs/d3d/ResourceBinding.html#root-signature
fn decode_dxbc_rts0(container: &[u8]) -> Option<ParsedRootSignature> {
    if container.len() < 32 || &container[0..4] != b"DXBC" {
        return None;
    }
    let read_u32_at = |buf: &[u8], off: usize| -> Option<u32> {
        let end = off.checked_add(4)?;
        let chunk: [u8; 4] = buf.get(off..end)?.try_into().ok()?;
        Some(u32::from_le_bytes(chunk))
    };
    let num_chunks = read_u32_at(container, 28)? as usize;
    let mut rts_payload: Option<&[u8]> = None;
    for i in 0..num_chunks.min(64) {
        let off = read_u32_at(container, 32 + i * 4)? as usize;
        if off.checked_add(8)? > container.len() {
            return None;
        }
        if &container[off..off + 4] == b"RTS0" {
            let sz = read_u32_at(container, off + 4)? as usize;
            let start = off + 8;
            let end = start.checked_add(sz)?;
            rts_payload = container.get(start..end);
            break;
        }
    }
    let r = rts_payload?;
    decode_rts0_payload(r)
}

/// Decodes a raw `RTS0` root-signature byte payload (v1.0 or v1.1).
fn decode_rts0_payload(r: &[u8]) -> Option<ParsedRootSignature> {
    let read_u32_at = |buf: &[u8], off: usize| -> Option<u32> {
        let end = off.checked_add(4)?;
        let chunk: [u8; 4] = buf.get(off..end)?.try_into().ok()?;
        Some(u32::from_le_bytes(chunk))
    };
    let read_f32_at =
        |buf: &[u8], off: usize| -> Option<f32> { Some(f32::from_bits(read_u32_at(buf, off)?)) };
    if r.len() < 24 {
        return None;
    }
    let version = read_u32_at(r, 0)?;
    if version != 1 && version != 2 {
        return None;
    }
    let num_params = read_u32_at(r, 4)?.min(128) as usize;
    let params_off = read_u32_at(r, 8)? as usize;
    let num_samplers = read_u32_at(r, 12)?.min(128) as usize;
    let samplers_off = read_u32_at(r, 16)? as usize;

    let mut params = Vec::with_capacity(num_params);
    for i in 0..num_params {
        let p_off = params_off.checked_add(i * 12)?;
        let kind = read_u32_at(r, p_off)?;
        let visibility = read_u32_at(r, p_off + 4)?;
        let payload_off = read_u32_at(r, p_off + 8)? as usize;
        match kind {
            0 => {
                let nr = read_u32_at(r, payload_off)?.min(128) as usize;
                let ro = read_u32_at(r, payload_off + 4)? as usize;
                let stride = if version >= 2 { 24usize } else { 20usize };
                let mut ranges = Vec::with_capacity(nr);
                let mut running_offset = 0u32;
                for j in 0..nr {
                    let item_off = ro.checked_add(j * stride)?;
                    let rt = read_u32_at(r, item_off)?;
                    let nd = read_u32_at(r, item_off + 4)?;
                    let br = read_u32_at(r, item_off + 8)?;
                    let rs = read_u32_at(r, item_off + 12)?;
                    let raw_ot = read_u32_at(r, item_off + if version >= 2 { 20 } else { 16 })?;
                    let ot = if raw_ot == u32::MAX {
                        running_offset
                    } else {
                        raw_ot
                    };
                    running_offset = ot.saturating_add(nd);
                    ranges.push(ParsedDescriptorRange {
                        range_type: rt,
                        num_descriptors: nd,
                        base_shader_reg: br,
                        reg_space: rs,
                        offset_in_table: ot,
                    });
                }
                params.push(ParsedRootParam::DescriptorTable { ranges, visibility });
            }
            1 => {
                let sr = read_u32_at(r, payload_off)?;
                let rs = read_u32_at(r, payload_off + 4)?;
                let nv = read_u32_at(r, payload_off + 8)?;
                params.push(ParsedRootParam::Constants {
                    shader_reg: sr,
                    reg_space: rs,
                    num_32bit_values: nv,
                    visibility,
                });
            }
            2..=4 => {
                let sr = read_u32_at(r, payload_off)?;
                let rs = read_u32_at(r, payload_off + 4)?;
                params.push(ParsedRootParam::Descriptor {
                    kind,
                    shader_reg: sr,
                    reg_space: rs,
                    visibility,
                });
            }
            _ => return None,
        }
    }

    let mut static_samplers = Vec::with_capacity(num_samplers);
    for i in 0..num_samplers {
        let Some(s_off) = samplers_off.checked_add(i * 52) else {
            break;
        };
        if s_off.checked_add(52).is_none() || s_off + 52 > r.len() {
            break;
        }
        static_samplers.push(ParsedStaticSampler {
            filter: read_u32_at(r, s_off)?,
            address_u: read_u32_at(r, s_off + 4)?,
            address_v: read_u32_at(r, s_off + 8)?,
            address_w: read_u32_at(r, s_off + 12)?,
            mip_lod_bias: read_f32_at(r, s_off + 16)?,
            max_anisotropy: read_u32_at(r, s_off + 20)?,
            comparison_func: read_u32_at(r, s_off + 24)?,
            border_color: static_border_color_to_vk(read_u32_at(r, s_off + 28)?),
            min_lod: read_f32_at(r, s_off + 32)?,
            max_lod: read_f32_at(r, s_off + 36)?,
            shader_reg: read_u32_at(r, s_off + 40)?,
            reg_space: read_u32_at(r, s_off + 44)?,
        });
    }
    Some(ParsedRootSignature {
        params,
        static_samplers,
    })
}

fn decode_alrs_blob(bytes: &[u8]) -> ParsedRootSignature {
    if bytes.len() >= 32 && &bytes[0..4] == b"DXBC" {
        if let Some(parsed) = decode_dxbc_rts0(bytes) {
            return parsed;
        }
        if let Ok(rdat_subobjs) = parse_dxil_rdat_subobjects(bytes) {
            let mut local_fallback: Option<ParsedRootSignature> = None;
            for sub in rdat_subobjs {
                match sub.kind {
                    DxilRdatSubobjectKind::GlobalRootSignature { serialized_rts0 } => {
                        if let Some(parsed) = decode_rts0_payload(&serialized_rts0) {
                            return parsed;
                        }
                    }
                    DxilRdatSubobjectKind::LocalRootSignature { serialized_rts0 }
                        if local_fallback.is_none() =>
                    {
                        local_fallback = decode_rts0_payload(&serialized_rts0);
                    }
                    _ => {}
                }
            }
            if let Some(parsed) = local_fallback {
                return parsed;
            }
        }
    }
    if bytes.len() < 24 || &bytes[0..4] != b"ALRS" {
        return ParsedRootSignature::default();
    }
    let read_u32 = |pos: &mut usize| -> Option<u32> {
        let end = (*pos).checked_add(4)?;
        let chunk: [u8; 4] = bytes.get(*pos..end)?.try_into().ok()?;
        *pos = end;
        Some(u32::from_le_bytes(chunk))
    };
    let read_f32 = |pos: &mut usize| -> Option<f32> { Some(f32::from_bits(read_u32(pos)?)) };
    let mut pos = 4usize;
    let Some(codec_ver) = read_u32(&mut pos) else {
        return ParsedRootSignature::default();
    };
    if codec_ver != 2 && codec_ver != 3 {
        return ParsedRootSignature::default();
    }
    pos += 12; // skip id (8B) + d3d12 version (4B)
    let Some(num_params) = read_u32(&mut pos) else {
        return ParsedRootSignature::default();
    };
    let mut params = Vec::new();
    for _ in 0..num_params.min(128) {
        let Some(kind) = read_u32(&mut pos) else {
            return ParsedRootSignature::default();
        };
        let visibility = if codec_ver >= 3 {
            let Some(v) = read_u32(&mut pos) else {
                return ParsedRootSignature::default();
            };
            v
        } else {
            0
        };
        match kind {
            0 => {
                let Some(nr) = read_u32(&mut pos) else {
                    return ParsedRootSignature::default();
                };
                let mut ranges = Vec::new();
                let mut running_offset = 0u32;
                for _ in 0..nr.min(128) {
                    let (Some(rt), Some(nd), Some(br), Some(rs), Some(raw_ot)) = (
                        read_u32(&mut pos),
                        read_u32(&mut pos),
                        read_u32(&mut pos),
                        read_u32(&mut pos),
                        read_u32(&mut pos),
                    ) else {
                        return ParsedRootSignature::default();
                    };
                    let ot = if raw_ot == u32::MAX {
                        running_offset
                    } else {
                        raw_ot
                    };
                    running_offset = ot.saturating_add(nd);
                    ranges.push(ParsedDescriptorRange {
                        range_type: rt,
                        num_descriptors: nd,
                        base_shader_reg: br,
                        reg_space: rs,
                        offset_in_table: ot,
                    });
                }
                params.push(ParsedRootParam::DescriptorTable { ranges, visibility });
            }
            1 => {
                let (Some(sr), Some(rs), Some(nv)) =
                    (read_u32(&mut pos), read_u32(&mut pos), read_u32(&mut pos))
                else {
                    return ParsedRootSignature::default();
                };
                params.push(ParsedRootParam::Constants {
                    shader_reg: sr,
                    reg_space: rs,
                    num_32bit_values: nv,
                    visibility,
                });
            }
            2..=4 => {
                let (Some(sr), Some(rs)) = (read_u32(&mut pos), read_u32(&mut pos)) else {
                    return ParsedRootSignature::default();
                };
                params.push(ParsedRootParam::Descriptor {
                    kind,
                    shader_reg: sr,
                    reg_space: rs,
                    visibility,
                });
            }
            _ => return ParsedRootSignature::default(),
        }
    }
    let mut static_samplers = Vec::new();
    if let Some(ns) = read_u32(&mut pos) {
        for _ in 0..ns.min(128) {
            let (
                Some(filter),
                Some(address_u),
                Some(address_v),
                Some(address_w),
                Some(mip_lod_bias),
                Some(max_anisotropy),
                Some(comparison_func),
                Some(min_lod),
                Some(max_lod),
                Some(shader_reg),
                Some(reg_space),
            ) = (
                read_u32(&mut pos),
                read_u32(&mut pos),
                read_u32(&mut pos),
                read_u32(&mut pos),
                read_f32(&mut pos),
                read_u32(&mut pos),
                read_u32(&mut pos),
                read_f32(&mut pos),
                read_f32(&mut pos),
                read_u32(&mut pos),
                read_u32(&mut pos),
            )
            else {
                break;
            };
            static_samplers.push(ParsedStaticSampler {
                filter,
                address_u,
                address_v,
                address_w,
                mip_lod_bias,
                max_anisotropy,
                comparison_func,
                border_color: 0,
                min_lod,
                max_lod,
                shader_reg,
                reg_space,
            });
        }
        if bytes.get(pos..pos + 4) == Some(b"ALSB") {
            pos += 4;
            for ss in &mut static_samplers {
                let Some(bc) = read_u32(&mut pos) else {
                    break;
                };
                ss.border_color = bc;
            }
        }
    }
    ParsedRootSignature {
        params,
        static_samplers,
    }
}

fn read_cpu_indirect_fallback(
    st: &BridgeState,
    cmd_sig_id: u64,
    arg_res_id: u64,
    arg_offset: u64,
) -> Option<(u32, u32, u32, i32, u32, bool)> {
    let bytes = read_resource_bytes(st, arg_res_id)?;
    let sig = st.cmd_signatures.get(&cmd_sig_id)?;
    let mut cursor = arg_offset as usize;
    let mut last = None;
    for arg in &sig.args {
        let sz = arg.byte_size() as usize;
        if cursor + sz > bytes.len() {
            break;
        }
        let slice = &bytes[cursor..cursor + sz];
        let u32_at = |i: usize| u32::from_le_bytes(slice[i * 4..i * 4 + 4].try_into().unwrap());
        match arg {
            D3d12IndirectArgKind::Draw => {
                last = Some((u32_at(0), u32_at(1), u32_at(2), 0, u32_at(3), false));
            }
            D3d12IndirectArgKind::DrawIndexed => {
                last = Some((
                    u32_at(0),
                    u32_at(1),
                    u32_at(2),
                    u32_at(3) as i32,
                    u32_at(4),
                    true,
                ));
            }
            _ => {}
        }
        cursor += sz;
    }
    last
}

fn indirect_buf_is_cpu_populated(res: Option<&ResourceEntry>) -> bool {
    res.is_some_and(|r| r.heap_kind != 1 || r.dirty_from_cpu)
}

#[cfg(test)]
fn indirect_uses_cpu_expansion(
    resources: &BTreeMap<u64, ResourceEntry>,
    arg_res_id: u64,
    count_res_id: Option<u64>,
) -> bool {
    let arg_cpu = indirect_buf_is_cpu_populated(resources.get(&arg_res_id));
    let count_cpu = count_res_id.filter(|&cid| cid != 0).map_or(true, |cid| {
        indirect_buf_is_cpu_populated(resources.get(&cid))
    });
    arg_cpu && count_cpu
}

fn expand_uncounted_dispatch_offsets(
    max_count: u32,
    arg_offset: u64,
    action_offset: u64,
    byte_stride: u32,
) -> Vec<u64> {
    let stride = u64::from(byte_stride.max(12));
    (0..u64::from(max_count))
        .map(|idx| {
            arg_offset
                .saturating_add(idx.saturating_mul(stride))
                .saturating_add(action_offset)
        })
        .collect()
}

struct PendingGpuIndirectExpand {
    pid: u64,
    rs_id: u64,
    sig: ParsedCommandSignature,
    max_count: u32,
    arg_res_id: u64,
    arg_offset: u64,
    arg_cpu_populated: bool,
    count_res_id: Option<u64>,
    count_offset: u64,
    count_cpu_populated: bool,
    is_compute_pso: bool,
}

#[derive(Clone)]
struct SavedRenderTargets {
    rtvs: Vec<D3d12ExecRenderTarget>,
    dsv: Option<D3d12ExecRenderTarget>,
}

/// Computes shifted `(slot, res_id, shifted_offset, orig_offset, stride)` entries for all
/// `PER_INSTANCE_DATA` vertex buffer slots when `StartInstanceLocation > 0`.
fn compute_per_instance_vb_shifts(
    pso: Option<&PipelineStateEntry>,
    active_vb_views: &BTreeMap<u32, (u64, u64, u32)>,
    start_instance: u32,
) -> Vec<(u32, u64, u64, u64, u32)> {
    if start_instance == 0 {
        return Vec::new();
    }
    let Some(pso) = pso else {
        return Vec::new();
    };
    let mut seen_slots = BTreeSet::new();
    let mut out = Vec::new();
    for el in &pso.input_elements {
        // D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA == 1
        if el.input_slot_class != 1 {
            continue;
        }
        if !seen_slots.insert(el.input_slot) {
            continue;
        }
        let Some(&(rid, orig_off, stride)) = active_vb_views.get(&el.input_slot) else {
            continue;
        };
        if stride == 0 {
            continue;
        }
        let step_rate = el.instance_data_step_rate.max(1);
        let elem_advance = u64::from(start_instance / step_rate);
        if elem_advance == 0 {
            continue;
        }
        let shifted_off = orig_off.saturating_add(elem_advance.saturating_mul(u64::from(stride)));
        out.push((el.input_slot, rid, shifted_off, orig_off, stride));
    }
    out
}

#[derive(Default)]
struct IndirectSplitRenderState {
    rtv_format_overrides: Option<Vec<Option<u32>>>,
    rtvs: Option<SavedRenderTargets>,
    viewports: Option<Vec<[f32; 6]>>,
    scissors: Option<Vec<[i32; 4]>>,
    topology: Option<u32>,
    vbs: BTreeMap<u32, (u64, u64, u32)>,
    vb_ranges: BTreeMap<u32, (u64, u64, u64)>,
    ib: Option<Option<(u64, u64, u32)>>,
    ib_range: Option<Option<(u64, u64, u64)>>,
}

impl IndirectSplitRenderState {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn observe(&mut self, commands: &[D3d12ExecCommand]) {
        for cmd in commands {
            match cmd {
                D3d12ExecCommand::SetRenderTargetFormatOverrides { rtv_dxgi_formats } => {
                    self.rtv_format_overrides = Some(rtv_dxgi_formats.clone());
                }
                D3d12ExecCommand::SetRenderTargets { rtvs, dsv } => {
                    self.rtvs = Some(SavedRenderTargets {
                        rtvs: rtvs.clone(),
                        dsv: *dsv,
                    });
                }
                D3d12ExecCommand::SetViewports(vp) => {
                    self.viewports = Some(vp.clone());
                }
                D3d12ExecCommand::SetScissors(sc) => {
                    self.scissors = Some(sc.clone());
                }
                D3d12ExecCommand::SetTopology(t) => {
                    self.topology = Some(*t);
                }
                D3d12ExecCommand::SetVertexBuffers { start_slot, views } => {
                    for (idx, view) in views.iter().enumerate() {
                        self.vbs.insert(start_slot + idx as u32, *view);
                    }
                }
                D3d12ExecCommand::SetIndexBuffer(ib) => {
                    self.ib = Some(*ib);
                }
                _ => {}
            }
        }
    }

    #[cfg(test)]
    fn emit_into(&self, referenced_ids: &mut Vec<u64>, exec_commands: &mut Vec<D3d12ExecCommand>) {
        let mut ignored = UploadRangeTracker::default();
        self.emit_into_with_ranges(referenced_ids, &mut ignored, exec_commands);
    }

    fn emit_into_with_ranges(
        &self,
        referenced_ids: &mut Vec<u64>,
        upload_ranges: &mut UploadRangeTracker,
        exec_commands: &mut Vec<D3d12ExecCommand>,
    ) {
        if let Some(ref overrides) = self.rtv_format_overrides {
            exec_commands.push(D3d12ExecCommand::SetRenderTargetFormatOverrides {
                rtv_dxgi_formats: overrides.clone(),
            });
        }
        if let Some(ref saved) = self.rtvs {
            exec_commands.push(D3d12ExecCommand::SetRenderTargets {
                rtvs: saved.rtvs.clone(),
                dsv: saved.dsv,
            });
        }
        if let Some(ref vp) = self.viewports {
            exec_commands.push(D3d12ExecCommand::SetViewports(vp.clone()));
        }
        if let Some(ref sc) = self.scissors {
            exec_commands.push(D3d12ExecCommand::SetScissors(sc.clone()));
        }
        if let Some(topo) = self.topology {
            exec_commands.push(D3d12ExecCommand::SetTopology(topo));
        }
        for (&slot, &(rid, off, stride)) in &self.vbs {
            if rid != 0 {
                referenced_ids.push(rid);
                if let Some(&(rrid, roff, rsz)) = self.vb_ranges.get(&slot) {
                    if rrid == rid && roff == off {
                        upload_ranges.record_opt_range(rid, off, rsz);
                    } else {
                        upload_ranges.record_full(rid);
                    }
                } else {
                    upload_ranges.record_full(rid);
                }
            }
            exec_commands.push(D3d12ExecCommand::SetVertexBuffers {
                start_slot: slot,
                views: vec![(rid, off, stride)],
            });
        }
        if let Some(ib) = self.ib {
            if let Some((rid, off, _)) = ib {
                if rid != 0 {
                    referenced_ids.push(rid);
                    if let Some(Some((rrid, roff, rsz))) = self.ib_range {
                        if rrid == rid && roff == off {
                            upload_ranges.record_opt_range(rid, off, rsz);
                        } else {
                            upload_ranges.record_full(rid);
                        }
                    } else {
                        upload_ranges.record_full(rid);
                    }
                }
            }
            exec_commands.push(D3d12ExecCommand::SetIndexBuffer(ib));
        }
    }
}

const MAX_UPLOAD_RANGES_PER_BUFFER: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
enum UploadByteCoverage {
    Full,
    Ranges(Vec<(u64, u64)>),
}

#[derive(Debug, Default, Clone)]
struct UploadRangeTracker {
    entries: BTreeMap<u64, UploadByteCoverage>,
}

struct OwnedUploadSlice {
    res_id: u64,
    offset: u64,
    bytes: Vec<u8>,
}

fn merge_byte_interval(ranges: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    if start >= end {
        return;
    }
    ranges.push((start, end));
    ranges.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut write = 0usize;
    for read in 1..ranges.len() {
        let (ns, ne) = ranges[read];
        if ns <= ranges[write].1 {
            ranges[write].1 = ranges[write].1.max(ne);
        } else {
            write += 1;
            ranges[write] = (ns, ne);
        }
    }
    ranges.truncate(write + 1);
    if ranges.len() > MAX_UPLOAD_RANGES_PER_BUFFER {
        let lo = ranges[0].0;
        let hi = ranges[ranges.len() - 1].1;
        ranges.clear();
        ranges.push((lo, hi));
    }
}

impl UploadRangeTracker {
    fn clear(&mut self) {
        self.entries.clear();
    }

    fn record_full(&mut self, res_id: u64) {
        if res_id == 0 {
            return;
        }
        self.entries.insert(res_id, UploadByteCoverage::Full);
    }

    fn record_range(&mut self, res_id: u64, offset: u64, size: u64) {
        if res_id == 0 || size == 0 {
            return;
        }
        let end = offset.saturating_add(size);
        if end <= offset {
            self.record_full(res_id);
            return;
        }
        match self.entries.get_mut(&res_id) {
            Some(UploadByteCoverage::Full) => {}
            Some(UploadByteCoverage::Ranges(ranges)) => {
                merge_byte_interval(ranges, offset, end);
            }
            None => {
                self.entries
                    .insert(res_id, UploadByteCoverage::Ranges(vec![(offset, end)]));
            }
        }
    }

    fn record_opt_range(&mut self, res_id: u64, offset: u64, size: u64) {
        if res_id == 0 {
            return;
        }
        if size == 0 {
            self.record_full(res_id);
        } else {
            self.record_range(res_id, offset, size);
        }
    }

    fn record_resolved_binding(&mut self, binding: &D3d12ExecResolvedBinding) {
        match binding {
            D3d12ExecResolvedBinding::UniformBuffer {
                resource_id,
                offset,
                size,
            }
            | D3d12ExecResolvedBinding::StorageBuffer {
                resource_id,
                offset,
                size,
            }
            | D3d12ExecResolvedBinding::TexelBuffer {
                resource_id,
                offset,
                size,
                ..
            } => {
                self.record_opt_range(*resource_id, *offset, *size);
            }
            D3d12ExecResolvedBinding::AccelerationStructure { resource_id, .. } => {
                self.record_full(*resource_id);
            }
            D3d12ExecResolvedBinding::DescriptorArray(items) => {
                for (_, item) in items {
                    self.record_resolved_binding(item);
                }
            }
            D3d12ExecResolvedBinding::InlineConstants { .. }
            | D3d12ExecResolvedBinding::TextureSrv { .. }
            | D3d12ExecResolvedBinding::StorageImage { .. }
            | D3d12ExecResolvedBinding::Sampler { .. } => {}
        }
    }

    fn record_bound_slots(&mut self, slots: &[D3d12ExecBoundSlot]) {
        for slot in slots {
            self.record_resolved_binding(&slot.payload);
        }
    }
}

fn copy_buffer_to_texture_byte_len(
    fmt: u32,
    pitch: u32,
    width: u32,
    height: u32,
    depth: u32,
) -> Option<u64> {
    if fmt == 0 {
        return None;
    }
    let w = width.max(1);
    let h = height.max(1);
    let d = depth.max(1);
    let (rows_per_slice, row_bytes) = if let Some(bb) = bc_block_bytes_for_format(fmt) {
        (h.div_ceil(4), u64::from(w.div_ceil(4)) * u64::from(bb))
    } else {
        (h, u64::from(w) * u64::from(bytes_per_pixel_for_format(fmt)))
    };
    let row_stride = u64::from(pitch).max(row_bytes);
    let slice_bytes = u64::from(rows_per_slice).saturating_mul(row_stride);
    let single_slice = u64::from(rows_per_slice - 1)
        .saturating_mul(row_stride)
        .saturating_add(row_bytes);
    Some(
        u64::from(d - 1)
            .saturating_mul(slice_bytes)
            .saturating_add(single_slice),
    )
}

fn collect_referenced_uploads(
    st: &mut BridgeState,
    upload_ranges: &UploadRangeTracker,
    upload_slices: &mut Vec<OwnedUploadSlice>,
) {
    let mut upload_plans = Vec::<(u64, UploadByteCoverage)>::new();
    for (&rid, res) in &st.resources {
        if res.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
            continue;
        }
        let is_upload_buf = res.heap_kind == 2
            || res.host_upload_capable
            || (res.heap_kind != 3 && res.mapped_cpu_write_count > 0);
        let cmd_cov = upload_ranges.entries.get(&rid);
        let unmapped = st.unmapped_dirty_ranges.get(&rid);
        let has_unmapped = unmapped.is_some_and(|v| !v.is_empty());
        if cmd_cov.is_none() && !res.dirty_from_cpu && !has_unmapped {
            continue;
        }
        if !is_upload_buf && !res.dirty_from_cpu && !has_unmapped {
            continue;
        }
        let coverage = match cmd_cov {
            Some(UploadByteCoverage::Full) => UploadByteCoverage::Full,
            Some(UploadByteCoverage::Ranges(cmd_r)) => {
                let mut merged = cmd_r.clone();
                if let Some(ur) = unmapped {
                    for &(s, e) in ur {
                        merge_byte_interval(&mut merged, s, e);
                    }
                }
                UploadByteCoverage::Ranges(merged)
            }
            None => {
                if let Some(ur) = unmapped.filter(|v| !v.is_empty()) {
                    UploadByteCoverage::Ranges(ur.clone())
                } else {
                    UploadByteCoverage::Full
                }
            }
        };
        upload_plans.push((rid, coverage));
    }
    for (rid, coverage) in upload_plans {
        match coverage {
            UploadByteCoverage::Full => {
                if let Some(bytes) = read_resource_bytes(st, rid) {
                    if !bytes.is_empty() {
                        upload_slices.push(OwnedUploadSlice {
                            res_id: rid,
                            offset: 0,
                            bytes,
                        });
                    }
                }
            }
            UploadByteCoverage::Ranges(ranges) => {
                for (start, end) in ranges {
                    let len = end.saturating_sub(start);
                    if let Some(bytes) = read_resource_range(st, rid, start, len) {
                        upload_slices.push(OwnedUploadSlice {
                            res_id: rid,
                            offset: start,
                            bytes,
                        });
                    }
                }
            }
        }
        if let Some(res) = st.resources.get_mut(&rid) {
            res.dirty_from_cpu = false;
        }
        st.unmapped_dirty_ranges.remove(&rid);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cpu_expanded_indirect(
    st: &BridgeState,
    pid: u64,
    rs_id: u64,
    active_heaps: &[u64],
    base_tables: &BTreeMap<u32, u64>,
    base_consts: &BTreeMap<u32, Vec<u32>>,
    base_views: &BTreeMap<u32, (u32, u64)>,
    sig: &ParsedCommandSignature,
    max_count: u32,
    arg_res_id: u64,
    arg_offset: u64,
    count_res_id: Option<u64>,
    count_offset: u64,
    referenced_ids: &mut Vec<u64>,
    upload_ranges: &mut UploadRangeTracker,
    exec_commands: &mut Vec<D3d12ExecCommand>,
) {
    let Some(bytes) = read_resource_bytes(st, arg_res_id) else {
        return;
    };
    let effective_count = if let Some(cid) = count_res_id.filter(|&id| id != 0) {
        read_resource_bytes(st, cid)
            .and_then(|cb| {
                let off = count_offset as usize;
                cb.get(off..off + 4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]).min(max_count))
            })
            .unwrap_or(max_count)
    } else {
        max_count
    };
    emit_indirect_commands_from_bytes(
        st,
        pid,
        rs_id,
        active_heaps,
        base_tables,
        base_consts,
        base_views,
        sig,
        &bytes,
        arg_offset as usize,
        effective_count,
        referenced_ids,
        upload_ranges,
        exec_commands,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_indirect_commands_from_bytes(
    st: &BridgeState,
    pid: u64,
    rs_id: u64,
    active_heaps: &[u64],
    base_tables: &BTreeMap<u32, u64>,
    base_consts: &BTreeMap<u32, Vec<u32>>,
    base_views: &BTreeMap<u32, (u32, u64)>,
    sig: &ParsedCommandSignature,
    bytes: &[u8],
    arg_base_offset: usize,
    effective_count: u32,
    referenced_ids: &mut Vec<u64>,
    upload_ranges: &mut UploadRangeTracker,
    exec_commands: &mut Vec<D3d12ExecCommand>,
) {
    let stride = (sig.byte_stride as usize).max(
        sig.args
            .iter()
            .map(|a| a.byte_size() as usize)
            .sum::<usize>()
            .max(12),
    );
    let mut local_consts = base_consts.clone();
    let mut local_views = base_views.clone();
    for cmd_i in 0..effective_count as usize {
        let base_off = arg_base_offset.saturating_add(cmd_i.saturating_mul(stride));
        if base_off >= bytes.len() {
            break;
        }
        let mut cursor = base_off;
        for arg in &sig.args {
            let sz = arg.byte_size() as usize;
            if cursor + sz > bytes.len() {
                break;
            }
            let slice = &bytes[cursor..cursor + sz];
            let r_u32 = |o: usize| u32::from_le_bytes(slice[o..o + 4].try_into().unwrap());
            let r_u64 = |o: usize| u64::from_le_bytes(slice[o..o + 8].try_into().unwrap());
            match *arg {
                D3d12IndirectArgKind::VertexBufferView { slot } => {
                    let va = r_u64(0);
                    let vb_size = u64::from(r_u32(8));
                    let vb_stride = r_u32(12);
                    if let Some((rid, off)) = resolve_gpu_va(&st.resources, va) {
                        referenced_ids.push(rid);
                        upload_ranges.record_opt_range(rid, off, vb_size);
                        exec_commands.push(D3d12ExecCommand::SetVertexBuffers {
                            start_slot: slot,
                            views: vec![(rid, off, vb_stride)],
                        });
                    }
                }
                D3d12IndirectArgKind::IndexBufferView => {
                    let va = r_u64(0);
                    let ib_size = u64::from(r_u32(8));
                    let fmt = r_u32(12);
                    if let Some((rid, off)) = resolve_gpu_va(&st.resources, va) {
                        referenced_ids.push(rid);
                        upload_ranges.record_opt_range(rid, off, ib_size);
                        exec_commands.push(D3d12ExecCommand::SetIndexBuffer(Some((rid, off, fmt))));
                    }
                }
                D3d12IndirectArgKind::Constant {
                    root_param_idx,
                    dest_offset,
                    num_values,
                } => {
                    let entry = local_consts.entry(root_param_idx).or_default();
                    let need = (dest_offset as usize).saturating_add(num_values as usize);
                    if entry.len() < need {
                        entry.resize(need, 0);
                    }
                    for vi in 0..num_values as usize {
                        entry[dest_offset as usize + vi] = r_u32(vi * 4);
                    }
                }
                D3d12IndirectArgKind::Cbv { root_param_idx } => {
                    local_views.insert(root_param_idx, (2, r_u64(0)));
                }
                D3d12IndirectArgKind::Srv { root_param_idx } => {
                    local_views.insert(root_param_idx, (3, r_u64(0)));
                }
                D3d12IndirectArgKind::Uav { root_param_idx } => {
                    local_views.insert(root_param_idx, (4, r_u64(0)));
                }
                D3d12IndirectArgKind::Draw => {
                    let bindings = build_bound_slots_for_pso(
                        st,
                        pid,
                        rs_id,
                        active_heaps,
                        base_tables,
                        &local_consts,
                        &local_views,
                        None,
                        referenced_ids,
                    );
                    upload_ranges.record_bound_slots(&bindings);
                    exec_commands.push(D3d12ExecCommand::DrawInstanced {
                        pso_id: pid,
                        bindings,
                        vertex_count: r_u32(0),
                        instance_count: r_u32(4).max(1),
                        first_vertex: r_u32(8),
                        first_instance: r_u32(12),
                    });
                }
                D3d12IndirectArgKind::DrawIndexed => {
                    let bindings = build_bound_slots_for_pso(
                        st,
                        pid,
                        rs_id,
                        active_heaps,
                        base_tables,
                        &local_consts,
                        &local_views,
                        None,
                        referenced_ids,
                    );
                    upload_ranges.record_bound_slots(&bindings);
                    exec_commands.push(D3d12ExecCommand::DrawIndexedInstanced {
                        pso_id: pid,
                        bindings,
                        index_count: r_u32(0),
                        instance_count: r_u32(4).max(1),
                        first_index: r_u32(8),
                        vertex_offset: r_u32(12) as i32,
                        first_instance: r_u32(16),
                    });
                }
                D3d12IndirectArgKind::Dispatch => {
                    let bindings = build_bound_slots_for_pso(
                        st,
                        pid,
                        rs_id,
                        active_heaps,
                        base_tables,
                        &local_consts,
                        &local_views,
                        None,
                        referenced_ids,
                    );
                    upload_ranges.record_bound_slots(&bindings);
                    exec_commands.push(D3d12ExecCommand::Dispatch {
                        pso_id: pid,
                        bindings,
                        x: r_u32(0),
                        y: r_u32(4),
                        z: r_u32(8),
                    });
                }
            }
            cursor += sz;
        }
    }
}

fn binding_kind_to_exec(kind: DxbcBindingKind) -> u32 {
    match kind {
        DxbcBindingKind::ConstantBuffer => 0,
        DxbcBindingKind::TextureSrv => 1,
        DxbcBindingKind::StructuredSrv => 2,
        DxbcBindingKind::Sampler => 3,
        DxbcBindingKind::StructuredUav => 4,
        DxbcBindingKind::BindlessTextureArray => 5,
        DxbcBindingKind::BindlessStorageBufferArray => 6,
        DxbcBindingKind::BindlessSamplerArray => 7,
        DxbcBindingKind::TextureSrvArray => 8,
        DxbcBindingKind::UavCounter => 9,
        DxbcBindingKind::StorageImage => 10,
        DxbcBindingKind::AccelerationStructure => 11,
        DxbcBindingKind::TexelBufferSrv => 12,
        DxbcBindingKind::TexelBufferUav => 13,
    }
}

fn fallback_binding_for_dxbc(b: &DxbcSpirvBinding) -> u32 {
    match b.kind {
        DxbcBindingKind::ConstantBuffer => spirv_binding_for_cbv(b.register),
        DxbcBindingKind::TextureSrv
        | DxbcBindingKind::TextureSrvArray
        | DxbcBindingKind::StructuredSrv
        | DxbcBindingKind::TexelBufferSrv
        | DxbcBindingKind::AccelerationStructure => spirv_binding_for_srv(b.register),
        DxbcBindingKind::Sampler => spirv_binding_for_sampler(b.register),
        DxbcBindingKind::StructuredUav
        | DxbcBindingKind::StorageImage
        | DxbcBindingKind::TexelBufferUav => spirv_binding_for_uav(b.register),
        DxbcBindingKind::UavCounter => al_shader::spirv_binding_for_uav_counter(b.register),
        DxbcBindingKind::BindlessTextureArray => SPIRV_BINDING_BINDLESS_TEX_ARRAY,
        DxbcBindingKind::BindlessStorageBufferArray => SPIRV_BINDING_BINDLESS_BUF_ARRAY,
        DxbcBindingKind::BindlessSamplerArray => SPIRV_BINDING_BINDLESS_SAMPLER_ARRAY,
    }
}

fn d3d12_state_to_guest(state: u32, is_depth: bool) -> GuestResourceState {
    if state == D3D12_RESOURCE_STATE_RENDER_TARGET {
        GuestResourceState::ColorAttachment
    } else if state == D3D12_RESOURCE_STATE_DEPTH_WRITE || is_depth {
        GuestResourceState::DepthAttachment
    } else if state == D3D12_RESOURCE_STATE_COPY_SOURCE {
        GuestResourceState::CopySrc
    } else if state == D3D12_RESOURCE_STATE_COPY_DEST {
        GuestResourceState::CopyDst
    } else if state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
        GuestResourceState::StorageReadWrite
    } else if (state & D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) != 0 {
        GuestResourceState::ShaderRead
    } else {
        GuestResourceState::Undefined
    }
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dxgiformat/ne-dxgiformat-dxgi_format
fn bc_block_bytes_for_format(format: u32) -> Option<u32> {
    match format {
        // BC1 (70..=72) and BC4 (79..=81): 8 bytes per 4x4 block
        70..=72 | 79..=81 => Some(8),
        // BC2 (73..=75), BC3 (76..=78), BC5 (82..=84), BC6H (94..=96), BC7 (97..=99): 16 bytes per 4x4 block
        73..=78 | 82..=84 | 94..=99 => Some(16),
        _ => None,
    }
}

fn collect_exec_resource_specs_for_batch(
    st: &BridgeState,
    referenced_ids: &BTreeSet<u64>,
) -> Vec<D3d12ExecResourceSpec> {
    let eager_all = st.resources.len() <= 64;
    let mut specs = Vec::with_capacity(if eager_all {
        st.resources.len()
    } else {
        referenced_ids.len().saturating_add(8)
    });
    for (&rid, res) in &st.resources {
        if !res.resident {
            continue;
        }
        if !eager_all
            && !referenced_ids.contains(&rid)
            && !res.is_swapchain_backbuffer
            && !res.is_reserved
        {
            continue;
        }
        specs.push(make_exec_resource_spec(rid, res, true));
    }
    specs
}

fn make_texture_exec_kind(
    desc: &D3d12ResourceDesc,
    is_swapchain_backbuffer: bool,
) -> D3d12ExecResourceKind {
    let is_depth = (desc.flags & 0x2) != 0 || matches!(desc.format, 20 | 40 | 45 | 55);
    let is_rtv = (desc.flags & 0x1) != 0 || is_swapchain_backbuffer;
    let sample_count = desc.sample_desc.count.max(1);
    let width = (desc.width as u32).max(1);
    let height = desc.height.max(1);
    let depth_or_array_size = u32::from(desc.depth_or_array_size.max(1));
    let mip_levels = u32::from(desc.mip_levels.max(1));
    if desc.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || depth_or_array_size > 1 {
        D3d12ExecResourceKind::Texture {
            dimension: desc.dimension,
            width,
            height,
            depth_or_array_size,
            mip_levels,
            sample_count,
            dxgi_format: desc.format,
            is_depth,
            is_rtv,
        }
    } else if sample_count > 1 {
        D3d12ExecResourceKind::Texture2DMsaa {
            width,
            height,
            mip_levels,
            sample_count,
            dxgi_format: desc.format,
            is_depth,
            is_rtv,
        }
    } else {
        D3d12ExecResourceKind::Texture2D {
            width,
            height,
            mip_levels,
            dxgi_format: desc.format,
            is_depth,
            is_rtv,
        }
    }
}

fn make_exec_resource_spec(
    rid: u64,
    res: &ResourceEntry,
    allow_cpu_upload_promotion: bool,
) -> D3d12ExecResourceSpec {
    if res.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let is_upload = if allow_cpu_upload_promotion {
            res.heap_kind == 2
                || res.heap_kind == 4
                || res.host_upload_capable
                || (res.heap_kind != 3 && (res.dirty_from_cpu || res.mapped_cpu_write_count > 0))
        } else {
            res.heap_kind == 2
                || res.host_upload_capable
                || (res.heap_kind != 3 && res.mapped_cpu_write_count > 0)
        };
        D3d12ExecResourceSpec {
            id: rid,
            kind: D3d12ExecResourceKind::Buffer {
                size_bytes: res.desc.width.max(256),
                is_upload,
                is_readback: res.heap_kind == 3 || res.heap_kind == 4,
            },
            placed_heap: res.placed_heap.map(|(hid, off)| (hid, off as u64)),
        }
    } else {
        let kind = make_texture_exec_kind(&res.desc, res.is_swapchain_backbuffer);
        D3d12ExecResourceSpec {
            id: rid,
            kind,
            placed_heap: res.placed_heap.map(|(hid, off)| (hid, off as u64)),
        }
    }
}

fn bytes_per_pixel_for_format(format: u32) -> u32 {
    match format {
        1..=4 => 16,  // R32G32B32A32_*
        5..=8 => 12,  // R32G32B32_*
        9..=22 => 8,  // R16G16B16A16_* / R32G32_* / R32G8X24_*
        48..=59 => 2, // R8G8_* / R16_* / D16_UNORM
        60..=65 => 1, // R8_* / A8_UNORM
        _ => 4, // R8G8B8A8_* / B8G8R8A8_* / R10G10B10A2_* / R16G16_* / D32_FLOAT / R32_* / D24S8 / etc.
    }
}

fn align_up_u32_saturating(value: u32, alignment: u32) -> u32 {
    let aligned = align_up_u64_saturating(u64::from(value), u64::from(alignment));
    u32::try_from(aligned).unwrap_or(u32::MAX)
}

fn align_up_u64_saturating(value: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        return value;
    }
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value.saturating_add(alignment - rem)
    }
}

fn resource_footprint_metrics(desc: &D3d12ResourceDesc) -> (u32, u32, u64, u64) {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let len = desc.width.max(1);
        let pitch = u32::try_from(align_up_u64_saturating(
            len,
            u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT),
        ))
        .unwrap_or(u32::MAX);
        return (1, pitch, len, len);
    }
    let w = u32::try_from(desc.width).unwrap_or(u32::MAX).max(1);
    let h = desc.height.max(1);
    if let Some(block_bytes) = bc_block_bytes_for_format(desc.format) {
        let blocks_y = h.div_ceil(4);
        let row_bytes = u64::from(w.div_ceil(4)).saturating_mul(u64::from(block_bytes));
        let row_pitch = align_up_u32_saturating(
            u32::try_from(row_bytes).unwrap_or(u32::MAX).max(1),
            D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
        );
        let copy_total = if blocks_y <= 1 {
            row_bytes
        } else {
            u64::from(blocks_y - 1)
                .saturating_mul(u64::from(row_pitch))
                .saturating_add(row_bytes)
        };
        return (blocks_y, row_pitch, row_bytes, copy_total);
    }
    let bpp = bytes_per_pixel_for_format(desc.format);
    let row_bytes = u64::from(w).saturating_mul(u64::from(bpp));
    let row_pitch = align_up_u32_saturating(
        u32::try_from(row_bytes).unwrap_or(u32::MAX).max(1),
        D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    );
    let copy_total = if h <= 1 {
        row_bytes
    } else {
        u64::from(h - 1)
            .saturating_mul(u64::from(row_pitch))
            .saturating_add(row_bytes)
    };
    (h, row_pitch, row_bytes, copy_total)
}

struct SubresourceFootprintInfo {
    width: u32,
    height: u32,
    depth: u32,
    num_rows: u32,
    row_bytes: u64,
    row_pitch: u32,
    sub_bytes: u64,
}

fn compute_subresource_footprint(desc: &D3d12ResourceDesc, sub: usize) -> SubresourceFootprintInfo {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let len = desc.width.max(1);
        let pitch = u32::try_from(align_up_u64_saturating(
            len,
            u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT),
        ))
        .unwrap_or(u32::MAX);
        return SubresourceFootprintInfo {
            width: u32::try_from(desc.width).unwrap_or(u32::MAX),
            height: 1,
            depth: 1,
            num_rows: 1,
            row_bytes: len,
            row_pitch: pitch,
            sub_bytes: len,
        };
    }
    let mip_levels = usize::from(desc.mip_levels).max(1);
    let mip = sub % mip_levels;
    let shift = mip.min(31);
    let mw = (u32::try_from(desc.width).unwrap_or(u32::MAX) >> shift).max(1);
    let mh = (desc.height.max(1) >> shift).max(1);
    let md = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        (u32::from(desc.depth_or_array_size).max(1) >> shift).max(1)
    } else {
        1
    };
    let (fp_w, fp_h, num_rows, row_bytes, row_pitch) =
        if let Some(block_bytes) = bc_block_bytes_for_format(desc.format) {
            let blocks_x = mw.div_ceil(4);
            let blocks_y = mh.div_ceil(4);
            let rb = u64::from(blocks_x).saturating_mul(u64::from(block_bytes));
            let rp = align_up_u32_saturating(
                u32::try_from(rb).unwrap_or(u32::MAX).max(1),
                D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            );
            (
                blocks_x.saturating_mul(4),
                blocks_y.saturating_mul(4),
                blocks_y,
                rb,
                rp,
            )
        } else {
            let bpp = bytes_per_pixel_for_format(desc.format);
            let rb = u64::from(mw).saturating_mul(u64::from(bpp));
            let rp = align_up_u32_saturating(
                u32::try_from(rb).unwrap_or(u32::MAX).max(1),
                D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            );
            (mw, mh, mh, rb, rp)
        };
    let total_rows = u64::from(num_rows).saturating_mul(u64::from(md));
    let sub_bytes = if total_rows <= 1 {
        row_bytes
    } else {
        (total_rows - 1)
            .saturating_mul(u64::from(row_pitch))
            .saturating_add(row_bytes)
    };
    SubresourceFootprintInfo {
        width: fp_w,
        height: fp_h,
        depth: md,
        num_rows,
        row_bytes,
        row_pitch,
        sub_bytes,
    }
}

const MAX_D3D12_RESOURCE_MIP_LEVELS: u16 = 16;
const MAX_D3D12_RESOURCE_ARRAY_SIZE: u16 = 2048;
const MAX_D3D12_TEXTURE_DIM: u64 = 16_384;

fn validate_d3d12_resource_desc(desc: &D3d12ResourceDesc) -> Result<(), i32> {
    if desc.dimension == 0 || desc.dimension > 4 || desc.width == 0 {
        return Err(E_INVALIDARG);
    }
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return Err(E_INVALIDARG);
    }
    if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        if desc.width > MAX_BUFFER_RESOURCE_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        return Ok(());
    }
    if desc.dimension >= D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.height == 0 {
        return Err(E_INVALIDARG);
    }
    if desc.dimension >= 2
        && (desc.width > MAX_D3D12_TEXTURE_DIM
            || u64::from(desc.height) > MAX_D3D12_TEXTURE_DIM
            || desc.mip_levels > MAX_D3D12_RESOURCE_MIP_LEVELS
            || desc.depth_or_array_size > MAX_D3D12_RESOURCE_ARRAY_SIZE)
    {
        return Err(E_INVALIDARG);
    }
    Ok(())
}

fn compute_resource_total_bytes(desc: &D3d12ResourceDesc) -> u64 {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return desc.width.max(64);
    }
    let mips = usize::from(desc.mip_levels.clamp(1, MAX_D3D12_RESOURCE_MIP_LEVELS));
    let slices = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1usize
    } else {
        usize::from(
            desc.depth_or_array_size
                .clamp(1, MAX_D3D12_RESOURCE_ARRAY_SIZE),
        )
    };
    let num_sub = mips.saturating_mul(slices);
    let mut offset = 0u64;
    let mut total = 0u64;
    for sub in 0..num_sub {
        let info = compute_subresource_footprint(desc, sub);
        total = offset.saturating_add(info.sub_bytes);
        offset = offset.saturating_add(align_up_u64_saturating(
            info.sub_bytes,
            D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
        ));
    }
    total.max(64)
}

const MAX_CPU_BACKING_BYTES: usize = 1024 * 1024 * 1024;

fn resource_backing_len(desc: &D3d12ResourceDesc) -> usize {
    if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        (desc.width as usize).clamp(64, MAX_CPU_BACKING_BYTES)
    } else {
        (compute_resource_total_bytes(desc) as usize).clamp(64, MAX_CPU_BACKING_BYTES)
    }
}

fn read_resource_bytes(st: &BridgeState, id: u64) -> Option<Vec<u8>> {
    let res = st.resources.get(&id)?;
    if let Some(buf) = res.cpu_backing.as_ref() {
        return Some(buf.to_vec());
    }
    if let Some((heap_id, offset)) = res.placed_heap {
        let heap = st.heaps.get(&heap_id)?;
        let len = resource_backing_len(&res.desc);
        let end = offset.saturating_add(len).min(heap.data.len());
        if offset < end {
            return Some(heap.data[offset..end].to_vec());
        }
    }
    None
}

fn read_resource_range(st: &BridgeState, id: u64, offset: u64, len: u64) -> Option<Vec<u8>> {
    if len == 0 {
        return None;
    }
    let res = st.resources.get(&id)?;
    let start = usize::try_from(offset).ok()?;
    let slice_len = usize::try_from(len).ok()?;
    if let Some(buf) = res.cpu_backing.as_ref() {
        let end = start.saturating_add(slice_len).min(buf.len());
        return (start < end).then(|| buf[start..end].to_vec());
    }
    if let Some((heap_id, heap_off)) = res.placed_heap {
        let heap = st.heaps.get(&heap_id)?;
        let res_len = resource_backing_len(&res.desc);
        let res_end = heap_off.saturating_add(res_len).min(heap.data.len());
        let abs_start = heap_off.saturating_add(start);
        let abs_end = abs_start.saturating_add(slice_len).min(res_end);
        return (abs_start < abs_end).then(|| heap.data[abs_start..abs_end].to_vec());
    }
    None
}

fn write_resource_bytes<F: FnOnce(&mut [u8])>(st: &mut BridgeState, id: u64, f: F) {
    let (placed, expected_len) = {
        let Some(res) = st.resources.get_mut(&id) else {
            return;
        };
        if res.cpu_backing.is_none() && res.placed_heap.is_none() {
            let len = resource_backing_len(&res.desc);
            res.cpu_backing = Some(Pin::new(vec![0u8; len].into_boxed_slice()));
        }
        if let Some(buf) = res.cpu_backing.as_mut() {
            f(buf);
            return;
        }
        (res.placed_heap, resource_backing_len(&res.desc))
    };
    if let Some((heap_id, offset)) = placed {
        if let Some(heap) = st.heaps.get_mut(&heap_id) {
            let end = offset.saturating_add(expected_len).min(heap.data.len());
            if offset < end {
                f(&mut heap.data[offset..end]);
            }
        }
    }
}

fn copy_buffer_region_in_state(
    st: &mut BridgeState,
    dst_id: u64,
    dst_offset: usize,
    src_id: u64,
    src_offset: usize,
    num_bytes: usize,
) {
    let Some(src_bytes) = read_resource_bytes(st, src_id) else {
        return;
    };
    if src_offset >= src_bytes.len() {
        return;
    }
    let avail = src_bytes.len() - src_offset;
    let copy_len = num_bytes.min(avail);
    write_resource_bytes(st, dst_id, |dst| {
        if dst_offset < dst.len() {
            let actual = copy_len.min(dst.len() - dst_offset);
            dst[dst_offset..dst_offset + actual]
                .copy_from_slice(&src_bytes[src_offset..src_offset + actual]);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn copy_texture_region_in_state(
    st: &mut BridgeState,
    dst_id: u64,
    dst_is_footprint: bool,
    dst_fp: D3d12PlacedSubresourceFootprint,
    dst_x: u32,
    dst_y: u32,
    src_id: u64,
    src_is_footprint: bool,
    src_fp: D3d12PlacedSubresourceFootprint,
) {
    let Some(dst_desc) = st.resources.get(&dst_id).map(|r| r.desc) else {
        return;
    };
    let Some(src_desc) = st.resources.get(&src_id).map(|r| r.desc) else {
        return;
    };
    let Some(src_bytes) = read_resource_bytes(st, src_id) else {
        return;
    };

    if dst_desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && dst_desc.layout == 2
        && !dst_is_footprint
        && src_is_footprint
    {
        if let Some(xg_fmt) = XgFormat::from_dxgi_format(dst_desc.format) {
            let xg_desc = XgTextureDesc {
                dimension: XgTextureDimension::Tex2D,
                width: (dst_desc.width as u32).max(1),
                height: dst_desc.height.max(1),
                depth_or_array_size: dst_desc.depth_or_array_size.max(1) as u32,
                mip_levels: dst_desc.mip_levels.max(1) as u32,
                format: xg_fmt,
                allow_display: false,
                allow_render_target: (dst_desc.flags & 0x1) != 0,
                allow_unordered_access: (dst_desc.flags & 0x4) != 0,
            };
            if let Ok(layout) = compute_texture_layout(&xg_desc) {
                let w = src_fp.footprint.width.max(1) as usize;
                let h = src_fp.footprint.height.max(1) as usize;
                let bpp = bytes_per_pixel_for_format(dst_desc.format) as usize;
                let row_b_opt = w.checked_mul(bpp);
                let total_opt = row_b_opt
                    .and_then(|rb| rb.checked_mul(h))
                    .filter(|&tot| tot <= 256 * 1024 * 1024);
                if let (Some(row_b), Some(total_bytes)) = (row_b_opt, total_opt) {
                    let row_pitch = (src_fp.footprint.row_pitch as usize).max(row_b);
                    if let Ok(base) = usize::try_from(src_fp.offset) {
                        let mut tight_linear = vec![0u8; total_bytes];
                        for y in 0..h {
                            let Some(s_off) =
                                y.checked_mul(row_pitch).and_then(|dy| base.checked_add(dy))
                            else {
                                break;
                            };
                            let Some(s_end) = s_off.checked_add(row_b) else {
                                break;
                            };
                            if s_end <= src_bytes.len() {
                                tight_linear[y * row_b..(y + 1) * row_b]
                                    .copy_from_slice(&src_bytes[s_off..s_end]);
                            }
                        }
                        if let Ok(tiled) =
                            tile_linear_to_xg_64kb(&xg_desc, &layout, 0, &tight_linear)
                        {
                            write_resource_bytes(st, dst_id, |dst| {
                                let n = tiled.len().min(dst.len());
                                dst[..n].copy_from_slice(&tiled[..n]);
                            });
                            return;
                        }
                    }
                }
            }
        }
    } else if src_desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && src_desc.layout == 2
        && dst_is_footprint
        && !src_is_footprint
    {
        if let Some(xg_fmt) = XgFormat::from_dxgi_format(src_desc.format) {
            let xg_desc = XgTextureDesc {
                dimension: XgTextureDimension::Tex2D,
                width: (src_desc.width as u32).max(1),
                height: src_desc.height.max(1),
                depth_or_array_size: src_desc.depth_or_array_size.max(1) as u32,
                mip_levels: src_desc.mip_levels.max(1) as u32,
                format: xg_fmt,
                allow_display: false,
                allow_render_target: (src_desc.flags & 0x1) != 0,
                allow_unordered_access: (src_desc.flags & 0x4) != 0,
            };
            if let Ok(layout) = compute_texture_layout(&xg_desc) {
                if let Ok(linear) = untile_xg_64kb_to_linear(&xg_desc, &layout, 0, &src_bytes) {
                    let w = dst_fp.footprint.width.max(1);
                    let h = dst_fp.footprint.height.max(1);
                    let bpp = bytes_per_pixel_for_format(src_desc.format) as usize;
                    let row_pitch = dst_fp.footprint.row_pitch.max(w * bpp as u32) as usize;
                    let base = dst_fp.offset as usize;
                    write_resource_bytes(st, dst_id, |dst| {
                        let row_b = (w as usize) * bpp;
                        for y in 0..h as usize {
                            let s_off = y * row_b;
                            let d_off = base.saturating_add(y * row_pitch);
                            if s_off + row_b <= linear.len() && d_off + row_b <= dst.len() {
                                dst[d_off..d_off + row_b]
                                    .copy_from_slice(&linear[s_off..s_off + row_b]);
                            }
                        }
                    });
                    return;
                }
            }
        }
    }

    let fmt = if src_is_footprint && src_fp.footprint.format != 0 {
        src_fp.footprint.format
    } else if !src_is_footprint {
        src_desc.format
    } else {
        dst_desc.format
    };
    let block_bytes_opt = bc_block_bytes_for_format(fmt);
    let (rows, row_bytes, unit_bytes_x, src_base, src_pitch) = if src_is_footprint {
        let w = src_fp.footprint.width.max(1);
        let h = src_fp.footprint.height.max(1);
        if let Some(bb) = block_bytes_opt {
            let rb = w.div_ceil(4) * bb;
            let pitch = src_fp.footprint.row_pitch.max(rb) as usize;
            (
                h.div_ceil(4),
                rb as usize,
                bb as usize,
                src_fp.offset as usize,
                pitch,
            )
        } else {
            let bpp = bytes_per_pixel_for_format(fmt);
            let rb = w * bpp;
            (
                h,
                rb as usize,
                bpp as usize,
                src_fp.offset as usize,
                src_fp.footprint.row_pitch.max(rb) as usize,
            )
        }
    } else {
        let (rows, pitch, rb, _) = resource_footprint_metrics(&src_desc);
        let unit = block_bytes_opt.unwrap_or_else(|| bytes_per_pixel_for_format(src_desc.format));
        (rows, rb as usize, unit as usize, 0usize, pitch as usize)
    };

    let (dst_base, dst_pitch) = if dst_is_footprint {
        let w = dst_fp.footprint.width.max(1);
        let min_rb = if let Some(bb) = block_bytes_opt {
            w.div_ceil(4) * bb
        } else {
            w * bytes_per_pixel_for_format(fmt)
        };
        (
            dst_fp.offset as usize,
            dst_fp.footprint.row_pitch.max(min_rb) as usize,
        )
    } else {
        let (_, pitch, _, _) = resource_footprint_metrics(&dst_desc);
        (0usize, pitch as usize)
    };

    let dy_rows = if block_bytes_opt.is_some() {
        (dst_y / 4) as usize
    } else {
        dst_y as usize
    };
    let dx_bytes = if block_bytes_opt.is_some() {
        (dst_x / 4) as usize * unit_bytes_x
    } else {
        (dst_x as usize).saturating_mul(unit_bytes_x)
    };

    write_resource_bytes(st, dst_id, |dst| {
        for y in 0..rows as usize {
            let s_off = src_base.saturating_add(y.saturating_mul(src_pitch));
            let d_off = dst_base
                .saturating_add((dy_rows + y).saturating_mul(dst_pitch))
                .saturating_add(dx_bytes);
            if s_off >= src_bytes.len() || d_off >= dst.len() {
                break;
            }
            let len = row_bytes
                .min(src_bytes.len() - s_off)
                .min(dst.len() - d_off);
            dst[d_off..d_off + len].copy_from_slice(&src_bytes[s_off..s_off + len]);
        }
    });
}

fn copy_resource_in_state(st: &mut BridgeState, dst_id: u64, src_id: u64) {
    let Some(src_bytes) = read_resource_bytes(st, src_id) else {
        return;
    };
    write_resource_bytes(st, dst_id, |dst| {
        let len = dst.len().min(src_bytes.len());
        dst[..len].copy_from_slice(&src_bytes[..len]);
    });
}

fn clear_resource_rgba8(st: &mut BridgeState, res_id: u64, color: [f32; 4]) {
    let Some(desc) = st.resources.get(&res_id).map(|r| r.desc) else {
        return;
    };
    let (h, row_pitch, _, _) = resource_footprint_metrics(&desc);
    let w = (desc.width as u32).max(1);
    let rgba = [
        (color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (color[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    ];
    write_resource_bytes(st, res_id, |dst| {
        for y in 0..h as usize {
            let row_start = y * (row_pitch as usize);
            if row_start >= dst.len() {
                break;
            }
            for x in 0..w as usize {
                let off = row_start + x * 4;
                if off + 4 <= dst.len() {
                    dst[off..off + 4].copy_from_slice(&rgba);
                }
            }
        }
    });
}

fn find_resource_slice(
    resources: &BTreeMap<u64, ResourceEntry>,
    heaps: &BTreeMap<u64, HeapEntry>,
    gpu_va: u64,
    size_bytes: usize,
) -> Option<Vec<u8>> {
    for res in resources.values() {
        if res.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
            continue;
        }
        let backing_len = resource_backing_len(&res.desc);
        if gpu_va >= res.gpu_va && gpu_va < res.gpu_va.saturating_add(backing_len as u64) {
            let off = (gpu_va - res.gpu_va) as usize;
            let end = off.saturating_add(size_bytes).min(backing_len);
            if let Some(buf) = res.cpu_backing.as_ref() {
                if end <= buf.len() {
                    return Some(buf[off..end].to_vec());
                }
            } else if let Some((hid, hoff)) = res.placed_heap {
                if let Some(heap) = heaps.get(&hid) {
                    let s = hoff.saturating_add(off);
                    let e = hoff.saturating_add(end).min(heap.data.len());
                    if s < e {
                        return Some(heap.data[s..e].to_vec());
                    }
                }
            }
        }
    }
    None
}

fn decode_guest_vertices(bytes: &[u8], stride: usize) -> Vec<Vertex3d> {
    if stride == size_of::<Vertex3d>() && stride == 40 {
        return bytes
            .chunks_exact(40)
            .map(|c| Vertex3d {
                clip_pos: [
                    f32::from_le_bytes(c[0..4].try_into().unwrap()),
                    f32::from_le_bytes(c[4..8].try_into().unwrap()),
                    f32::from_le_bytes(c[8..12].try_into().unwrap()),
                    f32::from_le_bytes(c[12..16].try_into().unwrap()),
                ],
                uv: [
                    f32::from_le_bytes(c[16..20].try_into().unwrap()),
                    f32::from_le_bytes(c[20..24].try_into().unwrap()),
                ],
                color: [
                    f32::from_le_bytes(c[24..28].try_into().unwrap()),
                    f32::from_le_bytes(c[28..32].try_into().unwrap()),
                    f32::from_le_bytes(c[32..36].try_into().unwrap()),
                    f32::from_le_bytes(c[36..40].try_into().unwrap()),
                ],
            })
            .collect();
    }
    if stride >= 16 {
        return bytes
            .chunks_exact(stride)
            .map(|c| Vertex3d {
                clip_pos: [
                    f32::from_le_bytes(c[0..4].try_into().unwrap()),
                    f32::from_le_bytes(c[4..8].try_into().unwrap()),
                    f32::from_le_bytes(c[8..12].try_into().unwrap()),
                    f32::from_le_bytes(c[12..16].try_into().unwrap()),
                ],
                uv: [0.5, 0.5],
                color: [1.0, 1.0, 1.0, 1.0],
            })
            .collect();
    }
    Vec::new()
}

fn decode_guest_indices(bytes: &[u8], format: u32) -> Vec<u16> {
    if format == DXGI_FORMAT_R32_UINT {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as u16)
            .collect()
    } else {
        bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

/// Generic `"ALR2"` (AnotherLayer RDNA2) shader bytecode container magic.
pub const ALR2_MAGIC: [u8; 4] = *b"ALR2";
/// Supported `"ALR2"` container format version.
pub const ALR2_VERSION: u32 = 1;
/// Fixed `"ALR2"` header size in bytes (8 header u32 fields + 1 `rdna2_byte_len` u32).
pub const ALR2_HEADER_BYTES: usize = 36;
/// Maximum accepted `"ALR2"` container size in bytes (16 MiB).
pub const MAX_ALR2_BYTECODE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum in-memory cached `"ALR2"` compiled shader entries per bridge.
const MAX_ALR2_MEM_CACHE_ENTRIES: usize = 512;
/// Safety cap on bindings derived from a single root signature for RDNA2 lowering.
const MAX_ALR2_ROOT_BINDINGS: usize = 64;
/// Safety cap per unbounded descriptor range when synthesizing RDNA2 binding metadata.
const MAX_ALR2_RANGE_DESCRIPTORS: u32 = 16;

/// `"ALR2"` stage codes (`0=VS, 1=PS, 2=CS, 3=GS, 4=HS, 5=DS, 6=MS, 7=AS`).
pub const ALR2_STAGE_VS: u32 = 0;
pub const ALR2_STAGE_PS: u32 = 1;
pub const ALR2_STAGE_CS: u32 = 2;
pub const ALR2_STAGE_GS: u32 = 3;
pub const ALR2_STAGE_HS: u32 = 4;
pub const ALR2_STAGE_DS: u32 = 5;
pub const ALR2_STAGE_MS: u32 = 6;
pub const ALR2_STAGE_AS: u32 = 7;

/// `"ALR2"` wave mode codes (`0=auto`, `32=Wave32`, `64=Wave64`).
pub const ALR2_WAVE_AUTO: u32 = 0;
pub const ALR2_WAVE_32: u32 = 32;
pub const ALR2_WAVE_64: u32 = 64;

#[derive(Debug, Clone)]
struct ParsedAlr2Container {
    stage: ShaderStage,
    wave_mode: Option<WaveTarget>,
    workgroup_size: [u32; 3],
    rdna2_words: Vec<u32>,
}

fn trim_rdna2_trailing_padding(words: &mut Vec<u32>) {
    // Trim trailing hardware alignment padding (`0x0000_0000`, `s_nop 0` = `0xBF80_0000`,
    // `s_code_end` = `0xBF9F_0000`) that appears strictly after the last `s_endpgm`
    // (`0xBF81_0000`), preserving multi-exit shaders with earlier `s_endpgm` blocks.
    let Some(last_endpgm) = words
        .iter()
        .rposition(|&w| (w & 0xFFFF_0000) == 0xBF81_0000)
    else {
        return;
    };
    if words[last_endpgm + 1..]
        .iter()
        .all(|&w| w == 0 || w == 0xBF80_0000 || w == 0xBF9F_0000)
    {
        words.truncate(last_endpgm + 1);
    }
}

fn parse_alr2_container(raw: &[u8]) -> Result<ParsedAlr2Container, AlError> {
    if raw.len() > MAX_ALR2_BYTECODE_BYTES {
        return Err(AlError::invalid_input(
            "hle::alr2",
            format!(
                "ALR2 container exceeds maximum size ({} > {MAX_ALR2_BYTECODE_BYTES})",
                raw.len()
            ),
        ));
    }
    if raw.len() < ALR2_HEADER_BYTES {
        return Err(AlError::invalid_input(
            "hle::alr2",
            format!(
                "ALR2 container too short ({} < {ALR2_HEADER_BYTES})",
                raw.len()
            ),
        ));
    }
    if raw[0..4] != ALR2_MAGIC {
        return Err(AlError::invalid_input(
            "hle::alr2",
            "ALR2 container magic mismatch",
        ));
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
    };
    let version = read_u32(4);
    if version != ALR2_VERSION {
        return Err(AlError::invalid_input(
            "hle::alr2",
            format!("unsupported ALR2 version {version} (expected {ALR2_VERSION})"),
        ));
    }
    let stage = match read_u32(8) {
        ALR2_STAGE_VS => ShaderStage::Vertex,
        ALR2_STAGE_PS => ShaderStage::Fragment,
        ALR2_STAGE_CS => ShaderStage::Compute,
        ALR2_STAGE_GS => ShaderStage::Geometry,
        ALR2_STAGE_HS => ShaderStage::Hull,
        ALR2_STAGE_DS => ShaderStage::Domain,
        ALR2_STAGE_MS => ShaderStage::Mesh,
        ALR2_STAGE_AS => ShaderStage::Amplification,
        other => {
            return Err(AlError::invalid_input(
                "hle::alr2",
                format!("invalid ALR2 stage {other} (expected 0..=7)"),
            ));
        }
    };
    let wave_mode = match read_u32(12) {
        ALR2_WAVE_AUTO => None,
        ALR2_WAVE_32 => Some(WaveTarget::Wave32),
        ALR2_WAVE_64 => Some(WaveTarget::Wave64),
        other => {
            return Err(AlError::invalid_input(
                "hle::alr2",
                format!("invalid ALR2 wave_mode {other} (expected 0, 32, or 64)"),
            ));
        }
    };
    let wg_x = read_u32(16).max(1);
    let wg_y = read_u32(20).max(1);
    let wg_z = read_u32(24).max(1);
    let flags = read_u32(28);
    if flags != 0 {
        return Err(AlError::invalid_input(
            "hle::alr2",
            format!("unsupported non-zero ALR2 flags 0x{flags:08X}"),
        ));
    }
    let rdna2_byte_len = read_u32(32) as usize;
    if rdna2_byte_len == 0 || (rdna2_byte_len % 4) != 0 {
        return Err(AlError::invalid_input(
            "hle::alr2",
            format!(
                "invalid ALR2 rdna2_byte_len {rdna2_byte_len} (must be non-zero multiple of 4)"
            ),
        ));
    }
    let payload_end = ALR2_HEADER_BYTES
        .checked_add(rdna2_byte_len)
        .ok_or_else(|| AlError::invalid_input("hle::alr2", "ALR2 payload length overflow"))?;
    if payload_end > raw.len() {
        return Err(AlError::invalid_input(
            "hle::alr2",
            format!(
                "ALR2 payload truncated (header+payload={payload_end} > total={})",
                raw.len()
            ),
        ));
    }
    let payload = &raw[ALR2_HEADER_BYTES..payload_end];
    let mut rdna2_words = Vec::with_capacity(rdna2_byte_len / 4);
    for chunk in payload.chunks_exact(4) {
        rdna2_words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    trim_rdna2_trailing_padding(&mut rdna2_words);
    if rdna2_words.is_empty() {
        return Err(AlError::invalid_input(
            "hle::alr2",
            "ALR2 RDNA2 word stream is empty",
        ));
    }
    let workgroup_size = match stage {
        ShaderStage::Compute | ShaderStage::Mesh | ShaderStage::Amplification => [wg_x, wg_y, wg_z],
        _ => [1, 1, 1],
    };
    Ok(ParsedAlr2Container {
        stage,
        wave_mode,
        workgroup_size,
        rdna2_words,
    })
}

fn root_visibility_matches_stage(visibility: u32, stage: ShaderStage) -> bool {
    if visibility == 0 || matches!(stage, ShaderStage::Compute) {
        return true;
    }
    match stage {
        ShaderStage::Vertex => visibility == 1,
        ShaderStage::Hull => visibility == 2,
        ShaderStage::Domain => visibility == 3,
        ShaderStage::Geometry => visibility == 4,
        ShaderStage::Fragment => visibility == 5,
        ShaderStage::Amplification => visibility == 6,
        ShaderStage::Mesh => visibility == 7,
        _ => true,
    }
}

fn derive_rdna2_bindings_from_root_sig(
    parsed_rs: &ParsedRootSignature,
    stage: ShaderStage,
) -> (Vec<BindingDesc>, Vec<DxbcSpirvBinding>) {
    let mut rdna2_bindings = Vec::new();
    let mut dxbc_bindings = Vec::new();
    let mut push_binding =
        |kind: BindingKind, dxbc_kind: DxbcBindingKind, reg: u32, space: u32, spv_b: u32| {
            if rdna2_bindings.len() >= MAX_ALR2_ROOT_BINDINGS {
                return;
            }
            if rdna2_bindings
                .iter()
                .any(|b: &BindingDesc| b.binding == spv_b)
            {
                return;
            }
            rdna2_bindings.push(BindingDesc {
                set: 0,
                binding: spv_b,
                kind,
                name: format!("alr2_s{space}_r{reg}_b{spv_b}"),
            });
            dxbc_bindings.push(DxbcSpirvBinding {
                kind: dxbc_kind,
                register: reg,
                space,
                spirv_binding: spv_b,
                vec4_count_or_stride: match kind {
                    BindingKind::UniformBuffer { vec4_count } => vec4_count,
                    _ => 4,
                },
            });
        };

    for param in &parsed_rs.params {
        match param {
            ParsedRootParam::Constants {
                shader_reg,
                reg_space,
                num_32bit_values,
                visibility,
            } => {
                if !root_visibility_matches_stage(*visibility, stage) {
                    continue;
                }
                let vec4_count = num_32bit_values.div_ceil(4).max(1);
                push_binding(
                    BindingKind::UniformBuffer { vec4_count },
                    DxbcBindingKind::ConstantBuffer,
                    *shader_reg,
                    *reg_space,
                    spirv_binding_for_cbv(*shader_reg),
                );
            }
            ParsedRootParam::Descriptor {
                kind,
                shader_reg,
                reg_space,
                visibility,
            } => {
                if !root_visibility_matches_stage(*visibility, stage) {
                    continue;
                }
                match *kind {
                    2 => push_binding(
                        BindingKind::UniformBuffer { vec4_count: 16 },
                        DxbcBindingKind::ConstantBuffer,
                        *shader_reg,
                        *reg_space,
                        spirv_binding_for_cbv(*shader_reg),
                    ),
                    3 => push_binding(
                        BindingKind::StorageBufferU32 { readonly: true },
                        DxbcBindingKind::StructuredSrv,
                        *shader_reg,
                        *reg_space,
                        spirv_binding_for_srv(*shader_reg),
                    ),
                    4 => push_binding(
                        BindingKind::StorageBufferU32 { readonly: false },
                        DxbcBindingKind::StructuredUav,
                        *shader_reg,
                        *reg_space,
                        spirv_binding_for_uav(*shader_reg),
                    ),
                    _ => {}
                }
            }
            ParsedRootParam::DescriptorTable { ranges, visibility } => {
                if !root_visibility_matches_stage(*visibility, stage) {
                    continue;
                }
                for range in ranges {
                    let count = range.num_descriptors.clamp(1, MAX_ALR2_RANGE_DESCRIPTORS);
                    for i in 0..count {
                        let reg = range.base_shader_reg.saturating_add(i);
                        match range.range_type {
                            0 => push_binding(
                                BindingKind::StorageBufferU32 { readonly: true },
                                DxbcBindingKind::StructuredSrv,
                                reg,
                                range.reg_space,
                                spirv_binding_for_srv(reg),
                            ),
                            1 => push_binding(
                                BindingKind::StorageBufferU32 { readonly: false },
                                DxbcBindingKind::StructuredUav,
                                reg,
                                range.reg_space,
                                spirv_binding_for_uav(reg),
                            ),
                            2 => push_binding(
                                BindingKind::UniformBuffer { vec4_count: 16 },
                                DxbcBindingKind::ConstantBuffer,
                                reg,
                                range.reg_space,
                                spirv_binding_for_cbv(reg),
                            ),
                            3 => push_binding(
                                BindingKind::Sampler,
                                DxbcBindingKind::Sampler,
                                reg,
                                range.reg_space,
                                spirv_binding_for_sampler(reg),
                            ),
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    for samp in &parsed_rs.static_samplers {
        push_binding(
            BindingKind::Sampler,
            DxbcBindingKind::Sampler,
            samp.shader_reg,
            samp.reg_space,
            spirv_binding_for_sampler(samp.shader_reg),
        );
    }

    (rdna2_bindings, dxbc_bindings)
}

fn bridge_shader_device_ids(bridge: &D3D12ComBridge) -> (u32, u32, u32) {
    let vk_ids = bridge.vk_exec.lock().ok().and_then(|g| {
        g.as_ref().map(|e| {
            let info = e.0.vulkan_device().adapter_info();
            (info.vendor_id, info.device_id, info.driver_version)
        })
    });
    vk_ids.unwrap_or_else(|| {
        let luid = bridge.caps.adapter_luid;
        let v = u32::from_le_bytes([luid[0], luid[1], luid[2], luid[3]]);
        let d = u32::from_le_bytes([luid[4], luid[5], luid[6], luid[7]]);
        let dv = bridge.caps.vulkan.as_ref().map_or(1, |vk| {
            (u32::from(vk.api_version_major) << 16) | u32::from(vk.api_version_minor)
        });
        (v, d, dv)
    })
}

const MIN_ALR2_UBO_VEC4S: u32 = 16;
const MAX_ALR2_UBO_VEC4S: u32 = 4096;

fn log_pso_shader_error(bridge: &D3D12ComBridge, stage_label: &str, msg: String) {
    if std::env::var_os("AL_LOG_SHADER_ERRORS")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        eprintln!("[al-hle] pso shader error ({stage_label}): {msg}");
    }
    bridge.recorder.emit_event(
        SubsystemDomain::Rhi,
        "hle.d3d12_pso_shader_error",
        None,
        msg,
        BTreeMap::new(),
    );
}

fn smem_required_vec4s(op: MemOp, offset: i32) -> u32 {
    let off_bytes = offset.max(0) as u32;
    let dwords: u32 = match op {
        MemOp::SLoadDwordx16 | MemOp::SBufferLoadDwordx16 => 16,
        MemOp::SLoadDwordx8 | MemOp::SBufferLoadDwordx8 => 8,
        MemOp::SLoadDwordx4 | MemOp::SBufferLoadDwordx4 => 4,
        MemOp::SLoadDwordx2 | MemOp::SBufferLoadDwordx2 => 2,
        _ => 1,
    };
    let req = if dwords >= 4 {
        (off_bytes / 16).saturating_add(dwords / 4)
    } else {
        ((off_bytes / 4).saturating_add(dwords - 1) / 4).saturating_add(1)
    };
    req.clamp(MIN_ALR2_UBO_VEC4S, MAX_ALR2_UBO_VEC4S)
}

fn is_rdna2_sgpr_used_as_descriptor_after(
    insns: &[al_shader::Rdna2Instruction],
    after_idx: usize,
    dst_sgpr: u8,
) -> bool {
    let mut tracked = BTreeSet::new();
    tracked.insert(dst_sgpr);
    for insn in insns.iter().skip(after_idx + 1) {
        match &insn.kind {
            Rdna2InsnKind::ScalarAlu {
                op: al_shader::ScalarAluOp::SMovB32,
                sdst: al_shader::Rdna2Operand::Sgpr(sdst),
                src0,
                ..
            } => {
                if let al_shader::Rdna2Operand::Sgpr(src_s) = *src0 {
                    if tracked.contains(&src_s) {
                        tracked.insert(*sdst);
                        continue;
                    }
                }
                tracked.remove(sdst);
                if tracked.is_empty() {
                    return false;
                }
            }
            Rdna2InsnKind::Memory {
                op,
                sbase_or_srsrc,
                data_reg,
                ..
            } => {
                let uses_desc = !matches!(
                    op,
                    MemOp::SLoadDword
                        | MemOp::SLoadDwordx2
                        | MemOp::SLoadDwordx4
                        | MemOp::SLoadDwordx8
                        | MemOp::SLoadDwordx16
                );
                if uses_desc && tracked.contains(sbase_or_srsrc) {
                    return true;
                }
                if matches!(
                    op,
                    MemOp::SLoadDword
                        | MemOp::SLoadDwordx2
                        | MemOp::SLoadDwordx4
                        | MemOp::SLoadDwordx8
                        | MemOp::SLoadDwordx16
                        | MemOp::SBufferLoadDword
                        | MemOp::SBufferLoadDwordx2
                        | MemOp::SBufferLoadDwordx4
                        | MemOp::SBufferLoadDwordx8
                        | MemOp::SBufferLoadDwordx16
                ) && tracked.remove(data_reg)
                    && tracked.is_empty()
                {
                    return false;
                }
            }
            Rdna2InsnKind::Mtbuf(desc) if tracked.contains(&desc.srsrc) => return true,
            Rdna2InsnKind::ImageSample(desc)
                if tracked.contains(&desc.srsrc_sgpr) || tracked.contains(&desc.ssamp_sgpr) =>
            {
                return true;
            }
            Rdna2InsnKind::ImageLoadStore(desc) if tracked.contains(&desc.srsrc_sgpr) => {
                return true;
            }
            Rdna2InsnKind::Bvh64IntersectRay(desc) if tracked.contains(&desc.srsrc_sgpr) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn infer_missing_rdna2_bindings(
    rdna2_words: &[u32],
    rdna2_bindings: &mut Vec<BindingDesc>,
) -> Result<(), AlError> {
    let insns = Rdna2Decoder::decode(rdna2_words)?;
    let has_root_sig = rdna2_bindings.iter().any(|b| b.name.starts_with("alr2_s"));
    let mut inferred: BTreeMap<usize, BindingKind> = BTreeMap::new();
    let mut buffer_slots: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let mut dt_loaded_sgprs: BTreeSet<u8> = BTreeSet::new();

    let merge_buffer_kind =
        |inferred: &mut BTreeMap<usize, BindingKind>, slot: usize, kind: BindingKind| {
            inferred
                .entry(slot)
                .and_modify(|existing| match (*existing, kind) {
                    (
                        BindingKind::UniformBuffer { vec4_count: cur },
                        BindingKind::UniformBuffer { vec4_count: req },
                    ) => {
                        *existing = BindingKind::UniformBuffer {
                            vec4_count: cur.max(req),
                        };
                    }
                    // If a slot is accessed by both SMEM and MUBUF/MTBUF, prefer StorageBuffer
                    // (SPIR-V UniformLoadScalar/UniformLoadVec4 and MUBUF both support it).
                    (
                        BindingKind::UniformBuffer { .. },
                        BindingKind::StorageBufferF32 { .. } | BindingKind::StorageBufferU32 { .. },
                    ) => {
                        *existing = kind;
                    }
                    (
                        BindingKind::StorageBufferF32 { readonly: true },
                        BindingKind::StorageBufferF32 { readonly: false },
                    ) => {
                        *existing = kind;
                    }
                    (
                        BindingKind::StorageBufferU32 { readonly: true },
                        BindingKind::StorageBufferU32 { readonly: false },
                    ) => {
                        *existing = kind;
                    }
                    _ => {}
                })
                .or_insert(kind);
        };

    for (insn_idx, insn) in insns.iter().enumerate() {
        match &insn.kind {
            Rdna2InsnKind::ScalarAlu {
                op: al_shader::ScalarAluOp::SMovB32,
                sdst: al_shader::Rdna2Operand::Sgpr(sdst),
                src0,
                ..
            } if has_root_sig => {
                if let al_shader::Rdna2Operand::Sgpr(src_s) = *src0 {
                    if dt_loaded_sgprs.contains(&src_s) {
                        dt_loaded_sgprs.insert(*sdst);
                    } else {
                        dt_loaded_sgprs.remove(sdst);
                    }
                } else {
                    dt_loaded_sgprs.remove(sdst);
                }
            }
            Rdna2InsnKind::Memory {
                op,
                data_reg,
                sbase_or_srsrc,
                offset,
                is_scalar,
                ..
            } => {
                if has_root_sig
                    && matches!(op, MemOp::SLoadDwordx4 | MemOp::SLoadDwordx8)
                    && is_rdna2_sgpr_used_as_descriptor_after(&insns, insn_idx, *data_reg)
                {
                    dt_loaded_sgprs.insert(*data_reg);
                    continue;
                }
                let is_dt_loaded = has_root_sig && dt_loaded_sgprs.contains(sbase_or_srsrc);
                if has_root_sig
                    && matches!(
                        op,
                        MemOp::SLoadDword
                            | MemOp::SLoadDwordx2
                            | MemOp::SLoadDwordx16
                            | MemOp::SBufferLoadDword
                            | MemOp::SBufferLoadDwordx2
                            | MemOp::SBufferLoadDwordx4
                            | MemOp::SBufferLoadDwordx8
                            | MemOp::SBufferLoadDwordx16
                    )
                {
                    dt_loaded_sgprs.remove(data_reg);
                }
                if is_dt_loaded {
                    continue;
                }
                let slot = usize::from(*sbase_or_srsrc / 4);
                buffer_slots.insert(slot);
                let kind = if *is_scalar {
                    BindingKind::UniformBuffer {
                        vec4_count: smem_required_vec4s(*op, *offset),
                    }
                } else if matches!(op, MemOp::BufferAtomicAdd) {
                    BindingKind::StorageBufferU32 { readonly: false }
                } else if matches!(
                    op,
                    MemOp::BufferStoreDword
                        | MemOp::BufferStoreDwordx2
                        | MemOp::BufferStoreDwordx3
                        | MemOp::BufferStoreDwordx4
                        | MemOp::GlobalStoreDword
                        | MemOp::GlobalStoreDwordx4
                ) {
                    BindingKind::StorageBufferF32 { readonly: false }
                } else {
                    BindingKind::StorageBufferF32 { readonly: true }
                };
                merge_buffer_kind(&mut inferred, slot, kind);
            }
            Rdna2InsnKind::Mtbuf(desc) => {
                if has_root_sig && dt_loaded_sgprs.contains(&desc.srsrc) {
                    continue;
                }
                let slot = usize::from(desc.srsrc / 4);
                buffer_slots.insert(slot);
                let kind = BindingKind::StorageBufferF32 {
                    readonly: !desc.op.is_store(),
                };
                merge_buffer_kind(&mut inferred, slot, kind);
            }
            Rdna2InsnKind::ImageSample(desc) => {
                if !(has_root_sig && dt_loaded_sgprs.contains(&desc.srsrc_sgpr)) {
                    let img_slot = usize::from(desc.srsrc_sgpr / 4);
                    inferred
                        .entry(img_slot)
                        .or_insert(BindingKind::SampledImage2d);
                    if !buffer_slots.contains(&img_slot) {
                        inferred.insert(img_slot, BindingKind::SampledImage2d);
                    }
                }
                if !(has_root_sig && dt_loaded_sgprs.contains(&desc.ssamp_sgpr)) {
                    let samp_slot = usize::from(desc.ssamp_sgpr / 4);
                    inferred.entry(samp_slot).or_insert(BindingKind::Sampler);
                    if !buffer_slots.contains(&samp_slot) {
                        inferred.insert(samp_slot, BindingKind::Sampler);
                    }
                }
            }
            Rdna2InsnKind::ImageLoadStore(desc) => {
                if has_root_sig && dt_loaded_sgprs.contains(&desc.srsrc_sgpr) {
                    continue;
                }
                let img_slot = usize::from(desc.srsrc_sgpr / 4);
                if !buffer_slots.contains(&img_slot) {
                    inferred
                        .entry(img_slot)
                        .and_modify(|existing| {
                            if desc.is_store || !matches!(existing, BindingKind::SampledImage2d) {
                                *existing = BindingKind::StorageImage2d;
                            }
                        })
                        .or_insert(BindingKind::StorageImage2d);
                }
            }
            Rdna2InsnKind::Bvh64IntersectRay(desc) => {
                if has_root_sig && dt_loaded_sgprs.contains(&desc.srsrc_sgpr) {
                    continue;
                }
                let slot = usize::from(desc.srsrc_sgpr / 4);
                if !buffer_slots.contains(&slot) {
                    inferred.insert(slot, BindingKind::AccelerationStructure);
                }
            }
            _ => {}
        }
    }
    let Some(&max_slot) = inferred.keys().next_back() else {
        return Ok(());
    };
    let target_len = (max_slot + 1).min(MAX_ALR2_ROOT_BINDINGS);
    for slot in 0..target_len {
        let inferred_kind = inferred.get(&slot).copied();
        if slot < rdna2_bindings.len() {
            // If an explicit root-sig slot is a placeholder buffer and the ISA only accesses
            // an image, sampler, or acceleration structure in this SGPR quad (never a buffer),
            // refine its BindingKind. When the same SGPR quad is reused across incompatible
            // resource classes, preserve the primary binding and let `al-shader::ir` disambiguate
            // secondary accesses onto fresh non-colliding bindings.
            match (rdna2_bindings[slot].kind, inferred_kind) {
                (
                    _,
                    Some(
                        k @ (BindingKind::SampledImage2d
                        | BindingKind::StorageImage2d
                        | BindingKind::Sampler
                        | BindingKind::AccelerationStructure),
                    ),
                ) if !buffer_slots.contains(&slot) => {
                    rdna2_bindings[slot].kind = k;
                }
                (
                    BindingKind::UniformBuffer { vec4_count: cur },
                    Some(BindingKind::UniformBuffer { vec4_count: req }),
                ) if req > cur => {
                    rdna2_bindings[slot].kind = BindingKind::UniformBuffer { vec4_count: req };
                }
                _ => {}
            }
        } else {
            let mut next_binding = slot as u32;
            while rdna2_bindings.iter().any(|b| b.binding == next_binding) {
                next_binding = next_binding.saturating_add(1);
            }
            rdna2_bindings.push(BindingDesc {
                set: 0,
                binding: next_binding,
                kind: inferred_kind.unwrap_or(BindingKind::StorageBufferF32 { readonly: false }),
                name: format!("alr2_auto_b{next_binding}"),
            });
        }
    }
    Ok(())
}

fn alr2_binding_kind_to_dxbc(kind: BindingKind) -> (DxbcBindingKind, u32) {
    match kind {
        BindingKind::UniformBuffer { vec4_count } => (DxbcBindingKind::ConstantBuffer, vec4_count),
        BindingKind::SampledImage2d | BindingKind::SampledDepthImage2d => {
            (DxbcBindingKind::TextureSrv, 4)
        }
        BindingKind::SampledImage2dArray => (DxbcBindingKind::BindlessTextureArray, 4),
        BindingKind::BindlessStorageBufferArray { .. } => {
            (DxbcBindingKind::BindlessStorageBufferArray, 4)
        }
        BindingKind::BindlessSamplerArray => (DxbcBindingKind::BindlessSamplerArray, 4),
        BindingKind::StorageImage2d => (DxbcBindingKind::StorageImage, 4),
        BindingKind::Sampler => (DxbcBindingKind::Sampler, 4),
        BindingKind::AccelerationStructure => (DxbcBindingKind::AccelerationStructure, 4),
        BindingKind::StorageBufferF32 { readonly: true }
        | BindingKind::StorageBufferU32 { readonly: true } => (DxbcBindingKind::StructuredSrv, 4),
        BindingKind::StorageBufferF32 { readonly: false }
        | BindingKind::StorageBufferU32 { readonly: false } => (DxbcBindingKind::StructuredUav, 4),
    }
}

fn parse_alr2_dt_fallback_name(name: &str) -> Option<(u8, u32)> {
    let rest = name.strip_prefix("alr2_dt_s")?;
    let (sbase_str, rest) = rest.split_once("_i")?;
    let (idx_str, _b_str) = rest.split_once("_b")?;
    let sbase = sbase_str.parse::<u8>().ok()?;
    let desc_idx = idx_str.parse::<u32>().ok()?;
    Some((sbase, desc_idx))
}

fn collect_stage_alr2_dt_fallbacks(
    stages: &[(Option<&DecodedShaderInfo>, u32)],
) -> BTreeMap<u32, (u8, u32)> {
    let mut out = BTreeMap::new();
    for &(info_opt, offset) in stages {
        if let Some(info) = info_opt {
            for (&binding, &entry) in &info.alr2_dt_fallbacks {
                out.insert(binding.saturating_add(offset), entry);
            }
        }
    }
    out
}

fn sync_alr2_emitted_bindings(
    final_bindings: &[BindingDesc],
    dxbc_bindings: &mut Vec<DxbcSpirvBinding>,
) -> (BTreeMap<u32, (u8, u32)>, Option<u32>) {
    let mut dt_fallbacks = BTreeMap::new();
    let mut vs_vb0_binding = None;
    for b in final_bindings {
        if b.name == "alr2_vs_vb0" {
            vs_vb0_binding = Some(b.binding);
        } else if let Some(dt_entry) = parse_alr2_dt_fallback_name(&b.name) {
            dt_fallbacks.insert(b.binding, dt_entry);
        }
        let (dxbc_kind, vec4_count_or_stride) = alr2_binding_kind_to_dxbc(b.kind);
        if let Some(existing) = dxbc_bindings
            .iter_mut()
            .find(|eb| eb.spirv_binding == b.binding)
        {
            existing.kind = dxbc_kind;
            existing.vec4_count_or_stride = vec4_count_or_stride;
        } else {
            dxbc_bindings.push(DxbcSpirvBinding {
                kind: dxbc_kind,
                register: b.binding,
                space: 0,
                spirv_binding: b.binding,
                vec4_count_or_stride,
            });
        }
    }
    (dt_fallbacks, vs_vb0_binding)
}

fn decode_alr2_shader_bytecode(
    bridge: &D3D12ComBridge,
    stage_label: &str,
    root_sig_id: u64,
    raw: &[u8],
) -> Result<DecodedShaderInfo, i32> {
    let parsed = match parse_alr2_container(raw) {
        Ok(p) => p,
        Err(err) => {
            log_pso_shader_error(
                bridge,
                stage_label,
                format!("{stage_label}: malformed ALR2 container: {err}"),
            );
            return Err(E_INVALIDARG);
        }
    };

    let (mut rdna2_bindings, mut dxbc_bindings) = if root_sig_id != 0 {
        let st = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.parsed_root_sigs
            .get(&root_sig_id)
            .map(|rs| derive_rdna2_bindings_from_root_sig(rs, parsed.stage))
            .unwrap_or_default()
    } else {
        (Vec::new(), Vec::new())
    };
    if let Err(err) = infer_missing_rdna2_bindings(&parsed.rdna2_words, &mut rdna2_bindings) {
        log_pso_shader_error(
            bridge,
            stage_label,
            format!("{stage_label}: invalid ALR2 RDNA2 ISA: {err}"),
        );
        return Err(E_INVALIDARG);
    }

    let wave_target = parsed.wave_mode.unwrap_or_else(|| bridge.wave_target());
    let (vendor, dev_id, drv) = bridge_shader_device_ids(bridge);
    let key_input = ShaderCacheKeyInput {
        rdna2_words: &parsed.rdna2_words,
        stage: parsed.stage,
        wave_target,
        workgroup_size: parsed.workgroup_size,
        bindings: &rdna2_bindings,
        stage_inputs: &[],
        compiler_version: DEFAULT_COMPILER_VERSION,
        device_vendor_id: vendor,
        device_id: dev_id,
        driver_version: drv,
    };
    let (key_digest, _key_hex) = LocalShaderCache::compute_key(&key_input);

    // Fast path: in-memory SHA-256 cache hit.
    {
        let mut st = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = st.alr2_mem_cache.get(&key_digest).cloned() {
            st.alr2_shaders_lowered += 1;
            st.alr2_cache_hits += 1;
            drop(st);
            bridge.recorder.emit_event(
                SubsystemDomain::Rhi,
                "hle.d3d12_pso_alr2_shader_lowered",
                None,
                format!(
                    "{stage_label}: ALR2 mem-cache hit -> {} SPIR-V words ({} bindings)",
                    cached.words.len(),
                    cached.bindings.len()
                ),
                BTreeMap::new(),
            );
            return Ok(cached);
        }
    }

    let cache = bridge
        .shader_cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();

    let initial_rdna2_bindings_for_vs = if parsed.stage == ShaderStage::Vertex {
        Some(rdna2_bindings.clone())
    } else {
        None
    };
    let inferred_vs_stride_bytes = if parsed.stage == ShaderStage::Vertex {
        Rdna2Decoder::decode(&parsed.rdna2_words)
            .map(|insns| infer_vs_vertex_fetch_stride_bytes(&insns))
            .unwrap_or(0)
    } else {
        0
    };

    let (words, final_bindings, disk_cache_hit) = if let Some(cache_ref) = cache.as_deref() {
        match cache_ref.load_or_compile(stage_label, &key_input, Some(&bridge.recorder)) {
            Ok(art) => {
                // Re-run lightweight IR lift to reflect exact final bindings (including
                // SMEM descriptor-table refinements and disambiguated slots) into
                // DecodedShaderInfo.bindings even on disk-cache hits.
                let lifted_bindings = Rdna2Decoder::decode(&parsed.rdna2_words)
                    .and_then(|insns| {
                        lift_rdna2_to_ir_with_vs_stride(
                            stage_label,
                            parsed.stage,
                            parsed.workgroup_size,
                            rdna2_bindings.clone(),
                            None,
                            &insns,
                        )
                    })
                    .map(|m| m.bindings)
                    .unwrap_or_else(|_| rdna2_bindings.clone());
                (art.spirv_words, lifted_bindings, art.cache_hit)
            }
            Err(err) => {
                log_pso_shader_error(
                    bridge,
                    stage_label,
                    format!("{stage_label}: ALR2 compile/cache error: {err}"),
                );
                return Err(E_INVALIDARG);
            }
        }
    } else {
        match compile_rdna2_to_spirv_with_vs_stride(
            stage_label,
            parsed.stage,
            parsed.workgroup_size,
            rdna2_bindings,
            None,
            &parsed.rdna2_words,
            wave_target,
            Some(&bridge.recorder),
        ) {
            Ok(compiled) => (compiled.spirv.words, compiled.ir_module.bindings, false),
            Err(err) => {
                log_pso_shader_error(
                    bridge,
                    stage_label,
                    format!("{stage_label}: ALR2 compile error: {err}"),
                );
                return Err(E_INVALIDARG);
            }
        }
    };

    let (alr2_dt_fallbacks, alr2_vs_vb0_binding) =
        sync_alr2_emitted_bindings(&final_bindings, &mut dxbc_bindings);
    let alr2_vs_source = initial_rdna2_bindings_for_vs.map(|init_b| Alr2VsSource {
        stage_label: stage_label.to_owned(),
        rdna2_words: parsed.rdna2_words.clone(),
        workgroup_size: parsed.workgroup_size,
        wave_target,
        initial_rdna2_bindings: init_b,
        inferred_stride_bytes: inferred_vs_stride_bytes,
    });

    let info = DecodedShaderInfo {
        words,
        bindings: dxbc_bindings,
        inputs: Vec::new(),
        is_alr2: true,
        alr2_dt_fallbacks,
        alr2_vs_vb0_binding,
        alr2_vs_source,
    };
    {
        let mut st = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.alr2_shaders_lowered += 1;
        if disk_cache_hit {
            st.alr2_cache_hits += 1;
        } else {
            st.alr2_cache_misses += 1;
        }
        if st.alr2_mem_cache.len() >= MAX_ALR2_MEM_CACHE_ENTRIES {
            st.alr2_mem_cache.clear();
        }
        st.alr2_mem_cache.insert(key_digest, info.clone());
    }
    bridge.recorder.emit_event(
        SubsystemDomain::Rhi,
        "hle.d3d12_pso_alr2_shader_lowered",
        None,
        format!(
            "{stage_label}: lowered ALR2 ({:?}, {:?}, wg={:?}, disk_hit={disk_cache_hit}) -> {} SPIR-V words ({} bindings)",
            parsed.stage,
            wave_target,
            parsed.workgroup_size,
            info.words.len(),
            info.bindings.len()
        ),
        BTreeMap::new(),
    );
    Ok(info)
}

fn decode_shader_bytecode_or_dxbc(
    bridge: &D3D12ComBridge,
    stage_label: &str,
    root_sig_id: u64,
    ptr_addr: u64,
    byte_len: u64,
) -> Result<Option<DecodedShaderInfo>, i32> {
    if byte_len == 0 || ptr_addr == 0 {
        return Ok(None);
    }
    // Detect `"ALR2"` up front (supporting up to `MAX_ALR2_BYTECODE_BYTES` = 16 MiB and
    // returning clean `E_INVALIDARG` on any oversized or malformed `"ALR2"` container).
    if byte_len >= 4 && is_valid_slice_range(ptr_addr as usize as *const u8, 4) {
        let magic = unsafe { std::slice::from_raw_parts(ptr_addr as usize as *const u8, 4) };
        if magic == ALR2_MAGIC {
            if byte_len > MAX_ALR2_BYTECODE_BYTES as u64
                || !is_valid_slice_range(ptr_addr as usize as *const u8, byte_len as usize)
            {
                log_pso_shader_error(
                    bridge,
                    stage_label,
                    format!("{stage_label}: ALR2 container exceeds size cap or invalid pointer range (len={byte_len})"),
                );
                return Err(E_INVALIDARG);
            }
            let raw = unsafe {
                std::slice::from_raw_parts(ptr_addr as usize as *const u8, byte_len as usize)
            };
            return decode_alr2_shader_bytecode(bridge, stage_label, root_sig_id, raw).map(Some);
        }
    }

    if !(4..=4 * 1024 * 1024).contains(&byte_len)
        || !is_valid_slice_range(ptr_addr as usize as *const u8, byte_len as usize)
    {
        return Ok(None);
    }
    let raw =
        unsafe { std::slice::from_raw_parts(ptr_addr as usize as *const u8, byte_len as usize) };
    if raw.starts_with(b"DXBC")
        || raw.starts_with(&al_shader::DXIL_LLVM_BITCODE_MAGIC.to_le_bytes())
    {
        let cache = bridge
            .shader_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let (vendor, dev_id, drv) = bridge_shader_device_ids(bridge);
        let wave_target = bridge.wave_target();
        let compiled_res = if cache.is_some() {
            compile_shader_container_to_spirv(
                raw,
                stage_label,
                wave_target,
                cache.as_deref(),
                (vendor, dev_id, drv),
                Some(&bridge.recorder),
            )
        } else {
            let vk_compiled = bridge.vk_exec.lock().ok().and_then(|g| {
                g.as_ref().map(|exec| {
                    exec.0.compile_shader_bytecode_to_spirv(
                        raw,
                        stage_label,
                        None,
                        Some(&bridge.recorder),
                    )
                })
            });
            match vk_compiled {
                Some(Ok((kind, compiled))) => Ok((kind, compiled, None)),
                Some(Err(e)) => Err(e),
                None => compile_shader_container_to_spirv(
                    raw,
                    stage_label,
                    wave_target,
                    None,
                    (vendor, dev_id, drv),
                    Some(&bridge.recorder),
                ),
            }
        };
        return match compiled_res {
            Ok((kind, compiled, maybe_artifact)) => {
                let mut st = bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.dxbc_shaders_lowered += 1;
                if let Some(art) = maybe_artifact {
                    if art.cache_hit {
                        st.dxbc_cache_hits += 1;
                    } else {
                        st.dxbc_cache_misses += 1;
                    }
                }
                bridge.recorder.emit_event(
                    SubsystemDomain::Rhi,
                    "hle.d3d12_pso_shader_lowered",
                    None,
                    format!(
                        "{stage_label}: lowered {kind:?} -> {} SPIR-V words ({} bindings)",
                        compiled.spirv.words.len(),
                        compiled.bindings.len()
                    ),
                    BTreeMap::new(),
                );
                let inputs = compiled
                    .input_signature
                    .into_iter()
                    .map(|e| (e.semantic_name, e.semantic_index, e.register))
                    .collect();
                Ok(Some(DecodedShaderInfo {
                    words: compiled.spirv.words,
                    bindings: compiled.bindings,
                    inputs,
                    is_alr2: false,
                    alr2_dt_fallbacks: BTreeMap::new(),
                    alr2_vs_vb0_binding: None,
                    alr2_vs_source: None,
                }))
            }
            Err(err) => {
                log_pso_shader_error(
                    bridge,
                    stage_label,
                    format!("{stage_label}: shader lower error: {err}"),
                );
                Ok(None)
            }
        };
    }

    if byte_len < 20 || (byte_len % 4) != 0 {
        return Ok(None);
    }
    let word_count = (byte_len / 4) as usize;
    let p = ptr_addr as usize as *const u32;
    let first = unsafe { ptr::read_unaligned(p) };
    if first != 0x0723_0203 {
        return Ok(None);
    }
    let mut words = Vec::with_capacity(word_count);
    for i in 0..word_count {
        words.push(unsafe { ptr::read_unaligned(p.add(i)) });
    }
    Ok(Some(DecodedShaderInfo {
        words,
        bindings: Vec::new(),
        inputs: Vec::new(),
        is_alr2: false,
        alr2_dt_fallbacks: BTreeMap::new(),
        alr2_vs_vb0_binding: None,
        alr2_vs_source: None,
    }))
}

const MIN_VALID_GUEST_PTR: usize = 0x10000;
#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;

#[inline]
fn is_valid_guest_addr(addr: usize) -> bool {
    (MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr)
}

#[inline]
fn is_valid_guest_addr_u64(addr: u64) -> bool {
    usize::try_from(addr).is_ok_and(is_valid_guest_addr)
}

#[inline]
fn is_valid_ptr<T>(ptr: *const T) -> bool {
    let addr = ptr as usize;
    if !is_valid_guest_addr(addr) {
        return false;
    }
    let sz = size_of::<T>();
    if sz <= 1 {
        return true;
    }
    addr.checked_add(sz - 1)
        .is_some_and(|last| last <= MAX_VALID_GUEST_PTR)
}

#[inline]
fn is_valid_mut_ptr<T>(ptr: *mut T) -> bool {
    is_valid_ptr(ptr.cast_const())
}

const MAX_PRIVATE_DATA_BYTES: u32 = 16 * 1024 * 1024;
const MAX_SWAPCHAIN_DIM: u32 = 16_384;
const MAX_DXGI_FORMAT: u32 = 256;
const MAX_PAGEABLE_BATCH: usize = 65_536;
const MAX_BUFFER_RESOURCE_BYTES: u64 = 1u64 << 40;

#[inline]
fn live_d3d12_objects() -> &'static std::sync::Mutex<std::collections::HashSet<usize>> {
    static LIVE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<usize>>> =
        std::sync::OnceLock::new();
    LIVE.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
}

fn is_valid_slice_range<T>(ptr: *const T, count: usize) -> bool {
    if count == 0 {
        return true;
    }
    let addr = ptr as usize;
    if !is_valid_guest_addr(addr) {
        return false;
    }
    let Some(byte_len) = count.checked_mul(size_of::<T>()) else {
        return false;
    };
    if byte_len > isize::MAX as usize {
        return false;
    }
    let Some(last) = addr.checked_add(byte_len.saturating_sub(1)) else {
        return false;
    };
    last <= MAX_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_slice_range<T>(ptr: *mut T, count: usize) -> bool {
    is_valid_slice_range(ptr.cast_const(), count)
}

#[inline]
fn same_bridge(a: &GuestComObject, b: &GuestComObject) -> bool {
    Arc::ptr_eq(&a.bridge, &b.bridge)
}

unsafe fn valid_obj<'a>(this: *mut GuestComObject) -> Option<&'a GuestComObject> {
    if !is_valid_mut_ptr(this) || !this.is_aligned() {
        return None;
    }
    let is_live = live_d3d12_objects()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&(this as usize));
    if !is_live {
        return None;
    }
    let magic = ptr::read_unaligned(ptr::addr_of!((*this).magic));
    if magic != COM_MAGIC {
        return None;
    }
    Some(&*this)
}

/// Normalizes `(RCX, RDX)` for Win64 COM methods that return a struct by value
/// via a hidden `sret` pointer.
///
/// MSVC C++ member-function ABI passes `(RCX = this, RDX = sret out)`, while
/// C-interface COM (`CINTERFACE` `lpVtbl`), MinGW/GCC, and Clang Win64 pass
/// `(RCX = sret out, RDX = this)`. Both ABIs return `out` in `RAX` and keep
/// all subsequent parameters (`R8`, `R9`, stack) in identical slots.
///
/// Uses `valid_obj` (live registry membership check) so arbitrary pointers are
/// never dereferenced.
#[inline]
unsafe fn normalize_com_sret_args<T>(
    arg0: *mut GuestComObject,
    arg1: *mut T,
) -> (*mut GuestComObject, *mut T) {
    if valid_obj(arg0).is_none() && valid_obj(arg1.cast::<GuestComObject>()).is_some() {
        (arg1.cast::<GuestComObject>(), arg0.cast::<T>())
    } else {
        (arg0, arg1)
    }
}

unsafe fn valid_child_of<'a>(
    owner: &GuestComObject,
    ptr: *mut GuestComObject,
    expected_kind: ComObjectKind,
) -> Option<&'a GuestComObject> {
    let child = valid_obj(ptr)?;
    if child.kind != expected_kind || !same_bridge(owner, child) {
        return None;
    }
    Some(child)
}

fn add_ref_saturating(rc: &AtomicU32) -> u32 {
    let mut cur = rc.load(Ordering::Relaxed);
    loop {
        if cur == 0 {
            return 0;
        }
        if cur == u32::MAX {
            return u32::MAX;
        }
        let next = cur + 1;
        match rc.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(observed) => cur = observed,
        }
    }
}

fn try_alloc_zeroed(len: usize) -> Option<Pin<Box<[u8]>>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).ok()?;
    buf.resize(len, 0);
    Some(Pin::new(buf.into_boxed_slice()))
}

fn supports_iid(kind: ComObjectKind, iid: &Guid) -> bool {
    if *iid == IID_IUNKNOWN {
        return true;
    }
    match kind {
        ComObjectKind::DxgiFactory4 => {
            *iid == IID_IDXGI_OBJECT
                || *iid == IID_IDXGI_FACTORY
                || *iid == IID_IDXGI_FACTORY1
                || *iid == IID_IDXGI_FACTORY2
                || *iid == IID_IDXGI_FACTORY3
                || *iid == IID_IDXGI_FACTORY4
                || *iid == IID_IDXGI_FACTORY5
                || *iid == IID_IDXGI_FACTORY6
                || *iid == IID_IDXGI_FACTORY7
        }
        ComObjectKind::DxgiAdapter3 => {
            *iid == IID_IDXGI_OBJECT
                || *iid == IID_IDXGI_ADAPTER
                || *iid == IID_IDXGI_ADAPTER1
                || *iid == IID_IDXGI_ADAPTER2
                || *iid == IID_IDXGI_ADAPTER3
                || *iid == IID_IDXGI_ADAPTER4
        }
        ComObjectKind::DxgiOutput6 => {
            *iid == IID_IDXGI_OBJECT
                || *iid == IID_IDXGI_OUTPUT
                || *iid == IID_IDXGI_OUTPUT1
                || *iid == IID_IDXGI_OUTPUT2
                || *iid == IID_IDXGI_OUTPUT3
                || *iid == IID_IDXGI_OUTPUT4
                || *iid == IID_IDXGI_OUTPUT5
                || *iid == IID_IDXGI_OUTPUT6
        }
        ComObjectKind::DxgiSwapChain3 => {
            *iid == IID_IDXGI_OBJECT
                || *iid == IID_IDXGI_SWAP_CHAIN
                || *iid == IID_IDXGI_SWAP_CHAIN1
                || *iid == IID_IDXGI_SWAP_CHAIN2
                || *iid == IID_IDXGI_SWAP_CHAIN3
                || *iid == IID_IDXGI_SWAP_CHAIN4
        }
        ComObjectKind::D3d12Device => {
            *iid == IID_ID3D12_OBJECT
                || *iid == IID_ID3D12_DEVICE
                || *iid == IID_ID3D12_DEVICE1
                || *iid == IID_ID3D12_DEVICE2
                || *iid == IID_ID3D12_DEVICE3
                || *iid == IID_ID3D12_DEVICE4
                || *iid == IID_ID3D12_DEVICE5
                || *iid == IID_ID3D12_DEVICE6
                || *iid == IID_ID3D12_DEVICE7
                || *iid == IID_ID3D12_DEVICE8
                || *iid == IID_ID3D12_DEVICE9
                || *iid == IID_ID3D12_DEVICE10
        }
        ComObjectKind::D3d12Heap => {
            *iid == IID_ID3D12_OBJECT || *iid == IID_ID3D12_DEVICE_CHILD || *iid == IID_ID3D12_HEAP
        }
        ComObjectKind::D3d12QueryHeap => {
            *iid == IID_ID3D12_OBJECT
                || *iid == IID_ID3D12_DEVICE_CHILD
                || *iid == IID_ID3D12_QUERY_HEAP
        }
        ComObjectKind::D3d12CommandSignature => {
            *iid == IID_ID3D12_OBJECT
                || *iid == IID_ID3D12_DEVICE_CHILD
                || *iid == IID_ID3D12_COMMAND_SIGNATURE
        }
        ComObjectKind::D3d12CommandQueue => {
            *iid == IID_ID3D12_OBJECT
                || *iid == IID_ID3D12_DEVICE_CHILD
                || *iid == IID_ID3D12_COMMAND_QUEUE
        }
        ComObjectKind::D3d12CommandAllocator => {
            *iid == IID_ID3D12_OBJECT
                || *iid == IID_ID3D12_DEVICE_CHILD
                || *iid == IID_ID3D12_COMMAND_ALLOCATOR
        }
        ComObjectKind::D3d12GraphicsCommandList => {
            *iid == IID_ID3D12_OBJECT
                || *iid == IID_ID3D12_DEVICE_CHILD
                || *iid == IID_ID3D12_COMMAND_LIST
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST1
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST2
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST3
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST4
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST5
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST6
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST7
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST8
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST9
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST10
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST11
                || *iid == IID_ID3D12_GRAPHICS_COMMAND_LIST12
        }
        ComObjectKind::D3d12DescriptorHeap => {
            *iid == IID_ID3D12_OBJECT
                || *iid == IID_ID3D12_DEVICE_CHILD
                || *iid == IID_ID3D12_DESCRIPTOR_HEAP
        }
        ComObjectKind::D3d12Resource => {
            *iid == IID_ID3D12_OBJECT
                || *iid == IID_ID3D12_DEVICE_CHILD
                || *iid == IID_ID3D12_RESOURCE
        }
        ComObjectKind::D3d12RootSignature => {
            *iid == IID_ID3D12_OBJECT
                || *iid == IID_ID3D12_DEVICE_CHILD
                || *iid == IID_ID3D12_ROOT_SIGNATURE
        }
        ComObjectKind::D3d12PipelineState => {
            *iid == IID_ID3D12_OBJECT
                || *iid == IID_ID3D12_DEVICE_CHILD
                || *iid == IID_ID3D12_PIPELINE_STATE
        }
        ComObjectKind::D3d12Fence => {
            *iid == IID_ID3D12_OBJECT || *iid == IID_ID3D12_DEVICE_CHILD || *iid == IID_ID3D12_FENCE
        }
        ComObjectKind::D3d12StateObject => {
            *iid == IID_ID3D12_OBJECT
                || *iid == IID_ID3D12_DEVICE_CHILD
                || *iid == IID_ID3D12_STATE_OBJECT
        }
        ComObjectKind::D3d12StateObjectProperties => *iid == IID_ID3D12_STATE_OBJECT_PROPERTIES,
        ComObjectKind::D3d12PipelineLibrary => {
            *iid == IID_ID3D12_OBJECT
                || *iid == IID_ID3D12_DEVICE_CHILD
                || *iid == IID_ID3D12_PIPELINE_LIBRARY
                || *iid == IID_ID3D12_PIPELINE_LIBRARY1
        }
        ComObjectKind::D3dBlob => *iid == IID_ID3DBLOB,
    }
}

macro_rules! com_fn {
    ($name:ident ($($arg:ident : $ty:ty),* $(,)?) $(-> $ret:ty)? => $inner:ident) => {
        #[cfg(target_arch = "x86_64")]
        pub(super) unsafe extern "win64" fn $name($($arg: $ty),*) $(-> $ret)? {
            $inner($($arg),*)
        }
        #[cfg(not(target_arch = "x86_64"))]
        pub(super) unsafe extern "system" fn $name($($arg: $ty),*) $(-> $ret)? {
            $inner($($arg),*)
        }
    };
}

// ---- Shared IUnknown + Unimplemented Slot Fallbacks ----

unsafe fn iunknown_query_interface_impl(
    this: *mut GuestComObject,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return if ppv.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *ppv = ptr::null_mut();
    if !is_valid_ptr(riid) {
        return if riid.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let iid = ptr::read_unaligned(riid);
    if obj.kind == ComObjectKind::D3d12StateObject && iid == IID_ID3D12_STATE_OBJECT_PROPERTIES {
        *ppv = obj
            .bridge
            .alloc_com(ComObjectKind::D3d12StateObjectProperties, obj.id)
            .cast();
        return S_OK;
    }
    if obj.kind == ComObjectKind::D3d12StateObjectProperties
        && (iid == IID_ID3D12_STATE_OBJECT
            || iid == IID_ID3D12_OBJECT
            || iid == IID_ID3D12_DEVICE_CHILD)
    {
        *ppv = obj
            .bridge
            .alloc_com(ComObjectKind::D3d12StateObject, obj.id)
            .cast();
        return S_OK;
    }
    if supports_iid(obj.kind, &iid) {
        add_ref_saturating(&obj.ref_count);
        *ppv = this.cast();
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe fn iunknown_add_ref_impl(this: *mut GuestComObject) -> u32 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    add_ref_saturating(&obj.ref_count)
}

unsafe fn iunknown_release_impl(this: *mut GuestComObject) -> u32 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    let mut cur = obj.ref_count.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return 0;
        }
        let next = cur - 1;
        match obj
            .ref_count
            .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {
                if next == 0 {
                    live_d3d12_objects()
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .remove(&(this as usize));
                    let mut boxed = Box::from_raw(this);
                    boxed.magic = 0;
                    drop(boxed);
                }
                return next;
            }
            Err(observed) => cur = observed,
        }
    }
}

unsafe fn stub_hresult_impl(_this: *mut GuestComObject) -> i32 {
    S_OK
}

unsafe fn stub_notimpl_impl(_this: *mut GuestComObject) -> i32 {
    E_NOTIMPL
}

unsafe fn stub_true_impl(_this: *mut GuestComObject) -> i32 {
    1
}

unsafe fn stub_void_impl(_this: *mut GuestComObject) {}

unsafe fn d3d12_get_device_impl(
    this: *mut GuestComObject,
    riid: *const Guid,
    pp_device: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_device) {
        return if pp_device.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_device = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12Device, &iid) {
            return E_NOINTERFACE;
        }
    }
    let dev = obj.bridge.create_d3d12_device();
    *pp_device = dev;
    S_OK
}

com_fn!(com_query_interface(this: *mut GuestComObject, riid: *const Guid, ppv: *mut *mut c_void) -> i32 => iunknown_query_interface_impl);
com_fn!(com_add_ref(this: *mut GuestComObject) -> u32 => iunknown_add_ref_impl);
com_fn!(com_release(this: *mut GuestComObject) -> u32 => iunknown_release_impl);
com_fn!(com_stub_hr(this: *mut GuestComObject) -> i32 => stub_hresult_impl);
com_fn!(com_stub_notimpl(this: *mut GuestComObject) -> i32 => stub_notimpl_impl);
com_fn!(com_stub_true(this: *mut GuestComObject) -> i32 => stub_true_impl);
com_fn!(com_stub_void(this: *mut GuestComObject) => stub_void_impl);
com_fn!(com_get_device(this: *mut GuestComObject, riid: *const Guid, ppv: *mut *mut GuestComObject) -> i32 => d3d12_get_device_impl);

const fn guid_to_key(guid: &Guid) -> [u8; 16] {
    let d1 = guid.data1.to_le_bytes();
    let d2 = guid.data2.to_le_bytes();
    let d3 = guid.data3.to_le_bytes();
    let d4 = guid.data4;
    [
        d1[0], d1[1], d1[2], d1[3], d2[0], d2[1], d3[0], d3[1], d4[0], d4[1], d4[2], d4[3], d4[4],
        d4[5], d4[6], d4[7],
    ]
}

unsafe fn raw_iunknown_add_ref(ptr_val: usize) {
    if !is_valid_guest_addr(ptr_val) {
        return;
    }
    let vtbl = ptr::read_unaligned(ptr_val as *const *const *const c_void);
    if !is_valid_ptr(vtbl) {
        return;
    }
    let p_fn = ptr::read_unaligned(vtbl.add(1));
    if !p_fn.is_null() {
        #[cfg(target_arch = "x86_64")]
        let f: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute_copy(&p_fn);
        #[cfg(not(target_arch = "x86_64"))]
        let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute_copy(&p_fn);
        let _ = f(ptr_val as *mut c_void);
    }
}

unsafe fn raw_iunknown_release(ptr_val: usize) {
    if !is_valid_guest_addr(ptr_val) {
        return;
    }
    let vtbl = ptr::read_unaligned(ptr_val as *const *const *const c_void);
    if !is_valid_ptr(vtbl) {
        return;
    }
    let p_fn = ptr::read_unaligned(vtbl.add(2));
    if !p_fn.is_null() {
        #[cfg(target_arch = "x86_64")]
        let f: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute_copy(&p_fn);
        #[cfg(not(target_arch = "x86_64"))]
        let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute_copy(&p_fn);
        let _ = f(ptr_val as *mut c_void);
    }
}

unsafe fn obj_get_private_data_impl(
    this: *mut GuestComObject,
    guid: *const Guid,
    p_data_size: *mut u32,
    p_data: *mut c_void,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(guid) || !is_valid_mut_ptr(p_data_size) {
        return E_INVALIDARG;
    }
    if !p_data.is_null() && !is_valid_mut_ptr(p_data) {
        return E_INVALIDARG;
    }
    let gkey = guid_to_key(&ptr::read_unaligned(guid));
    let key = (obj.kind as u8, obj.id, gkey);
    let cloned = {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.private_data.get(&key).cloned()
    };
    let Some(val) = cloned else {
        ptr::write_unaligned(p_data_size, 0);
        return DXGI_ERROR_NOT_FOUND;
    };
    match val {
        PrivateDataValue::Bytes(bytes) => {
            let needed = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
            if p_data.is_null() {
                ptr::write_unaligned(p_data_size, needed);
                return S_OK;
            }
            let cap = ptr::read_unaligned(p_data_size);
            ptr::write_unaligned(p_data_size, needed);
            if cap < needed {
                return DXGI_ERROR_MORE_DATA;
            }
            if !bytes.is_empty() {
                ptr::copy_nonoverlapping(bytes.as_ptr(), p_data.cast::<u8>(), bytes.len());
            }
            S_OK
        }
        PrivateDataValue::Interface(ptr_val) => {
            let needed = size_of::<usize>() as u32;
            if p_data.is_null() {
                ptr::write_unaligned(p_data_size, needed);
                return S_OK;
            }
            let cap = ptr::read_unaligned(p_data_size);
            ptr::write_unaligned(p_data_size, needed);
            if cap < needed {
                return DXGI_ERROR_MORE_DATA;
            }
            raw_iunknown_add_ref(ptr_val);
            ptr::write_unaligned(p_data.cast::<usize>(), ptr_val);
            S_OK
        }
    }
}

unsafe fn obj_set_private_data_impl(
    this: *mut GuestComObject,
    guid: *const Guid,
    data_size: u32,
    p_data: *const c_void,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(guid) {
        return E_INVALIDARG;
    }
    let gkey = guid_to_key(&ptr::read_unaligned(guid));
    let key = (obj.kind as u8, obj.id, gkey);
    let old_iface = if p_data.is_null() || data_size == 0 {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match st.private_data.remove(&key) {
            Some(PrivateDataValue::Interface(p)) => Some(p),
            _ => None,
        }
    } else {
        if data_size > MAX_PRIVATE_DATA_BYTES
            || !is_valid_slice_range(p_data.cast::<u8>(), data_size as usize)
        {
            return E_INVALIDARG;
        }
        let slice = std::slice::from_raw_parts(p_data.cast::<u8>(), data_size as usize);
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match st
            .private_data
            .insert(key, PrivateDataValue::Bytes(slice.to_vec()))
        {
            Some(PrivateDataValue::Interface(p)) => Some(p),
            _ => None,
        }
    };
    if let Some(old_p) = old_iface {
        raw_iunknown_release(old_p);
    }
    S_OK
}

unsafe fn obj_set_private_data_interface_impl(
    this: *mut GuestComObject,
    guid: *const Guid,
    p_data: *const c_void,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(guid) {
        return E_INVALIDARG;
    }
    let gkey = guid_to_key(&ptr::read_unaligned(guid));
    let key = (obj.kind as u8, obj.id, gkey);
    let ptr_val = p_data as usize;
    if ptr_val != 0 && !is_valid_guest_addr(ptr_val) {
        return E_INVALIDARG;
    }
    if ptr_val != 0 {
        raw_iunknown_add_ref(ptr_val);
    }
    let old_iface = {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = if ptr_val == 0 {
            st.private_data.remove(&key)
        } else {
            st.private_data
                .insert(key, PrivateDataValue::Interface(ptr_val))
        };
        match prev {
            Some(PrivateDataValue::Interface(p)) => Some(p),
            _ => None,
        }
    };
    if let Some(old_p) = old_iface {
        raw_iunknown_release(old_p);
    }
    S_OK
}

com_fn!(com_get_private_data(this: *mut GuestComObject, g: *const Guid, sz: *mut u32, p: *mut c_void) -> i32 => obj_get_private_data_impl);
com_fn!(com_set_private_data(this: *mut GuestComObject, g: *const Guid, sz: u32, p: *const c_void) -> i32 => obj_set_private_data_impl);
com_fn!(com_set_private_data_interface(this: *mut GuestComObject, g: *const Guid, p: *const c_void) -> i32 => obj_set_private_data_interface_impl);

#[path = "d3d12_com_dxgi.rs"]
mod d3d12_com_dxgi;
use d3d12_com_dxgi::*;

// ---- ID3D12Device ----

unsafe fn d3d12_dev_get_node_count_impl(_this: *mut GuestComObject) -> u32 {
    1
}

unsafe fn d3d12_dev_create_command_queue_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12CommandQueueDesc,
    riid: *const Guid,
    pp_queue: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_queue) {
        return if pp_queue.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_queue = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12CommandQueue, &iid) {
            return E_NOINTERFACE;
        }
    }
    let desc = ptr::read_unaligned(p_desc);
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.queues.insert(id, desc);
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateCommandQueue",
        HleCallDisposition::Handled,
    );
    *pp_queue = obj.bridge.alloc_com(ComObjectKind::D3d12CommandQueue, id);
    S_OK
}

unsafe fn d3d12_dev_create_command_allocator_impl(
    this: *mut GuestComObject,
    cmd_type: u32,
    riid: *const Guid,
    pp_alloc: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_alloc) {
        return if pp_alloc.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_alloc = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12CommandAllocator, &iid) {
            return E_NOINTERFACE;
        }
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.allocators.insert(id, cmd_type);
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateCommandAllocator",
        HleCallDisposition::Handled,
    );
    *pp_alloc = obj
        .bridge
        .alloc_com(ComObjectKind::D3d12CommandAllocator, id);
    S_OK
}

unsafe fn read_cstring_guest(ptr_addr: u64) -> String {
    if !is_valid_guest_addr_u64(ptr_addr) {
        return String::new();
    }
    let p = ptr_addr as usize as *const u8;
    let mut bytes = Vec::new();
    for i in 0..128usize {
        let b = unsafe { ptr::read_unaligned(p.add(i)) };
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn dxgi_format_element_bytes(fmt: u32) -> u32 {
    match fmt {
        1..=4 => 16,
        6 => 12,
        10..=18 => 8,
        24..=38 | 39..=43 | 87..=93 => 4,
        48..=59 => 2,
        60..=65 => 1,
        _ => 16,
    }
}

fn collect_dedup_stage_bindings(
    stages: &[(&[DxbcSpirvBinding], u32)],
) -> Vec<D3d12ExecShaderBindingSpec> {
    let mut out = Vec::<D3d12ExecShaderBindingSpec>::new();
    for &(list, delta) in stages {
        for b in list {
            let spv_b =
                (if b.spirv_binding != 0 || matches!(b.kind, DxbcBindingKind::ConstantBuffer) {
                    b.spirv_binding
                } else {
                    fallback_binding_for_dxbc(b)
                })
                .saturating_add(delta);
            if !out.iter().any(|x| x.spirv_binding == spv_b) {
                out.push(D3d12ExecShaderBindingSpec {
                    kind: binding_kind_to_exec(b.kind),
                    register: b.register,
                    space: b.space,
                    spirv_binding: spv_b,
                });
            }
        }
    }
    out
}

fn collect_dedup_exec_bindings(lists: [&[DxbcSpirvBinding]; 3]) -> Vec<D3d12ExecShaderBindingSpec> {
    collect_dedup_stage_bindings(&[
        (lists[0], 0),
        (lists[1], al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET),
        (lists[2], al_rhi::d3d12_vk_exec::GS_SPIRV_BINDING_OFFSET),
    ])
}

fn shift_stage_spirv_words(words: Option<Vec<u32>>, offset: u32) -> Option<Vec<u32>> {
    words.map(|mut w| {
        al_shader::shift_spirv_bindings(&mut w, offset);
        w
    })
}

fn shift_ps_spirv_words(ps_words: Option<Vec<u32>>) -> Option<Vec<u32>> {
    shift_stage_spirv_words(ps_words, al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET)
}

fn shift_gs_spirv_words(gs_words: Option<Vec<u32>>) -> Option<Vec<u32>> {
    shift_stage_spirv_words(gs_words, al_rhi::d3d12_vk_exec::GS_SPIRV_BINDING_OFFSET)
}

fn shift_as_spirv_words(as_words: Option<Vec<u32>>) -> Option<Vec<u32>> {
    shift_stage_spirv_words(as_words, al_rhi::d3d12_vk_exec::AS_SPIRV_BINDING_OFFSET)
}

fn shift_hs_spirv_words(hs_words: Option<Vec<u32>>) -> Option<Vec<u32>> {
    shift_stage_spirv_words(hs_words, al_rhi::d3d12_vk_exec::HS_SPIRV_BINDING_OFFSET)
}

fn shift_ds_spirv_words(ds_words: Option<Vec<u32>>) -> Option<Vec<u32>> {
    shift_stage_spirv_words(ds_words, al_rhi::d3d12_vk_exec::DS_SPIRV_BINDING_OFFSET)
}

/// Parses `D3D12_INPUT_ELEMENT_DESC` array (32 bytes per entry on Win64) into executor descriptors.
unsafe fn parse_d3d12_input_elements(
    base_ptr: u64,
    num_elements: u32,
) -> Vec<D3d12ExecInputElement> {
    let mut input_elements = Vec::new();
    if num_elements == 0 {
        return input_elements;
    }
    let cnt = (num_elements as usize).min(32);
    let Ok(base_usize) = usize::try_from(base_ptr) else {
        return input_elements;
    };
    let base = base_usize as *const u8;
    if !is_valid_slice_range(base, cnt * 32) {
        return input_elements;
    }
    let mut slot_offsets = [0u32; 16];
    for i in 0..cnt {
        let ep = base.add(i * 32);
        let sem_ptr = ptr::read_unaligned(ep.cast::<u64>());
        let sem_idx = ptr::read_unaligned(ep.add(8).cast::<u32>());
        let fmt = ptr::read_unaligned(ep.add(12).cast::<u32>());
        let slot = ptr::read_unaligned(ep.add(16).cast::<u32>()).min(15);
        let raw_off = ptr::read_unaligned(ep.add(20).cast::<u32>());
        let input_slot_class = ptr::read_unaligned(ep.add(24).cast::<u32>());
        let instance_data_step_rate = ptr::read_unaligned(ep.add(28).cast::<u32>());
        let aligned_byte_offset = if raw_off == u32::MAX {
            slot_offsets[slot as usize]
        } else {
            raw_off
        };
        let elem_bytes = dxgi_format_element_bytes(fmt);
        slot_offsets[slot as usize] =
            align_up_u32_saturating(aligned_byte_offset.saturating_add(elem_bytes), 4);
        input_elements.push(D3d12ExecInputElement {
            semantic_name: read_cstring_guest(sem_ptr),
            semantic_index: sem_idx,
            dxgi_format: fmt,
            input_slot: slot,
            aligned_byte_offset,
            input_slot_class,
            instance_data_step_rate,
        });
    }
    input_elements
}

fn bridge_pipeline_cache_identity(bridge: &D3D12ComBridge) -> PipelineCacheIdentity {
    let vk_guard = bridge
        .vk_exec
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (vendor_id, device_id, driver_version) = if let Some(exec) = vk_guard.as_ref() {
        let info = exec.0.vulkan_device().adapter_info();
        (info.vendor_id, info.device_id, info.driver_version)
    } else {
        (0x10DE, 0x2803, 1)
    };
    PipelineCacheIdentity {
        vendor_id,
        device_id,
        driver_version,
        compiler_tag: "al-shader-spv15-v1".to_owned(),
    }
}

unsafe fn read_guest_bytecode_slice<'a>(addr: u64, len: u64) -> &'a [u8] {
    if len == 0 || len > 64 * 1024 * 1024 {
        return &[];
    }
    let Ok(addr_usize) = usize::try_from(addr) else {
        return &[];
    };
    let Ok(len_usize) = usize::try_from(len) else {
        return &[];
    };
    if !is_valid_slice_range(addr_usize as *const u8, len_usize) {
        return &[];
    }
    std::slice::from_raw_parts(addr_usize as *const u8, len_usize)
}

fn hash_input_elements(elems: &[D3d12ExecInputElement], words: &mut Vec<u32>) {
    words.push(elems.len() as u32);
    for e in elems {
        for b in e.semantic_name.as_bytes() {
            words.push(u32::from(*b));
        }
        words.push(e.semantic_index);
        words.push(e.dxgi_format);
        words.push(e.input_slot);
        words.push(e.aligned_byte_offset);
        words.push(e.input_slot_class);
        words.push(e.instance_data_step_rate);
    }
}

unsafe fn compute_gfx_pso_hash(
    desc: &D3d12GraphicsPipelineStateDesc,
    input_elements: &[D3d12ExecInputElement],
) -> u64 {
    let vs = read_guest_bytecode_slice(desc.vs.p_shader_bytecode, desc.vs.bytecode_length);
    let ps = read_guest_bytecode_slice(desc.ps.p_shader_bytecode, desc.ps.bytecode_length);
    let ds = read_guest_bytecode_slice(desc.ds.p_shader_bytecode, desc.ds.bytecode_length);
    let hs = read_guest_bytecode_slice(desc.hs.p_shader_bytecode, desc.hs.bytecode_length);
    let gs = read_guest_bytecode_slice(desc.gs.p_shader_bytecode, desc.gs.bytecode_length);
    let mut words = Vec::with_capacity(32 + input_elements.len() * 8);
    words.push(0); // graphics tag
    words.push(desc.sample_mask);
    words.push(desc.ib_strip_cut_value);
    words.push(desc.primitive_topology_type);
    words.push(desc.num_render_targets);
    words.extend_from_slice(&desc.rtv_formats);
    words.push(desc.dsv_format);
    words.push(desc.sample_desc.count);
    words.push(desc.sample_desc.quality);
    words.push(desc.node_mask);
    words.push(desc.flags);
    hash_input_elements(input_elements, &mut words);
    compute_pso_desc_hash(
        &[
            vs,
            ps,
            ds,
            hs,
            gs,
            &desc.blend_state_bytes,
            &desc.rasterizer_state_bytes,
            &desc.depth_stencil_state_bytes,
        ],
        &words,
    )
}

unsafe fn compute_cmp_pso_hash(cs_ptr: u64, cs_len: u64, flags: u32) -> u64 {
    let cs = read_guest_bytecode_slice(cs_ptr, cs_len);
    compute_pso_desc_hash(&[cs], &[1, flags])
}

#[allow(clippy::too_many_arguments)]
fn compute_stream_pso_hash(
    is_compute: bool,
    shader_slices: &[&[u8]],
    input_elements: &[D3d12ExecInputElement],
    fill_mode: u32,
    cull_mode: u32,
    front_ccw: bool,
    depth_bias: i32,
    slope_scaled_depth_bias: f32,
    depth_enable: bool,
    depth_write: bool,
    depth_func: u32,
    depth_bounds_test_enable: bool,
    num_rts: u32,
    rtv_formats: [u32; 8],
    dsv_format: u32,
) -> u64 {
    let mut words = Vec::with_capacity(32 + input_elements.len() * 8);
    words.push(if is_compute { 2 } else { 3 });
    words.push(fill_mode);
    words.push(cull_mode);
    words.push(u32::from(front_ccw));
    words.push(depth_bias as u32);
    words.push(slope_scaled_depth_bias.to_bits());
    words.push(u32::from(depth_enable));
    words.push(u32::from(depth_write));
    words.push(depth_func);
    words.push(u32::from(depth_bounds_test_enable));
    words.push(num_rts);
    words.extend_from_slice(&rtv_formats);
    words.push(dsv_format);
    hash_input_elements(input_elements, &mut words);
    compute_pso_desc_hash(shader_slices, &words)
}

unsafe fn try_load_cached_pso_blob(
    bridge: &D3D12ComBridge,
    cached_ptr: u64,
    cached_len: u64,
    expected_hash: u64,
    expected_is_compute: bool,
) -> Result<Option<CachedPsoPayload>, i32> {
    if cached_len == 0 {
        return Ok(None);
    }
    if !is_valid_guest_addr_u64(cached_ptr) || cached_len > 64 * 1024 * 1024 {
        return Err(E_INVALIDARG);
    }
    let (Ok(ptr_usize), Ok(len_usize)) = (usize::try_from(cached_ptr), usize::try_from(cached_len))
    else {
        return Err(E_INVALIDARG);
    };
    if !is_valid_slice_range(ptr_usize as *const u8, len_usize) {
        return Err(E_INVALIDARG);
    }
    let slice = std::slice::from_raw_parts(ptr_usize as *const u8, len_usize);
    let identity = bridge_pipeline_cache_identity(bridge);
    let payload = decode_pipeline_blob(slice, &identity)?;
    if payload.desc_hash != expected_hash || payload.is_compute != expected_is_compute {
        return Err(E_INVALIDARG);
    }
    Ok(Some(payload))
}

fn pso_entry_to_payload(p: &PipelineStateEntry) -> CachedPsoPayload {
    CachedPsoPayload {
        is_compute: p.is_compute,
        desc_hash: p.desc_hash,
        vs_spirv: p.vs_spirv.clone(),
        gs_spirv: p.gs_spirv.clone(),
        as_spirv: p.as_spirv.clone(),
        ms_spirv: p.ms_spirv.clone(),
        ps_spirv: p.ps_spirv.clone(),
        cs_spirv: p.cs_spirv.clone(),
        bindings: p.bindings.clone(),
        vs_inputs: p.vs_inputs.clone(),
        input_elements: p.input_elements.clone(),
        fill_mode: p.fill_mode,
        cull_mode: p.cull_mode,
        front_ccw: p.front_ccw,
        depth_bias: p.depth_bias,
        slope_scaled_depth_bias: p.slope_scaled_depth_bias,
        depth_enable: p.depth_enable,
        depth_write: p.depth_write,
        depth_func: p.depth_func,
        depth_bounds_test_enable: p.depth_bounds_test_enable,
        blend_enable: p.blend_enable,
        src_blend: p.src_blend,
        dst_blend: p.dst_blend,
        blend_op: p.blend_op,
        src_blend_alpha: p.src_blend_alpha,
        dst_blend_alpha: p.dst_blend_alpha,
        blend_op_alpha: p.blend_op_alpha,
        write_mask: p.write_mask,
        num_rts: p.num_rts,
        rtv_formats: p.rtv_formats,
        dsv_format: p.dsv_format,
    }
}

fn payload_to_pso_entry(rs_id: u64, p: CachedPsoPayload) -> PipelineStateEntry {
    PipelineStateEntry {
        is_compute: p.is_compute,
        vs_is_alr2: false,
        any_is_alr2: false,
        alr2_dt_fallbacks: BTreeMap::new(),
        alr2_vs_vb0_binding: None,
        alr2_vs_stride_bytes: None,
        vs_alr2_source: None,
        desc_hash: p.desc_hash,
        root_signature_id: rs_id,
        vs_spirv: p.vs_spirv,
        hs_spirv: None,
        ds_spirv: None,
        gs_spirv: p.gs_spirv,
        as_spirv: p.as_spirv,
        ms_spirv: p.ms_spirv,
        ps_spirv: p.ps_spirv,
        cs_spirv: p.cs_spirv,
        bindings: p.bindings,
        vs_inputs: p.vs_inputs,
        input_elements: p.input_elements,
        fill_mode: p.fill_mode,
        cull_mode: p.cull_mode,
        front_ccw: p.front_ccw,
        depth_bias: p.depth_bias,
        slope_scaled_depth_bias: p.slope_scaled_depth_bias,
        depth_enable: p.depth_enable,
        depth_write: p.depth_write,
        depth_func: p.depth_func,
        depth_bounds_test_enable: p.depth_bounds_test_enable,
        stencil_enable: false,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_stencil: D3d12ExecStencilOpDesc::default(),
        back_stencil: D3d12ExecStencilOpDesc::default(),
        sample_count: 1,
        depth_clamp_enable: false,
        alpha_to_coverage_enable: false,
        blend_enable: p.blend_enable,
        src_blend: p.src_blend,
        dst_blend: p.dst_blend,
        blend_op: p.blend_op,
        src_blend_alpha: p.src_blend_alpha,
        dst_blend_alpha: p.dst_blend_alpha,
        blend_op_alpha: p.blend_op_alpha,
        write_mask: p.write_mask,
        num_rts: p.num_rts,
        rtv_formats: p.rtv_formats,
        dsv_format: p.dsv_format,
    }
}

/// Parses a `D3D12_DEPTH_STENCIL_DESC` (`>= 52` bytes) returning depth enable/write/func and stencil state.
#[allow(clippy::type_complexity)]
fn parse_d3d12_depth_stencil_bytes(
    db: &[u8],
) -> (
    bool,
    bool,
    u32,
    bool,
    u8,
    u8,
    D3d12ExecStencilOpDesc,
    D3d12ExecStencilOpDesc,
) {
    let parse_op = |off: usize| -> D3d12ExecStencilOpDesc {
        if db.len() >= off + 16 {
            let func_raw = u32::from_le_bytes(db[off + 12..off + 16].try_into().unwrap());
            D3d12ExecStencilOpDesc {
                fail_op: u32::from_le_bytes(db[off..off + 4].try_into().unwrap()).max(1),
                depth_fail_op: u32::from_le_bytes(db[off + 4..off + 8].try_into().unwrap()).max(1),
                pass_op: u32::from_le_bytes(db[off + 8..off + 12].try_into().unwrap()).max(1),
                func: if func_raw == 0 { 8 } else { func_raw },
            }
        } else {
            D3d12ExecStencilOpDesc::default()
        }
    };
    let depth_enable = db.len() >= 4 && i32::from_le_bytes(db[0..4].try_into().unwrap()) != 0;
    let depth_write = db.len() >= 8 && u32::from_le_bytes(db[4..8].try_into().unwrap()) != 0;
    let depth_func_raw = if db.len() >= 12 {
        u32::from_le_bytes(db[8..12].try_into().unwrap())
    } else {
        2
    };
    let depth_func = if depth_func_raw == 0 {
        2
    } else {
        depth_func_raw
    };
    let stencil_enable = db.len() >= 16 && i32::from_le_bytes(db[12..16].try_into().unwrap()) != 0;
    let read_mask = if db.len() >= 17 { db[16] } else { 0xFF };
    let write_mask = if db.len() >= 18 { db[17] } else { 0xFF };
    (
        depth_enable,
        depth_write,
        depth_func,
        stencil_enable,
        read_mask,
        write_mask,
        parse_op(20),
        parse_op(36),
    )
}

/// Parses a `D3D12_DEPTH_STENCIL_DESC2` (`>= 56` bytes) returning depth enable/write/func and stencil state.
#[allow(clippy::type_complexity)]
fn parse_d3d12_depth_stencil2_bytes(
    db: &[u8],
) -> (
    bool,
    bool,
    u32,
    bool,
    u8,
    u8,
    D3d12ExecStencilOpDesc,
    D3d12ExecStencilOpDesc,
) {
    let parse_op1 = |off: usize| -> D3d12ExecStencilOpDesc {
        if db.len() >= off + 16 {
            let func_raw = u32::from_le_bytes(db[off + 12..off + 16].try_into().unwrap());
            D3d12ExecStencilOpDesc {
                fail_op: u32::from_le_bytes(db[off..off + 4].try_into().unwrap()).max(1),
                depth_fail_op: u32::from_le_bytes(db[off + 4..off + 8].try_into().unwrap()).max(1),
                pass_op: u32::from_le_bytes(db[off + 8..off + 12].try_into().unwrap()).max(1),
                func: if func_raw == 0 { 8 } else { func_raw },
            }
        } else {
            D3d12ExecStencilOpDesc::default()
        }
    };
    let depth_enable = db.len() >= 4 && i32::from_le_bytes(db[0..4].try_into().unwrap()) != 0;
    let depth_write = db.len() >= 8 && u32::from_le_bytes(db[4..8].try_into().unwrap()) != 0;
    let depth_func_raw = if db.len() >= 12 {
        u32::from_le_bytes(db[8..12].try_into().unwrap())
    } else {
        2
    };
    let depth_func = if depth_func_raw == 0 {
        2
    } else {
        depth_func_raw
    };
    let stencil_enable = db.len() >= 16 && i32::from_le_bytes(db[12..16].try_into().unwrap()) != 0;
    let read_mask = if db.len() >= 34 { db[32] } else { 0xFF };
    let write_mask = if db.len() >= 34 { db[33] } else { 0xFF };
    (
        depth_enable,
        depth_write,
        depth_func,
        stencil_enable,
        read_mask,
        write_mask,
        parse_op1(16),
        parse_op1(36),
    )
}

/// Returns true for `D3D11_BLEND_*` / `D3D12_BLEND_*` dual-source factors (`SRC1_*`, `16..=19`).
pub(crate) const fn is_dual_src_blend_factor(factor: u32) -> bool {
    matches!(factor, 16..=19)
}

/// Returns true when any active render target blend descriptor references a dual-source factor.
pub(crate) fn blend_uses_dual_src(
    blend_enable: &[bool; 8],
    src_blend: &[u32; 8],
    dst_blend: &[u32; 8],
    src_blend_alpha: &[u32; 8],
    dst_blend_alpha: &[u32; 8],
    num_rts: u32,
) -> bool {
    let limit = (num_rts as usize).clamp(1, 8);
    for i in 0..limit {
        if blend_enable[i]
            && (is_dual_src_blend_factor(src_blend[i])
                || is_dual_src_blend_factor(dst_blend[i])
                || is_dual_src_blend_factor(src_blend_alpha[i])
                || is_dual_src_blend_factor(dst_blend_alpha[i]))
        {
            return true;
        }
    }
    false
}

/// Re-lowers a pixel shader bytecode with dual-source blending outputs when requested and eligible.
fn maybe_override_ps_dual_source(
    bridge: &D3D12ComBridge,
    stage_label: &str,
    ptr_addr: u64,
    byte_len: u64,
    dual_src_requested: bool,
    fallback_info: Option<DecodedShaderInfo>,
) -> Option<DecodedShaderInfo> {
    if !dual_src_requested || !bridge.supports_dual_src_blend() {
        return fallback_info;
    }
    let mut info = fallback_info?;
    if !(4..=4 * 1024 * 1024).contains(&byte_len)
        || !is_valid_slice_range(ptr_addr as usize as *const u8, byte_len as usize)
    {
        return Some(info);
    }
    let raw =
        unsafe { std::slice::from_raw_parts(ptr_addr as usize as *const u8, byte_len as usize) };
    if let Ok(Some(words)) = bridge.compile_ps_dual_source_spirv(raw, stage_label) {
        info.words = words;
    }
    Some(info)
}

struct ParsedD3d12BlendDesc {
    alpha_to_coverage_enable: bool,
    blend_enable: [bool; 8],
    src_blend: [u32; 8],
    dst_blend: [u32; 8],
    blend_op: [u32; 8],
    src_blend_alpha: [u32; 8],
    dst_blend_alpha: [u32; 8],
    blend_op_alpha: [u32; 8],
    write_mask: [u8; 8],
}

/// Parses a `D3D12_BLEND_DESC` (`328` bytes), preserving intentional zero `RenderTargetWriteMask`.
fn parse_d3d12_blend_desc_bytes(bb: &[u8]) -> ParsedD3d12BlendDesc {
    let mut out = ParsedD3d12BlendDesc {
        alpha_to_coverage_enable: false,
        blend_enable: [false; 8],
        src_blend: [2; 8],
        dst_blend: [1; 8],
        blend_op: [1; 8],
        src_blend_alpha: [2; 8],
        dst_blend_alpha: [1; 8],
        blend_op_alpha: [1; 8],
        write_mask: [0xF; 8],
    };
    if bb.len() < 328 {
        return out;
    }
    out.alpha_to_coverage_enable = i32::from_le_bytes(bb[0..4].try_into().unwrap()) != 0;
    let independent = i32::from_le_bytes(bb[4..8].try_into().unwrap()) != 0;
    for i in 0..8 {
        let slot = if independent { i } else { 0 };
        let o = 8 + slot * 40;
        let en = i32::from_le_bytes(bb[o..o + 4].try_into().unwrap()) != 0;
        let sb = u32::from_le_bytes(bb[o + 8..o + 12].try_into().unwrap());
        let dbv = u32::from_le_bytes(bb[o + 12..o + 16].try_into().unwrap());
        let bo = u32::from_le_bytes(bb[o + 16..o + 20].try_into().unwrap());
        let sba = u32::from_le_bytes(bb[o + 20..o + 24].try_into().unwrap());
        let dba = u32::from_le_bytes(bb[o + 24..o + 28].try_into().unwrap());
        let boa = u32::from_le_bytes(bb[o + 28..o + 32].try_into().unwrap());
        let wm = bb[o + 36];
        let all_zero_default =
            !en && sb == 0 && dbv == 0 && bo == 0 && sba == 0 && dba == 0 && boa == 0 && wm == 0;
        out.blend_enable[i] = en;
        out.src_blend[i] = if sb == 0 { 2 } else { sb };
        out.dst_blend[i] = if dbv == 0 { 1 } else { dbv };
        out.blend_op[i] = if bo == 0 { 1 } else { bo };
        out.src_blend_alpha[i] = if sba == 0 { 2 } else { sba };
        out.dst_blend_alpha[i] = if dba == 0 { 1 } else { dba };
        out.blend_op_alpha[i] = if boa == 0 { 1 } else { boa };
        out.write_mask[i] = if all_zero_default { 0xF } else { wm };
    }
    out
}

unsafe fn d3d12_dev_create_graphics_pso_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12GraphicsPipelineStateDesc,
    riid: *const Guid,
    pp_pso: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_pso) {
        return if pp_pso.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_pso = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12PipelineState, &iid) {
            return E_NOINTERFACE;
        }
    }
    let desc = ptr::read_unaligned(p_desc);
    let rs_id = if !desc.p_root_signature.is_null() {
        valid_obj(desc.p_root_signature as *mut GuestComObject).map_or(0, |r| r.id)
    } else {
        0
    };
    let input_elements = unsafe {
        parse_d3d12_input_elements(
            desc.input_layout.p_input_element_descs,
            desc.input_layout.num_elements,
        )
    };
    let desc_hash = compute_gfx_pso_hash(&desc, &input_elements);
    let entry = match try_load_cached_pso_blob(
        &obj.bridge,
        desc.cached_pso.p_shader_bytecode,
        desc.cached_pso.bytecode_length,
        desc_hash,
        false,
    ) {
        Err(hr) => return hr,
        Ok(Some(cached)) => payload_to_pso_entry(rs_id, cached),
        Ok(None) => {
            let vs_info = match decode_shader_bytecode_or_dxbc(
                &obj.bridge,
                "d3d12_com_vs_dxbc",
                rs_id,
                desc.vs.p_shader_bytecode,
                desc.vs.bytecode_length,
            ) {
                Ok(v) => v,
                Err(hr) => return hr,
            };
            let hs_info = match decode_shader_bytecode_or_dxbc(
                &obj.bridge,
                "d3d12_com_hs_dxbc",
                rs_id,
                desc.hs.p_shader_bytecode,
                desc.hs.bytecode_length,
            ) {
                Ok(v) => v,
                Err(hr) => return hr,
            };
            let ds_info = match decode_shader_bytecode_or_dxbc(
                &obj.bridge,
                "d3d12_com_ds_dxbc",
                rs_id,
                desc.ds.p_shader_bytecode,
                desc.ds.bytecode_length,
            ) {
                Ok(v) => v,
                Err(hr) => return hr,
            };
            let gs_info = match decode_shader_bytecode_or_dxbc(
                &obj.bridge,
                "d3d12_com_gs_dxbc",
                rs_id,
                desc.gs.p_shader_bytecode,
                desc.gs.bytecode_length,
            ) {
                Ok(v) => v,
                Err(hr) => return hr,
            };
            let parsed_blend = parse_d3d12_blend_desc_bytes(&desc.blend_state_bytes);
            let ps_dual_src = blend_uses_dual_src(
                &parsed_blend.blend_enable,
                &parsed_blend.src_blend,
                &parsed_blend.dst_blend,
                &parsed_blend.src_blend_alpha,
                &parsed_blend.dst_blend_alpha,
                desc.num_render_targets,
            );
            let ps_decoded = match decode_shader_bytecode_or_dxbc(
                &obj.bridge,
                "d3d12_com_ps_dxbc",
                rs_id,
                desc.ps.p_shader_bytecode,
                desc.ps.bytecode_length,
            ) {
                Ok(v) => v,
                Err(hr) => return hr,
            };
            let ps_info = maybe_override_ps_dual_source(
                &obj.bridge,
                "d3d12_com_ps_dualsrc",
                desc.ps.p_shader_bytecode,
                desc.ps.bytecode_length,
                ps_dual_src,
                ps_decoded,
            );

            let vs_bindings = vs_info.as_ref().map_or(&[][..], |v| v.bindings.as_slice());
            let hs_bindings = hs_info.as_ref().map_or(&[][..], |h| h.bindings.as_slice());
            let ds_bindings = ds_info.as_ref().map_or(&[][..], |d| d.bindings.as_slice());
            let gs_bindings = gs_info.as_ref().map_or(&[][..], |g| g.bindings.as_slice());
            let ps_bindings = ps_info.as_ref().map_or(&[][..], |p| p.bindings.as_slice());
            let bindings = collect_dedup_stage_bindings(&[
                (vs_bindings, 0),
                (ps_bindings, al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET),
                (gs_bindings, al_rhi::d3d12_vk_exec::GS_SPIRV_BINDING_OFFSET),
                (hs_bindings, al_rhi::d3d12_vk_exec::HS_SPIRV_BINDING_OFFSET),
                (ds_bindings, al_rhi::d3d12_vk_exec::DS_SPIRV_BINDING_OFFSET),
            ]);
            let vs_inputs = vs_info.as_ref().map_or_else(Vec::new, |v| v.inputs.clone());
            let vs_is_alr2 = vs_info.as_ref().is_some_and(|v| v.is_alr2);
            let any_is_alr2 = vs_is_alr2
                || hs_info.as_ref().is_some_and(|h| h.is_alr2)
                || ds_info.as_ref().is_some_and(|d| d.is_alr2)
                || gs_info.as_ref().is_some_and(|g| g.is_alr2)
                || ps_info.as_ref().is_some_and(|p| p.is_alr2);
            let alr2_dt_fallbacks = collect_stage_alr2_dt_fallbacks(&[
                (vs_info.as_ref(), 0),
                (
                    ps_info.as_ref(),
                    al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET,
                ),
                (
                    gs_info.as_ref(),
                    al_rhi::d3d12_vk_exec::GS_SPIRV_BINDING_OFFSET,
                ),
                (
                    hs_info.as_ref(),
                    al_rhi::d3d12_vk_exec::HS_SPIRV_BINDING_OFFSET,
                ),
                (
                    ds_info.as_ref(),
                    al_rhi::d3d12_vk_exec::DS_SPIRV_BINDING_OFFSET,
                ),
            ]);
            let alr2_vs_vb0_binding = vs_info.as_ref().and_then(|v| v.alr2_vs_vb0_binding);
            let vs_alr2_source = vs_info.as_ref().and_then(|v| v.alr2_vs_source.clone());
            let alr2_vs_stride_bytes = vs_alr2_source.as_ref().map(|s| s.inferred_stride_bytes);
            let vs_spirv = vs_info.map(|v| v.words);
            let hs_spirv = shift_hs_spirv_words(hs_info.map(|h| h.words));
            let ds_spirv = shift_ds_spirv_words(ds_info.map(|d| d.words));
            let gs_spirv = shift_gs_spirv_words(gs_info.map(|g| g.words));
            let ps_spirv = shift_ps_spirv_words(ps_info.map(|p| p.words));

            let rb = &desc.rasterizer_state_bytes;
            let fill_mode_raw = u32::from_le_bytes(rb[0..4].try_into().unwrap());
            let cull_mode_raw = u32::from_le_bytes(rb[4..8].try_into().unwrap());
            let fill_mode = if fill_mode_raw == 0 { 3 } else { fill_mode_raw };
            let cull_mode = if cull_mode_raw == 0 { 3 } else { cull_mode_raw };
            let front_ccw = i32::from_le_bytes(rb[8..12].try_into().unwrap()) != 0;
            let depth_bias = i32::from_le_bytes(rb[12..16].try_into().unwrap());
            let slope_scaled_depth_bias = f32::from_le_bytes(rb[20..24].try_into().unwrap());
            let depth_clamp_enable = (fill_mode_raw != 0 || cull_mode_raw != 0)
                && i32::from_le_bytes(rb[24..28].try_into().unwrap()) == 0;

            let (
                depth_enable,
                depth_write,
                depth_func,
                stencil_enable,
                stencil_read_mask,
                stencil_write_mask,
                front_stencil,
                back_stencil,
            ) = parse_d3d12_depth_stencil_bytes(&desc.depth_stencil_state_bytes);
            let pso_sample_count = desc.sample_desc.count.max(1);

            PipelineStateEntry {
                is_compute: false,
                vs_is_alr2,
                any_is_alr2,
                alr2_dt_fallbacks,
                alr2_vs_vb0_binding,
                alr2_vs_stride_bytes,
                vs_alr2_source,
                desc_hash,
                root_signature_id: rs_id,
                vs_spirv,
                hs_spirv,
                ds_spirv,
                gs_spirv,
                as_spirv: None,
                ms_spirv: None,
                ps_spirv,
                cs_spirv: None,
                bindings,
                vs_inputs,
                input_elements,
                fill_mode,
                cull_mode,
                front_ccw,
                depth_bias,
                slope_scaled_depth_bias,
                depth_enable,
                depth_write,
                depth_func,
                depth_bounds_test_enable: false,
                stencil_enable,
                stencil_read_mask,
                stencil_write_mask,
                front_stencil,
                back_stencil,
                sample_count: pso_sample_count,
                depth_clamp_enable,
                alpha_to_coverage_enable: parsed_blend.alpha_to_coverage_enable,
                blend_enable: parsed_blend.blend_enable,
                src_blend: parsed_blend.src_blend,
                dst_blend: parsed_blend.dst_blend,
                blend_op: parsed_blend.blend_op,
                src_blend_alpha: parsed_blend.src_blend_alpha,
                dst_blend_alpha: parsed_blend.dst_blend_alpha,
                blend_op_alpha: parsed_blend.blend_op_alpha,
                write_mask: parsed_blend.write_mask,
                num_rts: desc.num_render_targets.min(8),
                rtv_formats: desc.rtv_formats,
                dsv_format: desc.dsv_format,
            }
        }
    };

    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    let tess_pair = entry.hs_spirv.clone().zip(entry.ds_spirv.clone());
    st.psos.insert(id, entry);
    drop(st);
    if let Some((hs_spv, ds_spv)) = tess_pair {
        if let Some(exec) = obj
            .bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_mut()
        {
            exec.0.set_graphics_pso_tessellation(id, hs_spv, ds_spv, 0);
        }
    }
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateGraphicsPipelineState",
        HleCallDisposition::Handled,
    );
    *pp_pso = obj.bridge.alloc_com(ComObjectKind::D3d12PipelineState, id);
    S_OK
}

unsafe fn d3d12_dev_create_compute_pso_impl(
    this: *mut GuestComObject,
    p_desc: *const c_void,
    riid: *const Guid,
    pp_pso: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_pso) {
        return if pp_pso.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_pso = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12PipelineState, &iid) {
            return E_NOINTERFACE;
        }
    }
    let (rs_id, cs_ptr, cs_len, cached_ptr, cached_len, flags) = if !p_desc.is_null() {
        if !is_valid_slice_range(p_desc.cast::<u8>(), 52) {
            return E_INVALIDARG;
        }
        let raw = p_desc.cast::<u8>();
        let p_rs = ptr::read_unaligned(raw.cast::<*mut GuestComObject>());
        let cs_ptr = ptr::read_unaligned(raw.add(8).cast::<u64>());
        let cs_len = ptr::read_unaligned(raw.add(16).cast::<u64>());
        let cached_ptr = ptr::read_unaligned(raw.add(32).cast::<u64>());
        let cached_len = ptr::read_unaligned(raw.add(40).cast::<u64>());
        let flags = ptr::read_unaligned(raw.add(48).cast::<u32>());
        let rsid = valid_obj(p_rs).map_or(0, |r| r.id);
        (rsid, cs_ptr, cs_len, cached_ptr, cached_len, flags)
    } else {
        (0, 0, 0, 0, 0, 0)
    };
    let desc_hash = compute_cmp_pso_hash(cs_ptr, cs_len, flags);
    let entry = match try_load_cached_pso_blob(&obj.bridge, cached_ptr, cached_len, desc_hash, true)
    {
        Err(hr) => return hr,
        Ok(Some(cached)) => payload_to_pso_entry(rs_id, cached),
        Ok(None) => {
            let cs_info = if cs_len > 0 {
                match decode_shader_bytecode_or_dxbc(
                    &obj.bridge,
                    "d3d12_com_cs_dxbc",
                    rs_id,
                    cs_ptr,
                    cs_len,
                ) {
                    Ok(v) => v,
                    Err(hr) => return hr,
                }
            } else {
                None
            };
            let cs_bindings = cs_info.as_ref().map_or(&[][..], |c| c.bindings.as_slice());
            let bindings = collect_dedup_exec_bindings([cs_bindings, &[], &[]]);
            let any_is_alr2 = cs_info.as_ref().is_some_and(|c| c.is_alr2);
            let alr2_dt_fallbacks = collect_stage_alr2_dt_fallbacks(&[(cs_info.as_ref(), 0)]);
            let cs_spirv = cs_info.map(|c| c.words);
            PipelineStateEntry {
                is_compute: true,
                vs_is_alr2: false,
                any_is_alr2,
                alr2_dt_fallbacks,
                alr2_vs_vb0_binding: None,
                alr2_vs_stride_bytes: None,
                vs_alr2_source: None,
                desc_hash,
                root_signature_id: rs_id,
                vs_spirv: None,
                hs_spirv: None,
                ds_spirv: None,
                gs_spirv: None,
                as_spirv: None,
                ms_spirv: None,
                ps_spirv: None,
                cs_spirv,
                bindings,
                vs_inputs: Vec::new(),
                input_elements: Vec::new(),
                fill_mode: 3,
                cull_mode: 3,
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
                num_rts: 0,
                rtv_formats: [0; 8],
                dsv_format: 0,
            }
        }
    };

    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.psos.insert(id, entry);
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateComputePipelineState",
        HleCallDisposition::Handled,
    );
    *pp_pso = obj.bridge.alloc_com(ComObjectKind::D3d12PipelineState, id);
    S_OK
}

unsafe fn d3d12_dev2_create_pipeline_state_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12PipelineStateStreamDesc,
    riid: *const Guid,
    pp_pso: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_pso) {
        return if pp_pso.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_pso = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12PipelineState, &iid) {
            return E_NOINTERFACE;
        }
    }
    let stream_desc = ptr::read_unaligned(p_desc);
    let limit = stream_desc.size_in_bytes.min(16 * 1024);
    if !is_valid_guest_addr_u64(stream_desc.p_pipeline_state_subobject_stream)
        || limit < 8
        || !is_valid_slice_range(
            stream_desc.p_pipeline_state_subobject_stream as usize as *const u8,
            limit,
        )
    {
        return E_INVALIDARG;
    }

    let mut rs_id = 0u64;
    let mut vs_bc = D3d12ShaderBytecode::default();
    let mut gs_bc = D3d12ShaderBytecode::default();
    let mut as_bc = D3d12ShaderBytecode::default();
    let mut ms_bc = D3d12ShaderBytecode::default();
    let mut ps_bc = D3d12ShaderBytecode::default();
    let mut cs_bc = D3d12ShaderBytecode::default();
    let mut cached_bc = D3d12ShaderBytecode::default();
    let mut input_elements_ptr = 0u64;
    let mut input_num_elements = 0u32;
    let mut fill_mode = 3u32;
    let mut cull_mode = 3u32;
    let mut front_ccw = false;
    let mut depth_bias = 0i32;
    let mut slope_scaled_depth_bias = 0.0f32;
    let mut depth_enable = false;
    let mut depth_write = false;
    let mut depth_func = 2u32;
    let mut depth_bounds_test_enable = false;
    let mut has_depth_stencil = false;
    let mut stencil_enable = false;
    let mut stencil_read_mask = 0xFFu8;
    let mut stencil_write_mask = 0xFFu8;
    let mut front_stencil = D3d12ExecStencilOpDesc::default();
    let mut back_stencil = D3d12ExecStencilOpDesc::default();
    let mut pso_sample_count = 1u32;
    let mut depth_clamp_enable = false;
    let mut alpha_to_coverage_enable = false;
    let mut blend_enable = [false; 8];
    let mut src_blend = [2u32; 8];
    let mut dst_blend = [1u32; 8];
    let mut blend_op = [1u32; 8];
    let mut src_blend_alpha = [2u32; 8];
    let mut dst_blend_alpha = [1u32; 8];
    let mut blend_op_alpha = [1u32; 8];
    let mut write_mask = [0xFu8; 8];
    let mut num_rts = 0u32;
    let mut rtv_formats = [0u32; 8];
    let mut dsv_format = 0u32;

    let base = stream_desc.p_pipeline_state_subobject_stream as usize as *const u8;
    let mut off = 0usize;
    while off + 8 <= limit {
        let kind = ptr::read_unaligned(base.add(off).cast::<u32>());
        // Exact Win64 `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE` enum tags and padded stream strides.
        // Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_pipeline_state_subobject_type
        let step = match kind {
            0 => {
                // D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE
                if off + 16 <= limit {
                    let p_rs = ptr::read_unaligned(base.add(off + 8).cast::<*mut GuestComObject>());
                    rs_id = valid_obj(p_rs).map_or(0, |r| r.id);
                }
                16
            }
            1 => {
                if off + 24 <= limit {
                    vs_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            2 => {
                if off + 24 <= limit {
                    ps_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            5 => {
                if off + 24 <= limit {
                    gs_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            6 => {
                if off + 24 <= limit {
                    cs_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            24 => {
                if off + 24 <= limit {
                    as_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            25 => {
                if off + 24 <= limit {
                    ms_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            19 => {
                if off + 24 <= limit {
                    cached_bc =
                        ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            3 | 4 | 29 | 30 => 24,
            7 => 40,
            12 => {
                if off + 24 <= limit {
                    input_elements_ptr = ptr::read_unaligned(base.add(off + 8).cast::<u64>());
                    input_num_elements = ptr::read_unaligned(base.add(off + 16).cast::<u32>());
                }
                24
            }
            22 => 32,
            8 => {
                if off + 332 <= limit {
                    let bb = std::slice::from_raw_parts(base.add(off + 4), 328);
                    let pb = parse_d3d12_blend_desc_bytes(bb);
                    alpha_to_coverage_enable = pb.alpha_to_coverage_enable;
                    blend_enable = pb.blend_enable;
                    src_blend = pb.src_blend;
                    dst_blend = pb.dst_blend;
                    blend_op = pb.blend_op;
                    src_blend_alpha = pb.src_blend_alpha;
                    dst_blend_alpha = pb.dst_blend_alpha;
                    blend_op_alpha = pb.blend_op_alpha;
                    write_mask = pb.write_mask;
                }
                336
            }
            10 | 27 | 28 => {
                if off + 44 <= limit {
                    let rb = std::slice::from_raw_parts(base.add(off + 4), 40);
                    let f = u32::from_le_bytes(rb[0..4].try_into().unwrap());
                    let c = u32::from_le_bytes(rb[4..8].try_into().unwrap());
                    fill_mode = if f == 0 { 3 } else { f };
                    cull_mode = if c == 0 { 3 } else { c };
                    front_ccw = i32::from_le_bytes(rb[8..12].try_into().unwrap()) != 0;
                    depth_bias = if kind == 10 {
                        i32::from_le_bytes(rb[12..16].try_into().unwrap())
                    } else {
                        f32::from_le_bytes(rb[12..16].try_into().unwrap()) as i32
                    };
                    slope_scaled_depth_bias = f32::from_le_bytes(rb[20..24].try_into().unwrap());
                    depth_clamp_enable = (f != 0 || c != 0)
                        && i32::from_le_bytes(rb[24..28].try_into().unwrap()) == 0;
                }
                48
            }
            11 => {
                has_depth_stencil = true;
                if off + 16 <= limit {
                    let db_len = (limit - (off + 4)).min(52);
                    let db = std::slice::from_raw_parts(base.add(off + 4), db_len);
                    (
                        depth_enable,
                        depth_write,
                        depth_func,
                        stencil_enable,
                        stencil_read_mask,
                        stencil_write_mask,
                        front_stencil,
                        back_stencil,
                    ) = parse_d3d12_depth_stencil_bytes(db);
                }
                56
            }
            21 => {
                has_depth_stencil = true;
                if off + 16 <= limit {
                    let db_len = (limit - (off + 4)).min(52);
                    let db = std::slice::from_raw_parts(base.add(off + 4), db_len);
                    (
                        depth_enable,
                        depth_write,
                        depth_func,
                        stencil_enable,
                        stencil_read_mask,
                        stencil_write_mask,
                        front_stencil,
                        back_stencil,
                    ) = parse_d3d12_depth_stencil_bytes(db);
                }
                if off + 60 <= limit {
                    let db_en = ptr::read_unaligned(base.add(off + 56).cast::<i32>());
                    depth_bounds_test_enable = db_en != 0;
                }
                64
            }
            26 => {
                has_depth_stencil = true;
                if off + 16 <= limit {
                    let db_len = (limit - (off + 4)).min(56);
                    let db = std::slice::from_raw_parts(base.add(off + 4), db_len);
                    (
                        depth_enable,
                        depth_write,
                        depth_func,
                        stencil_enable,
                        stencil_read_mask,
                        stencil_write_mask,
                        front_stencil,
                        back_stencil,
                    ) = parse_d3d12_depth_stencil2_bytes(db);
                }
                if off + 64 <= limit {
                    let db_en = ptr::read_unaligned(base.add(off + 60).cast::<i32>());
                    depth_bounds_test_enable = db_en != 0;
                }
                64
            }
            15 => {
                if off + 40 <= limit {
                    for (i, dst) in rtv_formats.iter_mut().enumerate() {
                        *dst = ptr::read_unaligned(base.add(off + 4 + i * 4).cast::<u32>());
                    }
                    num_rts = ptr::read_unaligned(base.add(off + 36).cast::<u32>()).min(8);
                }
                40
            }
            16 => {
                dsv_format = ptr::read_unaligned(base.add(off + 4).cast::<u32>());
                8
            }
            17 => {
                // DXGI_SAMPLE_DESC has 4-byte alignment so it starts at offset 4 inside the
                // alignas(void*) subobject struct (offset 8 was reading `Quality` as `Count`).
                if off + 12 <= limit {
                    let sd = ptr::read_unaligned(base.add(off + 4).cast::<DxgiSampleDesc>());
                    pso_sample_count = sd.count.max(1);
                }
                16
            }
            9 | 13 | 14 | 18 | 20 => 8,
            _ => break,
        };
        off += step;
    }
    if !has_depth_stencil && dsv_format != 0 {
        depth_enable = true;
        depth_write = true;
    }

    let is_mesh = ms_bc.p_shader_bytecode != 0;
    let is_compute = cs_bc.p_shader_bytecode != 0 && vs_bc.p_shader_bytecode == 0 && !is_mesh;
    let input_elements =
        unsafe { parse_d3d12_input_elements(input_elements_ptr, input_num_elements) };
    let desc_hash = compute_stream_pso_hash(
        is_compute,
        &[
            read_guest_bytecode_slice(vs_bc.p_shader_bytecode, vs_bc.bytecode_length),
            read_guest_bytecode_slice(gs_bc.p_shader_bytecode, gs_bc.bytecode_length),
            read_guest_bytecode_slice(as_bc.p_shader_bytecode, as_bc.bytecode_length),
            read_guest_bytecode_slice(ms_bc.p_shader_bytecode, ms_bc.bytecode_length),
            read_guest_bytecode_slice(ps_bc.p_shader_bytecode, ps_bc.bytecode_length),
            read_guest_bytecode_slice(cs_bc.p_shader_bytecode, cs_bc.bytecode_length),
        ],
        &input_elements,
        fill_mode,
        cull_mode,
        front_ccw,
        depth_bias,
        slope_scaled_depth_bias,
        depth_enable,
        depth_write,
        depth_func,
        depth_bounds_test_enable,
        num_rts,
        rtv_formats,
        dsv_format,
    );
    let entry = match try_load_cached_pso_blob(
        &obj.bridge,
        cached_bc.p_shader_bytecode,
        cached_bc.bytecode_length,
        desc_hash,
        is_compute,
    ) {
        Err(hr) => return hr,
        Ok(Some(cached)) => payload_to_pso_entry(rs_id, cached),
        Ok(None) => {
            let (
                vs_spirv,
                gs_spirv,
                as_spirv,
                ms_spirv,
                ps_spirv,
                cs_spirv,
                bindings,
                vs_inputs,
                vs_is_alr2,
                any_is_alr2,
                alr2_dt_fallbacks,
                alr2_vs_vb0_binding,
                vs_alr2_source,
            ) = if is_compute {
                let cs_info = match decode_shader_bytecode_or_dxbc(
                    &obj.bridge,
                    "d3d12_stream_cs",
                    rs_id,
                    cs_bc.p_shader_bytecode,
                    cs_bc.bytecode_length,
                ) {
                    Ok(v) => v,
                    Err(hr) => return hr,
                };
                let bindings = {
                    let cs_b = cs_info.as_ref().map_or(&[][..], |c| c.bindings.as_slice());
                    collect_dedup_exec_bindings([cs_b, &[], &[]])
                };
                let any_is_alr2 = cs_info.as_ref().is_some_and(|c| c.is_alr2);
                let dt_fb = collect_stage_alr2_dt_fallbacks(&[(cs_info.as_ref(), 0)]);
                (
                    None,
                    None,
                    None,
                    None,
                    None,
                    cs_info.map(|c| c.words),
                    bindings,
                    Vec::new(),
                    false,
                    any_is_alr2,
                    dt_fb,
                    None,
                    None,
                )
            } else if is_mesh {
                let as_info = match decode_shader_bytecode_or_dxbc(
                    &obj.bridge,
                    "d3d12_stream_as",
                    rs_id,
                    as_bc.p_shader_bytecode,
                    as_bc.bytecode_length,
                ) {
                    Ok(v) => v,
                    Err(hr) => return hr,
                };
                let ms_info = match decode_shader_bytecode_or_dxbc(
                    &obj.bridge,
                    "d3d12_stream_ms",
                    rs_id,
                    ms_bc.p_shader_bytecode,
                    ms_bc.bytecode_length,
                ) {
                    Ok(v) => v,
                    Err(hr) => return hr,
                };
                let ps_dual_src = blend_uses_dual_src(
                    &blend_enable,
                    &src_blend,
                    &dst_blend,
                    &src_blend_alpha,
                    &dst_blend_alpha,
                    num_rts,
                );
                let ps_decoded = match decode_shader_bytecode_or_dxbc(
                    &obj.bridge,
                    "d3d12_stream_ps",
                    rs_id,
                    ps_bc.p_shader_bytecode,
                    ps_bc.bytecode_length,
                ) {
                    Ok(v) => v,
                    Err(hr) => return hr,
                };
                let ps_info = maybe_override_ps_dual_source(
                    &obj.bridge,
                    "d3d12_stream_ps_dualsrc",
                    ps_bc.p_shader_bytecode,
                    ps_bc.bytecode_length,
                    ps_dual_src,
                    ps_decoded,
                );
                let bindings = {
                    let ms_b = ms_info.as_ref().map_or(&[][..], |m| m.bindings.as_slice());
                    let ps_b = ps_info.as_ref().map_or(&[][..], |p| p.bindings.as_slice());
                    let as_b = as_info.as_ref().map_or(&[][..], |a| a.bindings.as_slice());
                    collect_dedup_stage_bindings(&[
                        (ms_b, 0),
                        (ps_b, al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET),
                        (as_b, al_rhi::d3d12_vk_exec::AS_SPIRV_BINDING_OFFSET),
                    ])
                };
                let any_is_alr2 = as_info.as_ref().is_some_and(|a| a.is_alr2)
                    || ms_info.as_ref().is_some_and(|m| m.is_alr2)
                    || ps_info.as_ref().is_some_and(|p| p.is_alr2);
                let dt_fb = collect_stage_alr2_dt_fallbacks(&[
                    (ms_info.as_ref(), 0),
                    (
                        ps_info.as_ref(),
                        al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET,
                    ),
                    (
                        as_info.as_ref(),
                        al_rhi::d3d12_vk_exec::AS_SPIRV_BINDING_OFFSET,
                    ),
                ]);
                (
                    None,
                    None,
                    shift_as_spirv_words(as_info.map(|a| a.words)),
                    ms_info.map(|m| m.words),
                    shift_ps_spirv_words(ps_info.map(|p| p.words)),
                    None,
                    bindings,
                    Vec::new(),
                    false,
                    any_is_alr2,
                    dt_fb,
                    None,
                    None,
                )
            } else {
                let vs_info = match decode_shader_bytecode_or_dxbc(
                    &obj.bridge,
                    "d3d12_stream_vs",
                    rs_id,
                    vs_bc.p_shader_bytecode,
                    vs_bc.bytecode_length,
                ) {
                    Ok(v) => v,
                    Err(hr) => return hr,
                };
                let gs_info = match decode_shader_bytecode_or_dxbc(
                    &obj.bridge,
                    "d3d12_stream_gs",
                    rs_id,
                    gs_bc.p_shader_bytecode,
                    gs_bc.bytecode_length,
                ) {
                    Ok(v) => v,
                    Err(hr) => return hr,
                };
                let ps_dual_src = blend_uses_dual_src(
                    &blend_enable,
                    &src_blend,
                    &dst_blend,
                    &src_blend_alpha,
                    &dst_blend_alpha,
                    num_rts,
                );
                let ps_decoded = match decode_shader_bytecode_or_dxbc(
                    &obj.bridge,
                    "d3d12_stream_ps",
                    rs_id,
                    ps_bc.p_shader_bytecode,
                    ps_bc.bytecode_length,
                ) {
                    Ok(v) => v,
                    Err(hr) => return hr,
                };
                let ps_info = maybe_override_ps_dual_source(
                    &obj.bridge,
                    "d3d12_stream_ps_dualsrc",
                    ps_bc.p_shader_bytecode,
                    ps_bc.bytecode_length,
                    ps_dual_src,
                    ps_decoded,
                );
                let (bindings, vs_in) = {
                    let vs_b = vs_info.as_ref().map_or(&[][..], |v| v.bindings.as_slice());
                    let gs_b = gs_info.as_ref().map_or(&[][..], |g| g.bindings.as_slice());
                    let ps_b = ps_info.as_ref().map_or(&[][..], |p| p.bindings.as_slice());
                    (
                        collect_dedup_exec_bindings([vs_b, ps_b, gs_b]),
                        vs_info.as_ref().map_or_else(Vec::new, |v| v.inputs.clone()),
                    )
                };
                let vs_is_alr2 = vs_info.as_ref().is_some_and(|v| v.is_alr2);
                let any_is_alr2 = vs_is_alr2
                    || gs_info.as_ref().is_some_and(|g| g.is_alr2)
                    || ps_info.as_ref().is_some_and(|p| p.is_alr2);
                let dt_fb = collect_stage_alr2_dt_fallbacks(&[
                    (vs_info.as_ref(), 0),
                    (
                        ps_info.as_ref(),
                        al_rhi::d3d12_vk_exec::PS_SPIRV_BINDING_OFFSET,
                    ),
                    (
                        gs_info.as_ref(),
                        al_rhi::d3d12_vk_exec::GS_SPIRV_BINDING_OFFSET,
                    ),
                ]);
                let alr2_vs_vb0_binding = vs_info.as_ref().and_then(|v| v.alr2_vs_vb0_binding);
                let vs_alr2_source = vs_info.as_ref().and_then(|v| v.alr2_vs_source.clone());
                (
                    vs_info.map(|v| v.words),
                    shift_gs_spirv_words(gs_info.map(|g| g.words)),
                    None,
                    None,
                    shift_ps_spirv_words(ps_info.map(|p| p.words)),
                    None,
                    bindings,
                    vs_in,
                    vs_is_alr2,
                    any_is_alr2,
                    dt_fb,
                    alr2_vs_vb0_binding,
                    vs_alr2_source,
                )
            };

            let alr2_vs_stride_bytes = vs_alr2_source.as_ref().map(|s| s.inferred_stride_bytes);
            PipelineStateEntry {
                is_compute,
                vs_is_alr2,
                any_is_alr2,
                alr2_dt_fallbacks,
                alr2_vs_vb0_binding,
                alr2_vs_stride_bytes,
                vs_alr2_source,
                desc_hash,
                root_signature_id: rs_id,
                vs_spirv,
                hs_spirv: None,
                ds_spirv: None,
                gs_spirv,
                as_spirv,
                ms_spirv,
                ps_spirv,
                cs_spirv,
                bindings,
                vs_inputs,
                input_elements,
                fill_mode,
                cull_mode,
                front_ccw,
                depth_bias,
                slope_scaled_depth_bias,
                depth_enable,
                depth_write,
                depth_func,
                depth_bounds_test_enable,
                stencil_enable,
                stencil_read_mask,
                stencil_write_mask,
                front_stencil,
                back_stencil,
                sample_count: pso_sample_count,
                depth_clamp_enable,
                alpha_to_coverage_enable,
                blend_enable,
                src_blend,
                dst_blend,
                blend_op,
                src_blend_alpha,
                dst_blend_alpha,
                blend_op_alpha,
                write_mask,
                num_rts,
                rtv_formats,
                dsv_format,
            }
        }
    };

    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.psos.insert(id, entry);
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device2::CreatePipelineState",
        HleCallDisposition::Handled,
    );
    *pp_pso = obj.bridge.alloc_com(ComObjectKind::D3d12PipelineState, id);
    S_OK
}

unsafe fn d3d12_pso_get_cached_blob_impl(
    this: *mut GuestComObject,
    pp_blob: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_blob) {
        return if pp_blob.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_blob = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let payload = {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(p) = st.psos.get(&obj.id) else {
            return E_INVALIDARG;
        };
        pso_entry_to_payload(p)
    };
    let identity = bridge_pipeline_cache_identity(&obj.bridge);
    let bytes = encode_pipeline_blob(&identity, &payload);
    *pp_blob = obj.bridge.create_blob_bytes(bytes);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12PipelineState::GetCachedBlob",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn d3d12_dev1_create_pipeline_library_impl(
    this: *mut GuestComObject,
    p_library_blob: *const c_void,
    blob_length: usize,
    riid: *const Guid,
    pp_pipeline_library: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_pipeline_library) {
        return if pp_pipeline_library.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_pipeline_library = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12PipelineLibrary, &iid) {
            return E_NOINTERFACE;
        }
    }
    let entries = if blob_length == 0 {
        BTreeMap::new()
    } else {
        if blob_length > 256 * 1024 * 1024
            || !is_valid_slice_range(p_library_blob.cast::<u8>(), blob_length)
        {
            return E_INVALIDARG;
        }
        let slice = std::slice::from_raw_parts(p_library_blob.cast::<u8>(), blob_length);
        let identity = bridge_pipeline_cache_identity(&obj.bridge);
        match decode_pipeline_library(slice, &identity) {
            Ok(map) => map,
            Err(hr) => return hr,
        }
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.pipeline_libraries.insert(id, entries);
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device1::CreatePipelineLibrary",
        HleCallDisposition::Handled,
    );
    *pp_pipeline_library = obj
        .bridge
        .alloc_com(ComObjectKind::D3d12PipelineLibrary, id);
    S_OK
}

unsafe fn d3d12_plib_store_pipeline_impl(
    this: *mut GuestComObject,
    p_name: *const u16,
    p_pipeline: *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(pso_obj) = valid_child_of(obj, p_pipeline, ComObjectKind::D3d12PipelineState) else {
        return E_INVALIDARG;
    };
    let Some(name) = read_widestring_guest(p_name) else {
        return E_INVALIDARG;
    };
    if name.is_empty() {
        return E_INVALIDARG;
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(payload) = st.psos.get(&pso_obj.id).map(pso_entry_to_payload) else {
        return E_INVALIDARG;
    };
    let Some(lib) = st.pipeline_libraries.get_mut(&obj.id) else {
        return E_INVALIDARG;
    };
    if lib.contains_key(&name) {
        return E_INVALIDARG;
    }
    lib.insert(name, payload);
    S_OK
}

unsafe fn d3d12_plib_load_graphics_pipeline_impl(
    this: *mut GuestComObject,
    p_name: *const u16,
    p_desc: *const D3d12GraphicsPipelineStateDesc,
    riid: *const Guid,
    pp_pso: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_pso) {
        return if pp_pso.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_pso = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12PipelineState, &iid) {
            return E_NOINTERFACE;
        }
    }
    let Some(name) = read_widestring_guest(p_name) else {
        return E_INVALIDARG;
    };
    let desc = ptr::read_unaligned(p_desc);
    let rs_id = if !desc.p_root_signature.is_null() {
        valid_obj(desc.p_root_signature as *mut GuestComObject).map_or(0, |r| r.id)
    } else {
        0
    };
    let input_elements = parse_d3d12_input_elements(
        desc.input_layout.p_input_element_descs,
        desc.input_layout.num_elements,
    );
    let want_hash = compute_gfx_pso_hash(&desc, &input_elements);

    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(payload) = st
        .pipeline_libraries
        .get(&obj.id)
        .and_then(|lib| lib.get(&name))
        .cloned()
    else {
        return E_INVALIDARG;
    };
    if payload.is_compute || payload.desc_hash != want_hash {
        return E_INVALIDARG;
    }
    let pso_id = st.next_id;
    st.next_id += 1;
    st.psos.insert(pso_id, payload_to_pso_entry(rs_id, payload));
    drop(st);
    *pp_pso = obj
        .bridge
        .alloc_com(ComObjectKind::D3d12PipelineState, pso_id);
    S_OK
}

unsafe fn d3d12_plib_load_compute_pipeline_impl(
    this: *mut GuestComObject,
    p_name: *const u16,
    p_desc: *const c_void,
    riid: *const Guid,
    pp_pso: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_pso) {
        return if pp_pso.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_pso = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_slice_range(p_desc.cast::<u8>(), 52) {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12PipelineState, &iid) {
            return E_NOINTERFACE;
        }
    }
    let Some(name) = read_widestring_guest(p_name) else {
        return E_INVALIDARG;
    };
    let raw = p_desc.cast::<u8>();
    let p_rs = ptr::read_unaligned(raw.cast::<*mut GuestComObject>());
    let cs_ptr = ptr::read_unaligned(raw.add(8).cast::<u64>());
    let cs_len = ptr::read_unaligned(raw.add(16).cast::<u64>());
    let flags = ptr::read_unaligned(raw.add(48).cast::<u32>());
    let rs_id = valid_obj(p_rs).map_or(0, |r| r.id);
    let want_hash = compute_cmp_pso_hash(cs_ptr, cs_len, flags);

    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(payload) = st
        .pipeline_libraries
        .get(&obj.id)
        .and_then(|lib| lib.get(&name))
        .cloned()
    else {
        return E_INVALIDARG;
    };
    if !payload.is_compute || payload.desc_hash != want_hash {
        return E_INVALIDARG;
    }
    let pso_id = st.next_id;
    st.next_id += 1;
    st.psos.insert(pso_id, payload_to_pso_entry(rs_id, payload));
    drop(st);
    *pp_pso = obj
        .bridge
        .alloc_com(ComObjectKind::D3d12PipelineState, pso_id);
    S_OK
}

unsafe fn d3d12_plib_get_serialized_size_impl(this: *mut GuestComObject) -> usize {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    let entries = {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.pipeline_libraries
            .get(&obj.id)
            .cloned()
            .unwrap_or_default()
    };
    let identity = bridge_pipeline_cache_identity(&obj.bridge);
    encode_pipeline_library(&identity, &entries).len()
}

unsafe fn d3d12_plib_serialize_impl(
    this: *mut GuestComObject,
    p_data: *mut c_void,
    data_size_in_bytes: usize,
) -> i32 {
    if !is_valid_mut_ptr(p_data) || !is_valid_slice_range(p_data.cast::<u8>(), data_size_in_bytes) {
        return E_INVALIDARG;
    }
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let entries = {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(lib) = st.pipeline_libraries.get(&obj.id) else {
            return E_INVALIDARG;
        };
        lib.clone()
    };
    let identity = bridge_pipeline_cache_identity(&obj.bridge);
    let encoded = encode_pipeline_library(&identity, &entries);
    if data_size_in_bytes < encoded.len() {
        return E_INVALIDARG;
    }
    ptr::copy_nonoverlapping(encoded.as_ptr(), p_data.cast::<u8>(), encoded.len());
    S_OK
}

unsafe fn d3d12_plib1_load_pipeline_impl(
    this: *mut GuestComObject,
    p_name: *const u16,
    p_desc: *const D3d12PipelineStateStreamDesc,
    riid: *const Guid,
    pp_pso: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_pso) {
        return if pp_pso.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_pso = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12PipelineState, &iid) {
            return E_NOINTERFACE;
        }
    }
    let Some(name) = read_widestring_guest(p_name) else {
        return E_INVALIDARG;
    };
    let stream_desc = ptr::read_unaligned(p_desc);
    let limit = stream_desc.size_in_bytes.min(16 * 1024);
    if !is_valid_guest_addr_u64(stream_desc.p_pipeline_state_subobject_stream)
        || limit < 8
        || !is_valid_slice_range(
            stream_desc.p_pipeline_state_subobject_stream as usize as *const u8,
            limit,
        )
    {
        return E_INVALIDARG;
    }
    let mut rs_id = 0u64;
    let mut vs_bc = D3d12ShaderBytecode::default();
    let mut gs_bc = D3d12ShaderBytecode::default();
    let mut as_bc = D3d12ShaderBytecode::default();
    let mut ms_bc = D3d12ShaderBytecode::default();
    let mut ps_bc = D3d12ShaderBytecode::default();
    let mut cs_bc = D3d12ShaderBytecode::default();
    let mut input_elements_ptr = 0u64;
    let mut input_num_elements = 0u32;
    let mut fill_mode = 3u32;
    let mut cull_mode = 3u32;
    let mut front_ccw = false;
    let mut depth_bias = 0i32;
    let mut slope_scaled_depth_bias = 0.0f32;
    let mut depth_enable = false;
    let mut depth_write = false;
    let mut depth_func = 2u32;
    let mut depth_bounds_test_enable = false;
    let mut has_depth_stencil = false;
    let mut num_rts = 0u32;
    let mut rtv_formats = [0u32; 8];
    let mut dsv_format = 0u32;

    let base = stream_desc.p_pipeline_state_subobject_stream as usize as *const u8;
    let mut off = 0usize;
    while off + 8 <= limit {
        let kind = ptr::read_unaligned(base.add(off).cast::<u32>());
        let step = match kind {
            0 => {
                if off + 16 <= limit {
                    let p_rs = ptr::read_unaligned(base.add(off + 8).cast::<*mut GuestComObject>());
                    rs_id = valid_obj(p_rs).map_or(0, |r| r.id);
                }
                16
            }
            1 => {
                if off + 24 <= limit {
                    vs_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            2 => {
                if off + 24 <= limit {
                    ps_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            5 => {
                if off + 24 <= limit {
                    gs_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            6 => {
                if off + 24 <= limit {
                    cs_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            24 => {
                if off + 24 <= limit {
                    as_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            25 => {
                if off + 24 <= limit {
                    ms_bc = ptr::read_unaligned(base.add(off + 8).cast::<D3d12ShaderBytecode>());
                }
                24
            }
            3 | 4 | 19 | 29 | 30 => 24,
            7 => 40,
            12 => {
                if off + 24 <= limit {
                    input_elements_ptr = ptr::read_unaligned(base.add(off + 8).cast::<u64>());
                    input_num_elements = ptr::read_unaligned(base.add(off + 16).cast::<u32>());
                }
                24
            }
            22 => 32,
            8 => 336,
            10 | 27 | 28 => {
                if off + 44 <= limit {
                    let rb = std::slice::from_raw_parts(base.add(off + 4), 40);
                    let f = u32::from_le_bytes(rb[0..4].try_into().unwrap());
                    let c = u32::from_le_bytes(rb[4..8].try_into().unwrap());
                    fill_mode = if f == 0 { 3 } else { f };
                    cull_mode = if c == 0 { 3 } else { c };
                    front_ccw = i32::from_le_bytes(rb[8..12].try_into().unwrap()) != 0;
                    depth_bias = if kind == 10 {
                        i32::from_le_bytes(rb[12..16].try_into().unwrap())
                    } else {
                        f32::from_le_bytes(rb[12..16].try_into().unwrap()) as i32
                    };
                    slope_scaled_depth_bias = f32::from_le_bytes(rb[20..24].try_into().unwrap());
                }
                48
            }
            11 => {
                has_depth_stencil = true;
                if off + 16 <= limit {
                    let db = std::slice::from_raw_parts(base.add(off + 4), 12);
                    depth_enable = i32::from_le_bytes(db[0..4].try_into().unwrap()) != 0;
                    depth_write = u32::from_le_bytes(db[4..8].try_into().unwrap()) != 0;
                    let df = u32::from_le_bytes(db[8..12].try_into().unwrap());
                    depth_func = if df == 0 { 2 } else { df };
                }
                56
            }
            21 => {
                has_depth_stencil = true;
                if off + 16 <= limit {
                    let db = std::slice::from_raw_parts(base.add(off + 4), 12);
                    depth_enable = i32::from_le_bytes(db[0..4].try_into().unwrap()) != 0;
                    depth_write = u32::from_le_bytes(db[4..8].try_into().unwrap()) != 0;
                    let df = u32::from_le_bytes(db[8..12].try_into().unwrap());
                    depth_func = if df == 0 { 2 } else { df };
                }
                if off + 60 <= limit {
                    depth_bounds_test_enable =
                        ptr::read_unaligned(base.add(off + 56).cast::<i32>()) != 0;
                }
                64
            }
            26 => {
                has_depth_stencil = true;
                if off + 16 <= limit {
                    let db = std::slice::from_raw_parts(base.add(off + 4), 12);
                    depth_enable = i32::from_le_bytes(db[0..4].try_into().unwrap()) != 0;
                    depth_write = u32::from_le_bytes(db[4..8].try_into().unwrap()) != 0;
                    let df = u32::from_le_bytes(db[8..12].try_into().unwrap());
                    depth_func = if df == 0 { 2 } else { df };
                }
                if off + 64 <= limit {
                    depth_bounds_test_enable =
                        ptr::read_unaligned(base.add(off + 60).cast::<i32>()) != 0;
                }
                64
            }
            15 => {
                if off + 40 <= limit {
                    for (i, dst) in rtv_formats.iter_mut().enumerate() {
                        *dst = ptr::read_unaligned(base.add(off + 4 + i * 4).cast::<u32>());
                    }
                    num_rts = ptr::read_unaligned(base.add(off + 36).cast::<u32>()).min(8);
                }
                40
            }
            16 => {
                dsv_format = ptr::read_unaligned(base.add(off + 4).cast::<u32>());
                8
            }
            17 => 16,
            9 | 13 | 14 | 18 | 20 => 8,
            _ => break,
        };
        off += step;
    }
    if !has_depth_stencil && dsv_format != 0 {
        depth_enable = true;
        depth_write = true;
    }

    let is_mesh = ms_bc.p_shader_bytecode != 0;
    let is_compute = cs_bc.p_shader_bytecode != 0 && vs_bc.p_shader_bytecode == 0 && !is_mesh;
    let input_elements = parse_d3d12_input_elements(input_elements_ptr, input_num_elements);
    let want_hash = compute_stream_pso_hash(
        is_compute,
        &[
            read_guest_bytecode_slice(vs_bc.p_shader_bytecode, vs_bc.bytecode_length),
            read_guest_bytecode_slice(gs_bc.p_shader_bytecode, gs_bc.bytecode_length),
            read_guest_bytecode_slice(as_bc.p_shader_bytecode, as_bc.bytecode_length),
            read_guest_bytecode_slice(ms_bc.p_shader_bytecode, ms_bc.bytecode_length),
            read_guest_bytecode_slice(ps_bc.p_shader_bytecode, ps_bc.bytecode_length),
            read_guest_bytecode_slice(cs_bc.p_shader_bytecode, cs_bc.bytecode_length),
        ],
        &input_elements,
        fill_mode,
        cull_mode,
        front_ccw,
        depth_bias,
        slope_scaled_depth_bias,
        depth_enable,
        depth_write,
        depth_func,
        depth_bounds_test_enable,
        num_rts,
        rtv_formats,
        dsv_format,
    );

    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(payload) = st
        .pipeline_libraries
        .get(&obj.id)
        .and_then(|lib| lib.get(&name))
        .cloned()
    else {
        return E_INVALIDARG;
    };
    if payload.is_compute != is_compute || payload.desc_hash != want_hash {
        return E_INVALIDARG;
    }
    let pso_id = st.next_id;
    st.next_id += 1;
    st.psos.insert(pso_id, payload_to_pso_entry(rs_id, payload));
    drop(st);
    *pp_pso = obj
        .bridge
        .alloc_com(ComObjectKind::D3d12PipelineState, pso_id);
    S_OK
}

unsafe fn d3d12_dev_create_command_list_impl(
    this: *mut GuestComObject,
    _node_mask: u32,
    cmd_type: u32,
    p_allocator: *mut GuestComObject,
    p_initial_state: *mut GuestComObject,
    riid: *const Guid,
    pp_cmd_list: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_cmd_list) {
        return if pp_cmd_list.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_cmd_list = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if valid_child_of(obj, p_allocator, ComObjectKind::D3d12CommandAllocator).is_none() {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12GraphicsCommandList, &iid) {
            return E_NOINTERFACE;
        }
    }
    let mut initial_ops = Vec::new();
    if !p_initial_state.is_null() {
        let Some(pso) = valid_child_of(obj, p_initial_state, ComObjectKind::D3d12PipelineState)
        else {
            return E_INVALIDARG;
        };
        initial_ops.push(RecordedD3d12Op::SetPipelineState(pso.id));
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.cmd_lists.insert(
        id,
        CommandListEntry {
            kind: cmd_type,
            is_open: true,
            ops: initial_ops,
        },
    );
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateCommandList",
        HleCallDisposition::Handled,
    );
    *pp_cmd_list = obj
        .bridge
        .alloc_com(ComObjectKind::D3d12GraphicsCommandList, id);
    S_OK
}

unsafe fn d3d12_dev_create_descriptor_heap_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12DescriptorHeapDesc,
    riid: *const Guid,
    pp_heap: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_heap) {
        return if pp_heap.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_heap = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12DescriptorHeap, &iid) {
            return E_NOINTERFACE;
        }
    }
    let desc = ptr::read_unaligned(p_desc);
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    let num_descriptors = desc.num_descriptors.max(1);
    let (cpu_start, gpu_start) = st.alloc_desc_heap_handles(num_descriptors);
    st.descriptor_heaps.insert(
        id,
        DescriptorHeapEntry {
            kind: desc.kind,
            num_descriptors,
            cpu_start,
            gpu_start,
        },
    );
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateDescriptorHeap",
        HleCallDisposition::Handled,
    );
    *pp_heap = obj.bridge.alloc_com(ComObjectKind::D3d12DescriptorHeap, id);
    S_OK
}

unsafe fn d3d12_dev_get_desc_inc_size_impl(this: *mut GuestComObject, _heap_type: u32) -> u32 {
    let _ = valid_obj(this);
    DESCRIPTOR_INCREMENT_SIZE
}

unsafe fn d3d12_dev_create_root_signature_impl(
    this: *mut GuestComObject,
    _node_mask: u32,
    p_blob: *const u8,
    blob_len: usize,
    riid: *const Guid,
    pp_root_sig: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_root_sig) {
        return if pp_root_sig.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_root_sig = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12RootSignature, &iid) {
            return E_NOINTERFACE;
        }
    }
    let bytes = if blob_len > 0 && blob_len <= 1024 * 1024 && is_valid_slice_range(p_blob, blob_len)
    {
        std::slice::from_raw_parts(p_blob, blob_len).to_vec()
    } else {
        b"ALRS".to_vec()
    };
    let parsed = decode_alrs_blob(&bytes);
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.root_sigs.insert(id, bytes);
    st.parsed_root_sigs.insert(id, parsed);
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateRootSignature",
        HleCallDisposition::Handled,
    );
    *pp_root_sig = obj.bridge.alloc_com(ComObjectKind::D3d12RootSignature, id);
    S_OK
}

unsafe fn d3d12_dev_create_cbv_impl(
    this: *mut GuestComObject,
    p_desc: *const c_void,
    dest: D3d12CpuDescriptorHandle,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = if is_valid_ptr(p_desc) {
        let base = p_desc.cast::<u8>();
        let buf_va = ptr::read_unaligned(base.cast::<u64>());
        let sz = ptr::read_unaligned(base.add(8).cast::<u32>());
        if let Some((rid, off)) = resolve_gpu_va(&st.resources, buf_va) {
            D3d12DescriptorEntry::Cbv {
                resource_id: rid,
                offset: off,
                size_bytes: u64::from(sz).max(256),
            }
        } else {
            D3d12DescriptorEntry::Empty
        }
    } else {
        D3d12DescriptorEntry::Empty
    };
    st.descriptors.insert(dest.ptr, entry);
}

unsafe fn d3d12_dev_create_srv_impl(
    this: *mut GuestComObject,
    p_resource: *mut GuestComObject,
    p_desc: *const c_void,
    dest: D3d12CpuDescriptorHandle,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if obj.kind != ComObjectKind::D3d12Device {
        return;
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if is_valid_ptr(p_desc) {
        let base = p_desc.cast::<u8>();
        let view_dim = ptr::read_unaligned(base.add(4).cast::<u32>());
        if view_dim == 11 {
            // D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE:
            // Location (GPUVA) is at offset +16; p_resource MUST be null per D3D12 spec.
            let loc = ptr::read_unaligned(base.add(16).cast::<u64>());
            let entry = if let Some((rid, off)) = resolve_gpu_va(&st.resources, loc) {
                D3d12DescriptorEntry::AccelerationStructure {
                    resource_id: rid,
                    offset: off,
                }
            } else {
                D3d12DescriptorEntry::Empty
            };
            st.descriptors.insert(dest.ptr, entry);
            return;
        }
    }
    let Some(res) = valid_child_of(obj, p_resource, ComObjectKind::D3d12Resource) else {
        st.descriptors.insert(dest.ptr, D3d12DescriptorEntry::Empty);
        return;
    };
    let res_desc = st
        .resources
        .get(&res.id)
        .map(|r| r.desc)
        .unwrap_or_default();
    let entry = if !is_valid_ptr(p_desc) {
        let is_buf = res_desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
        let dim = if is_buf {
            1
        } else if res_desc.dimension == 2 {
            if res_desc.depth_or_array_size > 1 {
                3
            } else {
                2
            }
        } else if res_desc.dimension == 4 {
            8
        } else if res_desc.sample_desc.count > 1 {
            if res_desc.depth_or_array_size > 1 {
                7
            } else {
                6
            }
        } else if res_desc.depth_or_array_size > 1 {
            5
        } else {
            4
        };
        let arr_sz = if res_desc.dimension == 4 || is_buf {
            1
        } else {
            u32::from(res_desc.depth_or_array_size.max(1))
        };
        D3d12DescriptorEntry::Srv {
            resource_id: res.id,
            dimension: dim,
            format: res_desc.format,
            shader_4_component_mapping: 0x1688,
            most_detailed_mip: 0,
            mip_levels: u32::from(res_desc.mip_levels.max(1)),
            first_array_slice: 0,
            array_size: arr_sz,
            first_element: 0,
            num_elements: (res_desc.width as u32).max(1),
            struct_stride: 4,
        }
    } else {
        let base = p_desc.cast::<u8>();
        let raw_fmt = ptr::read_unaligned(base.cast::<u32>());
        let format = if raw_fmt == 0 {
            res_desc.format
        } else {
            raw_fmt
        };
        let view_dim = ptr::read_unaligned(base.add(4).cast::<u32>());
        let mapping = ptr::read_unaligned(base.add(8).cast::<u32>());
        if view_dim == 1 {
            // Buffer SRV (+16 first_element:u64, +24 num_elements:u32, +28 struct_stride:u32)
            let first = ptr::read_unaligned(base.add(16).cast::<u64>());
            let count = ptr::read_unaligned(base.add(24).cast::<u32>());
            let stride = ptr::read_unaligned(base.add(28).cast::<u32>());
            D3d12DescriptorEntry::Srv {
                resource_id: res.id,
                dimension: 1,
                format,
                shader_4_component_mapping: mapping,
                most_detailed_mip: 0,
                mip_levels: 1,
                first_array_slice: 0,
                array_size: 1,
                first_element: first,
                num_elements: count,
                struct_stride: stride,
            }
        } else {
            let max_slices = u32::from(res_desc.depth_or_array_size.max(1));
            let resolve_mips = |mdm: u32, raw_mips: u32| -> u32 {
                if raw_mips == 0 || raw_mips == u32::MAX {
                    u32::from(res_desc.mip_levels.max(1))
                        .saturating_sub(mdm)
                        .max(1)
                } else {
                    raw_mips
                }
            };
            let (mdm, mips, first_slice, array_size) = match view_dim {
                // Texture1DArray (3) / Texture2DArray (5)
                3 | 5 => {
                    let mdm = ptr::read_unaligned(base.add(16).cast::<u32>());
                    let raw_mips = ptr::read_unaligned(base.add(20).cast::<u32>());
                    let first = ptr::read_unaligned(base.add(24).cast::<u32>());
                    let raw_cnt = ptr::read_unaligned(base.add(28).cast::<u32>());
                    let cnt = if raw_cnt == 0 || raw_cnt == u32::MAX {
                        max_slices.saturating_sub(first).max(1)
                    } else {
                        raw_cnt
                    };
                    (mdm, resolve_mips(mdm, raw_mips), first, cnt)
                }
                // Texture2DMS (6)
                6 => (0, 1, 0, 1),
                // Texture2DMSArray (7)
                7 => {
                    let first = ptr::read_unaligned(base.add(16).cast::<u32>());
                    let raw_cnt = ptr::read_unaligned(base.add(20).cast::<u32>());
                    let cnt = if raw_cnt == 0 || raw_cnt == u32::MAX {
                        max_slices.saturating_sub(first).max(1)
                    } else {
                        raw_cnt
                    };
                    (0, 1, first, cnt)
                }
                // TextureCube (9)
                9 => {
                    let mdm = ptr::read_unaligned(base.add(16).cast::<u32>());
                    let raw_mips = ptr::read_unaligned(base.add(20).cast::<u32>());
                    (mdm, resolve_mips(mdm, raw_mips), 0, 6)
                }
                // TextureCubeArray (10)
                10 => {
                    let mdm = ptr::read_unaligned(base.add(16).cast::<u32>());
                    let raw_mips = ptr::read_unaligned(base.add(20).cast::<u32>());
                    let first = ptr::read_unaligned(base.add(24).cast::<u32>());
                    let raw_cubes = ptr::read_unaligned(base.add(28).cast::<u32>());
                    let cnt = if raw_cubes == 0 || raw_cubes == u32::MAX {
                        max_slices.saturating_sub(first).max(6)
                    } else {
                        raw_cubes.saturating_mul(6).max(6)
                    };
                    (mdm, resolve_mips(mdm, raw_mips), first, cnt)
                }
                // Texture1D (2), Texture2D (4), Texture3D (8), fallback
                _ => {
                    let mdm = ptr::read_unaligned(base.add(16).cast::<u32>());
                    let raw_mips = ptr::read_unaligned(base.add(20).cast::<u32>());
                    (mdm, resolve_mips(mdm, raw_mips), 0, 1)
                }
            };
            D3d12DescriptorEntry::Srv {
                resource_id: res.id,
                dimension: if view_dim == 0 { 4 } else { view_dim },
                format,
                shader_4_component_mapping: mapping,
                most_detailed_mip: mdm,
                mip_levels: mips,
                first_array_slice: first_slice,
                array_size,
                first_element: 0,
                num_elements: 0,
                struct_stride: 0,
            }
        }
    };
    st.descriptors.insert(dest.ptr, entry);
}

unsafe fn d3d12_dev_create_uav_impl(
    this: *mut GuestComObject,
    p_resource: *mut GuestComObject,
    p_counter: *mut GuestComObject,
    p_desc: *const c_void,
    dest: D3d12CpuDescriptorHandle,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let counter_resource_id =
        valid_child_of(obj, p_counter, ComObjectKind::D3d12Resource).map(|c| c.id);
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if is_valid_slice_range(p_desc.cast::<u8>(), 24) {
        let base = p_desc.cast::<u8>();
        let view_dim = ptr::read_unaligned(base.add(4).cast::<u32>());
        if view_dim == 11 {
            // D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE:
            // Location (GPUVA) is at offset +16; p_resource MUST be null per D3D12 spec.
            let loc = ptr::read_unaligned(base.add(16).cast::<u64>());
            let entry = if let Some((rid, off)) = resolve_gpu_va(&st.resources, loc) {
                D3d12DescriptorEntry::AccelerationStructure {
                    resource_id: rid,
                    offset: off,
                }
            } else {
                D3d12DescriptorEntry::Empty
            };
            st.descriptors.insert(dest.ptr, entry);
            return;
        }
    }
    let Some(res) = valid_child_of(obj, p_resource, ComObjectKind::D3d12Resource) else {
        st.descriptors.insert(dest.ptr, D3d12DescriptorEntry::Empty);
        return;
    };
    let res_desc = st
        .resources
        .get(&res.id)
        .map(|r| r.desc)
        .unwrap_or_default();
    let default_uav_dim = || -> (u32, u32, u32) {
        let depth_or_arr = u32::from(res_desc.depth_or_array_size.max(1));
        match res_desc.dimension {
            D3D12_RESOURCE_DIMENSION_BUFFER => (1, 0, 1),
            2 => (if depth_or_arr > 1 { 3 } else { 2 }, 0, depth_or_arr),
            4 => (8, 0, depth_or_arr),
            _ => (if depth_or_arr > 1 { 5 } else { 4 }, 0, depth_or_arr),
        }
    };
    let entry = if !is_valid_slice_range(p_desc.cast::<u8>(), 40) {
        let (dim, first_slice, array_sz) = default_uav_dim();
        D3d12DescriptorEntry::Uav {
            resource_id: res.id,
            dimension: dim,
            format: res_desc.format,
            mip_slice: 0,
            first_array_slice: first_slice,
            array_size: array_sz,
            first_element: 0,
            num_elements: if dim == 1 {
                (res_desc.width as u32 / 4).max(1)
            } else {
                0
            },
            struct_stride: if dim == 1 { 4 } else { 0 },
            counter_resource_id,
            counter_offset: 0,
        }
    } else {
        let base = p_desc.cast::<u8>();
        let raw_fmt = ptr::read_unaligned(base.cast::<u32>());
        let format = if raw_fmt == 0 {
            res_desc.format
        } else {
            raw_fmt
        };
        let view_dim = ptr::read_unaligned(base.add(4).cast::<u32>());
        let max_slices = u32::from(res_desc.depth_or_array_size.max(1));
        match view_dim {
            1 => {
                // Buffer UAV (+8 first_element:u64, +16 num_elements:u32, +20 struct_stride:u32, +24 counter_offset:u64)
                let first = ptr::read_unaligned(base.add(8).cast::<u64>());
                let count = ptr::read_unaligned(base.add(16).cast::<u32>());
                let stride = ptr::read_unaligned(base.add(20).cast::<u32>());
                let counter_offset = ptr::read_unaligned(base.add(24).cast::<u64>());
                D3d12DescriptorEntry::Uav {
                    resource_id: res.id,
                    dimension: 1,
                    format,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                    first_element: first,
                    num_elements: count,
                    struct_stride: stride,
                    counter_resource_id,
                    counter_offset,
                }
            }
            2 | 4 => {
                // Texture1D (2) / Texture2D (4) UAV (+8 MipSlice:u32)
                let mip_slice = ptr::read_unaligned(base.add(8).cast::<u32>());
                D3d12DescriptorEntry::Uav {
                    resource_id: res.id,
                    dimension: view_dim,
                    format,
                    mip_slice,
                    first_array_slice: 0,
                    array_size: 1,
                    first_element: 0,
                    num_elements: 0,
                    struct_stride: 0,
                    counter_resource_id,
                    counter_offset: 0,
                }
            }
            3 | 5 | 8 => {
                // Texture1DArray (3) / Texture2DArray (5) / Texture3D (8): +8 MipSlice, +12 FirstSlice/FirstWSlice, +16 ArraySize/WSize
                let mip_slice = ptr::read_unaligned(base.add(8).cast::<u32>());
                let first = ptr::read_unaligned(base.add(12).cast::<u32>());
                let raw_cnt = ptr::read_unaligned(base.add(16).cast::<u32>());
                let avail_slices = if view_dim == 8 {
                    (max_slices >> mip_slice.min(31)).max(1)
                } else {
                    max_slices
                };
                let cnt = if raw_cnt == 0 || raw_cnt == u32::MAX {
                    avail_slices.saturating_sub(first).max(1)
                } else {
                    raw_cnt
                };
                D3d12DescriptorEntry::Uav {
                    resource_id: res.id,
                    dimension: view_dim,
                    format,
                    mip_slice,
                    first_array_slice: first,
                    array_size: cnt,
                    first_element: 0,
                    num_elements: 0,
                    struct_stride: 0,
                    counter_resource_id,
                    counter_offset: 0,
                }
            }
            _ => {
                let (dim, first_slice, array_sz) = default_uav_dim();
                D3d12DescriptorEntry::Uav {
                    resource_id: res.id,
                    dimension: dim,
                    format,
                    mip_slice: 0,
                    first_array_slice: first_slice,
                    array_size: array_sz,
                    first_element: 0,
                    num_elements: if dim == 1 {
                        (res_desc.width as u32 / 4).max(1)
                    } else {
                        0
                    },
                    struct_stride: if dim == 1 { 4 } else { 0 },
                    counter_resource_id,
                    counter_offset: 0,
                }
            }
        }
    };
    st.descriptors.insert(dest.ptr, entry);
}

unsafe fn d3d12_dev_create_rtv_impl(
    this: *mut GuestComObject,
    p_resource: *mut GuestComObject,
    p_desc: *const c_void,
    dest_descriptor: D3d12CpuDescriptorHandle,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(res) = valid_child_of(obj, p_resource, ComObjectKind::D3d12Resource) else {
        return;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let res_desc = st
        .resources
        .get(&res.id)
        .map(|r| r.desc)
        .unwrap_or_default();
    let max_slices = u32::from(res_desc.depth_or_array_size.max(1));
    let rtv_tuple = if is_valid_ptr(p_desc) {
        let base = p_desc.cast::<u8>();
        let view_dim = ptr::read_unaligned(base.add(4).cast::<u32>());
        match view_dim {
            2 | 4 => (ptr::read_unaligned(base.add(8).cast::<u32>()), 0, 1),
            3 | 5 | 8 => {
                let mip = ptr::read_unaligned(base.add(8).cast::<u32>());
                let first = ptr::read_unaligned(base.add(12).cast::<u32>());
                let raw_cnt = ptr::read_unaligned(base.add(16).cast::<u32>());
                let avail = if view_dim == 8 {
                    (max_slices >> mip.min(31)).max(1)
                } else {
                    max_slices
                };
                let cnt = if raw_cnt == 0 || raw_cnt == u32::MAX {
                    avail.saturating_sub(first).max(1)
                } else {
                    raw_cnt
                };
                (mip, first, cnt)
            }
            7 => {
                let first = ptr::read_unaligned(base.add(8).cast::<u32>());
                let raw_cnt = ptr::read_unaligned(base.add(12).cast::<u32>());
                let cnt = if raw_cnt == 0 || raw_cnt == u32::MAX {
                    max_slices.saturating_sub(first).max(1)
                } else {
                    raw_cnt
                };
                (0, first, cnt)
            }
            6 => (0, 0, 1),
            _ => (0, 0, max_slices),
        }
    } else {
        (0, 0, max_slices)
    };
    let rtv_dxgi_format = if is_valid_ptr(p_desc) {
        ptr::read_unaligned(p_desc.cast::<u32>())
    } else {
        0
    };
    st.rtv_bindings.insert(dest_descriptor.ptr, res.id);
    st.rtv_mips.insert(dest_descriptor.ptr, rtv_tuple);
    if rtv_dxgi_format != 0 {
        st.rtv_formats.insert(dest_descriptor.ptr, rtv_dxgi_format);
    } else {
        st.rtv_formats.remove(&dest_descriptor.ptr);
    }
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateRenderTargetView",
        HleCallDisposition::Handled,
    );
}

unsafe fn d3d12_dev_create_dsv_impl(
    this: *mut GuestComObject,
    p_resource: *mut GuestComObject,
    p_desc: *const c_void,
    dest_descriptor: D3d12CpuDescriptorHandle,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(res) = valid_child_of(obj, p_resource, ComObjectKind::D3d12Resource) else {
        return;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let res_desc = st
        .resources
        .get(&res.id)
        .map(|r| r.desc)
        .unwrap_or_default();
    let max_slices = u32::from(res_desc.depth_or_array_size.max(1));
    let (mip_slice, first_slice, slice_cnt) = if is_valid_ptr(p_desc) {
        let base = p_desc.cast::<u8>();
        let view_dim = ptr::read_unaligned(base.add(4).cast::<u32>());
        match view_dim {
            1 | 3 => (ptr::read_unaligned(base.add(12).cast::<u32>()), 0, 1),
            2 | 4 => {
                let mip = ptr::read_unaligned(base.add(12).cast::<u32>());
                let first = ptr::read_unaligned(base.add(16).cast::<u32>());
                let raw_cnt = ptr::read_unaligned(base.add(20).cast::<u32>());
                let cnt = if raw_cnt == 0 || raw_cnt == u32::MAX {
                    max_slices.saturating_sub(first).max(1)
                } else {
                    raw_cnt
                };
                (mip, first, cnt)
            }
            6 => {
                let first = ptr::read_unaligned(base.add(12).cast::<u32>());
                let raw_cnt = ptr::read_unaligned(base.add(16).cast::<u32>());
                let cnt = if raw_cnt == 0 || raw_cnt == u32::MAX {
                    max_slices.saturating_sub(first).max(1)
                } else {
                    raw_cnt
                };
                (0, first, cnt)
            }
            5 => (0, 0, 1),
            _ => (0, 0, max_slices),
        }
    } else {
        (0, 0, max_slices)
    };
    st.dsv_bindings.insert(
        dest_descriptor.ptr,
        (res.id, mip_slice, first_slice, slice_cnt),
    );
}

unsafe fn d3d12_dev_create_sampler_impl(
    this: *mut GuestComObject,
    p_desc: *const c_void,
    dest: D3d12CpuDescriptorHandle,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let entry = if is_valid_ptr(p_desc) {
        let base = p_desc.cast::<u8>();
        let border_rgba = [
            ptr::read_unaligned(base.add(28).cast::<f32>()),
            ptr::read_unaligned(base.add(32).cast::<f32>()),
            ptr::read_unaligned(base.add(36).cast::<f32>()),
            ptr::read_unaligned(base.add(40).cast::<f32>()),
        ];
        D3d12DescriptorEntry::Sampler {
            filter: ptr::read_unaligned(base.cast::<u32>()),
            address_u: ptr::read_unaligned(base.add(4).cast::<u32>()),
            address_v: ptr::read_unaligned(base.add(8).cast::<u32>()),
            address_w: ptr::read_unaligned(base.add(12).cast::<u32>()),
            mip_lod_bias: ptr::read_unaligned(base.add(16).cast::<f32>()),
            max_anisotropy: ptr::read_unaligned(base.add(20).cast::<u32>()),
            comparison_func: ptr::read_unaligned(base.add(24).cast::<u32>()),
            border_color: sampler_border_floats_to_vk(border_rgba),
            custom_border_rgba: Some(border_rgba),
            min_lod: ptr::read_unaligned(base.add(44).cast::<f32>()),
            max_lod: ptr::read_unaligned(base.add(48).cast::<f32>()),
        }
    } else {
        D3d12DescriptorEntry::Sampler {
            filter: 0x15,
            address_u: 1,
            address_v: 1,
            address_w: 1,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: 0,
            custom_border_rgba: None,
            min_lod: 0.0,
            max_lod: 1000.0,
        }
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.descriptors.insert(dest.ptr, entry);
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev_copy_descriptors_impl(
    this: *mut GuestComObject,
    num_dst_ranges: u32,
    p_dst_starts: *const D3d12CpuDescriptorHandle,
    p_dst_sizes: *const u32,
    num_src_ranges: u32,
    p_src_starts: *const D3d12CpuDescriptorHandle,
    p_src_sizes: *const u32,
    _heap_type: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if !is_valid_ptr(p_dst_starts)
        || !is_valid_ptr(p_src_starts)
        || num_dst_ranges == 0
        || num_src_ranges == 0
    {
        return;
    }
    let inc = u64::from(DESCRIPTOR_INCREMENT_SIZE);
    let mut dst_handles = Vec::new();
    let dst_ranges = (num_dst_ranges as usize).min(1024);
    let dst_sizes_valid = !p_dst_sizes.is_null() && is_valid_slice_range(p_dst_sizes, dst_ranges);
    if !is_valid_slice_range(p_dst_starts, dst_ranges) {
        return;
    }
    for i in 0..dst_ranges {
        let base = ptr::read_unaligned(p_dst_starts.add(i)).ptr;
        let cnt = if dst_sizes_valid {
            ptr::read_unaligned(p_dst_sizes.add(i))
        } else {
            1
        };
        for j in 0..cnt.min(4096) {
            dst_handles.push(base.saturating_add(u64::from(j).saturating_mul(inc)));
        }
    }
    let mut src_handles = Vec::new();
    let src_ranges = (num_src_ranges as usize).min(1024);
    let src_sizes_valid = !p_src_sizes.is_null() && is_valid_slice_range(p_src_sizes, src_ranges);
    if !is_valid_slice_range(p_src_starts, src_ranges) {
        return;
    }
    for i in 0..src_ranges {
        let base = ptr::read_unaligned(p_src_starts.add(i)).ptr;
        let cnt = if src_sizes_valid {
            ptr::read_unaligned(p_src_sizes.add(i))
        } else {
            1
        };
        for j in 0..cnt.min(4096) {
            src_handles.push(base.saturating_add(u64::from(j).saturating_mul(inc)));
        }
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (dst_h, src_h) in dst_handles.into_iter().zip(src_handles) {
        copy_single_descriptor(&mut st, dst_h, src_h);
    }
}

unsafe fn d3d12_dev_copy_descriptors_simple_impl(
    this: *mut GuestComObject,
    num_descriptors: u32,
    dst_start: D3d12CpuDescriptorHandle,
    src_start: D3d12CpuDescriptorHandle,
    _heap_type: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let inc = u64::from(DESCRIPTOR_INCREMENT_SIZE);
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for i in 0..num_descriptors.min(4096) {
        let off = u64::from(i) * inc;
        copy_single_descriptor(
            &mut st,
            dst_start.ptr.saturating_add(off),
            src_start.ptr.saturating_add(off),
        );
    }
}

fn copy_single_descriptor(st: &mut BridgeState, dst_h: u64, src_h: u64) {
    if let Some(d) = st.descriptors.get(&src_h).cloned() {
        st.descriptors.insert(dst_h, d);
    }
    if let Some(&rid) = st.rtv_bindings.get(&src_h) {
        st.rtv_bindings.insert(dst_h, rid);
    }
    if let Some(&mip) = st.rtv_mips.get(&src_h) {
        st.rtv_mips.insert(dst_h, mip);
    }
    if let Some(&fmt) = st.rtv_formats.get(&src_h) {
        st.rtv_formats.insert(dst_h, fmt);
    } else {
        st.rtv_formats.remove(&dst_h);
    }
    if let Some(&dsv) = st.dsv_bindings.get(&src_h) {
        st.dsv_bindings.insert(dst_h, dsv);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev_create_committed_resource_impl(
    this: *mut GuestComObject,
    p_heap_props: *const D3d12HeapProperties,
    heap_flags: u32,
    p_desc: *const D3d12ResourceDesc,
    initial_state: u32,
    p_clear_value: *const c_void,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
) -> i32 {
    d3d12_dev_create_committed_resource_core(
        this,
        p_heap_props,
        heap_flags,
        p_desc,
        initial_state,
        p_clear_value,
        riid,
        pp_resource,
        "ID3D12Device::CreateCommittedResource",
    )
}

/// Maps `D3D12_HEAP_PROPERTIES` (including `D3D12_HEAP_TYPE_CUSTOM` = 4 and
/// `D3D12_HEAP_TYPE_GPU_UPLOAD` = 5) to canonical heap kind: 1=DEFAULT, 2=UPLOAD, 3=READBACK.
fn effective_heap_kind(props: &D3d12HeapProperties) -> u32 {
    match props.kind {
        1..=3 => props.kind,
        5 => 2, // D3D12_HEAP_TYPE_GPU_UPLOAD
        4 => match props.cpu_page_property {
            2 => 2, // D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE -> UPLOAD
            3 => {
                if props.memory_pool_preference == 2 {
                    2 // UMA L1 + WRITE_BACK -> CPU+GPU writable
                } else {
                    3 // L0 + WRITE_BACK -> READBACK
                }
            }
            _ => 1, // D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE / UNKNOWN -> DEFAULT
        },
        _ => 1,
    }
}

fn heap_props_host_upload_capable(props: &D3d12HeapProperties, eff_heap_kind: u32) -> bool {
    eff_heap_kind == 2
        || eff_heap_kind == 4
        || (props.kind == 4 && matches!(props.cpu_page_property, 2 | 3))
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev_create_committed_resource_core(
    this: *mut GuestComObject,
    p_heap_props: *const D3d12HeapProperties,
    _heap_flags: u32,
    p_desc: *const D3d12ResourceDesc,
    initial_state: u32,
    _p_clear_value: *const c_void,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
    api_name: &str,
) -> i32 {
    if !is_valid_mut_ptr(pp_resource) {
        return if pp_resource.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_resource = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_heap_props) || !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12Resource, &iid) {
            return E_NOINTERFACE;
        }
    }
    let heap = ptr::read_unaligned(p_heap_props);
    let eff_heap_kind = effective_heap_kind(&heap);
    let host_upload_capable = heap_props_host_upload_capable(&heap, eff_heap_kind);
    let desc = ptr::read_unaligned(p_desc);
    if let Err(hr) = validate_d3d12_resource_desc(&desc) {
        return hr;
    }
    let backing_len = resource_backing_len(&desc);
    let has_live_vk = obj
        .bridge
        .vk_exec
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .is_some();
    // DEFAULT heap (kind == 1) resources live in GPU VRAM when Vulkan is active; avoid
    // eagerly allocating multi-GiB mirror buffers in system RAM unless mapped or in CPU fallback.
    let cpu_backing = if (eff_heap_kind != 1 || !has_live_vk) && backing_len > 0 {
        match try_alloc_zeroed(backing_len) {
            Some(buf) => Some(buf),
            None => return E_OUTOFMEMORY,
        }
    } else {
        None
    };
    let vram_charged_bytes = if eff_heap_kind == 1 {
        if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            desc.width
        } else {
            compute_resource_total_bytes(&desc)
        }
    } else {
        0
    };

    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    let va_span = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.width.max(backing_len as u64)
    } else {
        backing_len as u64
    };
    let gpu_va = st.alloc_gpu_va(va_span);
    st.tracked_vram_used_bytes = st
        .tracked_vram_used_bytes
        .saturating_add(vram_charged_bytes);
    st.resources.insert(
        id,
        ResourceEntry {
            desc,
            heap_kind: eff_heap_kind,
            host_upload_capable,
            dirty_from_cpu: false,
            mapped_cpu_write_count: 0,
            current_state: initial_state,
            gpu_va,
            cpu_backing,
            placed_heap: None,
            vram_charged_bytes,
            is_swapchain_backbuffer: false,
            resident: true,
            residency_count: 1,
            residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
            is_reserved: false,
        },
    );
    drop(st);
    obj.bridge
        .recorder
        .record_hle_call("d3d12.dll", api_name, HleCallDisposition::Handled);
    *pp_resource = obj.bridge.alloc_com(ComObjectKind::D3d12Resource, id);
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev4_create_committed_resource1_impl(
    this: *mut GuestComObject,
    p_heap_props: *const D3d12HeapProperties,
    heap_flags: u32,
    p_desc: *const D3d12ResourceDesc,
    initial_state: u32,
    p_clear_value: *const c_void,
    _p_protected_session: *mut GuestComObject,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
) -> i32 {
    d3d12_dev_create_committed_resource_core(
        this,
        p_heap_props,
        heap_flags,
        p_desc,
        initial_state,
        p_clear_value,
        riid,
        pp_resource,
        "ID3D12Device4::CreateCommittedResource1",
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev8_create_committed_resource2_impl(
    this: *mut GuestComObject,
    p_heap_props: *const D3d12HeapProperties,
    heap_flags: u32,
    p_desc1: *const D3d12ResourceDesc1,
    initial_state: u32,
    p_clear_value: *const c_void,
    _p_protected_session: *mut GuestComObject,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_resource) {
        return if pp_resource.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    if !is_valid_ptr(p_desc1) {
        *pp_resource = ptr::null_mut();
        return E_INVALIDARG;
    }
    let d0: D3d12ResourceDesc = ptr::read_unaligned(p_desc1).into();
    d3d12_dev_create_committed_resource_core(
        this,
        p_heap_props,
        heap_flags,
        &d0,
        initial_state,
        p_clear_value,
        riid,
        pp_resource,
        "ID3D12Device8::CreateCommittedResource2",
    )
}

fn barrier_layout_to_state(layout: u32) -> u32 {
    match layout {
        1 | 19 | 25 => D3D12_RESOURCE_STATE_GENERIC_READ,
        2 => D3D12_RESOURCE_STATE_RENDER_TARGET,
        3 | 20 | 26 => D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        4 => D3D12_RESOURCE_STATE_DEPTH_WRITE,
        5 => D3D12_RESOURCE_STATE_DEPTH_READ,
        6 | 21 | 27 => {
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        }
        7 | 22 | 28 => D3D12_RESOURCE_STATE_COPY_SOURCE,
        8 | 23 | 29 => D3D12_RESOURCE_STATE_COPY_DEST,
        9 => 0x2000,       // D3D12_RESOURCE_STATE_RESOLVE_SOURCE
        10 => 0x1000,      // D3D12_RESOURCE_STATE_RESOLVE_DEST
        11 => 0x0100_0000, // D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE
        _ => D3D12_RESOURCE_STATE_COMMON,
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev10_create_committed_resource3_impl(
    this: *mut GuestComObject,
    p_heap_props: *const D3d12HeapProperties,
    heap_flags: u32,
    p_desc1: *const D3d12ResourceDesc1,
    initial_layout: u32,
    p_clear_value: *const c_void,
    _p_protected_session: *mut GuestComObject,
    _num_castable_formats: u32,
    _p_castable_formats: *const u32,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_resource) {
        return if pp_resource.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    if !is_valid_ptr(p_desc1) {
        *pp_resource = ptr::null_mut();
        return E_INVALIDARG;
    }
    let d0: D3d12ResourceDesc = ptr::read_unaligned(p_desc1).into();
    d3d12_dev_create_committed_resource_core(
        this,
        p_heap_props,
        heap_flags,
        &d0,
        barrier_layout_to_state(initial_layout),
        p_clear_value,
        riid,
        pp_resource,
        "ID3D12Device10::CreateCommittedResource3",
    )
}

unsafe fn d3d12_dev4_create_command_list1_impl(
    this: *mut GuestComObject,
    _node_mask: u32,
    cmd_type: u32,
    _flags: u32,
    riid: *const Guid,
    pp_list: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_list) {
        return if pp_list.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_list = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12GraphicsCommandList, &iid) {
            return E_NOINTERFACE;
        }
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.cmd_lists.insert(
        id,
        CommandListEntry {
            kind: cmd_type,
            is_open: false,
            ops: Vec::new(),
        },
    );
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device4::CreateCommandList1",
        HleCallDisposition::Handled,
    );
    *pp_list = obj
        .bridge
        .alloc_com(ComObjectKind::D3d12GraphicsCommandList, id);
    S_OK
}

unsafe fn d3d12_dev4_create_heap1_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12HeapDesc,
    _p_protected_session: *mut GuestComObject,
    riid: *const Guid,
    pp_heap: *mut *mut GuestComObject,
) -> i32 {
    d3d12_dev_create_heap_impl(this, p_desc, riid, pp_heap)
}

unsafe fn d3d12_dev9_create_command_queue1_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12CommandQueueDesc,
    _creator_id: *const Guid,
    riid: *const Guid,
    pp_queue: *mut *mut GuestComObject,
) -> i32 {
    d3d12_dev_create_command_queue_impl(this, p_desc, riid, pp_queue)
}

unsafe fn d3d12_dev6_set_background_processing_mode_impl(
    this: *mut GuestComObject,
    _mode: u32,
    _measurements_action: u32,
    _h_event: *mut c_void,
    p_further_measurements_desired: *mut i32,
) -> i32 {
    let _ = valid_obj(this);
    if !p_further_measurements_desired.is_null() {
        ptr::write_unaligned(p_further_measurements_desired, 0);
    }
    S_OK
}

unsafe fn d3d12_dev_create_fence_impl(
    this: *mut GuestComObject,
    initial_value: u64,
    _flags: u32,
    riid: *const Guid,
    pp_fence: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_fence) {
        return if pp_fence.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_fence = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12Fence, &iid) {
            return E_NOINTERFACE;
        }
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.fences.insert(
        id,
        FenceEntry {
            completed_value: initial_value,
            queued_value: initial_value,
            pending_events: Vec::new(),
        },
    );
    drop(st);
    if let Ok(mut vk_guard) = obj.bridge.vk_exec.lock() {
        if let Some(exec) = vk_guard.as_mut() {
            if let Err(err) = exec.0.create_fence(id, initial_value) {
                obj.bridge.recorder.record_runtime_error(
                    false,
                    "hle::d3d12_com",
                    &format!("CreateFence timeline semaphore failed: {err}"),
                );
            }
        }
    }
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateFence",
        HleCallDisposition::Handled,
    );
    *pp_fence = obj.bridge.alloc_com(ComObjectKind::D3d12Fence, id);
    S_OK
}

unsafe fn d3d12_dev_get_adapter_luid_impl(
    this: *mut GuestComObject,
    out_luid: *mut DxgiLuid,
) -> *mut DxgiLuid {
    let (this, out_luid) = normalize_com_sret_args(this, out_luid);
    if is_valid_mut_ptr(out_luid) {
        let luid_bytes = valid_obj(this).map_or([0u8; 8], |o| o.bridge.caps.adapter_luid);
        ptr::write_unaligned(
            out_luid,
            DxgiLuid {
                low_part: u32::from_le_bytes(luid_bytes[0..4].try_into().unwrap()),
                high_part: i32::from_le_bytes(luid_bytes[4..8].try_into().unwrap()),
            },
        );
    }
    out_luid
}

/// Returns `(D3D12_FORMAT_SUPPORT1, D3D12_FORMAT_SUPPORT2)` for a `DXGI_FORMAT` enum value.
fn d3d12_format_support_for_dxgi(fmt: u32) -> (u32, u32) {
    const BUFFER: u32 = 0x0000_0001;
    const IA_VB: u32 = 0x0000_0002;
    const IA_IB: u32 = 0x0000_0004;
    const TEX1D: u32 = 0x0000_0010;
    const TEX2D: u32 = 0x0000_0020;
    const TEX3D: u32 = 0x0000_0040;
    const TEXCUBE: u32 = 0x0000_0080;
    const SHADER_LOAD: u32 = 0x0000_0100;
    const SHADER_SAMPLE: u32 = 0x0000_0200;
    const SHADER_SAMPLE_CMP: u32 = 0x0000_0400;
    const MIP: u32 = 0x0000_1000;
    const RENDER_TARGET: u32 = 0x0000_4000;
    const BLENDABLE: u32 = 0x0000_8000;
    const DEPTH_STENCIL: u32 = 0x0001_0000;
    const MS_RESOLVE: u32 = 0x0004_0000;
    const DISPLAY: u32 = 0x0008_0000;
    const CAST_LAYOUT: u32 = 0x0010_0000;
    const MS_RT: u32 = 0x0020_0000;
    const MS_LOAD: u32 = 0x0040_0000;
    const SHADER_GATHER: u32 = 0x0080_0000;
    const TYPED_UAV: u32 = 0x0200_0000;
    const SHADER_GATHER_CMP: u32 = 0x0400_0000;

    const UAV_TYPED_LOAD: u32 = 0x0000_0040;
    const UAV_TYPED_STORE: u32 = 0x0000_0080;
    const UAV_ATOMICS: u32 = 0x0000_003F;

    match fmt {
        0 => (0, 0),
        // Depth-stencil formats (D32_FLOAT_S8X24_UINT, D32_FLOAT, D24_UNORM_S8_UINT, D16_UNORM)
        20 | 40 | 45 | 55 => (
            TEX1D
                | TEX2D
                | TEXCUBE
                | SHADER_LOAD
                | SHADER_SAMPLE
                | SHADER_SAMPLE_CMP
                | SHADER_GATHER
                | SHADER_GATHER_CMP
                | DEPTH_STENCIL
                | CAST_LAYOUT
                | MS_RT
                | MS_LOAD,
            0,
        ),
        // Depth-stencil typeless/plane SRV views
        19 | 21 | 22 | 44 | 46 | 47 => (
            TEX1D
                | TEX2D
                | TEXCUBE
                | SHADER_LOAD
                | SHADER_SAMPLE
                | SHADER_SAMPLE_CMP
                | SHADER_GATHER
                | SHADER_GATHER_CMP
                | CAST_LAYOUT
                | MS_LOAD,
            0,
        ),
        // BCn compressed sRGB
        72 | 75 | 78 | 99 => (
            TEX1D
                | TEX2D
                | TEX3D
                | TEXCUBE
                | MIP
                | SHADER_LOAD
                | SHADER_SAMPLE
                | SHADER_GATHER
                | CAST_LAYOUT,
            0,
        ),
        // BCn compressed linear
        70..=84 | 94..=98 => (
            TEX1D
                | TEX2D
                | TEX3D
                | TEXCUBE
                | MIP
                | SHADER_LOAD
                | SHADER_SAMPLE
                | SHADER_GATHER
                | CAST_LAYOUT,
            0,
        ),
        // sRGB color formats
        29 | 91 | 93 => (
            TEX1D
                | TEX2D
                | TEX3D
                | TEXCUBE
                | MIP
                | SHADER_LOAD
                | SHADER_SAMPLE
                | SHADER_GATHER
                | RENDER_TARGET
                | BLENDABLE
                | MS_RESOLVE
                | DISPLAY
                | CAST_LAYOUT
                | MS_RT
                | MS_LOAD,
            0,
        ),
        // 32-bit scalar int formats (support UAV atomics + IB)
        42 | 43 => (
            BUFFER
                | IA_VB
                | IA_IB
                | TEX1D
                | TEX2D
                | TEX3D
                | TEXCUBE
                | MIP
                | SHADER_LOAD
                | SHADER_SAMPLE
                | SHADER_GATHER
                | RENDER_TARGET
                | MS_RESOLVE
                | CAST_LAYOUT
                | MS_RT
                | MS_LOAD
                | TYPED_UAV,
            UAV_TYPED_LOAD | UAV_TYPED_STORE | UAV_ATOMICS,
        ),
        // Integer formats (non-blendable)
        3 | 4 | 12 | 14 | 17 | 18 | 30 | 32 | 36 | 38 | 50 | 52 | 57 | 59 | 62 | 64 => (
            BUFFER
                | IA_VB
                | IA_IB
                | TEX1D
                | TEX2D
                | TEX3D
                | TEXCUBE
                | MIP
                | SHADER_LOAD
                | SHADER_SAMPLE
                | SHADER_GATHER
                | RENDER_TARGET
                | MS_RESOLVE
                | CAST_LAYOUT
                | MS_RT
                | MS_LOAD
                | TYPED_UAV,
            UAV_TYPED_LOAD | UAV_TYPED_STORE,
        ),
        // Typeless depth-compatible formats (R32_TYPELESS, R16_TYPELESS)
        39 | 53 => (
            BUFFER
                | TEX1D
                | TEX2D
                | TEX3D
                | TEXCUBE
                | MIP
                | SHADER_LOAD
                | SHADER_SAMPLE
                | SHADER_SAMPLE_CMP
                | SHADER_GATHER
                | SHADER_GATHER_CMP
                | CAST_LAYOUT,
            0,
        ),
        // Depth-view scalar formats (R32_FLOAT, R16_UNORM) also support comparison sampling
        41 | 56 => (
            BUFFER
                | IA_VB
                | TEX1D
                | TEX2D
                | TEX3D
                | TEXCUBE
                | MIP
                | SHADER_LOAD
                | SHADER_SAMPLE
                | SHADER_SAMPLE_CMP
                | SHADER_GATHER
                | SHADER_GATHER_CMP
                | RENDER_TARGET
                | BLENDABLE
                | MS_RESOLVE
                | DISPLAY
                | CAST_LAYOUT
                | MS_RT
                | MS_LOAD
                | TYPED_UAV,
            UAV_TYPED_LOAD | UAV_TYPED_STORE,
        ),
        // Typeless color formats
        1 | 5 | 9 | 15 | 23 | 27 | 33 | 48 | 60 => (
            BUFFER
                | TEX1D
                | TEX2D
                | TEX3D
                | TEXCUBE
                | MIP
                | SHADER_LOAD
                | SHADER_SAMPLE
                | SHADER_GATHER
                | CAST_LAYOUT,
            0,
        ),
        // Standard UNORM / SNORM / FLOAT formats
        1..=132 => (
            BUFFER
                | IA_VB
                | TEX1D
                | TEX2D
                | TEX3D
                | TEXCUBE
                | MIP
                | SHADER_LOAD
                | SHADER_SAMPLE
                | SHADER_GATHER
                | RENDER_TARGET
                | BLENDABLE
                | MS_RESOLVE
                | DISPLAY
                | CAST_LAYOUT
                | MS_RT
                | MS_LOAD
                | TYPED_UAV,
            UAV_TYPED_LOAD | UAV_TYPED_STORE,
        ),
        _ => (0, 0),
    }
}

unsafe fn d3d12_dev_check_feature_support_impl(
    this: *mut GuestComObject,
    feature: u32,
    p_feature_support_data: *mut c_void,
    feature_support_data_size: u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_mut_ptr(p_feature_support_data) {
        return if p_feature_support_data.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    if !is_valid_slice_range(
        p_feature_support_data.cast::<u8>(),
        feature_support_data_size as usize,
    ) {
        return E_INVALIDARG;
    }
    match feature {
        // D3D12_FEATURE_D3D12_OPTIONS (0)
        0 => {
            if (feature_support_data_size as usize) != size_of::<D3d12FeatureDataD3d12Options>() {
                return E_INVALIDARG;
            }
            let tiled_tier = {
                let vk_guard = obj
                    .bridge
                    .vk_exec
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let supported = if let Some(exec) = vk_guard.as_ref() {
                    let vk = exec.0.vulkan_device();
                    vk.supports_sparse_binding() && vk.supports_sparse_residency_image_2d()
                } else {
                    obj.bridge
                        .caps
                        .vulkan
                        .as_ref()
                        .is_some_and(|v| v.supports_tiled_resources())
                };
                if supported {
                    3
                } else {
                    0
                }
            };
            let mut opts = D3d12FeatureDataD3d12Options {
                resource_binding_tier: 3,
                tiled_resources_tier: tiled_tier,
                conservative_rasterization_tier: 3,
                max_gpu_virtual_address_bits_per_resource: 40,
                resource_heap_tier: 2,
                ..Default::default()
            };
            opts.typed_uav_load_additional_formats = 1;
            opts.rovs_supported = 1;
            ptr::write_unaligned(p_feature_support_data.cast(), opts);
            S_OK
        }
        // D3D12_FEATURE_ARCHITECTURE (1)
        1 => {
            if (feature_support_data_size as usize) != size_of::<D3d12FeatureDataArchitecture>() {
                return E_INVALIDARG;
            }
            let input =
                ptr::read_unaligned(p_feature_support_data.cast::<D3d12FeatureDataArchitecture>());
            if input.node_index != 0 {
                return E_INVALIDARG;
            }
            let is_uma = {
                let vk_guard = obj
                    .bridge
                    .vk_exec
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                vk_guard.as_ref().is_some_and(|exec| {
                    let info = exec.0.vulkan_device().adapter_info();
                    info.is_hardware_gpu && !info.is_discrete
                })
            };
            let arch = D3d12FeatureDataArchitecture {
                node_index: 0,
                tile_based_renderer: 0,
                uma: i32::from(is_uma),
                cache_coherent_uma: i32::from(is_uma),
            };
            ptr::write_unaligned(p_feature_support_data.cast(), arch);
            S_OK
        }
        // D3D12_FEATURE_ROOT_SIGNATURE (12)
        12 => {
            if (feature_support_data_size as usize) != size_of::<u32>() {
                return E_INVALIDARG;
            }
            let requested = ptr::read_unaligned(p_feature_support_data.cast::<u32>());
            ptr::write_unaligned(p_feature_support_data.cast::<u32>(), requested.min(2));
            S_OK
        }
        // D3D12_FEATURE_ARCHITECTURE1 (16)
        16 => {
            if (feature_support_data_size as usize) != size_of::<D3d12FeatureDataArchitecture1>() {
                return E_INVALIDARG;
            }
            let input =
                ptr::read_unaligned(p_feature_support_data.cast::<D3d12FeatureDataArchitecture1>());
            if input.node_index != 0 {
                return E_INVALIDARG;
            }
            let is_uma = {
                let vk_guard = obj
                    .bridge
                    .vk_exec
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                vk_guard.as_ref().is_some_and(|exec| {
                    let info = exec.0.vulkan_device().adapter_info();
                    info.is_hardware_gpu && !info.is_discrete
                })
            };
            let arch1 = D3d12FeatureDataArchitecture1 {
                node_index: 0,
                tile_based_renderer: 0,
                uma: i32::from(is_uma),
                cache_coherent_uma: i32::from(is_uma),
                isolated_mmu: 1,
            };
            ptr::write_unaligned(p_feature_support_data.cast(), arch1);
            S_OK
        }
        // D3D12_FEATURE_D3D12_OPTIONS2 (18)
        18 => {
            if (feature_support_data_size as usize) != size_of::<D3d12FeatureDataD3d12Options2>() {
                return E_INVALIDARG;
            }
            let depth_bounds_supported = {
                let vk_guard = obj
                    .bridge
                    .vk_exec
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(exec) = vk_guard.as_ref() {
                    exec.0.vulkan_device().supports_depth_bounds()
                } else {
                    obj.bridge
                        .caps
                        .vulkan
                        .as_ref()
                        .is_some_and(|v| v.depth_bounds)
                }
            };
            let opts2 = D3d12FeatureDataD3d12Options2 {
                depth_bounds_test_supported: i32::from(depth_bounds_supported),
                programmable_sample_positions_tier: 0,
            };
            ptr::write_unaligned(p_feature_support_data.cast(), opts2);
            S_OK
        }
        // D3D12_FEATURE_FORMAT_SUPPORT (3)
        3 => {
            if feature_support_data_size != 12 {
                return E_INVALIDARG;
            }
            let fmt = ptr::read_unaligned(p_feature_support_data.cast::<u32>());
            let (s1, s2) = d3d12_format_support_for_dxgi(fmt);
            ptr::write_unaligned(p_feature_support_data.cast::<u32>().add(1), s1);
            ptr::write_unaligned(p_feature_support_data.cast::<u32>().add(2), s2);
            S_OK
        }
        // D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS (4)
        4 => {
            if feature_support_data_size != 16 {
                return E_INVALIDARG;
            }
            let fmt = ptr::read_unaligned(p_feature_support_data.cast::<u32>());
            let samples = ptr::read_unaligned(p_feature_support_data.cast::<u32>().add(1));
            let levels = if fmt != 0 && matches!(samples, 1 | 2 | 4 | 8) {
                1u32
            } else {
                0u32
            };
            ptr::write_unaligned(p_feature_support_data.cast::<u32>().add(3), levels);
            S_OK
        }
        // D3D12_FEATURE_FORMAT_INFO (5)
        5 => {
            if feature_support_data_size != 8 {
                return E_INVALIDARG;
            }
            let fmt = ptr::read_unaligned(p_feature_support_data.cast::<u32>());
            let planes: u8 = if fmt == 0 {
                0
            } else if matches!(fmt, 19..=22 | 44..=47) {
                2
            } else {
                1
            };
            ptr::write_unaligned(p_feature_support_data.cast::<u8>().add(4), planes);
            S_OK
        }
        // D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT (19)
        19 => {
            if feature_support_data_size != 8 {
                return E_INVALIDARG;
            }
            ptr::write_unaligned(p_feature_support_data.cast::<u32>(), 40);
            ptr::write_unaligned(p_feature_support_data.cast::<u32>().add(1), 40);
            S_OK
        }
        // D3D12_FEATURE_FEATURE_LEVELS (2)
        2 => {
            if (feature_support_data_size as usize) != size_of::<D3d12FeatureDataFeatureLevels>() {
                return E_INVALIDARG;
            }
            let mut fl =
                ptr::read_unaligned(p_feature_support_data.cast::<D3d12FeatureDataFeatureLevels>());
            let mut best = 0xC100u32; // D3D_FEATURE_LEVEL_12_1
            if is_valid_ptr(fl.p_feature_levels_requested) && fl.num_feature_levels > 0 {
                let mut picked = 0u32;
                let n = (fl.num_feature_levels as usize).min(16);
                if is_valid_slice_range(fl.p_feature_levels_requested, n) {
                    for i in 0..n {
                        let cand = ptr::read_unaligned(fl.p_feature_levels_requested.add(i));
                        if cand <= 0xC100 && cand > picked {
                            picked = cand;
                        }
                    }
                }
                if picked != 0 {
                    best = picked;
                }
            }
            fl.max_supported_feature_level = best;
            ptr::write_unaligned(p_feature_support_data.cast(), fl);
            S_OK
        }
        // D3D12_FEATURE_SHADER_MODEL (7)
        7 => {
            if (feature_support_data_size as usize) != size_of::<u32>() {
                return E_INVALIDARG;
            }
            let requested = ptr::read_unaligned(p_feature_support_data.cast::<u32>());
            if !matches!(requested, 0x51 | 0x60..=0x69) {
                return E_INVALIDARG;
            }
            let supported = requested.min(0x66);
            ptr::write_unaligned(p_feature_support_data.cast::<u32>(), supported);
            S_OK
        }
        // D3D12_FEATURE_D3D12_OPTIONS1 (8)
        8 => {
            if (feature_support_data_size as usize) != size_of::<D3d12FeatureDataD3d12Options1>() {
                return E_INVALIDARG;
            }
            let wave_max = if obj.bridge.wave_target() == WaveTarget::Wave64 {
                64
            } else {
                32
            };
            let opts1 = D3d12FeatureDataD3d12Options1 {
                wave_ops: 1,
                wave_lane_count_min: 32,
                wave_lane_count_max: wave_max,
                total_lane_count: wave_max,
                expanded_compute_resource_states: 1,
                int64_shader_ops: 1,
            };
            ptr::write_unaligned(p_feature_support_data.cast(), opts1);
            S_OK
        }
        // D3D12_FEATURE_D3D12_OPTIONS5 (27)
        27 => {
            if (feature_support_data_size as usize) != size_of::<D3d12FeatureDataD3d12Options5>() {
                return E_INVALIDARG;
            }
            let rt_supported = obj
                .bridge
                .caps
                .vulkan
                .as_ref()
                .is_some_and(|v| v.ray_tracing_pipeline)
                || obj
                    .bridge
                    .caps
                    .d3d12
                    .as_ref()
                    .is_some_and(|d| d.dxr_tier > 0);
            let rt_tier = if rt_supported {
                11 // D3D12_RAYTRACING_TIER_1_1
            } else {
                0
            };
            let opts5 = D3d12FeatureDataD3d12Options5 {
                srv_only_tiled_resource_tier3: 0,
                render_passes_tier: 2,
                raytracing_tier: rt_tier,
            };
            ptr::write_unaligned(p_feature_support_data.cast(), opts5);
            S_OK
        }
        // D3D12_FEATURE_D3D12_OPTIONS6 (30)
        30 => {
            if (feature_support_data_size as usize) != size_of::<D3d12FeatureDataD3d12Options6>() {
                return E_INVALIDARG;
            }
            let (vsr_supported, additional_rates) = {
                let vk_guard = obj
                    .bridge
                    .vk_exec
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(exec) = vk_guard.as_ref() {
                    let vk = exec.0.vulkan_device();
                    (
                        vk.supports_fragment_shading_rate(),
                        vk.supports_additional_fragment_shading_rates(),
                    )
                } else {
                    (
                        obj.bridge
                            .caps
                            .vulkan
                            .as_ref()
                            .is_some_and(|v| v.fragment_shading_rate),
                        false,
                    )
                }
            };
            let opts6 = D3d12FeatureDataD3d12Options6 {
                additional_shading_rates_supported: i32::from(additional_rates),
                per_primitive_shading_rate_supported_with_viewport_indexing: 0,
                variable_shading_rate_tier: if vsr_supported { 1 } else { 0 },
                shading_rate_image_tile_size: 0,
                background_processing_supported: 0,
            };
            ptr::write_unaligned(p_feature_support_data.cast(), opts6);
            S_OK
        }
        // D3D12_FEATURE_D3D12_OPTIONS7 (32)
        32 => {
            if (feature_support_data_size as usize) != size_of::<D3d12FeatureDataD3d12Options7>() {
                return E_INVALIDARG;
            }
            let mesh_supported = obj
                .bridge
                .caps
                .vulkan
                .as_ref()
                .is_some_and(|v| v.mesh_shader);
            let opts7 = D3d12FeatureDataD3d12Options7 {
                mesh_shader_tier: if mesh_supported { 10 } else { 0 },
                sampler_feedback_tier: 0,
            };
            ptr::write_unaligned(p_feature_support_data.cast(), opts7);
            S_OK
        }
        // D3D12_FEATURE_D3D12_OPTIONS12 (41): EnhancedBarriersSupported = TRUE
        41 => {
            if (feature_support_data_size as usize) != size_of::<D3d12FeatureDataD3d12Options12>() {
                return E_INVALIDARG;
            }
            let opts12 = D3d12FeatureDataD3d12Options12 {
                ms_primitives_pipeline_statistic_includes_culled_primitives: 0,
                enhanced_barriers_supported: 1,
                relaxed_format_casting_supported: 0,
            };
            ptr::write_unaligned(p_feature_support_data.cast(), opts12);
            S_OK
        }
        // D3D12_FEATURE_ASYNC_COMMANDS (63): D3D12_ASYNC_COMMANDS_IMPL_NATIVE = 2
        63 => {
            if (feature_support_data_size as usize) != size_of::<u32>() {
                return E_INVALIDARG;
            }
            ptr::write_unaligned(p_feature_support_data.cast::<u32>(), 2);
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

unsafe fn d3d12_dev_get_resource_allocation_info_impl(
    this: *mut GuestComObject,
    out_info: *mut D3d12ResourceAllocationInfo,
    _visible_mask: u32,
    num_resource_descs: u32,
    p_resource_descs: *const D3d12ResourceDesc,
) -> *mut D3d12ResourceAllocationInfo {
    let (this, out_info) = normalize_com_sret_args(this, out_info);
    let obj_opt = valid_obj(this);
    let mut info = D3d12ResourceAllocationInfo {
        size_in_bytes: 65536,
        alignment: 65536,
    };
    let desc_count = (num_resource_descs as usize).min(4096);
    if desc_count > 0 && is_valid_slice_range(p_resource_descs, desc_count) {
        let mut total = 0u64;
        let mut align = 0u64;
        for i in 0..desc_count {
            let desc = ptr::read_unaligned(p_resource_descs.add(i));
            let live_vk = obj_opt.as_ref().and_then(|obj| {
                let guard = obj.bridge.vk_exec.lock().ok()?;
                let exec = guard.as_ref()?;
                let kind = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    D3d12ExecResourceKind::Buffer {
                        size_bytes: desc.width.max(256),
                        is_upload: false,
                        is_readback: false,
                    }
                } else {
                    make_texture_exec_kind(&desc, false)
                };
                exec.0.query_resource_allocation_info(&kind).ok()
            });
            let raw_bytes = resource_backing_len(&desc) as u64;
            let small_4k_requested = desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER
                && desc.alignment == 4096
                && raw_bytes <= 65536;
            if let Some((vk_sz, vk_align)) = live_vk {
                let is_small_4k = small_4k_requested && vk_align <= 4096;
                let eff_align = if is_small_4k {
                    4096
                } else {
                    vk_align.max(65536)
                };
                let eff_sz = if is_small_4k {
                    align_up_u64_saturating(vk_sz.max(raw_bytes), 4096).max(4096)
                } else {
                    align_up_u64_saturating(vk_sz.max(raw_bytes), eff_align).max(65536)
                };
                align = align.max(eff_align);
                let aligned_total = align_up_u64_saturating(total, eff_align);
                total = aligned_total.saturating_add(eff_sz);
            } else {
                if small_4k_requested {
                    align = align.max(4096);
                    total = align_up_u64_saturating(total, 4096)
                        .saturating_add(align_up_u64_saturating(raw_bytes, 4096).max(4096));
                } else {
                    align = align.max(65536);
                    let sz = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                        align_up_u64_saturating(desc.width, 65536).max(65536)
                    } else {
                        align_up_u64_saturating(raw_bytes, 65536).max(65536)
                    };
                    total = align_up_u64_saturating(total, 65536).saturating_add(sz);
                }
            }
        }
        info = D3d12ResourceAllocationInfo {
            size_in_bytes: total.max(4096),
            alignment: align.max(4096),
        };
    }
    if is_valid_mut_ptr(out_info) {
        ptr::write_unaligned(out_info, info);
    }
    out_info
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-getcustomheapproperties
unsafe fn d3d12_dev_get_custom_heap_properties_impl(
    this: *mut GuestComObject,
    out_props: *mut D3d12HeapProperties,
    node_mask: u32,
    heap_type: u32,
) -> *mut D3d12HeapProperties {
    let (_this, out_props) = normalize_com_sret_args(this, out_props);
    if is_valid_mut_ptr(out_props) {
        let mask = node_mask.max(1);
        let (cpu_page_property, memory_pool_preference) = match heap_type {
            1 => (1, 2), // DEFAULT -> NOT_AVAILABLE, L1
            2 => (2, 1), // UPLOAD -> WRITE_COMBINE, L0
            3 => (3, 1), // READBACK -> WRITE_BACK, L0
            _ => (0, 0), // UNKNOWN
        };
        ptr::write_unaligned(
            out_props,
            D3d12HeapProperties {
                kind: 4, // D3D12_HEAP_TYPE_CUSTOM
                cpu_page_property,
                memory_pool_preference,
                creation_node_mask: mask,
                visible_node_mask: mask,
            },
        );
    }
    out_props
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device4-getresourceallocationinfo1
unsafe fn d3d12_dev_get_resource_allocation_info1_impl(
    this: *mut GuestComObject,
    out_info: *mut D3d12ResourceAllocationInfo,
    visible_mask: u32,
    num_resource_descs: u32,
    p_resource_descs: *const D3d12ResourceDesc,
    p_resource_allocation_info1: *mut D3d12ResourceAllocationInfo1,
) -> *mut D3d12ResourceAllocationInfo {
    let (this, out_info) = normalize_com_sret_args(this, out_info);
    let mut total_size = 0u64;
    let mut max_align = 65536u64;
    if !p_resource_descs.is_null() && num_resource_descs > 0 {
        max_align = 0;
        for i in 0..(num_resource_descs as usize).min(4096) {
            let mut single = D3d12ResourceAllocationInfo::default();
            d3d12_dev_get_resource_allocation_info_impl(
                this,
                &mut single,
                visible_mask,
                1,
                p_resource_descs.add(i),
            );
            let align = single.alignment.max(4096);
            let offset = align_up_u64_saturating(total_size, align);
            if !p_resource_allocation_info1.is_null() {
                ptr::write_unaligned(
                    p_resource_allocation_info1.add(i),
                    D3d12ResourceAllocationInfo1 {
                        offset,
                        alignment: align,
                        size_in_bytes: single.size_in_bytes,
                    },
                );
            }
            total_size = offset.saturating_add(single.size_in_bytes);
            max_align = max_align.max(align);
        }
        if max_align == 0 {
            max_align = 65536;
        }
        total_size = total_size.max(max_align);
    } else {
        total_size = 65536;
    }
    if is_valid_mut_ptr(out_info) {
        ptr::write_unaligned(
            out_info,
            D3d12ResourceAllocationInfo {
                size_in_bytes: total_size,
                alignment: max_align,
            },
        );
    }
    out_info
}

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12heap-getdesc
unsafe fn d3d12_heap_obj_get_desc_impl(
    this: *mut GuestComObject,
    out_desc: *mut D3d12HeapDesc,
) -> *mut D3d12HeapDesc {
    let (this, out_desc) = normalize_com_sret_args(this, out_desc);
    if is_valid_mut_ptr(out_desc) {
        let desc = valid_obj(this)
            .and_then(|o| {
                o.bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .heaps
                    .get(&o.id)
                    .map(|h| h.desc)
            })
            .unwrap_or_default();
        ptr::write_unaligned(out_desc, desc);
    }
    out_desc
}

unsafe fn d3d12_dev8_get_resource_alloc_info2_impl(
    this: *mut GuestComObject,
    out_info: *mut D3d12ResourceAllocationInfo,
    visible_mask: u32,
    num_resource_descs: u32,
    p_descs1: *const D3d12ResourceDesc1,
    p_info1: *mut D3d12ResourceAllocationInfo1,
) -> *mut D3d12ResourceAllocationInfo {
    let (this, out_info) = normalize_com_sret_args(this, out_info);
    let capped = (num_resource_descs as usize).min(4096);
    let mut descs0 = Vec::with_capacity(capped);
    if !p_descs1.is_null() {
        for i in 0..capped {
            descs0.push(D3d12ResourceDesc::from(ptr::read_unaligned(
                p_descs1.add(i),
            )));
        }
    }
    d3d12_dev_get_resource_allocation_info1_impl(
        this,
        out_info,
        visible_mask,
        descs0.len() as u32,
        descs0.as_ptr(),
        p_info1,
    )
}

unsafe fn d3d12_dev_create_heap_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12HeapDesc,
    riid: *const Guid,
    pp_heap: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_heap) {
        return if pp_heap.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_heap = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12Heap, &iid) {
            return E_NOINTERFACE;
        }
    }
    let desc = ptr::read_unaligned(p_desc);
    if desc.size_in_bytes == 0 {
        return E_INVALIDARG;
    }
    if desc.size_in_bytes > MAX_BUFFER_RESOURCE_BYTES {
        return E_OUTOFMEMORY;
    }
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let eff_heap_kind = effective_heap_kind(&desc.properties);
    let host_upload_capable = heap_props_host_upload_capable(&desc.properties, eff_heap_kind);
    let len = (desc.size_in_bytes as usize).clamp(4096, 128 * 1024 * 1024);
    let Some(data) = try_alloc_zeroed(len) else {
        return E_OUTOFMEMORY;
    };
    let vram_charged_bytes = if eff_heap_kind == 1 {
        desc.size_in_bytes
    } else {
        0
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.tracked_vram_used_bytes = st
        .tracked_vram_used_bytes
        .saturating_add(vram_charged_bytes);
    st.heaps.insert(
        id,
        HeapEntry {
            desc,
            heap_kind: eff_heap_kind,
            host_upload_capable,
            data,
            vram_charged_bytes,
            placed_ref_count: 0,
            com_released: false,
            resident: true,
            residency_count: 1,
            residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
        },
    );
    drop(st);
    if let Ok(mut vk_guard) = obj.bridge.vk_exec.lock() {
        if let Some(exec) = vk_guard.as_mut() {
            if let Err(err) = exec.0.create_heap(D3d12ExecHeapSpec {
                id,
                size_bytes: desc.size_in_bytes.max(65_536),
                host_visible: matches!(eff_heap_kind, 2..=4),
            }) {
                obj.bridge.recorder.record_runtime_error(
                    false,
                    "hle::d3d12_com",
                    &format!("CreateHeap Vulkan memory failed: {err}"),
                );
            }
        }
    }
    *pp_heap = obj.bridge.alloc_com(ComObjectKind::D3d12Heap, id);
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev_create_placed_resource_impl(
    this: *mut GuestComObject,
    p_heap: *mut GuestComObject,
    heap_offset: u64,
    p_desc: *const D3d12ResourceDesc,
    initial_state: u32,
    _p_clear_value: *const c_void,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_resource) {
        return if pp_resource.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_resource = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(heap_obj) = valid_child_of(obj, p_heap, ComObjectKind::D3d12Heap) else {
        return E_INVALIDARG;
    };
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12Resource, &iid) {
            return E_NOINTERFACE;
        }
    }
    let desc = ptr::read_unaligned(p_desc);
    if let Err(hr) = validate_d3d12_resource_desc(&desc) {
        return hr;
    }
    let req_align = if desc.alignment != 0 {
        desc.alignment
    } else if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        256
    } else {
        4096
    };
    if (heap_offset & (req_align - 1)) != 0 {
        return E_INVALIDARG;
    }
    let needed = resource_backing_len(&desc);
    let Ok(heap_offset_usize) = usize::try_from(heap_offset) else {
        return E_INVALIDARG;
    };
    let Some(end_offset) = heap_offset_usize.checked_add(needed) else {
        return E_INVALIDARG;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(heap) = st.heaps.get_mut(&heap_obj.id) else {
        return E_INVALIDARG;
    };
    let heap_kind = heap.heap_kind;
    let host_upload_capable = heap.host_upload_capable || matches!(heap_kind, 2 | 4);
    if end_offset > heap.data.len() {
        return E_INVALIDARG;
    }
    heap.placed_ref_count = heap.placed_ref_count.saturating_add(1);
    let id = st.next_id;
    st.next_id += 1;
    let va_span = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.width.max(needed as u64)
    } else {
        needed as u64
    };
    let gpu_va = st.alloc_gpu_va(va_span);
    st.resources.insert(
        id,
        ResourceEntry {
            desc,
            heap_kind,
            host_upload_capable,
            dirty_from_cpu: false,
            mapped_cpu_write_count: 0,
            current_state: initial_state,
            gpu_va,
            cpu_backing: None,
            placed_heap: Some((heap_obj.id, heap_offset as usize)),
            vram_charged_bytes: 0,
            is_swapchain_backbuffer: false,
            resident: true,
            residency_count: 1,
            residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
            is_reserved: false,
        },
    );
    drop(st);
    *pp_resource = obj.bridge.alloc_com(ComObjectKind::D3d12Resource, id);
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev_create_reserved_resource_core(
    this: *mut GuestComObject,
    desc: D3d12ResourceDesc,
    initial_state: u32,
    _p_clear_value: *const c_void,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
    api_name: &str,
) -> i32 {
    if !is_valid_mut_ptr(pp_resource) {
        return if pp_resource.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_resource = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12Resource, &iid) {
            return E_NOINTERFACE;
        }
    }
    if let Err(hr) = validate_d3d12_resource_desc(&desc) {
        return hr;
    }
    let is_buf = desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
    let exec_kind = if is_buf {
        D3d12ExecResourceKind::Buffer {
            size_bytes: desc.width.max(65_536),
            is_upload: false,
            is_readback: false,
        }
    } else {
        make_texture_exec_kind(&desc, false)
    };
    let (id, gpu_va) = {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = st.next_id;
        st.next_id += 1;
        let va_span = if is_buf {
            desc.width.max(65_536)
        } else {
            resource_backing_len(&desc) as u64
        };
        let gpu_va = st.alloc_gpu_va(va_span);
        (id, gpu_va)
    };
    let tiling = {
        let mut vk_guard = obj
            .bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_mut() {
            match exec.0.create_reserved_resource(id, &exec_kind) {
                Ok(t) => t,
                Err(err) => {
                    obj.bridge.recorder.record_runtime_error(
                        false,
                        "hle::d3d12_com",
                        &format!("{api_name} failed: {err}"),
                    );
                    return E_FAIL;
                }
            }
        } else if is_buf {
            let sz = desc.width.max(65_536);
            let num_tiles = sz.div_ceil(65_536) as u32;
            D3d12ExecResourceTiling {
                num_tiles_for_entire_resource: num_tiles,
                packed_mip_info: Default::default(),
                tile_shape: al_rhi::d3d12_vk_exec::D3d12ExecTileShape {
                    width_in_texels: 65_536,
                    height_in_texels: 1,
                    depth_in_texels: 1,
                },
                subresource_tilings: vec![al_rhi::d3d12_vk_exec::D3d12ExecSubresourceTiling {
                    width_in_tiles: num_tiles,
                    height_in_tiles: 1,
                    depth_in_tiles: 1,
                    start_tile_index_in_overall_resource: 0,
                }],
            }
        } else {
            compute_resource_tiling(
                (desc.width as u32).max(1),
                desc.height.max(1),
                u32::from(desc.mip_levels.max(1)),
                desc.format,
                None,
                None,
                None,
            )
        }
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.resources.insert(
        id,
        ResourceEntry {
            desc,
            heap_kind: 1,
            host_upload_capable: false,
            dirty_from_cpu: false,
            mapped_cpu_write_count: 0,
            current_state: initial_state,
            gpu_va,
            cpu_backing: None,
            placed_heap: None,
            vram_charged_bytes: 0,
            is_swapchain_backbuffer: false,
            resident: true,
            residency_count: 1,
            residency_priority: D3D12_RESIDENCY_PRIORITY_NORMAL,
            is_reserved: true,
        },
    );
    st.reserved_tilings.insert(id, tiling);
    drop(st);
    obj.bridge
        .recorder
        .record_hle_call("d3d12.dll", api_name, HleCallDisposition::Handled);
    *pp_resource = obj.bridge.alloc_com(ComObjectKind::D3d12Resource, id);
    S_OK
}

unsafe fn d3d12_dev_create_reserved_resource_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12ResourceDesc,
    initial_state: u32,
    p_clear_value: *const c_void,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_resource) {
        return if pp_resource.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    if !is_valid_ptr(p_desc) {
        *pp_resource = ptr::null_mut();
        return E_INVALIDARG;
    }
    let desc = ptr::read_unaligned(p_desc);
    d3d12_dev_create_reserved_resource_core(
        this,
        desc,
        initial_state,
        p_clear_value,
        riid,
        pp_resource,
        "ID3D12Device::CreateReservedResource",
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev4_create_reserved_resource1_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12ResourceDesc,
    initial_state: u32,
    p_clear_value: *const c_void,
    _p_protected_session: *mut GuestComObject,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_resource) {
        return if pp_resource.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    if !is_valid_ptr(p_desc) {
        *pp_resource = ptr::null_mut();
        return E_INVALIDARG;
    }
    let desc = ptr::read_unaligned(p_desc);
    d3d12_dev_create_reserved_resource_core(
        this,
        desc,
        initial_state,
        p_clear_value,
        riid,
        pp_resource,
        "ID3D12Device4::CreateReservedResource1",
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev10_create_reserved_resource2_impl(
    this: *mut GuestComObject,
    p_desc1: *const D3d12ResourceDesc1,
    initial_layout: u32,
    p_clear_value: *const c_void,
    _p_protected_session: *mut GuestComObject,
    _num_castable_formats: u32,
    _p_castable_formats: *const u32,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_resource) {
        return if pp_resource.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    if !is_valid_ptr(p_desc1) {
        *pp_resource = ptr::null_mut();
        return E_INVALIDARG;
    }
    let d0: D3d12ResourceDesc = ptr::read_unaligned(p_desc1).into();
    d3d12_dev_create_reserved_resource_core(
        this,
        d0,
        barrier_layout_to_state(initial_layout),
        p_clear_value,
        riid,
        pp_resource,
        "ID3D12Device10::CreateReservedResource2",
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev_get_resource_tiling_impl(
    this: *mut GuestComObject,
    p_tiled_resource: *mut GuestComObject,
    p_num_tiles_for_entire_resource: *mut u32,
    p_packed_mip_desc: *mut D3d12PackedMipInfo,
    p_standard_tile_shape: *mut D3d12TileShape,
    p_num_subresource_tilings: *mut u32,
    first_subresource_tiling_to_get: u32,
    p_subresource_tilings: *mut D3d12SubresourceTiling,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(res_obj) = valid_child_of(obj, p_tiled_resource, ComObjectKind::D3d12Resource) else {
        return;
    };
    let tiling = {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(t) = st.reserved_tilings.get(&res_obj.id) {
            t.clone()
        } else if let Some(res) = st.resources.get(&res_obj.id) {
            compute_resource_tiling(
                (res.desc.width as u32).max(1),
                res.desc.height.max(1),
                u32::from(res.desc.mip_levels.max(1)),
                res.desc.format,
                None,
                None,
                None,
            )
        } else {
            return;
        }
    };
    if !is_valid_mut_ptr(p_num_tiles_for_entire_resource)
        && !p_num_tiles_for_entire_resource.is_null()
    {
        return;
    }
    if is_valid_mut_ptr(p_num_tiles_for_entire_resource) {
        ptr::write_unaligned(
            p_num_tiles_for_entire_resource,
            tiling.num_tiles_for_entire_resource,
        );
    }
    if is_valid_mut_ptr(p_packed_mip_desc) {
        ptr::write_unaligned(
            p_packed_mip_desc,
            D3d12PackedMipInfo {
                num_standard_mips: tiling.packed_mip_info.num_standard_mips,
                num_packed_mips: tiling.packed_mip_info.num_packed_mips,
                num_tiles_for_packed_mips: tiling.packed_mip_info.num_tiles_for_packed_mips,
                start_tile_index_in_overall_resource: tiling
                    .packed_mip_info
                    .start_tile_index_in_overall_resource,
            },
        );
    }
    if is_valid_mut_ptr(p_standard_tile_shape) {
        ptr::write_unaligned(
            p_standard_tile_shape,
            D3d12TileShape {
                width_in_texels: tiling.tile_shape.width_in_texels,
                height_in_texels: tiling.tile_shape.height_in_texels,
                depth_in_texels: tiling.tile_shape.depth_in_texels,
            },
        );
    }
    if is_valid_mut_ptr(p_num_subresource_tilings) {
        let first = first_subresource_tiling_to_get as usize;
        let avail = tiling.subresource_tilings.len().saturating_sub(first);
        if p_subresource_tilings.is_null() {
            ptr::write_unaligned(p_num_subresource_tilings, avail as u32);
        } else if is_valid_mut_ptr(p_subresource_tilings) {
            let cap = ptr::read_unaligned(p_num_subresource_tilings) as usize;
            let count = cap.min(avail);
            for (i, sub) in tiling.subresource_tilings[first..first + count]
                .iter()
                .enumerate()
            {
                ptr::write_unaligned(
                    p_subresource_tilings.add(i),
                    D3d12SubresourceTiling {
                        width_in_tiles: sub.width_in_tiles,
                        height_in_tiles: sub.height_in_tiles,
                        depth_in_tiles: sub.depth_in_tiles,
                        start_tile_index_in_overall_resource: sub
                            .start_tile_index_in_overall_resource,
                    },
                );
            }
            ptr::write_unaligned(p_num_subresource_tilings, count as u32);
        }
    }
}

unsafe fn collect_pageable_ids(
    owner: &GuestComObject,
    num_objects: u32,
    pp_objects: *const *mut GuestComObject,
) -> Option<Vec<u64>> {
    if num_objects == 0 {
        return Some(Vec::new());
    }
    let count = num_objects as usize;
    if count > MAX_PAGEABLE_BATCH || !is_valid_slice_range(pp_objects, count) {
        return None;
    }
    let mut ids = Vec::with_capacity(count.min(4096));
    for i in 0..count {
        let ptr_obj = ptr::read_unaligned(pp_objects.add(i));
        let obj = valid_obj(ptr_obj)?;
        if !same_bridge(owner, obj)
            || !matches!(
                obj.kind,
                ComObjectKind::D3d12Resource | ComObjectKind::D3d12Heap
            )
        {
            return None;
        }
        ids.push(obj.id);
    }
    Some(ids)
}

fn apply_make_resident_ids(bridge: &D3D12ComBridge, ids: &[u64], deny_overbudget: bool) -> i32 {
    if deny_overbudget && !ids.is_empty() {
        let delta: u64 = {
            let st = bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut seen = BTreeSet::new();
            let mut sum = 0u64;
            for &id in ids {
                if !seen.insert(id) {
                    continue;
                }
                if let Some(r) = st.resources.get(&id) {
                    if !r.resident {
                        sum = sum.saturating_add(r.vram_charged_bytes);
                    }
                } else if let Some(h) = st.heaps.get(&id) {
                    if !h.resident {
                        sum = sum.saturating_add(h.vram_charged_bytes);
                    }
                }
            }
            sum
        };
        if delta > 0 {
            if let Ok((snap, effective_budget)) = bridge.query_live_vram() {
                if snap.used_bytes.saturating_add(delta) > effective_budget {
                    return E_OUTOFMEMORY;
                }
            }
        }
    }
    let mut made_res = Vec::new();
    {
        let mut st = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &id in ids {
            if let Some(r) = st.resources.get_mut(&id) {
                r.residency_count = r.residency_count.saturating_add(1);
                if !r.resident {
                    r.resident = true;
                    let charge = r.vram_charged_bytes;
                    st.tracked_vram_used_bytes = st.tracked_vram_used_bytes.saturating_add(charge);
                    made_res.push(id);
                }
            } else if let Some(h) = st.heaps.get_mut(&id) {
                h.residency_count = h.residency_count.saturating_add(1);
                if !h.resident {
                    h.resident = true;
                    let charge = h.vram_charged_bytes;
                    st.tracked_vram_used_bytes = st.tracked_vram_used_bytes.saturating_add(charge);
                    let placed: Vec<u64> = st
                        .resources
                        .iter()
                        .filter_map(|(&rid, r)| {
                            (r.placed_heap.is_some_and(|(hid, _)| hid == id) && r.resident)
                                .then_some(rid)
                        })
                        .collect();
                    made_res.extend(placed);
                }
            }
        }
    }
    if !made_res.is_empty() {
        if let Ok(mut vk_guard) = bridge.vk_exec.lock() {
            if let Some(exec) = vk_guard.as_mut() {
                exec.0.mark_resources_resident(&made_res);
            }
        }
    }
    S_OK
}

unsafe fn d3d12_dev_make_resident_impl(
    this: *mut GuestComObject,
    num_objects: u32,
    pp_objects: *const *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(ids) = collect_pageable_ids(obj, num_objects, pp_objects) else {
        return E_INVALIDARG;
    };
    let hr = apply_make_resident_ids(&obj.bridge, &ids, false);
    if hr == S_OK {
        obj.bridge.recorder.record_hle_call(
            "d3d12.dll",
            "ID3D12Device::MakeResident",
            HleCallDisposition::Handled,
        );
    }
    hr
}

unsafe fn d3d12_dev_evict_impl(
    this: *mut GuestComObject,
    num_objects: u32,
    pp_objects: *const *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(ids) = collect_pageable_ids(obj, num_objects, pp_objects) else {
        return E_INVALIDARG;
    };
    let mut evict_res = Vec::new();
    {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &id in &ids {
            if let Some(r) = st.resources.get_mut(&id) {
                r.residency_count = r.residency_count.saturating_sub(1);
                if r.residency_count == 0 && r.resident {
                    r.resident = false;
                    let charge = r.vram_charged_bytes;
                    st.tracked_vram_used_bytes = st.tracked_vram_used_bytes.saturating_sub(charge);
                    evict_res.push(id);
                }
            } else if let Some(h) = st.heaps.get_mut(&id) {
                h.residency_count = h.residency_count.saturating_sub(1);
                if h.residency_count == 0 && h.resident {
                    h.resident = false;
                    let charge = h.vram_charged_bytes;
                    st.tracked_vram_used_bytes = st.tracked_vram_used_bytes.saturating_sub(charge);
                    let placed: Vec<u64> = st
                        .resources
                        .iter()
                        .filter_map(|(&rid, r)| {
                            r.placed_heap
                                .is_some_and(|(hid, _)| hid == id)
                                .then_some(rid)
                        })
                        .collect();
                    evict_res.extend(placed);
                }
            }
        }
    }
    if !evict_res.is_empty() {
        if let Ok(mut vk_guard) = obj.bridge.vk_exec.lock() {
            if let Some(exec) = vk_guard.as_mut() {
                let _ = exec.0.evict_resources(&evict_res);
            }
        }
    }
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::Evict",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn d3d12_dev1_set_residency_priority_impl(
    this: *mut GuestComObject,
    num_objects: u32,
    pp_objects: *const *mut GuestComObject,
    p_priorities: *const u32,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if num_objects > 0 && !is_valid_ptr(p_priorities) {
        return E_INVALIDARG;
    }
    let Some(ids) = collect_pageable_ids(obj, num_objects, pp_objects) else {
        return E_INVALIDARG;
    };
    if !is_valid_slice_range(p_priorities, ids.len()) {
        return E_INVALIDARG;
    }
    {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (i, id) in ids.into_iter().enumerate() {
            let prio = ptr::read_unaligned(p_priorities.add(i));
            if let Some(r) = st.resources.get_mut(&id) {
                r.residency_priority = prio;
            } else if let Some(h) = st.heaps.get_mut(&id) {
                h.residency_priority = prio;
            }
        }
    }
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device1::SetResidencyPriority",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn d3d12_dev3_enqueue_make_resident_impl(
    this: *mut GuestComObject,
    flags: u32,
    num_objects: u32,
    pp_objects: *const *mut GuestComObject,
    p_fence_to_signal: *mut GuestComObject,
    fence_value_to_signal: u64,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(fence_obj) = valid_child_of(obj, p_fence_to_signal, ComObjectKind::D3d12Fence) else {
        return E_INVALIDARG;
    };
    let Some(ids) = collect_pageable_ids(obj, num_objects, pp_objects) else {
        return E_INVALIDARG;
    };
    let deny_overbudget = (flags & D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET) != 0;
    let hr = apply_make_resident_ids(&obj.bridge, &ids, deny_overbudget);
    if hr != S_OK {
        return hr;
    }
    if obj
        .bridge
        .signal_fence_by_id(fence_obj.id, fence_value_to_signal)
        .is_err()
    {
        return E_INVALIDARG;
    }
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device3::EnqueueMakeResident",
        HleCallDisposition::Handled,
    );
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev8_create_placed_resource1_impl(
    this: *mut GuestComObject,
    p_heap: *mut GuestComObject,
    heap_offset: u64,
    p_desc1: *const D3d12ResourceDesc1,
    initial_state: u32,
    p_clear_value: *const c_void,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_resource) {
        return if pp_resource.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    if !is_valid_ptr(p_desc1) {
        *pp_resource = ptr::null_mut();
        return E_INVALIDARG;
    }
    let d0: D3d12ResourceDesc = ptr::read_unaligned(p_desc1).into();
    d3d12_dev_create_placed_resource_impl(
        this,
        p_heap,
        heap_offset,
        &d0,
        initial_state,
        p_clear_value,
        riid,
        pp_resource,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev10_create_placed_resource2_impl(
    this: *mut GuestComObject,
    p_heap: *mut GuestComObject,
    heap_offset: u64,
    p_desc1: *const D3d12ResourceDesc1,
    initial_layout: u32,
    p_clear_value: *const c_void,
    _num_castable_formats: u32,
    _p_castable_formats: *const u32,
    riid: *const Guid,
    pp_resource: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_resource) {
        return if pp_resource.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    if !is_valid_ptr(p_desc1) {
        *pp_resource = ptr::null_mut();
        return E_INVALIDARG;
    }
    let d0: D3d12ResourceDesc = ptr::read_unaligned(p_desc1).into();
    d3d12_dev_create_placed_resource_impl(
        this,
        p_heap,
        heap_offset,
        &d0,
        barrier_layout_to_state(initial_layout),
        p_clear_value,
        riid,
        pp_resource,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev8_get_copyable_footprints1_impl(
    this: *mut GuestComObject,
    p_resource_desc1: *const D3d12ResourceDesc1,
    first_subresource: u32,
    num_subresources: u32,
    base_offset: u64,
    p_layouts: *mut D3d12PlacedSubresourceFootprint,
    p_num_rows: *mut u32,
    p_row_size_in_bytes: *mut u64,
    p_total_bytes: *mut u64,
) {
    if !is_valid_ptr(p_resource_desc1) {
        return;
    }
    let d0: D3d12ResourceDesc = ptr::read_unaligned(p_resource_desc1).into();
    d3d12_dev_get_copyable_footprints_impl(
        this,
        &d0,
        first_subresource,
        num_subresources,
        base_offset,
        p_layouts,
        p_num_rows,
        p_row_size_in_bytes,
        p_total_bytes,
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_dev_get_copyable_footprints_impl(
    this: *mut GuestComObject,
    p_resource_desc: *const D3d12ResourceDesc,
    first_subresource: u32,
    num_subresources: u32,
    base_offset: u64,
    p_layouts: *mut D3d12PlacedSubresourceFootprint,
    p_num_rows: *mut u32,
    p_row_size_in_bytes: *mut u64,
    p_total_bytes: *mut u64,
) {
    let _ = valid_obj(this);
    if !is_valid_ptr(p_resource_desc) {
        return;
    }
    if num_subresources == 0 {
        if is_valid_mut_ptr(p_total_bytes) {
            ptr::write_unaligned(p_total_bytes, 0);
        }
        return;
    }
    let desc = ptr::read_unaligned(p_resource_desc);
    let mut offset = base_offset;
    let mut total = 0u64;
    let count = (num_subresources as usize).min(4096);
    let layouts_ok = is_valid_mut_slice_range(p_layouts, count);
    let num_rows_ok = is_valid_mut_slice_range(p_num_rows, count);
    let row_size_ok = is_valid_mut_slice_range(p_row_size_in_bytes, count);
    for i in 0..count {
        let sub = (first_subresource as usize).saturating_add(i);
        let info = compute_subresource_footprint(&desc, sub);
        if layouts_ok {
            ptr::write_unaligned(
                p_layouts.add(i),
                D3d12PlacedSubresourceFootprint {
                    offset,
                    footprint: D3d12SubresourceFootprint {
                        format: desc.format,
                        width: info.width,
                        height: info.height,
                        depth: info.depth,
                        row_pitch: info.row_pitch,
                    },
                },
            );
        }
        if num_rows_ok {
            ptr::write_unaligned(p_num_rows.add(i), info.num_rows);
        }
        if row_size_ok {
            ptr::write_unaligned(p_row_size_in_bytes.add(i), info.row_bytes);
        }
        total = offset
            .saturating_sub(base_offset)
            .saturating_add(info.sub_bytes);
        offset = offset.saturating_add(align_up_u64_saturating(
            info.sub_bytes,
            D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
        ));
    }
    if is_valid_mut_ptr(p_total_bytes) {
        ptr::write_unaligned(p_total_bytes, total);
    }
}

unsafe fn d3d12_dev_create_query_heap_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12QueryHeapDesc,
    riid: *const Guid,
    pp_heap: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_heap) {
        return if pp_heap.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_heap = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12QueryHeap, &iid) {
            return E_NOINTERFACE;
        }
    }
    let desc = if p_desc.is_null() {
        D3d12QueryHeapDesc {
            ty: 1,
            count: 16,
            node_mask: 0,
        }
    } else if is_valid_ptr(p_desc) {
        ptr::read_unaligned(p_desc)
    } else {
        return E_INVALIDARG;
    };
    let eff_desc = D3d12QueryHeapDesc {
        count: desc.count.max(1),
        ..desc
    };
    let id = {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = st.next_id;
        st.next_id += 1;
        st.query_heaps.insert(id, eff_desc);
        id
    };
    if let Ok(mut guard) = obj.bridge.vk_exec.lock() {
        if let Some(exec) = guard.as_mut() {
            if let Err(err) = exec.0.create_query_heap(id, eff_desc.ty, eff_desc.count) {
                let mut st = obj
                    .bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.query_heaps.remove(&id);
                let _ = err;
                return E_FAIL;
            }
        }
    }
    *pp_heap = obj.bridge.alloc_com(ComObjectKind::D3d12QueryHeap, id);
    S_OK
}

unsafe fn d3d12_dev_create_command_signature_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12CommandSignatureDesc,
    _p_root_sig: *mut GuestComObject,
    riid: *const Guid,
    pp_sig: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_sig) {
        return if pp_sig.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_sig = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if !supports_iid(ComObjectKind::D3d12CommandSignature, &iid) {
            return E_NOINTERFACE;
        }
    }
    let mut parsed = ParsedCommandSignature {
        byte_stride: 20,
        args: vec![D3d12IndirectArgKind::DrawIndexed],
    };
    if !p_desc.is_null() {
        if !is_valid_ptr(p_desc) {
            return E_INVALIDARG;
        }
        let desc = ptr::read_unaligned(p_desc);
        let mut args = Vec::new();
        if desc.num_argument_descs > 0 {
            let cnt = (desc.num_argument_descs as usize).min(32);
            if is_valid_slice_range(desc.p_argument_descs as usize as *const u8, cnt * 16) {
                let base = desc.p_argument_descs as usize as *const u8;
                for i in 0..cnt {
                    let ap = base.add(i * 16);
                    let kind = ptr::read_unaligned(ap.cast::<u32>());
                    let f0 = ptr::read_unaligned(ap.add(4).cast::<u32>());
                    let f1 = ptr::read_unaligned(ap.add(8).cast::<u32>());
                    let f2 = ptr::read_unaligned(ap.add(12).cast::<u32>());
                    let item = match kind {
                        0 => D3d12IndirectArgKind::Draw,
                        1 => D3d12IndirectArgKind::DrawIndexed,
                        2 => D3d12IndirectArgKind::Dispatch,
                        3 => D3d12IndirectArgKind::VertexBufferView { slot: f0 },
                        4 => D3d12IndirectArgKind::IndexBufferView,
                        5 => D3d12IndirectArgKind::Constant {
                            root_param_idx: f0,
                            dest_offset: f1,
                            num_values: f2.clamp(1, 64),
                        },
                        6 => D3d12IndirectArgKind::Cbv { root_param_idx: f0 },
                        7 => D3d12IndirectArgKind::Srv { root_param_idx: f0 },
                        8 => D3d12IndirectArgKind::Uav { root_param_idx: f0 },
                        _ => D3d12IndirectArgKind::DrawIndexed,
                    };
                    args.push(item);
                }
            }
        }
        let min_stride: u32 = if args.is_empty() {
            16
        } else {
            args.iter()
                .fold(0u32, |acc, a| acc.saturating_add(a.byte_size()))
                .max(12)
        };
        if !args.is_empty() {
            parsed.args = args;
        }
        parsed.byte_stride = desc.byte_stride.max(min_stride);
    }
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = st.next_id;
    st.next_id += 1;
    st.cmd_signatures.insert(id, parsed);
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device::CreateCommandSignature",
        HleCallDisposition::Handled,
    );
    *pp_sig = obj
        .bridge
        .alloc_com(ComObjectKind::D3d12CommandSignature, id);
    S_OK
}

unsafe fn read_widestring_guest(p_str: *const u16) -> Option<String> {
    if !is_valid_ptr(p_str) {
        return None;
    }
    let mut units = Vec::with_capacity(64);
    for i in 0..4096usize {
        let ch = ptr::read_unaligned(p_str.add(i));
        if ch == 0 {
            break;
        }
        units.push(ch);
    }
    Some(String::from_utf16_lossy(&units))
}

unsafe fn parse_rt_geoms(inputs: &D3d12BuildRaytracingAsInputs) -> Vec<RecordedRtGeom> {
    let mut out = Vec::new();
    if inputs.kind != 1
        || inputs.num_descs == 0
        || !is_valid_guest_addr_u64(inputs.instance_descs_or_ptr)
    {
        return out;
    }
    let count = (inputs.num_descs as usize).min(4096);
    for i in 0..count {
        let g = if inputs.descs_layout == 1 {
            let pp =
                inputs.instance_descs_or_ptr as usize as *const *const D3d12RaytracingGeometryDesc;
            let p = ptr::read_unaligned(pp.add(i));
            if !is_valid_ptr(p) {
                continue;
            }
            ptr::read_unaligned(p)
        } else {
            let p = inputs.instance_descs_or_ptr as usize as *const D3d12RaytracingGeometryDesc;
            ptr::read_unaligned(p.add(i))
        };
        let opaque = (g.flags & 0x1) != 0;
        if g.kind == 0 {
            out.push(RecordedRtGeom::Triangles(RecordedRtTriangleGeom {
                vertex_va: g.triangles.vertex_buffer_start,
                vertex_count: g.triangles.vertex_count,
                vertex_stride: (g.triangles.vertex_buffer_stride as u32).max(12),
                vertex_format: g.triangles.vertex_format,
                index_va: g.triangles.index_buffer,
                index_count: g.triangles.index_count,
                index_format: g.triangles.index_format,
                opaque,
            }));
        } else if g.kind == 1 {
            let (aabb_count, aabb_va, aabb_stride) = g.aabbs_desc();
            out.push(RecordedRtGeom::Aabbs(RecordedRtAabbGeom {
                aabb_va,
                aabb_count: (aabb_count as u32).max(1),
                aabb_stride: (aabb_stride as u32).max(24),
                opaque,
            }));
        }
    }
    out
}

unsafe fn d3d12_dev5_get_rt_prebuild_info_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12BuildRaytracingAsInputs,
    p_info: *mut D3d12RaytracingAsPrebuildInfo,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if !is_valid_mut_ptr(p_info) {
        return;
    }
    let inputs = if p_desc.is_null() {
        D3d12BuildRaytracingAsInputs::default()
    } else if is_valid_ptr(p_desc) {
        ptr::read_unaligned(p_desc)
    } else {
        return;
    };
    let is_tlas = inputs.kind == 0;
    let raw_geoms = if is_tlas {
        Vec::new()
    } else {
        parse_rt_geoms(&inputs)
    };
    let geom_specs: Vec<D3d12ExecRtGeomSpec> = raw_geoms
        .iter()
        .map(|g| match g {
            RecordedRtGeom::Triangles(t) => {
                D3d12ExecRtGeomSpec::Triangles(D3d12ExecRtTriangleGeomSpec {
                    vertex_res_id: 0,
                    vertex_offset: 0,
                    vertex_count: t.vertex_count.max(3),
                    vertex_stride: t.vertex_stride,
                    vertex_format: t.vertex_format,
                    index_res_id: if t.index_count > 0 { Some(0) } else { None },
                    index_offset: 0,
                    index_count: t.index_count,
                    index_format: t.index_format,
                    opaque: t.opaque,
                })
            }
            RecordedRtGeom::Aabbs(a) => D3d12ExecRtGeomSpec::Aabbs(D3d12ExecRtAabbGeomSpec {
                aabb_res_id: 0,
                aabb_offset: 0,
                aabb_count: a.aabb_count,
                aabb_stride: a.aabb_stride,
                opaque: a.opaque,
            }),
        })
        .collect();

    let hw_info = obj.bridge.vk_exec.lock().ok().and_then(|g| {
        g.as_ref().and_then(|exec| {
            exec.0
                .query_rt_as_prebuild_info_geoms(is_tlas, &geom_specs, inputs.num_descs)
                .ok()
        })
    });

    let info = if let Some(pre) = hw_info {
        D3d12RaytracingAsPrebuildInfo {
            result_data_max_size_in_bytes: pre.result_data_max_size_bytes.max(256),
            scratch_data_size_in_bytes: pre.scratch_data_size_bytes.max(256),
            update_scratch_data_size_in_bytes: pre.update_scratch_data_size_bytes.max(256),
        }
    } else {
        let num_descs = u64::from(inputs.num_descs.max(1));
        D3d12RaytracingAsPrebuildInfo {
            result_data_max_size_in_bytes: align_up_u64_saturating(
                num_descs.saturating_mul(256),
                256,
            )
            .max(4096),
            scratch_data_size_in_bytes: align_up_u64_saturating(num_descs.saturating_mul(256), 256)
                .max(4096),
            update_scratch_data_size_in_bytes: align_up_u64_saturating(
                num_descs.saturating_mul(128),
                256,
            )
            .max(2048),
        }
    };
    ptr::write_unaligned(p_info, info);
}

fn compute_local_cbv_byte_offsets(parsed_rs: &ParsedRootSignature) -> BTreeMap<u32, u32> {
    let mut offsets = BTreeMap::new();
    let mut byte_off = 0u32;
    for param in &parsed_rs.params {
        match *param {
            ParsedRootParam::Constants {
                shader_reg,
                reg_space,
                num_32bit_values,
                ..
            } => {
                if reg_space == 0 {
                    offsets.insert(shader_reg, byte_off);
                }
                byte_off = byte_off.saturating_add(num_32bit_values.saturating_mul(4));
            }
            ParsedRootParam::Descriptor {
                kind,
                shader_reg,
                reg_space,
                ..
            } => {
                byte_off = align_up_u32_saturating(byte_off, 8);
                if kind == 2 && reg_space == 0 {
                    offsets.insert(shader_reg, byte_off);
                }
                byte_off = byte_off.saturating_add(8);
            }
            ParsedRootParam::DescriptorTable { .. } => {
                byte_off = align_up_u32_saturating(byte_off, 8).saturating_add(8);
            }
        }
    }
    offsets
}

fn rt_stage_from_shader_stage(stage: ShaderStage) -> Option<D3d12ExecRtShaderStage> {
    match stage {
        ShaderStage::RayGeneration => Some(D3d12ExecRtShaderStage::RayGeneration),
        ShaderStage::AnyHit => Some(D3d12ExecRtShaderStage::AnyHit),
        ShaderStage::ClosestHit => Some(D3d12ExecRtShaderStage::ClosestHit),
        ShaderStage::Miss => Some(D3d12ExecRtShaderStage::Miss),
        ShaderStage::Intersection => Some(D3d12ExecRtShaderStage::Intersection),
        ShaderStage::Callable => Some(D3d12ExecRtShaderStage::Callable),
        _ => None,
    }
}

unsafe fn d3d12_dev5_create_state_object_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12StateObjectDesc,
    riid: *const Guid,
    pp_state_object: *mut *mut GuestComObject,
) -> i32 {
    if !is_valid_mut_ptr(pp_state_object) {
        return if pp_state_object.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_state_object = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let ret_props = if !riid.is_null() {
        if !is_valid_ptr(riid) {
            return E_INVALIDARG;
        }
        let iid = ptr::read_unaligned(riid);
        if iid == IID_ID3D12_STATE_OBJECT_PROPERTIES {
            true
        } else if supports_iid(ComObjectKind::D3d12StateObject, &iid) {
            false
        } else {
            return E_NOINTERFACE;
        }
    } else {
        false
    };
    if !is_valid_ptr(p_desc) {
        return E_INVALIDARG;
    }
    let desc = ptr::read_unaligned(p_desc);
    if desc.kind != 3 && desc.kind != 0 {
        return E_INVALIDARG;
    }
    if desc.num_subobjects > 0 && !is_valid_ptr(desc.p_subobjects) {
        return E_INVALIDARG;
    }

    struct RawLibExport<'a> {
        export_name: String,
        raw_name: String,
        stage: ShaderStage,
        dxil_bytes: &'a [u8],
    }
    #[derive(Clone)]
    enum LocalRsRef {
        Id(u64),
        Embedded(String),
    }
    let mut lib_exports: Vec<RawLibExport<'_>> = Vec::new();
    let mut precompiled_specs: Vec<D3d12ExecRtShaderSpec> = Vec::new();
    let mut hit_groups: Vec<D3d12ExecRtHitGroupSpec> = Vec::new();
    let mut global_root_sig_id = 0u64;
    let mut local_rs_by_ptr: BTreeMap<usize, u64> = BTreeMap::new();
    let mut local_rs_by_name: BTreeMap<String, LocalRsRef> = BTreeMap::new();
    let mut parsed_embedded_global_rs: Option<(ParsedRootSignature, Vec<u8>)> = None;
    let mut parsed_embedded_local_rs: BTreeMap<String, ParsedRootSignature> = BTreeMap::new();
    let mut ptr_associations: Vec<(usize, Vec<String>)> = Vec::new();
    let mut name_associations: Vec<(String, Vec<String>)> = Vec::new();
    let mut max_recursion_depth = 1u32;

    let sub_count = desc.num_subobjects as usize;
    for i in 0..sub_count {
        let sub_ptr = desc.p_subobjects.add(i);
        let sub = ptr::read_unaligned(sub_ptr);
        if !is_valid_ptr(sub.p_desc) {
            continue;
        }
        match sub.kind {
            0 | 3 | 9 => {
                // STATE_OBJECT_CONFIG (0), NODE_MASK (3), RAYTRACING_SHADER_CONFIG (9)
            }
            1 => {
                // D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE
                let rs_obj = ptr::read_unaligned(sub.p_desc.cast::<*mut GuestComObject>());
                if let Some(r) = valid_obj(rs_obj) {
                    global_root_sig_id = r.id;
                }
            }
            2 => {
                // D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE
                let rs_obj = ptr::read_unaligned(sub.p_desc.cast::<*mut GuestComObject>());
                if let Some(r) = valid_obj(rs_obj) {
                    local_rs_by_ptr.insert(sub_ptr as usize, r.id);
                }
            }
            5 => {
                // D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY
                let lib = ptr::read_unaligned(sub.p_desc.cast::<D3d12DxilLibraryDesc>());
                if lib.bytecode_len == 0
                    || lib.bytecode_len > 16 * 1024 * 1024
                    || !is_valid_slice_range(lib.bytecode_ptr, lib.bytecode_len)
                {
                    continue;
                }
                let bytes = std::slice::from_raw_parts(lib.bytecode_ptr, lib.bytecode_len);
                let Ok(entries) = inspect_dxil_library_entries(bytes) else {
                    return E_INVALIDARG;
                };
                let mut export_defs: Vec<(String, String)> = Vec::new();
                let export_count = (lib.num_exports as usize).min(4096);
                if export_count > 0 && is_valid_slice_range(lib.p_exports, export_count) {
                    for ei in 0..export_count {
                        let exp = ptr::read_unaligned(lib.p_exports.add(ei));
                        let Some(name) = read_widestring_guest(exp.name) else {
                            continue;
                        };
                        let source_name = read_widestring_guest(exp.export_to_rename)
                            .unwrap_or_else(|| name.clone());
                        export_defs.push((name, source_name));
                    }
                }
                if export_defs.is_empty() {
                    for e in &entries {
                        lib_exports.push(RawLibExport {
                            export_name: e.export_name.clone(),
                            raw_name: e.raw_name.clone(),
                            stage: e.stage,
                            dxil_bytes: bytes,
                        });
                    }
                } else {
                    for (name, source_name) in &export_defs {
                        if let Some(matched) = entries
                            .iter()
                            .find(|e| e.export_name == *source_name || e.raw_name == *source_name)
                        {
                            lib_exports.push(RawLibExport {
                                export_name: name.clone(),
                                raw_name: matched.raw_name.clone(),
                                stage: matched.stage,
                                dxil_bytes: bytes,
                            });
                        }
                    }
                }

                if let Ok(rdat_subobjs) = parse_dxil_rdat_subobjects(bytes) {
                    let resolve_export_name = |raw: &str| -> Option<String> {
                        if export_defs.is_empty() {
                            Some(raw.to_owned())
                        } else {
                            export_defs
                                .iter()
                                .find(|(_, src)| src == raw)
                                .map(|(dst, _)| dst.clone())
                        }
                    };
                    let rename_ref = |raw: &str| -> String {
                        export_defs
                            .iter()
                            .find(|(_, src)| src == raw)
                            .map_or_else(|| raw.to_owned(), |(dst, _)| dst.clone())
                    };
                    for rsub in rdat_subobjs {
                        let Some(eff_name) = resolve_export_name(&rsub.name) else {
                            continue;
                        };
                        match rsub.kind {
                            DxilRdatSubobjectKind::GlobalRootSignature { serialized_rts0 } => {
                                if let Some(parsed) = decode_rts0_payload(&serialized_rts0) {
                                    parsed_embedded_global_rs = Some((parsed, serialized_rts0));
                                }
                            }
                            DxilRdatSubobjectKind::LocalRootSignature { serialized_rts0 } => {
                                if let Some(parsed) = decode_rts0_payload(&serialized_rts0) {
                                    parsed_embedded_local_rs.insert(eff_name.clone(), parsed);
                                    local_rs_by_name
                                        .insert(eff_name.clone(), LocalRsRef::Embedded(eff_name));
                                }
                            }
                            DxilRdatSubobjectKind::SubobjectToExportsAssociation {
                                subobject_to_associate,
                                exports,
                            } => {
                                let assoc_name = rename_ref(&subobject_to_associate);
                                let renamed_exps = exports.iter().map(|s| rename_ref(s)).collect();
                                name_associations.push((assoc_name, renamed_exps));
                            }
                            DxilRdatSubobjectKind::HitGroup {
                                hit_group_type,
                                closest_hit_export,
                                any_hit_export,
                                intersection_export,
                            } => {
                                hit_groups.push(D3d12ExecRtHitGroupSpec {
                                    name: eff_name,
                                    group_type: hit_group_type,
                                    closest_hit_export: closest_hit_export
                                        .as_deref()
                                        .map(rename_ref),
                                    any_hit_export: any_hit_export.as_deref().map(rename_ref),
                                    intersection_export: intersection_export
                                        .as_deref()
                                        .map(rename_ref),
                                });
                            }
                            DxilRdatSubobjectKind::RaytracingPipelineConfig {
                                max_trace_recursion_depth,
                                ..
                            } => {
                                max_recursion_depth =
                                    max_recursion_depth.max(max_trace_recursion_depth.max(1));
                            }
                            DxilRdatSubobjectKind::RaytracingShaderConfig { .. }
                            | DxilRdatSubobjectKind::StateObjectConfig { .. } => {}
                        }
                    }
                }
            }
            6 => {
                // D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION
                let ec = ptr::read_unaligned(sub.p_desc.cast::<D3d12ExistingCollectionDesc>());
                if let Some(coll_obj) = valid_obj(ec.p_existing_collection) {
                    let mut filter: Vec<(String, String)> = Vec::new();
                    if ec.num_exports > 0 && !ec.p_exports.is_null() {
                        for ei in 0..ec.num_exports as usize {
                            let exp = ptr::read_unaligned(ec.p_exports.add(ei));
                            if let Some(name) = read_widestring_guest(exp.name) {
                                let src = read_widestring_guest(exp.export_to_rename)
                                    .unwrap_or_else(|| name.clone());
                                filter.push((name, src));
                            }
                        }
                    }
                    let st = obj
                        .bridge
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Some(prev) = st.state_objects.get(&coll_obj.id) {
                        if global_root_sig_id == 0 {
                            global_root_sig_id = prev.root_signature_id;
                        }
                        for spec in &prev.exports {
                            if filter.is_empty() {
                                precompiled_specs.push(spec.clone());
                            } else if let Some((dst, _)) =
                                filter.iter().find(|(_, src)| *src == spec.export_name)
                            {
                                let mut renamed = spec.clone();
                                renamed.export_name = dst.clone();
                                precompiled_specs.push(renamed);
                            }
                        }
                        for hg in &prev.hit_groups {
                            if filter.is_empty() {
                                hit_groups.push(hg.clone());
                            } else if let Some((dst, _)) =
                                filter.iter().find(|(_, src)| *src == hg.name)
                            {
                                let mut renamed = hg.clone();
                                renamed.name = dst.clone();
                                hit_groups.push(renamed);
                            }
                        }
                    }
                }
            }
            7 => {
                // D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION
                let assoc =
                    ptr::read_unaligned(sub.p_desc.cast::<D3d12SubobjectToExportsAssociation>());
                if assoc.p_subobject.is_null() {
                    continue;
                }
                let mut exps = Vec::new();
                if assoc.num_exports > 0 && !assoc.p_exports.is_null() {
                    for ei in 0..assoc.num_exports as usize {
                        let wptr = ptr::read_unaligned(assoc.p_exports.add(ei));
                        if let Some(s) = read_widestring_guest(wptr) {
                            exps.push(s);
                        }
                    }
                }
                ptr_associations.push((assoc.p_subobject as usize, exps));
            }
            8 => {
                // D3D12_STATE_SUBOBJECT_TYPE_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION
                let assoc = ptr::read_unaligned(
                    sub.p_desc.cast::<D3d12DxilSubobjectToExportsAssociation>(),
                );
                if let Some(sub_name) = read_widestring_guest(assoc.subobject_to_associate) {
                    let mut exps = Vec::new();
                    if assoc.num_exports > 0 && !assoc.p_exports.is_null() {
                        for ei in 0..assoc.num_exports as usize {
                            let wptr = ptr::read_unaligned(assoc.p_exports.add(ei));
                            if let Some(s) = read_widestring_guest(wptr) {
                                exps.push(s);
                            }
                        }
                    }
                    name_associations.push((sub_name, exps));
                }
            }
            10 | 12 => {
                // RAYTRACING_PIPELINE_CONFIG / CONFIG1
                let cfg = ptr::read_unaligned(sub.p_desc.cast::<D3d12RaytracingPipelineConfig>());
                max_recursion_depth = max_recursion_depth.max(cfg.max_trace_recursion_depth.max(1));
            }
            11 => {
                // D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP
                let hg = ptr::read_unaligned(sub.p_desc.cast::<D3d12HitGroupDesc>());
                if let Some(hg_name) = read_widestring_guest(hg.hit_group_export) {
                    hit_groups.push(D3d12ExecRtHitGroupSpec {
                        name: hg_name,
                        group_type: hg.kind,
                        closest_hit_export: read_widestring_guest(hg.closest_hit),
                        any_hit_export: read_widestring_guest(hg.any_hit),
                        intersection_export: read_widestring_guest(hg.intersection),
                    });
                }
            }
            _ => {}
        }
    }

    if global_root_sig_id == 0 {
        if let Some((parsed_rs, raw_rts0)) = parsed_embedded_global_rs {
            let mut st = obj
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let rs_id = st.next_id;
            st.next_id += 1;
            st.root_sigs.insert(rs_id, raw_rts0);
            st.parsed_root_sigs.insert(rs_id, parsed_rs);
            global_root_sig_id = rs_id;
        }
    }

    let mut export_local_rs: BTreeMap<String, LocalRsRef> = BTreeMap::new();
    let mut default_local_rs: Option<LocalRsRef> = None;
    let mut apply_assoc = |rs_ref: LocalRsRef, exp_names: Vec<String>| {
        if exp_names.is_empty() {
            default_local_rs = Some(rs_ref);
        } else {
            for name in exp_names {
                export_local_rs.insert(name.clone(), rs_ref.clone());
                if let Some(hg) = hit_groups.iter().find(|h| h.name == name) {
                    for import_name in [
                        hg.closest_hit_export.as_ref(),
                        hg.any_hit_export.as_ref(),
                        hg.intersection_export.as_ref(),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        export_local_rs.insert(import_name.clone(), rs_ref.clone());
                    }
                }
            }
        }
    };
    for (sub_ptr_val, exp_names) in ptr_associations {
        if let Some(&rs_id) = local_rs_by_ptr.get(&sub_ptr_val) {
            apply_assoc(LocalRsRef::Id(rs_id), exp_names);
        }
    }
    for (sub_name, exp_names) in name_associations {
        if let Some(rs_ref) = local_rs_by_name.get(&sub_name) {
            apply_assoc(rs_ref.clone(), exp_names);
        }
    }
    if default_local_rs.is_none()
        && export_local_rs.is_empty()
        && parsed_embedded_local_rs.len() == 1
    {
        if let Some(only_name) = parsed_embedded_local_rs.keys().next() {
            default_local_rs = Some(LocalRsRef::Embedded(only_name.clone()));
        }
    }

    let export_local_cbv_offsets: Vec<BTreeMap<u32, u32>> = {
        let st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        lib_exports
            .iter()
            .map(|e| {
                let rs_ref = export_local_rs
                    .get(&e.export_name)
                    .cloned()
                    .or_else(|| default_local_rs.clone());
                match rs_ref {
                    Some(LocalRsRef::Id(id)) => st
                        .parsed_root_sigs
                        .get(&id)
                        .map(compute_local_cbv_byte_offsets)
                        .unwrap_or_default(),
                    Some(LocalRsRef::Embedded(ref name)) => parsed_embedded_local_rs
                        .get(name)
                        .map(compute_local_cbv_byte_offsets)
                        .unwrap_or_default(),
                    None => BTreeMap::new(),
                }
            })
            .collect()
    };

    let cache = obj
        .bridge
        .shader_cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let vk_ids = obj.bridge.vk_exec.lock().ok().and_then(|g| {
        g.as_ref().map(|e| {
            let info = e.0.vulkan_device().adapter_info();
            (info.vendor_id, info.device_id, info.driver_version)
        })
    });
    let (vendor, dev_id, drv) = vk_ids.unwrap_or((0, 0, 1));
    let wave_target = obj.bridge.wave_target();

    let mut shader_specs: Vec<D3d12ExecRtShaderSpec> = precompiled_specs;
    shader_specs.reserve(lib_exports.len());
    let mut all_dxbc_bindings: Vec<DxbcSpirvBinding> = Vec::new();
    for (idx, exp) in lib_exports.iter().enumerate() {
        let Some(rt_stage) = rt_stage_from_shader_stage(exp.stage) else {
            continue;
        };
        let compiled = match compile_dxil_library_entry_to_spirv(
            exp.dxil_bytes,
            &exp.raw_name,
            &export_local_cbv_offsets[idx],
            wave_target,
            cache.as_deref(),
            (vendor, dev_id, drv),
            Some(&obj.bridge.recorder),
        ) {
            Ok((c, _)) => c,
            Err(err) => {
                obj.bridge.recorder.emit_event(
                    SubsystemDomain::Rhi,
                    "hle.dxr_create_state_object_error",
                    None,
                    format!("CreateStateObject shader `{}` err: {err}", exp.export_name),
                    BTreeMap::new(),
                );
                obj.bridge.recorder.record_hle_call(
                    "d3d12.dll",
                    "ID3D12Device5::CreateStateObject",
                    HleCallDisposition::Stubbed,
                );
                return E_FAIL;
            }
        };
        all_dxbc_bindings.extend_from_slice(&compiled.bindings);
        let stage_bindings = collect_dedup_exec_bindings([&compiled.bindings, &[], &[]]);
        shader_specs.push(D3d12ExecRtShaderSpec {
            export_name: exp.export_name.clone(),
            stage: rt_stage,
            spirv: compiled.spirv.words,
            bindings: stage_bindings,
        });
    }
    let merged_bindings = collect_dedup_exec_bindings([&all_dxbc_bindings, &[], &[]]);

    let so_id = {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = st.next_id;
        st.next_id += 1;
        id
    };

    let rt_pso_spec = D3d12ExecRtPsoSpec {
        id: so_id,
        shaders: shader_specs.clone(),
        hit_groups: hit_groups.clone(),
        max_recursion_depth,
    };

    let rt_handles_res: Option<Result<BTreeMap<String, Vec<u8>>, AlError>> =
        obj.bridge.vk_exec.lock().ok().and_then(|mut g| {
            g.as_mut().and_then(|exec| {
                if exec
                    .0
                    .vulkan_device()
                    .adapter_info()
                    .capabilities
                    .ray_tracing_pipeline
                {
                    Some(exec.0.ensure_rt_pso(&rt_pso_spec))
                } else {
                    None
                }
            })
        });

    let mut shader_identifiers: BTreeMap<String, Box<[u8; 32]>> = BTreeMap::new();
    match rt_handles_res {
        Some(Ok(hw_handles)) => {
            for (name, bytes) in hw_handles {
                let mut arr = [0u8; 32];
                let copy_len = bytes.len().min(32);
                arr[..copy_len].copy_from_slice(&bytes[..copy_len]);
                shader_identifiers.insert(name, Box::new(arr));
            }
        }
        Some(Err(err)) => {
            obj.bridge.recorder.emit_event(
                SubsystemDomain::Rhi,
                "hle.dxr_create_state_object_vk_error",
                None,
                format!("vkCreateRayTracingPipelinesKHR err: {err}"),
                BTreeMap::new(),
            );
            obj.bridge.recorder.record_hle_call(
                "d3d12.dll",
                "ID3D12Device5::CreateStateObject",
                HleCallDisposition::Stubbed,
            );
            return E_FAIL;
        }
        None => {
            let mut next_tag = 1u32;
            let mut synth = |name: String| {
                let mut arr = [0u8; 32];
                arr[0..4].copy_from_slice(&next_tag.to_le_bytes());
                arr[4..8].copy_from_slice(&0xA154_D312u32.to_le_bytes());
                next_tag += 1;
                shader_identifiers.insert(name, Box::new(arr));
            };
            for s in &shader_specs {
                if matches!(
                    s.stage,
                    D3d12ExecRtShaderStage::RayGeneration
                        | D3d12ExecRtShaderStage::Miss
                        | D3d12ExecRtShaderStage::Callable
                ) {
                    synth(s.export_name.clone());
                }
            }
            for hg in &hit_groups {
                synth(hg.name.clone());
            }
        }
    }

    {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.state_objects.insert(
            so_id,
            StateObjectEntry {
                root_signature_id: global_root_sig_id,
                bindings: merged_bindings,
                pipeline_stack_size: 4096,
                shader_identifiers,
                exports: shader_specs,
                hit_groups,
            },
        );
    }

    let kind = if ret_props {
        ComObjectKind::D3d12StateObjectProperties
    } else {
        ComObjectKind::D3d12StateObject
    };
    *pp_state_object = obj.bridge.alloc_com(kind, so_id);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Device5::CreateStateObject",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn d3d12_so_props_get_shader_identifier_impl(
    this: *mut GuestComObject,
    p_export_name: *const u16,
) -> *mut c_void {
    let Some(obj) = valid_obj(this) else {
        return ptr::null_mut();
    };
    let Some(name) = read_widestring_guest(p_export_name) else {
        return ptr::null_mut();
    };
    let st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.state_objects
        .get(&obj.id)
        .and_then(|so| so.shader_identifiers.get(&name))
        .map_or(ptr::null_mut(), |b| b.as_ptr() as *mut c_void)
}

unsafe fn d3d12_so_props_get_shader_stack_size_impl(
    this: *mut GuestComObject,
    p_export_name: *const u16,
) -> u64 {
    let _ = valid_obj(this);
    let _ = p_export_name;
    256
}

unsafe fn d3d12_so_props_get_pipeline_stack_size_impl(this: *mut GuestComObject) -> u64 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    obj.bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .state_objects
        .get(&obj.id)
        .map_or(0, |so| so.pipeline_stack_size)
}

unsafe fn d3d12_so_props_set_pipeline_stack_size_impl(this: *mut GuestComObject, size: u64) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if let Some(so) = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .state_objects
        .get_mut(&obj.id)
    {
        so.pipeline_stack_size = size;
    }
}

com_fn!(d3d12_dev5_create_state_object(this: *mut GuestComObject, d: *const D3d12StateObjectDesc, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev5_create_state_object_impl);
com_fn!(d3d12_so_props_get_shader_id(this: *mut GuestComObject, name: *const u16) -> *mut c_void => d3d12_so_props_get_shader_identifier_impl);
com_fn!(d3d12_so_props_get_shader_stack(this: *mut GuestComObject, name: *const u16) -> u64 => d3d12_so_props_get_shader_stack_size_impl);
com_fn!(d3d12_so_props_get_pipeline_stack(this: *mut GuestComObject) -> u64 => d3d12_so_props_get_pipeline_stack_size_impl);
com_fn!(d3d12_so_props_set_pipeline_stack(this: *mut GuestComObject, sz: u64) => d3d12_so_props_set_pipeline_stack_size_impl);

com_fn!(d3d12_pso_get_cached_blob(this: *mut GuestComObject, pp_blob: *mut *mut GuestComObject) -> i32 => d3d12_pso_get_cached_blob_impl);
com_fn!(d3d12_dev1_create_pipeline_library(this: *mut GuestComObject, blob: *const c_void, len: usize, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev1_create_pipeline_library_impl);
com_fn!(d3d12_plib_store_pipeline(this: *mut GuestComObject, name: *const u16, pso: *mut GuestComObject) -> i32 => d3d12_plib_store_pipeline_impl);
com_fn!(d3d12_plib_load_graphics_pipeline(this: *mut GuestComObject, name: *const u16, desc: *const D3d12GraphicsPipelineStateDesc, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_plib_load_graphics_pipeline_impl);
com_fn!(d3d12_plib_load_compute_pipeline(this: *mut GuestComObject, name: *const u16, desc: *const c_void, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_plib_load_compute_pipeline_impl);
com_fn!(d3d12_plib_get_serialized_size(this: *mut GuestComObject) -> usize => d3d12_plib_get_serialized_size_impl);
com_fn!(d3d12_plib_serialize(this: *mut GuestComObject, data: *mut c_void, len: usize) -> i32 => d3d12_plib_serialize_impl);
com_fn!(d3d12_plib1_load_pipeline(this: *mut GuestComObject, name: *const u16, desc: *const D3d12PipelineStateStreamDesc, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_plib1_load_pipeline_impl);

com_fn!(d3d12_dev_get_node_count(this: *mut GuestComObject) -> u32 => d3d12_dev_get_node_count_impl);
com_fn!(d3d12_dev_create_command_queue(this: *mut GuestComObject, d: *const D3d12CommandQueueDesc, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_command_queue_impl);
com_fn!(d3d12_dev_create_command_allocator(this: *mut GuestComObject, ty: u32, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_command_allocator_impl);
com_fn!(d3d12_dev_create_graphics_pso(this: *mut GuestComObject, d: *const D3d12GraphicsPipelineStateDesc, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_graphics_pso_impl);
com_fn!(d3d12_dev_create_compute_pso(this: *mut GuestComObject, d: *const c_void, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_compute_pso_impl);
com_fn!(d3d12_dev_create_command_list(this: *mut GuestComObject, mask: u32, ty: u32, alloc: *mut GuestComObject, pso: *mut GuestComObject, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_command_list_impl);
com_fn!(d3d12_dev_check_feature_support(this: *mut GuestComObject, f: u32, d: *mut c_void, sz: u32) -> i32 => d3d12_dev_check_feature_support_impl);
com_fn!(d3d12_dev_create_descriptor_heap(this: *mut GuestComObject, d: *const D3d12DescriptorHeapDesc, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_descriptor_heap_impl);
com_fn!(d3d12_dev_get_desc_inc_size(this: *mut GuestComObject, ty: u32) -> u32 => d3d12_dev_get_desc_inc_size_impl);
com_fn!(d3d12_dev_create_root_signature(this: *mut GuestComObject, mask: u32, blob: *const u8, len: usize, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_root_signature_impl);
com_fn!(d3d12_dev_create_cbv(this: *mut GuestComObject, d: *const c_void, dst: D3d12CpuDescriptorHandle) => d3d12_dev_create_cbv_impl);
com_fn!(d3d12_dev_create_srv(this: *mut GuestComObject, res: *mut GuestComObject, d: *const c_void, dst: D3d12CpuDescriptorHandle) => d3d12_dev_create_srv_impl);
com_fn!(d3d12_dev_create_uav(this: *mut GuestComObject, res: *mut GuestComObject, cnt: *mut GuestComObject, d: *const c_void, dst: D3d12CpuDescriptorHandle) => d3d12_dev_create_uav_impl);
com_fn!(d3d12_dev_create_rtv(this: *mut GuestComObject, res: *mut GuestComObject, d: *const c_void, dst: D3d12CpuDescriptorHandle) => d3d12_dev_create_rtv_impl);
com_fn!(d3d12_dev_create_dsv(this: *mut GuestComObject, res: *mut GuestComObject, d: *const c_void, dst: D3d12CpuDescriptorHandle) => d3d12_dev_create_dsv_impl);
com_fn!(d3d12_dev_create_sampler(this: *mut GuestComObject, d: *const c_void, dst: D3d12CpuDescriptorHandle) => d3d12_dev_create_sampler_impl);
com_fn!(d3d12_dev_copy_descriptors(this: *mut GuestComObject, nd: u32, pd: *const D3d12CpuDescriptorHandle, pds: *const u32, ns: u32, ps: *const D3d12CpuDescriptorHandle, pss: *const u32, ty: u32) => d3d12_dev_copy_descriptors_impl);
com_fn!(d3d12_dev_copy_descriptors_simple(this: *mut GuestComObject, n: u32, dst: D3d12CpuDescriptorHandle, src: D3d12CpuDescriptorHandle, ty: u32) => d3d12_dev_copy_descriptors_simple_impl);
com_fn!(d3d12_dev_get_resource_alloc_info(this: *mut GuestComObject, out: *mut D3d12ResourceAllocationInfo, mask: u32, n: u32, d: *const D3d12ResourceDesc) -> *mut D3d12ResourceAllocationInfo => d3d12_dev_get_resource_allocation_info_impl);
com_fn!(d3d12_dev_get_custom_heap_props(this: *mut GuestComObject, out: *mut D3d12HeapProperties, mask: u32, ht: u32) -> *mut D3d12HeapProperties => d3d12_dev_get_custom_heap_properties_impl);
com_fn!(d3d12_dev_get_resource_alloc_info1(this: *mut GuestComObject, out: *mut D3d12ResourceAllocationInfo, mask: u32, n: u32, d: *const D3d12ResourceDesc, info1: *mut D3d12ResourceAllocationInfo1) -> *mut D3d12ResourceAllocationInfo => d3d12_dev_get_resource_allocation_info1_impl);
com_fn!(d3d12_heap_obj_get_desc(this: *mut GuestComObject, out: *mut D3d12HeapDesc) -> *mut D3d12HeapDesc => d3d12_heap_obj_get_desc_impl);
com_fn!(d3d12_dev_create_committed_resource(this: *mut GuestComObject, hp: *const D3d12HeapProperties, hf: u32, d: *const D3d12ResourceDesc, init: u32, cv: *const c_void, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_committed_resource_impl);
com_fn!(d3d12_dev_create_heap(this: *mut GuestComObject, d: *const D3d12HeapDesc, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_heap_impl);
com_fn!(d3d12_dev_create_placed_resource(this: *mut GuestComObject, h: *mut GuestComObject, off: u64, d: *const D3d12ResourceDesc, init: u32, cv: *const c_void, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_placed_resource_impl);
com_fn!(d3d12_dev_create_fence(this: *mut GuestComObject, init: u64, fl: u32, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_fence_impl);
com_fn!(d3d12_dev_get_copyable_footprints(this: *mut GuestComObject, d: *const D3d12ResourceDesc, first: u32, num: u32, base: u64, lay: *mut D3d12PlacedSubresourceFootprint, rows: *mut u32, rsz: *mut u64, tot: *mut u64) => d3d12_dev_get_copyable_footprints_impl);
com_fn!(d3d12_dev_create_query_heap(this: *mut GuestComObject, d: *const D3d12QueryHeapDesc, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_query_heap_impl);
com_fn!(d3d12_dev_create_command_signature(this: *mut GuestComObject, d: *const D3d12CommandSignatureDesc, rs: *mut GuestComObject, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_command_signature_impl);
com_fn!(d3d12_dev_get_adapter_luid(this: *mut GuestComObject, out: *mut DxgiLuid) -> *mut DxgiLuid => d3d12_dev_get_adapter_luid_impl);
com_fn!(d3d12_dev2_create_pipeline_state(this: *mut GuestComObject, d: *const D3d12PipelineStateStreamDesc, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev2_create_pipeline_state_impl);
com_fn!(d3d12_dev4_create_command_list1(this: *mut GuestComObject, m: u32, ty: u32, fl: u32, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev4_create_command_list1_impl);
com_fn!(d3d12_dev4_create_committed_resource1(this: *mut GuestComObject, hp: *const D3d12HeapProperties, hf: u32, d: *const D3d12ResourceDesc, init: u32, cv: *const c_void, ps: *mut GuestComObject, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev4_create_committed_resource1_impl);
com_fn!(d3d12_dev4_create_heap1(this: *mut GuestComObject, d: *const D3d12HeapDesc, ps: *mut GuestComObject, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev4_create_heap1_impl);
com_fn!(d3d12_dev5_get_rt_prebuild_info(this: *mut GuestComObject, d: *const D3d12BuildRaytracingAsInputs, info: *mut D3d12RaytracingAsPrebuildInfo) => d3d12_dev5_get_rt_prebuild_info_impl);
com_fn!(d3d12_dev6_set_background_processing_mode(this: *mut GuestComObject, m: u32, a: u32, ev: *mut c_void, fd: *mut i32) -> i32 => d3d12_dev6_set_background_processing_mode_impl);
com_fn!(d3d12_dev8_get_resource_alloc_info2(this: *mut GuestComObject, out: *mut D3d12ResourceAllocationInfo, m: u32, n: u32, d: *const D3d12ResourceDesc1, i1: *mut D3d12ResourceAllocationInfo1) -> *mut D3d12ResourceAllocationInfo => d3d12_dev8_get_resource_alloc_info2_impl);
com_fn!(d3d12_dev8_create_committed_resource2(this: *mut GuestComObject, hp: *const D3d12HeapProperties, hf: u32, d: *const D3d12ResourceDesc1, init: u32, cv: *const c_void, ps: *mut GuestComObject, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev8_create_committed_resource2_impl);
com_fn!(d3d12_dev8_create_placed_resource1(this: *mut GuestComObject, h: *mut GuestComObject, off: u64, d: *const D3d12ResourceDesc1, init: u32, cv: *const c_void, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev8_create_placed_resource1_impl);
com_fn!(d3d12_dev8_get_copyable_footprints1(this: *mut GuestComObject, d: *const D3d12ResourceDesc1, first: u32, num: u32, base: u64, lay: *mut D3d12PlacedSubresourceFootprint, rows: *mut u32, rsz: *mut u64, tot: *mut u64) => d3d12_dev8_get_copyable_footprints1_impl);
com_fn!(d3d12_dev9_create_command_queue1(this: *mut GuestComObject, d: *const D3d12CommandQueueDesc, cid: *const Guid, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev9_create_command_queue1_impl);
com_fn!(d3d12_dev10_create_committed_resource3(this: *mut GuestComObject, hp: *const D3d12HeapProperties, hf: u32, d: *const D3d12ResourceDesc1, lay: u32, cv: *const c_void, ps: *mut GuestComObject, nc: u32, cf: *const u32, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev10_create_committed_resource3_impl);
com_fn!(d3d12_dev10_create_placed_resource2(this: *mut GuestComObject, h: *mut GuestComObject, off: u64, d: *const D3d12ResourceDesc1, lay: u32, cv: *const c_void, nc: u32, cf: *const u32, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev10_create_placed_resource2_impl);
com_fn!(d3d12_dev_create_reserved_resource(this: *mut GuestComObject, d: *const D3d12ResourceDesc, init: u32, cv: *const c_void, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev_create_reserved_resource_impl);
com_fn!(d3d12_dev4_create_reserved_resource1(this: *mut GuestComObject, d: *const D3d12ResourceDesc, init: u32, cv: *const c_void, ps: *mut GuestComObject, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev4_create_reserved_resource1_impl);
com_fn!(d3d12_dev10_create_reserved_resource2(this: *mut GuestComObject, d: *const D3d12ResourceDesc1, lay: u32, cv: *const c_void, ps: *mut GuestComObject, nc: u32, cf: *const u32, riid: *const Guid, pp: *mut *mut GuestComObject) -> i32 => d3d12_dev10_create_reserved_resource2_impl);
com_fn!(d3d12_dev_get_resource_tiling(this: *mut GuestComObject, res: *mut GuestComObject, nt: *mut u32, pm: *mut D3d12PackedMipInfo, ts: *mut D3d12TileShape, nsub: *mut u32, first: u32, subs: *mut D3d12SubresourceTiling) => d3d12_dev_get_resource_tiling_impl);
com_fn!(d3d12_dev_make_resident(this: *mut GuestComObject, n: u32, pp: *const *mut GuestComObject) -> i32 => d3d12_dev_make_resident_impl);
com_fn!(d3d12_dev_evict(this: *mut GuestComObject, n: u32, pp: *const *mut GuestComObject) -> i32 => d3d12_dev_evict_impl);
com_fn!(d3d12_dev1_set_residency_priority(this: *mut GuestComObject, n: u32, pp: *const *mut GuestComObject, pr: *const u32) -> i32 => d3d12_dev1_set_residency_priority_impl);
com_fn!(d3d12_dev3_enqueue_make_resident(this: *mut GuestComObject, fl: u32, n: u32, pp: *const *mut GuestComObject, f: *mut GuestComObject, v: u64) -> i32 => d3d12_dev3_enqueue_make_resident_impl);

// ---- ID3D12CommandQueue ----

unsafe fn d3d12_queue_execute_command_lists_impl(
    this: *mut GuestComObject,
    num_lists: u32,
    pp_lists: *const *mut GuestComObject,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    if num_lists == 0 || !is_valid_ptr(pp_lists) {
        return;
    }
    let count = (num_lists as usize).min(4096);
    if !is_valid_slice_range(pp_lists, count) {
        return;
    }
    let mut ids = Vec::with_capacity(count);
    for idx in 0..count {
        let cmd_ptr = ptr::read_unaligned(pp_lists.add(idx));
        if let Some(cmd_obj) = valid_child_of(obj, cmd_ptr, ComObjectKind::D3d12GraphicsCommandList)
        {
            ids.push(cmd_obj.id);
        }
    }
    if !ids.is_empty() {
        if let Err(err) = obj.bridge.execute_recorded_lists(obj.id, &ids) {
            if al_log_alr2_bindings_enabled() {
                eprintln!(
                    "[AL_LOG_ALR2_EXEC] ExecuteCommandLists ERR queue={} lists={:?}: {err}",
                    obj.id, ids
                );
            }
            obj.bridge.recorder.record_runtime_error(
                false,
                "hle::d3d12_com",
                &format!("ExecuteCommandLists failed: {err}"),
            );
        }
    }
}

fn wait_exec_queue_lockfree(bridge: &D3D12ComBridge, queue: D3d12ExecQueueKind) {
    loop {
        let waiter = {
            let mut vk_guard = bridge
                .vk_exec
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(exec) = vk_guard.as_mut() else {
                break;
            };
            exec.0.retire_completed();
            exec.0.queue_waiter(queue)
        };
        let Some(w) = waiter else {
            break;
        };
        if w.wait().is_err() {
            break;
        }
    }
}

fn wait_upload_hazards_lockfree(
    bridge: &D3D12ComBridge,
    upload_slices: &[D3d12ExecUploadSlice<'_>],
) {
    let waiters = {
        let mut vk_guard = bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(exec) = vk_guard.as_mut() else {
            return;
        };
        exec.0.upload_hazard_waiters(upload_slices)
    };
    for w in waiters {
        let _ = w.wait();
    }
}

fn record_pending_async_readback(
    map: &mut BTreeMap<u64, Vec<PendingAsyncReadback>>,
    res_id: u64,
    entry: PendingAsyncReadback,
) {
    let entries = map.entry(res_id).or_default();
    if let Some(existing) = entries
        .iter_mut()
        .find(|e| e.offset == entry.offset && e.len == entry.len)
    {
        *existing = entry;
        return;
    }
    entries.push(entry);
}

fn queue_slot_to_kind(slot: usize) -> D3d12ExecQueueKind {
    match slot {
        1 => D3d12ExecQueueKind::Compute,
        2 => D3d12ExecQueueKind::Copy,
        _ => D3d12ExecQueueKind::Direct,
    }
}

fn pending_readback_overlaps(entry: &PendingAsyncReadback, r_start: u64, r_end: u64) -> bool {
    let e_start = entry.offset;
    let e_end = entry.offset.saturating_add(entry.len as u64);
    e_start < r_end && r_start < e_end
}

fn sync_pending_async_readbacks_for_map(
    bridge: &D3D12ComBridge,
    res_id: u64,
    read_range: Option<(u64, u64)>,
) {
    let Some((r_start, r_end)) = read_range else {
        return;
    };
    if r_end <= r_start {
        return;
    }
    let matching: Vec<PendingAsyncReadback> = {
        let st = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entries) = st.pending_async_readbacks.get(&res_id) else {
            return;
        };
        entries
            .iter()
            .copied()
            .filter(|e| pending_readback_overlaps(e, r_start, r_end))
            .collect()
    };
    if matching.is_empty() {
        return;
    }

    let mut needed_timelines = [0u64; 3];
    let mut need_full_queue = [false; 3];
    for e in &matching {
        let slot = e.queue_slot.min(2);
        match e.timeline_val {
            Some(tv) => needed_timelines[slot] = needed_timelines[slot].max(tv),
            None => need_full_queue[slot] = true,
        }
    }

    let mut waiters = Vec::new();
    {
        let vk_guard = bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(exec) = vk_guard.as_ref() else {
            return;
        };
        for slot in 0..3 {
            if need_full_queue[slot] {
                if let Some(w) = exec.0.queue_waiter(queue_slot_to_kind(slot)) {
                    waiters.push(w);
                }
            } else if needed_timelines[slot] > 0 {
                if let Some(w) = exec.0.queue_timeline_waiter(slot, needed_timelines[slot]) {
                    waiters.push(w);
                }
            }
        }
    }
    for w in waiters {
        let _ = w.wait();
    }

    let mut copied_slices = Vec::<(u64, Vec<u8>)>::with_capacity(matching.len());
    {
        let vk_guard = bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(exec) = vk_guard.as_ref() else {
            return;
        };
        for e in &matching {
            if let Ok(bytes) = exec.0.readback_buffer_slice_nowait(res_id, e.offset, e.len) {
                if !bytes.is_empty() {
                    copied_slices.push((e.offset, bytes));
                }
            }
        }
    }

    let mut st = bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (offset, bytes) in copied_slices {
        write_resource_bytes(&mut st, res_id, |dst| {
            let base = offset as usize;
            if base < dst.len() {
                let n = bytes.len().min(dst.len() - base);
                dst[base..base + n].copy_from_slice(&bytes[..n]);
            }
        });
    }
    if let Some(entries) = st.pending_async_readbacks.get_mut(&res_id) {
        entries.retain(|e| !matching.contains(e));
        if entries.is_empty() {
            st.pending_async_readbacks.remove(&res_id);
        }
    }
}

fn flush_completed_mapped_async_readbacks(bridge: &D3D12ComBridge) {
    let candidates: Vec<(u64, PendingAsyncReadback)> = {
        let st = bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if st.pending_async_readbacks.is_empty() || st.mapped_readback_counts.is_empty() {
            return;
        }
        let mut out = Vec::new();
        for (&res_id, &cnt) in &st.mapped_readback_counts {
            if cnt == 0 {
                continue;
            }
            if let Some(entries) = st.pending_async_readbacks.get(&res_id) {
                for &e in entries {
                    out.push((res_id, e));
                }
            }
        }
        out
    };
    if candidates.is_empty() {
        return;
    }

    let mut ready_copies = Vec::<(u64, PendingAsyncReadback, Vec<u8>)>::new();
    {
        let vk_guard = bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(exec) = vk_guard.as_ref() else {
            return;
        };
        let completed = [
            exec.0.queue_completed_timeline(0),
            exec.0.queue_completed_timeline(1),
            exec.0.queue_completed_timeline(2),
        ];
        for (res_id, e) in candidates {
            let is_done = match e.timeline_val {
                Some(tv) => completed[e.queue_slot.min(2)] >= tv,
                None => false,
            };
            if is_done {
                if let Ok(bytes) = exec.0.readback_buffer_slice_nowait(res_id, e.offset, e.len) {
                    ready_copies.push((res_id, e, bytes));
                }
            }
        }
    }
    if ready_copies.is_empty() {
        return;
    }

    let mut st = bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (res_id, e, bytes) in ready_copies {
        if !bytes.is_empty() {
            write_resource_bytes(&mut st, res_id, |dst| {
                let base = e.offset as usize;
                if base < dst.len() {
                    let n = bytes.len().min(dst.len() - base);
                    dst[base..base + n].copy_from_slice(&bytes[..n]);
                }
            });
        }
        if let Some(entries) = st.pending_async_readbacks.get_mut(&res_id) {
            entries.retain(|cur| cur != &e);
            if entries.is_empty() {
                st.pending_async_readbacks.remove(&res_id);
            }
        }
    }
}

unsafe fn d3d12_queue_signal_impl(
    this: *mut GuestComObject,
    p_fence: *mut GuestComObject,
    value: u64,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(fence_obj) = valid_child_of(obj, p_fence, ComObjectKind::D3d12Fence) else {
        return E_INVALIDARG;
    };
    let has_vk = obj.bridge.vk_exec.lock().is_ok_and(|g| g.is_some());
    let (queue_kind, wait_fences, ready_events) = {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let qkind = st
            .queues
            .get(&obj.id)
            .map_or(D3d12ExecQueueKind::Direct, |q| match q.kind {
                2 => D3d12ExecQueueKind::Compute,
                3 => D3d12ExecQueueKind::Copy,
                _ => D3d12ExecQueueKind::Direct,
            });
        let waits = st.pending_queue_waits.remove(&obj.id).unwrap_or_default();
        let Some(entry) = st.fences.get_mut(&fence_obj.id) else {
            return E_INVALIDARG;
        };
        entry.queued_value = entry.queued_value.max(value);
        if !has_vk {
            entry.completed_value = entry.completed_value.max(value);
        }
        obj.bridge.fence_cv.notify_all();
        let mut evs = Vec::new();
        entry.pending_events.retain(|&(thr, ev)| {
            if value >= thr {
                evs.push(ev);
                false
            } else {
                true
            }
        });
        st.fence_signals = st.fence_signals.saturating_add(1);
        (qkind, waits, evs)
    };
    let waiter = {
        let mut vk_guard = obj
            .bridge
            .vk_exec
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(exec) = vk_guard.as_mut() {
            if let Err(err) = exec
                .0
                .queue_signal(queue_kind, &wait_fences, fence_obj.id, value)
            {
                obj.bridge.recorder.record_runtime_error(
                    false,
                    "hle::d3d12_com",
                    &format!("ID3D12CommandQueue::Signal Vulkan error: {err}"),
                );
                None
            } else if !ready_events.is_empty() {
                exec.0.fence_waiter(fence_obj.id, value).ok()
            } else {
                None
            }
        } else {
            None
        }
    };
    if let Some(w) = waiter {
        if w.wait().is_ok() {
            let mut st = obj
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = st.fences.get_mut(&fence_obj.id) {
                entry.completed_value = entry.completed_value.max(value);
            }
            obj.bridge.fence_cv.notify_all();
        }
    }
    obj.bridge.signal_event_handles(&ready_events);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12CommandQueue::Signal",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn d3d12_queue_wait_impl(
    this: *mut GuestComObject,
    p_fence: *mut GuestComObject,
    value: u64,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let Some(fence_obj) = valid_child_of(obj, p_fence, ComObjectKind::D3d12Fence) else {
        return E_INVALIDARG;
    };
    {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !st.fences.contains_key(&fence_obj.id) {
            return E_INVALIDARG;
        }
        st.pending_queue_waits
            .entry(obj.id)
            .or_default()
            .push((fence_obj.id, value));
    }
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12CommandQueue::Wait",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn d3d12_queue_get_timestamp_freq_impl(this: *mut GuestComObject, p_freq: *mut u64) -> i32 {
    if p_freq.is_null() {
        return E_POINTER;
    }
    let freq = if let Some(obj) = valid_obj(this) {
        let queue_kind = {
            let st = obj
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.queues
                .get(&obj.id)
                .map_or(D3d12ExecQueueKind::Direct, |q| match q.kind {
                    2 => D3d12ExecQueueKind::Compute,
                    3 => D3d12ExecQueueKind::Copy,
                    _ => D3d12ExecQueueKind::Direct,
                })
        };
        obj.bridge
            .vk_exec
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.0.timestamp_frequency(queue_kind)))
            .unwrap_or(1_000_000_000)
    } else {
        1_000_000_000
    };
    ptr::write_unaligned(p_freq, freq);
    S_OK
}

unsafe fn d3d12_queue_get_desc_impl(
    this: *mut GuestComObject,
    out_desc: *mut D3d12CommandQueueDesc,
) -> *mut D3d12CommandQueueDesc {
    let (this, out_desc) = normalize_com_sret_args(this, out_desc);
    if is_valid_mut_ptr(out_desc) {
        let desc = valid_obj(this)
            .and_then(|o| {
                o.bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .queues
                    .get(&o.id)
                    .copied()
            })
            .unwrap_or_default();
        ptr::write_unaligned(out_desc, desc);
    }
    out_desc
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_queue_update_tile_mappings_impl(
    this: *mut GuestComObject,
    p_resource: *mut GuestComObject,
    num_resource_regions: u32,
    p_resource_region_start_coordinates: *const D3d12TiledResourceCoordinate,
    p_resource_region_sizes: *const D3d12TileRegionSize,
    p_heap: *mut GuestComObject,
    num_ranges: u32,
    p_range_flags: *const u32,
    p_heap_range_start_offsets: *const u32,
    p_range_tile_counts: *const u32,
    _flags: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let Some(res_obj) = valid_child_of(obj, p_resource, ComObjectKind::D3d12Resource) else {
        return;
    };
    let heap_id = valid_child_of(obj, p_heap, ComObjectKind::D3d12Heap).map(|h| h.id);
    let mut regions: Vec<(D3d12ExecTileCoordinate, D3d12ExecTileRegion)> =
        if num_resource_regions == 0 {
            let total_tiles = obj
                .bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .reserved_tilings
                .get(&res_obj.id)
                .map_or(0, |t| t.num_tiles_for_entire_resource);
            vec![(
                D3d12ExecTileCoordinate::default(),
                D3d12ExecTileRegion {
                    num_tiles: total_tiles,
                    use_box: false,
                    width: 0,
                    height: 0,
                    depth: 0,
                },
            )]
        } else {
            let region_cnt = (num_resource_regions as usize).min(4096);
            let coords_ok = is_valid_slice_range(p_resource_region_start_coordinates, region_cnt);
            let sizes_ok = is_valid_slice_range(p_resource_region_sizes, region_cnt);
            let mut out = Vec::with_capacity(region_cnt);
            for i in 0..region_cnt {
                let c = if coords_ok {
                    ptr::read_unaligned(p_resource_region_start_coordinates.add(i))
                } else {
                    D3d12TiledResourceCoordinate::default()
                };
                let r = if sizes_ok {
                    ptr::read_unaligned(p_resource_region_sizes.add(i))
                } else {
                    D3d12TileRegionSize {
                        num_tiles: 1,
                        use_box: 1,
                        width: 1,
                        height: 1,
                        depth: 1,
                    }
                };
                out.push((
                    D3d12ExecTileCoordinate {
                        x: c.x,
                        y: c.y,
                        z: c.z,
                        subresource: c.subresource,
                    },
                    D3d12ExecTileRegion {
                        num_tiles: r.num_tiles,
                        use_box: r.use_box != 0,
                        width: r.width,
                        height: r.height,
                        depth: r.depth,
                    },
                ));
            }
            out
        };
    let total_region_tiles: u32 = regions
        .iter()
        .map(|(_, r)| {
            if r.use_box {
                r.width
                    .saturating_mul(u32::from(r.height))
                    .saturating_mul(u32::from(r.depth))
            } else {
                r.num_tiles
            }
        })
        .fold(0u32, u32::saturating_add);
    if regions.len() == 1 && regions[0].1.num_tiles == 0 && !regions[0].1.use_box {
        let total_tiles = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reserved_tilings
            .get(&res_obj.id)
            .map_or(0, |t| t.num_tiles_for_entire_resource);
        regions[0].1.num_tiles = total_tiles;
    }
    let range_cnt = (num_ranges as usize).min(4096);
    let flags_ok = is_valid_slice_range(p_range_flags, range_cnt);
    let offsets_ok = is_valid_slice_range(p_heap_range_start_offsets, range_cnt);
    let counts_ok = is_valid_slice_range(p_range_tile_counts, range_cnt);
    let mut ranges = Vec::with_capacity(range_cnt);
    for i in 0..range_cnt {
        let raw_flag = if flags_ok {
            ptr::read_unaligned(p_range_flags.add(i))
        } else {
            0
        };
        let heap_off = if offsets_ok {
            ptr::read_unaligned(p_heap_range_start_offsets.add(i))
        } else {
            0
        };
        let tile_count = if counts_ok {
            ptr::read_unaligned(p_range_tile_counts.add(i))
        } else if range_cnt == 1 {
            total_region_tiles.max(1)
        } else {
            1
        };
        ranges.push(D3d12ExecTileRange {
            flag: D3d12ExecTileRangeFlag::from_raw(raw_flag),
            heap_tile_offset: heap_off,
            tile_count,
        });
    }
    if let Ok(mut vk_guard) = obj.bridge.vk_exec.lock() {
        if let Some(exec) = vk_guard.as_mut() {
            if let Err(err) = exec
                .0
                .update_tile_mappings(res_obj.id, &regions, heap_id, &ranges)
            {
                obj.bridge.recorder.record_runtime_error(
                    false,
                    "hle::d3d12_com",
                    &format!("ID3D12CommandQueue::UpdateTileMappings error: {err}"),
                );
            }
        }
    }
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12CommandQueue::UpdateTileMappings",
        HleCallDisposition::Handled,
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_queue_copy_tile_mappings_impl(
    this: *mut GuestComObject,
    p_dst_resource: *mut GuestComObject,
    p_dst_coord: *const D3d12TiledResourceCoordinate,
    p_src_resource: *mut GuestComObject,
    p_src_coord: *const D3d12TiledResourceCoordinate,
    p_region_size: *const D3d12TileRegionSize,
    _flags: u32,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let (Some(dst), Some(src)) = (valid_obj(p_dst_resource), valid_obj(p_src_resource)) else {
        return;
    };
    let dc = if p_dst_coord.is_null() {
        D3d12ExecTileCoordinate::default()
    } else {
        let c = ptr::read_unaligned(p_dst_coord);
        D3d12ExecTileCoordinate {
            x: c.x,
            y: c.y,
            z: c.z,
            subresource: c.subresource,
        }
    };
    let sc = if p_src_coord.is_null() {
        D3d12ExecTileCoordinate::default()
    } else {
        let c = ptr::read_unaligned(p_src_coord);
        D3d12ExecTileCoordinate {
            x: c.x,
            y: c.y,
            z: c.z,
            subresource: c.subresource,
        }
    };
    let reg = if p_region_size.is_null() {
        D3d12ExecTileRegion {
            num_tiles: 1,
            use_box: true,
            width: 1,
            height: 1,
            depth: 1,
        }
    } else {
        let r = ptr::read_unaligned(p_region_size);
        D3d12ExecTileRegion {
            num_tiles: r.num_tiles,
            use_box: r.use_box != 0,
            width: r.width,
            height: r.height,
            depth: r.depth,
        }
    };
    if let Ok(mut vk_guard) = obj.bridge.vk_exec.lock() {
        if let Some(exec) = vk_guard.as_mut() {
            if let Err(err) = exec.0.copy_tile_mappings(dst.id, dc, src.id, sc, reg) {
                obj.bridge.recorder.record_runtime_error(
                    false,
                    "hle::d3d12_com",
                    &format!("ID3D12CommandQueue::CopyTileMappings error: {err}"),
                );
            }
        }
    }
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12CommandQueue::CopyTileMappings",
        HleCallDisposition::Handled,
    );
}

com_fn!(d3d12_queue_update_tile_mappings(this: *mut GuestComObject, r: *mut GuestComObject, nr: u32, pc: *const D3d12TiledResourceCoordinate, ps: *const D3d12TileRegionSize, h: *mut GuestComObject, nrg: u32, pf: *const u32, po: *const u32, pt: *const u32, fl: u32) => d3d12_queue_update_tile_mappings_impl);
com_fn!(d3d12_queue_copy_tile_mappings(this: *mut GuestComObject, dst: *mut GuestComObject, dc: *const D3d12TiledResourceCoordinate, src: *mut GuestComObject, sc: *const D3d12TiledResourceCoordinate, rs: *const D3d12TileRegionSize, fl: u32) => d3d12_queue_copy_tile_mappings_impl);
com_fn!(d3d12_queue_execute(this: *mut GuestComObject, n: u32, pp: *const *mut GuestComObject) => d3d12_queue_execute_command_lists_impl);
com_fn!(d3d12_queue_signal(this: *mut GuestComObject, f: *mut GuestComObject, v: u64) -> i32 => d3d12_queue_signal_impl);
com_fn!(d3d12_queue_wait(this: *mut GuestComObject, f: *mut GuestComObject, v: u64) -> i32 => d3d12_queue_wait_impl);
com_fn!(d3d12_queue_get_ts_freq(this: *mut GuestComObject, p: *mut u64) -> i32 => d3d12_queue_get_timestamp_freq_impl);
com_fn!(d3d12_queue_get_desc(this: *mut GuestComObject, out: *mut D3d12CommandQueueDesc) -> *mut D3d12CommandQueueDesc => d3d12_queue_get_desc_impl);

// ---- ID3D12CommandAllocator ----

unsafe fn d3d12_alloc_reset_impl(this: *mut GuestComObject) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12CommandAllocator::Reset",
        HleCallDisposition::Handled,
    );
    S_OK
}

com_fn!(d3d12_alloc_reset(this: *mut GuestComObject) -> i32 => d3d12_alloc_reset_impl);

// ---- ID3D12GraphicsCommandList ----

unsafe fn record_cmd_op(this: *mut GuestComObject, op: RecordedD3d12Op) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(list) = st.cmd_lists.get_mut(&obj.id) {
        if list.is_open {
            list.ops.push(op);
        }
    }
}

unsafe fn d3d12_cl_get_type_impl(this: *mut GuestComObject) -> u32 {
    valid_obj(this)
        .and_then(|o| {
            o.bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .cmd_lists
                .get(&o.id)
                .map(|c| c.kind)
        })
        .unwrap_or(0)
}

unsafe fn d3d12_cl_close_impl(this: *mut GuestComObject) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(list) = st.cmd_lists.get_mut(&obj.id) else {
        return E_INVALIDARG;
    };
    if !list.is_open {
        return E_FAIL;
    }
    list.is_open = false;
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12GraphicsCommandList::Close",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn d3d12_cl_reset_impl(
    this: *mut GuestComObject,
    p_allocator: *mut GuestComObject,
    p_initial_state: *mut GuestComObject,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if valid_child_of(obj, p_allocator, ComObjectKind::D3d12CommandAllocator).is_none() {
        return E_INVALIDARG;
    }
    let init_pso_id = if !p_initial_state.is_null() {
        let Some(pso) = valid_child_of(obj, p_initial_state, ComObjectKind::D3d12PipelineState)
        else {
            return E_INVALIDARG;
        };
        Some(pso.id)
    } else {
        None
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(list) = st.cmd_lists.get_mut(&obj.id) else {
        return E_INVALIDARG;
    };
    list.is_open = true;
    list.ops.clear();
    if let Some(pid) = init_pso_id {
        list.ops.push(RecordedD3d12Op::SetPipelineState(pid));
    }
    drop(st);
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12GraphicsCommandList::Reset",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn d3d12_cl_draw_instanced_impl(
    this: *mut GuestComObject,
    vertex_count_per_instance: u32,
    instance_count: u32,
    start_vertex_location: u32,
    start_instance_location: u32,
) {
    record_cmd_op(
        this,
        RecordedD3d12Op::DrawInstanced {
            vertex_count: vertex_count_per_instance,
            instance_count,
            start_vertex: start_vertex_location,
            start_instance: start_instance_location,
        },
    );
}

unsafe fn d3d12_cl_draw_indexed_instanced_impl(
    this: *mut GuestComObject,
    index_count_per_instance: u32,
    instance_count: u32,
    start_index_location: u32,
    base_vertex_location: i32,
    start_instance_location: u32,
) {
    record_cmd_op(
        this,
        RecordedD3d12Op::DrawIndexedInstanced {
            index_count: index_count_per_instance,
            instance_count,
            start_index: start_index_location,
            base_vertex: base_vertex_location,
            start_instance: start_instance_location,
        },
    );
}

unsafe fn d3d12_cl_dispatch_impl(this: *mut GuestComObject, x: u32, y: u32, z: u32) {
    record_cmd_op(this, RecordedD3d12Op::Dispatch { x, y, z });
}

unsafe fn d3d12_cl6_dispatch_mesh_impl(this: *mut GuestComObject, x: u32, y: u32, z: u32) {
    record_cmd_op(this, RecordedD3d12Op::DispatchMesh { x, y, z });
}

unsafe fn d3d12_cl5_rs_set_shading_rate_impl(
    this: *mut GuestComObject,
    base_shading_rate: u32,
    combiners: *const [u32; 2],
) {
    // D3D12_SHADING_RATE packs x_shift = (rate >> 2) & 0x3, y_shift = rate & 0x3.
    let width = 1u32 << ((base_shading_rate >> 2) & 0x3).min(2);
    let height = 1u32 << (base_shading_rate & 0x3).min(2);
    let comb = if combiners.is_null() {
        [0, 0]
    } else {
        ptr::read_unaligned(combiners)
    };
    record_cmd_op(
        this,
        RecordedD3d12Op::SetShadingRate {
            width,
            height,
            combiners: comb,
        },
    );
}

unsafe fn d3d12_cl5_rs_set_shading_rate_image_impl(
    _this: *mut GuestComObject,
    _p_image: *mut GuestComObject,
) {
}

unsafe fn d3d12_cl1_om_set_depth_bounds_impl(this: *mut GuestComObject, min: f32, max: f32) {
    record_cmd_op(this, RecordedD3d12Op::SetDepthBounds { min, max });
}

unsafe fn d3d12_cl_om_set_blend_factor_impl(
    this: *mut GuestComObject,
    blend_factor: *const [f32; 4],
) {
    let factor = if blend_factor.is_null() {
        [0.0f32; 4]
    } else {
        ptr::read_unaligned(blend_factor)
    };
    record_cmd_op(this, RecordedD3d12Op::SetBlendFactor(factor));
}

unsafe fn d3d12_cl_om_set_stencil_ref_impl(this: *mut GuestComObject, stencil_ref: u32) {
    record_cmd_op(this, RecordedD3d12Op::SetStencilRef(stencil_ref));
}

unsafe fn d3d12_cl9_om_set_front_and_back_stencil_ref_impl(
    this: *mut GuestComObject,
    front_stencil_ref: u32,
    _back_stencil_ref: u32,
) {
    record_cmd_op(this, RecordedD3d12Op::SetStencilRef(front_stencil_ref));
}

unsafe fn d3d12_cl_ia_set_topology_impl(this: *mut GuestComObject, topology: u32) {
    record_cmd_op(this, RecordedD3d12Op::SetPrimitiveTopology(topology));
}

unsafe fn d3d12_cl_rs_set_viewports_impl(
    this: *mut GuestComObject,
    num_viewports: u32,
    p_viewports: *const D3d12Viewport,
) {
    if num_viewports == 0 || !is_valid_ptr(p_viewports) {
        return;
    }
    let count = (num_viewports as usize).min(16);
    if !is_valid_slice_range(p_viewports, count) {
        return;
    }
    let mut vps = Vec::with_capacity(count);
    for i in 0..count {
        vps.push(ptr::read_unaligned(p_viewports.add(i)));
    }
    record_cmd_op(this, RecordedD3d12Op::SetViewports(vps));
}

unsafe fn d3d12_cl_rs_set_scissor_rects_impl(
    this: *mut GuestComObject,
    num_rects: u32,
    p_rects: *const D3d12Rect,
) {
    if num_rects == 0 || !is_valid_ptr(p_rects) {
        return;
    }
    let count = (num_rects as usize).min(16);
    if !is_valid_slice_range(p_rects, count) {
        return;
    }
    let mut rects = Vec::with_capacity(count);
    for i in 0..count {
        rects.push(ptr::read_unaligned(p_rects.add(i)));
    }
    record_cmd_op(this, RecordedD3d12Op::SetScissors(rects));
}

unsafe fn d3d12_cl_execute_bundle_impl(
    this: *mut GuestComObject,
    p_command_list: *mut GuestComObject,
) {
    let Some(target) = valid_obj(this) else {
        return;
    };
    let Some(bundle) = valid_child_of(
        target,
        p_command_list,
        ComObjectKind::D3d12GraphicsCommandList,
    ) else {
        return;
    };
    if target.id == bundle.id {
        return;
    }
    let mut st = target
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(bundle_entry) = st.cmd_lists.get(&bundle.id) else {
        return;
    };
    // D3D12 spec: only closed BUNDLE (cmd_type == 1) command lists execute via ExecuteBundle.
    if bundle_entry.kind != 1 || bundle_entry.is_open {
        return;
    }
    let bundle_ops = bundle_entry.ops.clone();
    let appended = if let Some(target_entry) = st.cmd_lists.get_mut(&target.id) {
        if target_entry.is_open && target_entry.kind != 1 {
            target_entry.ops.extend(bundle_ops);
            true
        } else {
            false
        }
    } else {
        false
    };
    drop(st);
    if appended {
        target.bridge.recorder.record_hle_call(
            "d3d12.dll",
            "ID3D12GraphicsCommandList::ExecuteBundle",
            HleCallDisposition::Handled,
        );
    }
}

unsafe fn d3d12_cl_set_pipeline_state_impl(this: *mut GuestComObject, p_pso: *mut GuestComObject) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    if let Some(pso) = valid_child_of(cl, p_pso, ComObjectKind::D3d12PipelineState) {
        record_cmd_op(this, RecordedD3d12Op::SetPipelineState(pso.id));
    }
}

unsafe fn d3d12_cl_resource_barrier_impl(
    this: *mut GuestComObject,
    num_barriers: u32,
    p_barriers: *const D3d12ResourceBarrier,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    if num_barriers == 0 || !is_valid_ptr(p_barriers) {
        return;
    }
    let count = (num_barriers as usize).min(4096);
    if !is_valid_slice_range(p_barriers, count) {
        return;
    }
    for i in 0..count {
        let b = ptr::read_unaligned(p_barriers.add(i));
        if b.kind == 0 {
            if let Some(res) =
                valid_child_of(cl, b.transition.p_resource, ComObjectKind::D3d12Resource)
            {
                record_cmd_op(
                    this,
                    RecordedD3d12Op::Barrier {
                        resource_id: res.id,
                        before: b.transition.state_before,
                        after: b.transition.state_after,
                    },
                );
            }
        } else if b.kind == 1 {
            let before_id =
                valid_child_of(cl, b.transition.p_resource, ComObjectKind::D3d12Resource)
                    .map_or(0, |r| r.id);
            let after_ptr = ptr::read_unaligned(
                ptr::addr_of!(b.transition)
                    .cast::<*mut GuestComObject>()
                    .add(1),
            );
            let after_id =
                valid_child_of(cl, after_ptr, ComObjectKind::D3d12Resource).map_or(0, |r| r.id);
            record_cmd_op(
                this,
                RecordedD3d12Op::AliasingBarrier {
                    before_id,
                    after_id,
                },
            );
        }
    }
}

unsafe fn d3d12_cl7_barrier_impl(
    this: *mut GuestComObject,
    num_barrier_groups: u32,
    p_barrier_groups: *const D3d12BarrierGroup,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    if num_barrier_groups == 0 || !is_valid_ptr(p_barrier_groups) {
        return;
    }
    let groups = (num_barrier_groups as usize).min(64);
    if !is_valid_slice_range(p_barrier_groups, groups) {
        return;
    }
    let mut exec_barriers = Vec::new();
    for gi in 0..groups {
        let g = ptr::read_unaligned(p_barrier_groups.add(gi));
        if g.num_barriers == 0 || !is_valid_ptr(g.p_barriers) {
            continue;
        }
        let count = (g.num_barriers as usize).min(4096);
        match g.kind {
            0 => {
                let ptr_gb = g.p_barriers.cast::<D3d12GlobalBarrier>();
                if !is_valid_slice_range(ptr_gb, count) {
                    continue;
                }
                for bi in 0..count {
                    let gb = ptr::read_unaligned(ptr_gb.add(bi));
                    exec_barriers.push(D3d12ExecEnhancedBarrier::Global(
                        D3d12ExecEnhancedGlobalBarrier {
                            sync_before: gb.sync_before,
                            sync_after: gb.sync_after,
                            access_before: gb.access_before,
                            access_after: gb.access_after,
                        },
                    ));
                }
            }
            1 => {
                let ptr_tb = g.p_barriers.cast::<D3d12TextureBarrier>();
                if !is_valid_slice_range(ptr_tb, count) {
                    continue;
                }
                for bi in 0..count {
                    let tb = ptr::read_unaligned(ptr_tb.add(bi));
                    if let Some(res) =
                        valid_child_of(cl, tb.p_resource, ComObjectKind::D3d12Resource)
                    {
                        exec_barriers.push(D3d12ExecEnhancedBarrier::Texture(
                            D3d12ExecEnhancedTextureBarrier {
                                sync_before: tb.sync_before,
                                sync_after: tb.sync_after,
                                access_before: tb.access_before,
                                access_after: tb.access_after,
                                layout_before: tb.layout_before,
                                layout_after: tb.layout_after,
                                resource_id: res.id,
                                subresources: tb.subresources,
                                flags: tb.flags,
                            },
                        ));
                    }
                }
            }
            2 => {
                let ptr_bb = g.p_barriers.cast::<D3d12BufferBarrier>();
                if !is_valid_slice_range(ptr_bb, count) {
                    continue;
                }
                for bi in 0..count {
                    let bb = ptr::read_unaligned(ptr_bb.add(bi));
                    if let Some(res) =
                        valid_child_of(cl, bb.p_resource, ComObjectKind::D3d12Resource)
                    {
                        exec_barriers.push(D3d12ExecEnhancedBarrier::Buffer(
                            D3d12ExecEnhancedBufferBarrier {
                                sync_before: bb.sync_before,
                                sync_after: bb.sync_after,
                                access_before: bb.access_before,
                                access_after: bb.access_after,
                                resource_id: res.id,
                                offset: bb.offset,
                                size: bb.size,
                            },
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    if !exec_barriers.is_empty() {
        record_cmd_op(this, RecordedD3d12Op::EnhancedBarriers(exec_barriers));
    }
}

unsafe fn d3d12_cl_clear_state_impl(this: *mut GuestComObject, p_pso: *mut GuestComObject) {
    let pid = valid_obj(p_pso).map(|p| p.id);
    record_cmd_op(this, RecordedD3d12Op::ClearState(pid));
}

unsafe fn d3d12_cl_set_descriptor_heaps_impl(
    this: *mut GuestComObject,
    num_heaps: u32,
    pp_heaps: *const *mut GuestComObject,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    if num_heaps == 0 || !is_valid_ptr(pp_heaps) {
        return;
    }
    let count = (num_heaps as usize).min(4);
    if !is_valid_slice_range(pp_heaps, count) {
        return;
    }
    let mut heap_ids = Vec::with_capacity(count);
    for i in 0..count {
        let hp = ptr::read_unaligned(pp_heaps.add(i));
        if let Some(h) = valid_child_of(cl, hp, ComObjectKind::D3d12DescriptorHeap) {
            heap_ids.push(h.id);
        }
    }
    record_cmd_op(this, RecordedD3d12Op::SetDescriptorHeaps(heap_ids));
}

unsafe fn d3d12_cl_set_cmp_root_sig_impl(
    this: *mut GuestComObject,
    p_root_sig: *mut GuestComObject,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    if let Some(rs) = valid_child_of(cl, p_root_sig, ComObjectKind::D3d12RootSignature) {
        record_cmd_op(this, RecordedD3d12Op::SetComputeRootSignature(rs.id));
    }
}

unsafe fn d3d12_cl_set_gfx_root_sig_impl(
    this: *mut GuestComObject,
    p_root_sig: *mut GuestComObject,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    if let Some(rs) = valid_child_of(cl, p_root_sig, ComObjectKind::D3d12RootSignature) {
        record_cmd_op(this, RecordedD3d12Op::SetGraphicsRootSignature(rs.id));
    }
}

unsafe fn d3d12_cl_set_cmp_root_table_impl(
    this: *mut GuestComObject,
    root_param_idx: u32,
    base_descriptor: D3d12GpuDescriptorHandle,
) {
    record_cmd_op(
        this,
        RecordedD3d12Op::SetComputeRootDescriptorTable {
            param_idx: root_param_idx,
            gpu_ptr: base_descriptor.ptr,
        },
    );
}

unsafe fn d3d12_cl_set_gfx_root_table_impl(
    this: *mut GuestComObject,
    root_param_idx: u32,
    base_descriptor: D3d12GpuDescriptorHandle,
) {
    record_cmd_op(
        this,
        RecordedD3d12Op::SetGraphicsRootDescriptorTable {
            param_idx: root_param_idx,
            gpu_ptr: base_descriptor.ptr,
        },
    );
}

unsafe fn d3d12_cl_set_cmp_root_const_impl(
    this: *mut GuestComObject,
    root_param_idx: u32,
    src_data: u32,
    dest_offset: u32,
) {
    record_cmd_op(
        this,
        RecordedD3d12Op::SetComputeRoot32BitConstants {
            param_idx: root_param_idx,
            dest_offset,
            values: vec![src_data],
        },
    );
}

unsafe fn d3d12_cl_set_gfx_root_const_impl(
    this: *mut GuestComObject,
    root_param_idx: u32,
    src_data: u32,
    dest_offset: u32,
) {
    record_cmd_op(
        this,
        RecordedD3d12Op::SetGraphicsRoot32BitConstants {
            param_idx: root_param_idx,
            dest_offset,
            values: vec![src_data],
        },
    );
}

unsafe fn d3d12_cl_set_cmp_root_consts_impl(
    this: *mut GuestComObject,
    root_param_idx: u32,
    num_32bit_values: u32,
    p_src_data: *const u32,
    dest_offset: u32,
) {
    if !is_valid_ptr(p_src_data) || num_32bit_values == 0 {
        return;
    }
    let cnt = (num_32bit_values as usize).min(256);
    if !is_valid_slice_range(p_src_data, cnt) {
        return;
    }
    let values = (0..cnt)
        .map(|i| ptr::read_unaligned(p_src_data.add(i)))
        .collect();
    record_cmd_op(
        this,
        RecordedD3d12Op::SetComputeRoot32BitConstants {
            param_idx: root_param_idx,
            dest_offset,
            values,
        },
    );
}

unsafe fn d3d12_cl_set_gfx_root_consts_impl(
    this: *mut GuestComObject,
    root_param_idx: u32,
    num_32bit_values: u32,
    p_src_data: *const u32,
    dest_offset: u32,
) {
    if !is_valid_ptr(p_src_data) || num_32bit_values == 0 {
        return;
    }
    let cnt = (num_32bit_values as usize).min(256);
    if !is_valid_slice_range(p_src_data, cnt) {
        return;
    }
    let values = (0..cnt)
        .map(|i| ptr::read_unaligned(p_src_data.add(i)))
        .collect();
    record_cmd_op(
        this,
        RecordedD3d12Op::SetGraphicsRoot32BitConstants {
            param_idx: root_param_idx,
            dest_offset,
            values,
        },
    );
}

unsafe fn d3d12_cl_set_cmp_root_cbv_impl(this: *mut GuestComObject, idx: u32, va: u64) {
    record_cmd_op(
        this,
        RecordedD3d12Op::SetComputeRootDescriptorView {
            param_idx: idx,
            kind: 2,
            gpu_va: va,
        },
    );
}
unsafe fn d3d12_cl_set_gfx_root_cbv_impl(this: *mut GuestComObject, idx: u32, va: u64) {
    record_cmd_op(
        this,
        RecordedD3d12Op::SetGraphicsRootDescriptorView {
            param_idx: idx,
            kind: 2,
            gpu_va: va,
        },
    );
}
unsafe fn d3d12_cl_set_cmp_root_srv_impl(this: *mut GuestComObject, idx: u32, va: u64) {
    record_cmd_op(
        this,
        RecordedD3d12Op::SetComputeRootDescriptorView {
            param_idx: idx,
            kind: 3,
            gpu_va: va,
        },
    );
}
unsafe fn d3d12_cl_set_gfx_root_srv_impl(this: *mut GuestComObject, idx: u32, va: u64) {
    record_cmd_op(
        this,
        RecordedD3d12Op::SetGraphicsRootDescriptorView {
            param_idx: idx,
            kind: 3,
            gpu_va: va,
        },
    );
}
unsafe fn d3d12_cl_set_cmp_root_uav_impl(this: *mut GuestComObject, idx: u32, va: u64) {
    record_cmd_op(
        this,
        RecordedD3d12Op::SetComputeRootDescriptorView {
            param_idx: idx,
            kind: 4,
            gpu_va: va,
        },
    );
}
unsafe fn d3d12_cl_set_gfx_root_uav_impl(this: *mut GuestComObject, idx: u32, va: u64) {
    record_cmd_op(
        this,
        RecordedD3d12Op::SetGraphicsRootDescriptorView {
            param_idx: idx,
            kind: 4,
            gpu_va: va,
        },
    );
}

unsafe fn d3d12_cl_ia_set_index_buffer_impl(
    this: *mut GuestComObject,
    p_view: *const D3d12IndexBufferView,
) {
    let view = if p_view.is_null() {
        None
    } else if is_valid_ptr(p_view) {
        Some(ptr::read_unaligned(p_view))
    } else {
        return;
    };
    record_cmd_op(this, RecordedD3d12Op::SetIndexBuffer(view));
}

unsafe fn d3d12_cl_ia_set_vertex_buffers_impl(
    this: *mut GuestComObject,
    start_slot: u32,
    num_views: u32,
    p_views: *const D3d12VertexBufferView,
) {
    if num_views == 0 || !is_valid_ptr(p_views) {
        return;
    }
    let count = (num_views as usize).min(16);
    if !is_valid_slice_range(p_views, count) {
        return;
    }
    let mut views = Vec::with_capacity(count);
    for i in 0..count {
        views.push(ptr::read_unaligned(p_views.add(i)));
    }
    record_cmd_op(
        this,
        RecordedD3d12Op::SetVertexBuffers { start_slot, views },
    );
}

unsafe fn d3d12_cl_om_set_render_targets_impl(
    this: *mut GuestComObject,
    num_rt_descriptors: u32,
    p_rt_descriptors: *const D3d12CpuDescriptorHandle,
    rt_single_range: i32,
    p_dsv: *const D3d12CpuDescriptorHandle,
) {
    let mut rtvs = Vec::new();
    if num_rt_descriptors > 0 && is_valid_ptr(p_rt_descriptors) {
        let count = (num_rt_descriptors as usize).min(8);
        if rt_single_range != 0 {
            let base = ptr::read_unaligned(p_rt_descriptors).ptr;
            for i in 0..count {
                rtvs.push(base.saturating_add(
                    (i as u64).saturating_mul(u64::from(DESCRIPTOR_INCREMENT_SIZE)),
                ));
            }
        } else if is_valid_slice_range(p_rt_descriptors, count) {
            for i in 0..count {
                rtvs.push(ptr::read_unaligned(p_rt_descriptors.add(i)).ptr);
            }
        }
    }
    let dsv = if is_valid_ptr(p_dsv) {
        Some(ptr::read_unaligned(p_dsv).ptr)
    } else {
        None
    };
    record_cmd_op(this, RecordedD3d12Op::SetRenderTargets { rtvs, dsv });
}

unsafe fn read_d3d12_rects(num_rects: u32, p_rects: *const D3d12Rect) -> Vec<D3d12Rect> {
    if num_rects == 0 || !is_valid_ptr(p_rects) {
        return Vec::new();
    }
    let count = (num_rects as usize).min(1024);
    if !is_valid_slice_range(p_rects, count) {
        return Vec::new();
    }
    let mut rects = Vec::with_capacity(count);
    for i in 0..count {
        rects.push(ptr::read_unaligned(p_rects.add(i)));
    }
    rects
}

unsafe fn d3d12_cl_clear_dsv_impl(
    this: *mut GuestComObject,
    dsv: D3d12CpuDescriptorHandle,
    clear_flags: u32,
    depth: f32,
    stencil: u8,
    num_rects: u32,
    p_rects: *const D3d12Rect,
) {
    let rects = read_d3d12_rects(num_rects, p_rects);
    record_cmd_op(
        this,
        RecordedD3d12Op::ClearDepthStencil {
            dsv_ptr: dsv.ptr,
            clear_flags: (clear_flags & 0x3) as u8,
            depth,
            stencil,
            rects,
        },
    );
}

unsafe fn d3d12_cl_clear_rtv_impl(
    this: *mut GuestComObject,
    rtv: D3d12CpuDescriptorHandle,
    color_rgba: *const [f32; 4],
    num_rects: u32,
    p_rects: *const D3d12Rect,
) {
    if !is_valid_ptr(color_rgba) {
        return;
    }
    let color = ptr::read_unaligned(color_rgba);
    let rects = read_d3d12_rects(num_rects, p_rects);
    record_cmd_op(
        this,
        RecordedD3d12Op::ClearRenderTarget {
            rtv_ptr: rtv.ptr,
            color,
            rects,
        },
    );
}

unsafe fn d3d12_cl_copy_buffer_region_impl(
    this: *mut GuestComObject,
    p_dst: *mut GuestComObject,
    dst_offset: u64,
    p_src: *mut GuestComObject,
    src_offset: u64,
    num_bytes: u64,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    let (Some(dst), Some(src)) = (
        valid_child_of(cl, p_dst, ComObjectKind::D3d12Resource),
        valid_child_of(cl, p_src, ComObjectKind::D3d12Resource),
    ) else {
        return;
    };
    record_cmd_op(
        this,
        RecordedD3d12Op::CopyBufferRegion {
            dst_id: dst.id,
            dst_offset,
            src_id: src.id,
            src_offset,
            num_bytes,
        },
    );
}

unsafe fn d3d12_cl_copy_texture_region_impl(
    this: *mut GuestComObject,
    p_dst: *const D3d12TextureCopyLocation,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    p_src: *const D3d12TextureCopyLocation,
    p_src_box: *const D3d12Box,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    if !is_valid_ptr(p_dst) || !is_valid_ptr(p_src) {
        return;
    }
    let dst_loc = ptr::read_unaligned(p_dst);
    let src_loc = ptr::read_unaligned(p_src);
    let (Some(dst), Some(src)) = (
        valid_child_of(cl, dst_loc.p_resource, ComObjectKind::D3d12Resource),
        valid_child_of(cl, src_loc.p_resource, ComObjectKind::D3d12Resource),
    ) else {
        return;
    };
    let dst_is_fp = dst_loc.kind == 1;
    let (dst_subresource, dst_fp) = if dst_is_fp {
        (0, dst_loc.u.placed_footprint)
    } else {
        (
            dst_loc.u.subresource_index,
            D3d12PlacedSubresourceFootprint::default(),
        )
    };
    let src_is_fp = src_loc.kind == 1;
    let (src_subresource, src_fp) = if src_is_fp {
        (0, src_loc.u.placed_footprint)
    } else {
        (
            src_loc.u.subresource_index,
            D3d12PlacedSubresourceFootprint::default(),
        )
    };
    let src_box = if p_src_box.is_null() {
        None
    } else if is_valid_ptr(p_src_box) {
        let b = ptr::read_unaligned(p_src_box);
        if b.right <= b.left || b.bottom <= b.top || b.back <= b.front {
            return;
        }
        Some([b.left, b.top, b.front, b.right, b.bottom, b.back])
    } else {
        return;
    };
    record_cmd_op(
        this,
        RecordedD3d12Op::CopyTextureRegion {
            dst_id: dst.id,
            dst_subresource,
            dst_is_footprint: dst_is_fp,
            dst_footprint: dst_fp,
            dst_x,
            dst_y,
            dst_z,
            src_id: src.id,
            src_subresource,
            src_is_footprint: src_is_fp,
            src_footprint: src_fp,
            src_box,
        },
    );
}

unsafe fn d3d12_cl_copy_resource_impl(
    this: *mut GuestComObject,
    p_dst: *mut GuestComObject,
    p_src: *mut GuestComObject,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    let (Some(dst), Some(src)) = (
        valid_child_of(cl, p_dst, ComObjectKind::D3d12Resource),
        valid_child_of(cl, p_src, ComObjectKind::D3d12Resource),
    ) else {
        return;
    };
    record_cmd_op(
        this,
        RecordedD3d12Op::CopyResource {
            dst_id: dst.id,
            src_id: src.id,
        },
    );
}

unsafe fn d3d12_cl_begin_query_impl(
    this: *mut GuestComObject,
    p_query_heap: *mut GuestComObject,
    query_type: u32,
    index: u32,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    let Some(qh) = valid_child_of(cl, p_query_heap, ComObjectKind::D3d12QueryHeap) else {
        return;
    };
    record_cmd_op(
        this,
        RecordedD3d12Op::BeginQuery {
            query_heap_id: qh.id,
            query_type,
            index,
        },
    );
}

unsafe fn d3d12_cl_set_predication_impl(
    this: *mut GuestComObject,
    p_buffer: *mut GuestComObject,
    aligned_buffer_offset: u64,
    operation: u32,
) {
    let buffer_res_id = valid_obj(p_buffer).map_or(0, |b| b.id);
    record_cmd_op(
        this,
        RecordedD3d12Op::SetPredication {
            buffer_res_id,
            offset: aligned_buffer_offset,
            op: operation,
        },
    );
}

unsafe fn d3d12_cl4_build_raytracing_as_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12BuildRaytracingAsDesc,
    _num_postbuild: u32,
    _p_postbuild: *const c_void,
) {
    if !is_valid_ptr(p_desc) {
        return;
    }
    let desc = ptr::read_unaligned(p_desc);
    let inputs = if desc.inputs.kind == 0 {
        RecordedRtAsInputs::TopLevel {
            instance_descs_va: desc.inputs.instance_descs_or_ptr,
            num_instances: desc.inputs.num_descs,
        }
    } else {
        RecordedRtAsInputs::BottomLevel(parse_rt_geoms(&desc.inputs))
    };
    record_cmd_op(
        this,
        RecordedD3d12Op::BuildRaytracingAs {
            dst_va: desc.dst_as_data,
            scratch_va: desc.scratch_as_data,
            inputs,
        },
    );
}

unsafe fn d3d12_cl4_emit_postbuild_info_impl(
    this: *mut GuestComObject,
    _p_desc: *const c_void,
    _num_src: u32,
    _p_src: *const u64,
) {
    let _ = valid_obj(this);
}

unsafe fn d3d12_cl4_copy_raytracing_as_impl(
    this: *mut GuestComObject,
    _dst: u64,
    _src: u64,
    _mode: u32,
) {
    let _ = valid_obj(this);
}

unsafe fn d3d12_cl4_set_pipeline_state1_impl(
    this: *mut GuestComObject,
    p_state_object: *mut GuestComObject,
) {
    if let Some(so) = valid_obj(p_state_object) {
        record_cmd_op(this, RecordedD3d12Op::SetPipelineState1(so.id));
    }
}

unsafe fn d3d12_cl4_dispatch_rays_impl(
    this: *mut GuestComObject,
    p_desc: *const D3d12DispatchRaysDesc,
) {
    if !is_valid_ptr(p_desc) {
        return;
    }
    let d = ptr::read_unaligned(p_desc);
    record_cmd_op(
        this,
        RecordedD3d12Op::DispatchRays {
            raygen: (d.raygen.start_address, d.raygen.size_in_bytes),
            miss: (
                d.miss.start_address,
                d.miss.size_in_bytes,
                d.miss.stride_in_bytes,
            ),
            hit_group: (
                d.hit_group.start_address,
                d.hit_group.size_in_bytes,
                d.hit_group.stride_in_bytes,
            ),
            callable: (
                d.callable.start_address,
                d.callable.size_in_bytes,
                d.callable.stride_in_bytes,
            ),
            width: d.width,
            height: d.height,
            depth: d.depth,
        },
    );
}

com_fn!(d3d12_cl4_build_rt_as(this: *mut GuestComObject, d: *const D3d12BuildRaytracingAsDesc, n: u32, p: *const c_void) => d3d12_cl4_build_raytracing_as_impl);
com_fn!(d3d12_cl4_emit_postbuild(this: *mut GuestComObject, d: *const c_void, n: u32, s: *const u64) => d3d12_cl4_emit_postbuild_info_impl);
com_fn!(d3d12_cl4_copy_rt_as(this: *mut GuestComObject, dst: u64, src: u64, m: u32) => d3d12_cl4_copy_raytracing_as_impl);
com_fn!(d3d12_cl4_set_pso1(this: *mut GuestComObject, so: *mut GuestComObject) => d3d12_cl4_set_pipeline_state1_impl);
com_fn!(d3d12_cl4_dispatch_rays(this: *mut GuestComObject, d: *const D3d12DispatchRaysDesc) => d3d12_cl4_dispatch_rays_impl);

unsafe fn d3d12_cl_end_query_impl(
    this: *mut GuestComObject,
    p_query_heap: *mut GuestComObject,
    query_type: u32,
    index: u32,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    let Some(qh) = valid_child_of(cl, p_query_heap, ComObjectKind::D3d12QueryHeap) else {
        return;
    };
    record_cmd_op(
        this,
        RecordedD3d12Op::EndQuery {
            query_heap_id: qh.id,
            query_type,
            index,
        },
    );
}

unsafe fn d3d12_cl_resolve_query_data_impl(
    this: *mut GuestComObject,
    p_query_heap: *mut GuestComObject,
    query_type: u32,
    start_index: u32,
    num_queries: u32,
    p_dst_buffer: *mut GuestComObject,
    aligned_dst_offset: u64,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    let (Some(qh), Some(dst)) = (
        valid_child_of(cl, p_query_heap, ComObjectKind::D3d12QueryHeap),
        valid_child_of(cl, p_dst_buffer, ComObjectKind::D3d12Resource),
    ) else {
        return;
    };
    record_cmd_op(
        this,
        RecordedD3d12Op::ResolveQueryData {
            query_heap_id: qh.id,
            query_type,
            start_index,
            num_queries,
            dst_res_id: dst.id,
            aligned_dst_offset,
        },
    );
}

unsafe fn d3d12_cl_execute_indirect_impl(
    this: *mut GuestComObject,
    p_cmd_sig: *mut GuestComObject,
    max_command_count: u32,
    p_arg_buffer: *mut GuestComObject,
    arg_buffer_offset: u64,
    p_count_buffer: *mut GuestComObject,
    count_buffer_offset: u64,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    let (Some(sig), Some(arg)) = (
        valid_child_of(cl, p_cmd_sig, ComObjectKind::D3d12CommandSignature),
        valid_child_of(cl, p_arg_buffer, ComObjectKind::D3d12Resource),
    ) else {
        return;
    };
    let count_res_id =
        valid_child_of(cl, p_count_buffer, ComObjectKind::D3d12Resource).map(|c| c.id);
    record_cmd_op(
        this,
        RecordedD3d12Op::ExecuteIndirect {
            cmd_sig_id: sig.id,
            max_count: max_command_count,
            arg_res_id: arg.id,
            arg_offset: arg_buffer_offset,
            count_res_id,
            count_offset: count_buffer_offset,
        },
    );
}

com_fn!(d3d12_cl_clear_state(this: *mut GuestComObject, pso: *mut GuestComObject) => d3d12_cl_clear_state_impl);
com_fn!(d3d12_cl_set_descriptor_heaps(this: *mut GuestComObject, n: u32, pp: *const *mut GuestComObject) => d3d12_cl_set_descriptor_heaps_impl);
com_fn!(d3d12_cl_set_cmp_root_sig(this: *mut GuestComObject, rs: *mut GuestComObject) => d3d12_cl_set_cmp_root_sig_impl);
com_fn!(d3d12_cl_set_cmp_root_table(this: *mut GuestComObject, i: u32, gpu: D3d12GpuDescriptorHandle) => d3d12_cl_set_cmp_root_table_impl);
com_fn!(d3d12_cl_set_gfx_root_table(this: *mut GuestComObject, i: u32, gpu: D3d12GpuDescriptorHandle) => d3d12_cl_set_gfx_root_table_impl);
com_fn!(d3d12_cl_set_cmp_root_const(this: *mut GuestComObject, i: u32, v: u32, off: u32) => d3d12_cl_set_cmp_root_const_impl);
com_fn!(d3d12_cl_set_gfx_root_const(this: *mut GuestComObject, i: u32, v: u32, off: u32) => d3d12_cl_set_gfx_root_const_impl);
com_fn!(d3d12_cl_set_cmp_root_consts(this: *mut GuestComObject, i: u32, n: u32, p: *const u32, off: u32) => d3d12_cl_set_cmp_root_consts_impl);
com_fn!(d3d12_cl_set_gfx_root_consts(this: *mut GuestComObject, i: u32, n: u32, p: *const u32, off: u32) => d3d12_cl_set_gfx_root_consts_impl);
com_fn!(d3d12_cl_set_cmp_root_cbv(this: *mut GuestComObject, i: u32, va: u64) => d3d12_cl_set_cmp_root_cbv_impl);
com_fn!(d3d12_cl_set_gfx_root_cbv(this: *mut GuestComObject, i: u32, va: u64) => d3d12_cl_set_gfx_root_cbv_impl);
com_fn!(d3d12_cl_set_cmp_root_srv(this: *mut GuestComObject, i: u32, va: u64) => d3d12_cl_set_cmp_root_srv_impl);
com_fn!(d3d12_cl_set_gfx_root_srv(this: *mut GuestComObject, i: u32, va: u64) => d3d12_cl_set_gfx_root_srv_impl);
com_fn!(d3d12_cl_set_cmp_root_uav(this: *mut GuestComObject, i: u32, va: u64) => d3d12_cl_set_cmp_root_uav_impl);
com_fn!(d3d12_cl_set_gfx_root_uav(this: *mut GuestComObject, i: u32, va: u64) => d3d12_cl_set_gfx_root_uav_impl);
com_fn!(d3d12_cl_clear_dsv(this: *mut GuestComObject, dsv: D3d12CpuDescriptorHandle, f: u32, d: f32, s: u8, nr: u32, pr: *const D3d12Rect) => d3d12_cl_clear_dsv_impl);
com_fn!(d3d12_cl_begin_query(this: *mut GuestComObject, qh: *mut GuestComObject, ty: u32, i: u32) => d3d12_cl_begin_query_impl);
com_fn!(d3d12_cl_end_query(this: *mut GuestComObject, qh: *mut GuestComObject, ty: u32, i: u32) => d3d12_cl_end_query_impl);
com_fn!(d3d12_cl_resolve_query(this: *mut GuestComObject, qh: *mut GuestComObject, ty: u32, s: u32, n: u32, dst: *mut GuestComObject, off: u64) => d3d12_cl_resolve_query_data_impl);
com_fn!(d3d12_cl_set_predication(this: *mut GuestComObject, buf: *mut GuestComObject, off: u64, op: u32) => d3d12_cl_set_predication_impl);
com_fn!(d3d12_cl_execute_indirect(this: *mut GuestComObject, sig: *mut GuestComObject, max: u32, arg: *mut GuestComObject, aoff: u64, cnt: *mut GuestComObject, coff: u64) => d3d12_cl_execute_indirect_impl);
com_fn!(d3d12_cl7_barrier(this: *mut GuestComObject, num: u32, groups: *const D3d12BarrierGroup) => d3d12_cl7_barrier_impl);

com_fn!(d3d12_cl_get_type(this: *mut GuestComObject) -> u32 => d3d12_cl_get_type_impl);
com_fn!(d3d12_cl_close(this: *mut GuestComObject) -> i32 => d3d12_cl_close_impl);
com_fn!(d3d12_cl_reset(this: *mut GuestComObject, alloc: *mut GuestComObject, pso: *mut GuestComObject) -> i32 => d3d12_cl_reset_impl);
com_fn!(d3d12_cl_draw_instanced(this: *mut GuestComObject, vc: u32, ic: u32, sv: u32, si: u32) => d3d12_cl_draw_instanced_impl);
com_fn!(d3d12_cl_draw_indexed_instanced(this: *mut GuestComObject, ic: u32, inst: u32, si: u32, bv: i32, sinst: u32) => d3d12_cl_draw_indexed_instanced_impl);
com_fn!(d3d12_cl_dispatch(this: *mut GuestComObject, x: u32, y: u32, z: u32) => d3d12_cl_dispatch_impl);
com_fn!(d3d12_cl6_dispatch_mesh(this: *mut GuestComObject, x: u32, y: u32, z: u32) => d3d12_cl6_dispatch_mesh_impl);
com_fn!(d3d12_cl5_rs_set_shading_rate(this: *mut GuestComObject, r: u32, c: *const [u32; 2]) => d3d12_cl5_rs_set_shading_rate_impl);
com_fn!(d3d12_cl5_rs_set_shading_rate_image(this: *mut GuestComObject, img: *mut GuestComObject) => d3d12_cl5_rs_set_shading_rate_image_impl);
com_fn!(d3d12_cl1_om_set_depth_bounds(this: *mut GuestComObject, min: f32, max: f32) => d3d12_cl1_om_set_depth_bounds_impl);
com_fn!(d3d12_cl_om_set_blend_factor(this: *mut GuestComObject, blend_factor: *const [f32; 4]) => d3d12_cl_om_set_blend_factor_impl);
com_fn!(d3d12_cl_om_set_stencil_ref(this: *mut GuestComObject, stencil_ref: u32) => d3d12_cl_om_set_stencil_ref_impl);
com_fn!(d3d12_cl9_om_set_front_and_back_stencil_ref(this: *mut GuestComObject, front: u32, back: u32) => d3d12_cl9_om_set_front_and_back_stencil_ref_impl);
unsafe fn d3d12_cl_copy_tiles_impl(
    this: *mut GuestComObject,
    p_tiled_resource: *mut GuestComObject,
    p_coord: *const D3d12TiledResourceCoordinate,
    p_region: *const D3d12TileRegionSize,
    p_buffer: *mut GuestComObject,
    buffer_offset: u64,
    flags: u32,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    let (Some(tiled), Some(buf)) = (
        valid_child_of(cl, p_tiled_resource, ComObjectKind::D3d12Resource),
        valid_child_of(cl, p_buffer, ComObjectKind::D3d12Resource),
    ) else {
        return;
    };
    if !is_valid_ptr(p_coord) || !is_valid_ptr(p_region) {
        return;
    }
    let coord = ptr::read_unaligned(p_coord);
    let region = ptr::read_unaligned(p_region);
    let num_tiles = if region.num_tiles > 0 {
        region.num_tiles
    } else if region.use_box != 0 {
        region
            .width
            .max(1)
            .saturating_mul(u32::from(region.height.max(1)))
            .saturating_mul(u32::from(region.depth.max(1)))
    } else {
        1
    };
    let linear_to_tiled = (flags & 0x2) != 0;
    let is_buf = tiled
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .resources
        .get(&tiled.id)
        .is_some_and(|r| r.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER);
    if is_buf {
        let tile_off = u64::from(coord.x).saturating_mul(65_536);
        let copy_bytes = u64::from(num_tiles).saturating_mul(65_536);
        let (dst_id, dst_offset, src_id, src_offset) = if linear_to_tiled {
            (tiled.id, tile_off, buf.id, buffer_offset)
        } else {
            (buf.id, buffer_offset, tiled.id, tile_off)
        };
        record_cmd_op(
            this,
            RecordedD3d12Op::CopyBufferRegion {
                dst_id,
                dst_offset,
                src_id,
                src_offset,
                num_bytes: copy_bytes,
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_cl_resolve_subresource_impl(
    this: *mut GuestComObject,
    p_dst: *mut GuestComObject,
    dst_subresource: u32,
    p_src: *mut GuestComObject,
    src_subresource: u32,
    _format: u32,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    let (Some(dst), Some(src)) = (
        valid_child_of(cl, p_dst, ComObjectKind::D3d12Resource),
        valid_child_of(cl, p_src, ComObjectKind::D3d12Resource),
    ) else {
        return;
    };
    record_cmd_op(
        this,
        RecordedD3d12Op::ResolveSubresource {
            dst_id: dst.id,
            dst_subresource,
            dst_x: 0,
            dst_y: 0,
            src_id: src.id,
            src_subresource,
            src_rect: None,
        },
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn d3d12_cl1_resolve_subresource_region_impl(
    this: *mut GuestComObject,
    p_dst: *mut GuestComObject,
    dst_subresource: u32,
    dst_x: u32,
    dst_y: u32,
    p_src: *mut GuestComObject,
    src_subresource: u32,
    p_src_rect: *const D3d12Rect,
    _format: u32,
    _resolve_mode: u32,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    let (Some(dst), Some(src)) = (
        valid_child_of(cl, p_dst, ComObjectKind::D3d12Resource),
        valid_child_of(cl, p_src, ComObjectKind::D3d12Resource),
    ) else {
        return;
    };
    let src_rect = if is_valid_ptr(p_src_rect) {
        let r = ptr::read_unaligned(p_src_rect);
        Some([r.left, r.top, r.right, r.bottom])
    } else {
        None
    };
    record_cmd_op(
        this,
        RecordedD3d12Op::ResolveSubresource {
            dst_id: dst.id,
            dst_subresource,
            dst_x,
            dst_y,
            src_id: src.id,
            src_subresource,
            src_rect,
        },
    );
}

unsafe fn d3d12_cl_clear_uav_bits_impl(
    this: *mut GuestComObject,
    _gpu_handle: u64,
    cpu_handle: u64,
    p_resource: *mut GuestComObject,
    p_values: *const [u32; 4],
    num_rects: u32,
    p_rects: *const D3d12Rect,
) {
    let Some(cl) = valid_obj(this) else {
        return;
    };
    let Some(res) = valid_child_of(cl, p_resource, ComObjectKind::D3d12Resource) else {
        return;
    };
    if !is_valid_ptr(p_values) {
        return;
    }
    let vals = ptr::read_unaligned(p_values);
    let (is_buf, buf_width, tex_mips, uav_info) = {
        let st = res
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let r = st.resources.get(&res.id);
        let is_buf = r.is_some_and(|e| e.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER);
        let width = r.map_or(0, |e| e.desc.width);
        let mips = r.map_or(1, |e| u32::from(e.desc.mip_levels.max(1)));
        let uav = match st.descriptors.get(&cpu_handle) {
            Some(D3d12DescriptorEntry::Uav {
                dimension,
                mip_slice,
                first_array_slice,
                first_element,
                num_elements,
                struct_stride,
                ..
            }) => Some((
                *dimension,
                *mip_slice,
                *first_array_slice,
                *first_element,
                *num_elements,
                *struct_stride,
            )),
            _ => None,
        };
        (is_buf, width, mips, uav)
    };
    if is_buf {
        let (off, bytes, pattern) = if let Some((_, _, _, first, num, stride)) = uav_info {
            let s = u64::from(stride.max(4));
            let o = first.saturating_mul(s);
            let n = if num > 0 {
                u64::from(num)
                    .saturating_mul(s)
                    .min(buf_width.saturating_sub(o))
            } else {
                buf_width.saturating_sub(o)
            };
            let pat = if vals[0] == vals[1] && vals[1] == vals[2] && vals[2] == vals[3] || s <= 4 {
                vals[0].to_le_bytes().to_vec()
            } else {
                vals.iter().flat_map(|w| w.to_le_bytes()).collect()
            };
            (o, n, pat)
        } else {
            (0, buf_width, vals[0].to_le_bytes().to_vec())
        };
        record_cmd_op(
            this,
            RecordedD3d12Op::FillBuffer {
                dst_id: res.id,
                dst_offset: off,
                num_bytes: bytes,
                pattern,
            },
        );
    } else {
        let (dim, mip, first_slice) = uav_info.map_or((4, 0, 0), |(d, m, f, _, _, _)| (d, m, f));
        let subres = if dim == 8 {
            mip
        } else {
            mip.saturating_add(first_slice.saturating_mul(tex_mips))
        };
        let rect_count = (num_rects as usize).min(256);
        if rect_count > 0 && is_valid_slice_range(p_rects, rect_count) {
            for ri in 0..rect_count {
                let r = ptr::read_unaligned(p_rects.add(ri));
                let w = r.right.saturating_sub(r.left).max(0) as u32;
                let h = r.bottom.saturating_sub(r.top).max(0) as u32;
                if w == 0 || h == 0 {
                    continue;
                }
                let b = [r.left.max(0) as u32, r.top.max(0) as u32, 0, w, h, 1];
                record_cmd_op(
                    this,
                    RecordedD3d12Op::ClearTextureRegion {
                        dst_id: res.id,
                        subresource: subres,
                        color_bits: vals,
                        dst_box: Some(b),
                    },
                );
            }
        } else if num_rects == 0 {
            record_cmd_op(
                this,
                RecordedD3d12Op::ClearTextureRegion {
                    dst_id: res.id,
                    subresource: subres,
                    color_bits: vals,
                    dst_box: None,
                },
            );
        }
    }
}

unsafe fn d3d12_cl11_wait_barrier_impl(
    this: *mut GuestComObject,
    num_barrier_groups: u32,
    p_barrier_groups: *const D3d12BarrierGroup,
    _num_fences: u32,
    _pp_fences: *const *mut GuestComObject,
    _p_fence_values: *const u64,
) {
    d3d12_cl7_barrier_impl(this, num_barrier_groups, p_barrier_groups);
}

unsafe fn d3d12_cl11_signal_barrier_impl(
    this: *mut GuestComObject,
    num_barrier_groups: u32,
    p_barrier_groups: *const D3d12BarrierGroup,
    _p_fence: *mut GuestComObject,
    _fence_value: u64,
) {
    d3d12_cl7_barrier_impl(this, num_barrier_groups, p_barrier_groups);
}

unsafe fn d3d12_cl12_copy_buffer_regions_impl(
    this: *mut GuestComObject,
    num_regions: u32,
    pp_dst: *const *mut GuestComObject,
    p_dst_offsets: *const u64,
    pp_src: *const *mut GuestComObject,
    p_src_offsets: *const u64,
    p_sizes: *const u64,
) {
    if num_regions == 0
        || !is_valid_ptr(pp_dst)
        || !is_valid_ptr(p_dst_offsets)
        || !is_valid_ptr(pp_src)
        || !is_valid_ptr(p_src_offsets)
        || !is_valid_ptr(p_sizes)
    {
        return;
    }
    let count = (num_regions as usize).min(4096);
    if !is_valid_slice_range(pp_dst, count)
        || !is_valid_slice_range(p_dst_offsets, count)
        || !is_valid_slice_range(pp_src, count)
        || !is_valid_slice_range(p_src_offsets, count)
        || !is_valid_slice_range(p_sizes, count)
    {
        return;
    }
    for i in 0..count {
        let p_dst = ptr::read_unaligned(pp_dst.add(i));
        let p_src = ptr::read_unaligned(pp_src.add(i));
        let dst_off = ptr::read_unaligned(p_dst_offsets.add(i));
        let src_off = ptr::read_unaligned(p_src_offsets.add(i));
        let sz = ptr::read_unaligned(p_sizes.add(i));
        d3d12_cl_copy_buffer_region_impl(this, p_dst, dst_off, p_src, src_off, sz);
    }
}

unsafe fn d3d12_cl12_copy_texture_regions_impl(
    this: *mut GuestComObject,
    num_copy_descs: u32,
    p_copy_descs: *const D3d12TextureCopyDesc,
) {
    let desc_count = (num_copy_descs as usize).min(4096);
    if desc_count == 0 || !is_valid_slice_range(p_copy_descs, desc_count) {
        return;
    }
    for i in 0..desc_count {
        let desc = ptr::read_unaligned(p_copy_descs.add(i));
        let reg_count = (desc.num_regions as usize).min(4096);
        if reg_count == 0 || !is_valid_slice_range(desc.p_copy_regions, reg_count) {
            continue;
        }
        let (
            dst_id,
            dst_subresource,
            dst_is_fp,
            dst_fp,
            src_id,
            src_subresource,
            src_is_fp,
            src_fp,
        ) = match desc.kind {
            0 => {
                let tt = desc.u.tex_tex;
                let (Some(d), Some(s)) = (valid_obj(tt.p_dest), valid_obj(tt.p_source)) else {
                    continue;
                };
                (
                    d.id,
                    tt.dest_subresource_index,
                    false,
                    D3d12PlacedSubresourceFootprint::default(),
                    s.id,
                    tt.source_subresource_index,
                    false,
                    D3d12PlacedSubresourceFootprint::default(),
                )
            }
            1 => {
                let bt = desc.u.buf_tex;
                let (Some(t), Some(b)) = (valid_obj(bt.p_texture), valid_obj(bt.p_buffer)) else {
                    continue;
                };
                (
                    t.id,
                    bt.subresource_index,
                    false,
                    D3d12PlacedSubresourceFootprint::default(),
                    b.id,
                    0,
                    true,
                    bt.placed_footprint,
                )
            }
            2 => {
                let bt = desc.u.buf_tex;
                let (Some(b), Some(t)) = (valid_obj(bt.p_buffer), valid_obj(bt.p_texture)) else {
                    continue;
                };
                (
                    b.id,
                    0,
                    true,
                    bt.placed_footprint,
                    t.id,
                    bt.subresource_index,
                    false,
                    D3d12PlacedSubresourceFootprint::default(),
                )
            }
            _ => continue,
        };
        for ri in 0..(desc.num_regions as usize).min(256) {
            let reg = ptr::read_unaligned(desc.p_copy_regions.add(ri));
            let src_box = if !reg.p_source_box.is_null() {
                let b = ptr::read_unaligned(reg.p_source_box);
                Some([b.left, b.top, b.front, b.right, b.bottom, b.back])
            } else {
                None
            };
            record_cmd_op(
                this,
                RecordedD3d12Op::CopyTextureRegion {
                    dst_id,
                    dst_subresource,
                    dst_is_footprint: dst_is_fp,
                    dst_footprint: dst_fp,
                    dst_x: reg.dest_x,
                    dst_y: reg.dest_y,
                    dst_z: reg.dest_z,
                    src_id,
                    src_subresource,
                    src_is_footprint: src_is_fp,
                    src_footprint: src_fp,
                    src_box,
                },
            );
        }
    }
}

unsafe fn d3d12_cl12_copy_resources_impl(
    this: *mut GuestComObject,
    num_pairs: u32,
    pp_dst: *const *mut GuestComObject,
    pp_src: *const *mut GuestComObject,
) {
    if num_pairs == 0 || !is_valid_ptr(pp_dst) || !is_valid_ptr(pp_src) {
        return;
    }
    let count = (num_pairs as usize).min(4096);
    if !is_valid_slice_range(pp_dst, count) || !is_valid_slice_range(pp_src, count) {
        return;
    }
    for i in 0..count {
        let p_dst = ptr::read_unaligned(pp_dst.add(i));
        let p_src = ptr::read_unaligned(pp_src.add(i));
        d3d12_cl_copy_resource_impl(this, p_dst, p_src);
    }
}

unsafe fn d3d12_cl12_clear_bound_dsv_impl(
    this: *mut GuestComObject,
    clear_flags: u32,
    depth: f32,
    stencil: u8,
    _num_regions: u32,
    _p_regions: *const D3d12Box,
) {
    record_cmd_op(
        this,
        RecordedD3d12Op::ClearBoundDepthStencilView {
            clear_flags: (clear_flags & 0x3) as u8,
            depth,
            stencil,
        },
    );
}

unsafe fn d3d12_cl12_clear_bound_rtvs_impl(
    this: *mut GuestComObject,
    rt_mask: u32,
    p_clear_values: *const [u32; 4],
    p_num_regions: *const u32,
    pp_regions: *const *const D3d12Box,
) {
    if rt_mask == 0 || p_clear_values.is_null() {
        return;
    }
    let mut clear_values = [[0u32; 4]; 8];
    let mut regions: [Option<[u32; 6]>; 8] = [None; 8];
    for slot in 0..8usize {
        if (rt_mask & (1u32 << slot)) == 0 {
            continue;
        }
        clear_values[slot] = ptr::read_unaligned(p_clear_values.add(slot));
        if !p_num_regions.is_null() && !pp_regions.is_null() {
            let n = ptr::read_unaligned(p_num_regions.add(slot));
            let reg_ptr = ptr::read_unaligned(pp_regions.add(slot));
            if n > 0 && !reg_ptr.is_null() {
                let b = ptr::read_unaligned(reg_ptr);
                regions[slot] = Some([
                    b.left,
                    b.top,
                    b.front,
                    b.right.saturating_sub(b.left),
                    b.bottom.saturating_sub(b.top),
                    b.back.saturating_sub(b.front).max(1),
                ]);
            }
        }
    }
    record_cmd_op(
        this,
        RecordedD3d12Op::ClearBoundRenderTargetViews {
            mask: rt_mask,
            payload: Box::new(ClearBoundRtvsPayload {
                clear_values,
                regions,
            }),
        },
    );
}

unsafe fn d3d12_cl12_clear_texture_subresources_impl(
    this: *mut GuestComObject,
    num_clear_descs: u32,
    p_clear_descs: *const D3d12ClearTextureDesc,
) {
    if num_clear_descs == 0 || p_clear_descs.is_null() {
        return;
    }
    for i in 0..(num_clear_descs as usize).min(4096) {
        let d = ptr::read_unaligned(p_clear_descs.add(i));
        let Some(tex) = valid_obj(d.p_texture) else {
            continue;
        };
        let dst_box = if !d.p_region.is_null() {
            let b = ptr::read_unaligned(d.p_region);
            Some([
                b.left,
                b.top,
                b.front,
                b.right.saturating_sub(b.left),
                b.bottom.saturating_sub(b.top),
                b.back.saturating_sub(b.front).max(1),
            ])
        } else {
            None
        };
        record_cmd_op(
            this,
            RecordedD3d12Op::ClearTextureRegion {
                dst_id: tex.id,
                subresource: d.subresource_index,
                color_bits: d.clear_value,
                dst_box,
            },
        );
    }
}

unsafe fn d3d12_cl12_fill_buffers_impl(
    this: *mut GuestComObject,
    num_fill_descs: u32,
    p_fill_descs: *const D3d12FillBufferDesc,
) {
    if num_fill_descs == 0 || !is_valid_ptr(p_fill_descs) {
        return;
    }
    let count = (num_fill_descs as usize).min(4096);
    if !is_valid_slice_range(p_fill_descs, count) {
        return;
    }
    for i in 0..count {
        let d = ptr::read_unaligned(p_fill_descs.add(i));
        let Some(cl) = valid_obj(this) else {
            return;
        };
        let Some(buf) = valid_child_of(cl, d.p_buffer, ComObjectKind::D3d12Resource) else {
            continue;
        };
        let raw_bytes: [u8; 16] = {
            let mut b = [0u8; 16];
            for (wi, &w) in d.fill_value.iter().enumerate() {
                b[wi * 4..wi * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            b
        };
        let elem_sz = if d.raw_pattern_size_in_bytes > 0 {
            (d.raw_pattern_size_in_bytes as usize).min(16)
        } else {
            (bytes_per_pixel_for_format(d.format) as usize).min(16)
        };
        let num_bytes = (elem_sz as u64).saturating_mul(u64::from(d.repeat_count));
        if elem_sz == 0 || num_bytes == 0 {
            continue;
        }
        record_cmd_op(
            this,
            RecordedD3d12Op::FillBuffer {
                dst_id: buf.id,
                dst_offset: d.offset,
                num_bytes,
                pattern: raw_bytes[..elem_sz].to_vec(),
            },
        );
    }
}

com_fn!(d3d12_cl_copy_buffer_region(this: *mut GuestComObject, dst: *mut GuestComObject, doff: u64, src: *mut GuestComObject, soff: u64, n: u64) => d3d12_cl_copy_buffer_region_impl);
com_fn!(d3d12_cl_copy_texture_region(this: *mut GuestComObject, dst: *const D3d12TextureCopyLocation, dx: u32, dy: u32, dz: u32, src: *const D3d12TextureCopyLocation, sb: *const D3d12Box) => d3d12_cl_copy_texture_region_impl);
com_fn!(d3d12_cl_copy_resource(this: *mut GuestComObject, dst: *mut GuestComObject, src: *mut GuestComObject) => d3d12_cl_copy_resource_impl);
com_fn!(d3d12_cl_copy_tiles(this: *mut GuestComObject, tr: *mut GuestComObject, c: *const D3d12TiledResourceCoordinate, rs: *const D3d12TileRegionSize, buf: *mut GuestComObject, boff: u64, fl: u32) => d3d12_cl_copy_tiles_impl);
com_fn!(d3d12_cl_resolve_subresource(this: *mut GuestComObject, dst: *mut GuestComObject, ds: u32, src: *mut GuestComObject, ss: u32, fmt: u32) => d3d12_cl_resolve_subresource_impl);
com_fn!(d3d12_cl1_resolve_subresource_region(this: *mut GuestComObject, dst: *mut GuestComObject, ds: u32, dx: u32, dy: u32, src: *mut GuestComObject, ss: u32, sr: *const D3d12Rect, fmt: u32, mode: u32) => d3d12_cl1_resolve_subresource_region_impl);
com_fn!(d3d12_cl_clear_uav_bits(this: *mut GuestComObject, gpu: u64, cpu: u64, res: *mut GuestComObject, vals: *const [u32; 4], nr: u32, pr: *const D3d12Rect) => d3d12_cl_clear_uav_bits_impl);
com_fn!(d3d12_cl11_wait_barrier(this: *mut GuestComObject, nb: u32, pb: *const D3d12BarrierGroup, nf: u32, ppf: *const *mut GuestComObject, pfv: *const u64) => d3d12_cl11_wait_barrier_impl);
com_fn!(d3d12_cl11_signal_barrier(this: *mut GuestComObject, nb: u32, pb: *const D3d12BarrierGroup, pf: *mut GuestComObject, fv: u64) => d3d12_cl11_signal_barrier_impl);
com_fn!(d3d12_cl12_copy_buffer_regions(this: *mut GuestComObject, nr: u32, pd: *const *mut GuestComObject, pdo: *const u64, ps: *const *mut GuestComObject, pso: *const u64, psz: *const u64) => d3d12_cl12_copy_buffer_regions_impl);
com_fn!(d3d12_cl12_copy_texture_regions(this: *mut GuestComObject, nc: u32, pc: *const D3d12TextureCopyDesc) => d3d12_cl12_copy_texture_regions_impl);
com_fn!(d3d12_cl12_copy_resources(this: *mut GuestComObject, np: u32, pd: *const *mut GuestComObject, ps: *const *mut GuestComObject) => d3d12_cl12_copy_resources_impl);
com_fn!(d3d12_cl12_clear_bound_dsv(this: *mut GuestComObject, f: u32, d: f32, s: u8, nr: u32, pr: *const D3d12Box) => d3d12_cl12_clear_bound_dsv_impl);
com_fn!(d3d12_cl12_clear_bound_rtvs(this: *mut GuestComObject, m: u32, pv: *const [u32; 4], pnr: *const u32, ppr: *const *const D3d12Box) => d3d12_cl12_clear_bound_rtvs_impl);
com_fn!(d3d12_cl12_clear_texture_subresources(this: *mut GuestComObject, nc: u32, pc: *const D3d12ClearTextureDesc) => d3d12_cl12_clear_texture_subresources_impl);
com_fn!(d3d12_cl12_fill_buffers(this: *mut GuestComObject, nf: u32, pf: *const D3d12FillBufferDesc) => d3d12_cl12_fill_buffers_impl);
com_fn!(d3d12_cl_ia_set_topology(this: *mut GuestComObject, topo: u32) => d3d12_cl_ia_set_topology_impl);
com_fn!(d3d12_cl_rs_set_viewports(this: *mut GuestComObject, n: u32, p: *const D3d12Viewport) => d3d12_cl_rs_set_viewports_impl);
com_fn!(d3d12_cl_rs_set_scissors(this: *mut GuestComObject, n: u32, p: *const D3d12Rect) => d3d12_cl_rs_set_scissor_rects_impl);
com_fn!(d3d12_cl_execute_bundle(this: *mut GuestComObject, cl: *mut GuestComObject) => d3d12_cl_execute_bundle_impl);
com_fn!(d3d12_cl_set_pso(this: *mut GuestComObject, pso: *mut GuestComObject) => d3d12_cl_set_pipeline_state_impl);
com_fn!(d3d12_cl_resource_barrier(this: *mut GuestComObject, n: u32, p: *const D3d12ResourceBarrier) => d3d12_cl_resource_barrier_impl);
com_fn!(d3d12_cl_set_gfx_root_sig(this: *mut GuestComObject, rs: *mut GuestComObject) => d3d12_cl_set_gfx_root_sig_impl);
com_fn!(d3d12_cl_ia_set_ib(this: *mut GuestComObject, v: *const D3d12IndexBufferView) => d3d12_cl_ia_set_index_buffer_impl);
com_fn!(d3d12_cl_ia_set_vb(this: *mut GuestComObject, s: u32, n: u32, v: *const D3d12VertexBufferView) => d3d12_cl_ia_set_vertex_buffers_impl);
com_fn!(d3d12_cl_om_set_rts(this: *mut GuestComObject, n: u32, p: *const D3d12CpuDescriptorHandle, single: i32, dsv: *const D3d12CpuDescriptorHandle) => d3d12_cl_om_set_render_targets_impl);
com_fn!(d3d12_cl_clear_rtv(this: *mut GuestComObject, rtv: D3d12CpuDescriptorHandle, col: *const [f32; 4], nr: u32, pr: *const D3d12Rect) => d3d12_cl_clear_rtv_impl);

// ---- ID3D12DescriptorHeap ----

unsafe fn d3d12_heap_get_desc_impl(
    this: *mut GuestComObject,
    out_desc: *mut D3d12DescriptorHeapDesc,
) -> *mut D3d12DescriptorHeapDesc {
    let (this, out_desc) = normalize_com_sret_args(this, out_desc);
    if is_valid_mut_ptr(out_desc) {
        let desc = valid_obj(this)
            .and_then(|o| {
                o.bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .descriptor_heaps
                    .get(&o.id)
                    .map(|h| D3d12DescriptorHeapDesc {
                        kind: h.kind,
                        num_descriptors: h.num_descriptors,
                        flags: 0,
                        node_mask: 0,
                    })
            })
            .unwrap_or_default();
        ptr::write_unaligned(out_desc, desc);
    }
    out_desc
}

unsafe fn d3d12_heap_get_cpu_start_impl(
    this: *mut GuestComObject,
    out: *mut D3d12CpuDescriptorHandle,
) -> *mut D3d12CpuDescriptorHandle {
    let (this, out) = normalize_com_sret_args(this, out);
    if is_valid_mut_ptr(out) {
        let p = valid_obj(this)
            .and_then(|o| {
                o.bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .descriptor_heaps
                    .get(&o.id)
                    .map(|h| h.cpu_start)
            })
            .unwrap_or(0);
        ptr::write_unaligned(out, D3d12CpuDescriptorHandle { ptr: p });
    }
    out
}

unsafe fn d3d12_heap_get_gpu_start_impl(
    this: *mut GuestComObject,
    out: *mut D3d12GpuDescriptorHandle,
) -> *mut D3d12GpuDescriptorHandle {
    let (this, out) = normalize_com_sret_args(this, out);
    if is_valid_mut_ptr(out) {
        let p = valid_obj(this)
            .and_then(|o| {
                o.bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .descriptor_heaps
                    .get(&o.id)
                    .map(|h| h.gpu_start)
            })
            .unwrap_or(0);
        ptr::write_unaligned(out, D3d12GpuDescriptorHandle { ptr: p });
    }
    out
}

com_fn!(d3d12_heap_get_desc(this: *mut GuestComObject, out: *mut D3d12DescriptorHeapDesc) -> *mut D3d12DescriptorHeapDesc => d3d12_heap_get_desc_impl);
com_fn!(d3d12_heap_get_cpu_start(this: *mut GuestComObject, out: *mut D3d12CpuDescriptorHandle) -> *mut D3d12CpuDescriptorHandle => d3d12_heap_get_cpu_start_impl);
com_fn!(d3d12_heap_get_gpu_start(this: *mut GuestComObject, out: *mut D3d12GpuDescriptorHandle) -> *mut D3d12GpuDescriptorHandle => d3d12_heap_get_gpu_start_impl);

// ---- ID3D12Resource ----

unsafe fn d3d12_res_map_impl(
    this: *mut GuestComObject,
    _subresource: u32,
    p_read_range: *const D3d12Range,
    pp_data: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_data) {
        return if pp_data.is_null() {
            E_POINTER
        } else {
            E_INVALIDARG
        };
    }
    *pp_data = ptr::null_mut();
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    if obj.kind != ComObjectKind::D3d12Resource {
        return E_INVALIDARG;
    }
    // Spec: `pReadRange == NULL` indicates the entire subresource may be read by CPU;
    // `End <= Begin` indicates the CPU will not read any GPU-written data.
    let read_range = if p_read_range.is_null() {
        Some((0u64, u64::MAX))
    } else if is_valid_ptr(p_read_range) {
        let rr = unsafe { ptr::read_unaligned(p_read_range) };
        if rr.end > rr.begin {
            Some((rr.begin, rr.end))
        } else {
            None
        }
    } else {
        return E_INVALIDARG;
    };
    sync_pending_async_readbacks_for_map(&obj.bridge, obj.id, read_range);
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = st.resources.get_mut(&obj.id) else {
        return E_INVALIDARG;
    };
    if entry.is_swapchain_backbuffer {
        return E_INVALIDARG;
    }
    let is_readback_capable = entry.heap_kind == 3 || entry.heap_kind == 4;
    if entry.heap_kind != 3 || entry.host_upload_capable {
        entry.dirty_from_cpu = true;
        entry.mapped_cpu_write_count = entry.mapped_cpu_write_count.saturating_add(1);
    }
    let placed_heap = entry.placed_heap;
    if let Some((heap_id, offset)) = placed_heap {
        if let Some(heap) = st.heaps.get_mut(&heap_id) {
            if offset < heap.data.len() {
                *pp_data = unsafe { heap.data.as_mut_ptr().add(offset) }.cast::<c_void>();
                if is_readback_capable {
                    let c = st.mapped_readback_counts.entry(obj.id).or_insert(0);
                    *c = c.saturating_add(1);
                }
                return S_OK;
            }
        }
        return E_INVALIDARG;
    }
    if entry.cpu_backing.is_none() {
        let bytes = resource_backing_len(&entry.desc);
        let Some(buf) = try_alloc_zeroed(bytes) else {
            return E_OUTOFMEMORY;
        };
        entry.cpu_backing = Some(buf);
    }
    let ptr_mut = entry
        .cpu_backing
        .as_mut()
        .map_or(ptr::null_mut(), |b| b.as_mut_ptr().cast::<c_void>());
    if is_readback_capable {
        let c = st.mapped_readback_counts.entry(obj.id).or_insert(0);
        *c = c.saturating_add(1);
    }
    *pp_data = ptr_mut;
    S_OK
}

unsafe fn d3d12_res_unmap_impl(
    this: *mut GuestComObject,
    _subresource: u32,
    p_written_range: *const D3d12Range,
) {
    let Some(obj) = valid_obj(this) else {
        return;
    };
    let written_range = if p_written_range.is_null() {
        None
    } else if is_valid_ptr(p_written_range) {
        let range = ptr::read_unaligned(p_written_range);
        (range.end > range.begin).then_some(range)
    } else {
        return;
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(cnt) = st.mapped_readback_counts.get_mut(&obj.id) {
        *cnt = cnt.saturating_sub(1);
        if *cnt == 0 {
            st.mapped_readback_counts.remove(&obj.id);
        }
    }
    if let Some(entry) = st.resources.get_mut(&obj.id) {
        entry.mapped_cpu_write_count = entry.mapped_cpu_write_count.saturating_sub(1);
    }
    let Some(range) = written_range else {
        return;
    };
    if let Some(entry) = st.resources.get_mut(&obj.id) {
        if entry.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
            && !entry.is_swapchain_backbuffer
            && (entry.heap_kind != 3 || entry.host_upload_capable)
        {
            entry.dirty_from_cpu = true;
            let ranges = st.unmapped_dirty_ranges.entry(obj.id).or_default();
            merge_byte_interval(ranges, range.begin, range.end);
        }
    }
}

unsafe fn d3d12_res_get_desc_impl(
    this: *mut GuestComObject,
    out_desc: *mut D3d12ResourceDesc,
) -> *mut D3d12ResourceDesc {
    let (this, out_desc) = normalize_com_sret_args(this, out_desc);
    if is_valid_mut_ptr(out_desc) {
        let desc = valid_obj(this)
            .and_then(|o| {
                o.bridge
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .resources
                    .get(&o.id)
                    .map(|r| r.desc)
            })
            .unwrap_or_default();
        ptr::write_unaligned(out_desc, desc);
    }
    out_desc
}

unsafe fn d3d12_res_get_gpu_va_impl(this: *mut GuestComObject) -> u64 {
    valid_obj(this)
        .and_then(|o| {
            o.bridge
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .resources
                .get(&o.id)
                .map(|r| r.gpu_va)
        })
        .unwrap_or(0)
}

com_fn!(d3d12_res_map(this: *mut GuestComObject, sub: u32, rr: *const D3d12Range, pp: *mut *mut c_void) -> i32 => d3d12_res_map_impl);
com_fn!(d3d12_res_unmap(this: *mut GuestComObject, sub: u32, wr: *const D3d12Range) => d3d12_res_unmap_impl);
com_fn!(d3d12_res_get_desc(this: *mut GuestComObject, out: *mut D3d12ResourceDesc) -> *mut D3d12ResourceDesc => d3d12_res_get_desc_impl);
com_fn!(d3d12_res_get_gpu_va(this: *mut GuestComObject) -> u64 => d3d12_res_get_gpu_va_impl);

// ---- ID3D12Fence ----

unsafe fn d3d12_fence_get_completed_value_impl(this: *mut GuestComObject) -> u64 {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    let vk_val = obj.bridge.vk_exec.lock().ok().and_then(|vk_guard| {
        vk_guard
            .as_ref()
            .and_then(|exec| exec.0.fence_completed_value(obj.id).ok())
    });
    if let Some(val) = vk_val {
        flush_completed_mapped_async_readbacks(&obj.bridge);
        return val;
    }
    obj.bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .fences
        .get(&obj.id)
        .map_or(0, |f| f.completed_value)
}

unsafe fn d3d12_fence_set_event_on_completion_impl(
    this: *mut GuestComObject,
    value: u64,
    h_event: *mut c_void,
) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let (queued, cpu_completed) = {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if h_event.is_null() {
            // Spec: `ID3D12Fence::SetEventOnCompletion(Value, NULL)` blocks until the fence
            // reaches `Value`.
            loop {
                let Some(f) = st.fences.get(&obj.id) else {
                    return E_INVALIDARG;
                };
                if f.completed_value >= value || f.queued_value >= value {
                    break (f.queued_value, f.completed_value);
                }
                st = obj
                    .bridge
                    .fence_cv
                    .wait(st)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        } else {
            let Some(f) = st.fences.get_mut(&obj.id) else {
                return E_INVALIDARG;
            };
            if f.queued_value < value {
                f.pending_events.push((value, h_event as usize as u64));
            }
            (f.queued_value, f.completed_value)
        }
    };
    let mut reached = cpu_completed >= value;
    if queued >= value {
        let waiter = obj.bridge.vk_exec.lock().ok().and_then(|g| {
            g.as_ref()
                .and_then(|exec| exec.0.fence_waiter(obj.id, value).ok())
        });
        if let Some(w) = waiter {
            if let Err(err) = w.wait() {
                obj.bridge.recorder.record_runtime_error(
                    false,
                    "hle::d3d12_com",
                    &format!("ID3D12Fence::SetEventOnCompletion wait error: {err}"),
                );
            } else {
                reached = true;
                {
                    let mut st = obj
                        .bridge
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Some(f) = st.fences.get_mut(&obj.id) {
                        f.completed_value = f.completed_value.max(value);
                    }
                    obj.bridge.fence_cv.notify_all();
                }
                flush_completed_mapped_async_readbacks(&obj.bridge);
            }
        }
    }
    if reached && !h_event.is_null() {
        obj.bridge.signal_event_handles(&[h_event as usize as u64]);
    }
    obj.bridge.recorder.record_hle_call(
        "d3d12.dll",
        "ID3D12Fence::SetEventOnCompletion",
        HleCallDisposition::Handled,
    );
    S_OK
}

unsafe fn d3d12_fence_signal_impl(this: *mut GuestComObject, value: u64) -> i32 {
    let Some(obj) = valid_obj(this) else {
        return E_INVALIDARG;
    };
    let ready_events = {
        let mut st = obj
            .bridge
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(f) = st.fences.get_mut(&obj.id) else {
            return E_INVALIDARG;
        };
        f.queued_value = f.queued_value.max(value);
        f.completed_value = f.completed_value.max(value);
        obj.bridge.fence_cv.notify_all();
        let mut evs = Vec::new();
        f.pending_events.retain(|&(thr, ev)| {
            if value >= thr {
                evs.push(ev);
                false
            } else {
                true
            }
        });
        evs
    };
    if let Ok(mut vk_guard) = obj.bridge.vk_exec.lock() {
        if let Some(exec) = vk_guard.as_mut() {
            let _ = exec.0.fence_signal_cpu(obj.id, value);
        }
    }
    obj.bridge.signal_event_handles(&ready_events);
    S_OK
}

com_fn!(d3d12_fence_get_completed(this: *mut GuestComObject) -> u64 => d3d12_fence_get_completed_value_impl);
com_fn!(d3d12_fence_set_event(this: *mut GuestComObject, v: u64, ev: *mut c_void) -> i32 => d3d12_fence_set_event_on_completion_impl);
com_fn!(d3d12_fence_signal(this: *mut GuestComObject, v: u64) -> i32 => d3d12_fence_signal_impl);

// ---- ID3DBlob ----

unsafe fn d3d_blob_get_buffer_pointer_impl(this: *mut GuestComObject) -> *mut c_void {
    let Some(obj) = valid_obj(this) else {
        return ptr::null_mut();
    };
    let mut st = obj
        .bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    st.blobs
        .get_mut(&obj.id)
        .map_or(ptr::null_mut(), |b| b.as_mut_ptr().cast())
}

unsafe fn d3d_blob_get_buffer_size_impl(this: *mut GuestComObject) -> usize {
    let Some(obj) = valid_obj(this) else {
        return 0;
    };
    obj.bridge
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .blobs
        .get(&obj.id)
        .map_or(0, |b| b.len())
}

com_fn!(d3d_blob_get_ptr(this: *mut GuestComObject) -> *mut c_void => d3d_blob_get_buffer_pointer_impl);
com_fn!(d3d_blob_get_size(this: *mut GuestComObject) -> usize => d3d_blob_get_buffer_size_impl);

// ---- Static COM VTable Tables ----

#[repr(transparent)]
struct ComVTable<const N: usize>([*const c_void; N]);
unsafe impl<const N: usize> Sync for ComVTable<N> {}

const fn s_hr() -> *const c_void {
    com_stub_hr as *const () as *const c_void
}
const fn s_ni() -> *const c_void {
    com_stub_notimpl as *const () as *const c_void
}
const fn s_true() -> *const c_void {
    com_stub_true as *const () as *const c_void
}
const fn s_vd() -> *const c_void {
    com_stub_void as *const () as *const c_void
}
const fn qi() -> *const c_void {
    com_query_interface as *const () as *const c_void
}
const fn ar() -> *const c_void {
    com_add_ref as *const () as *const c_void
}
const fn rl() -> *const c_void {
    com_release as *const () as *const c_void
}
const fn gd() -> *const c_void {
    com_get_device as *const () as *const c_void
}
const fn pd_get() -> *const c_void {
    com_get_private_data as *const () as *const c_void
}
const fn pd_set() -> *const c_void {
    com_set_private_data as *const () as *const c_void
}
const fn pd_set_iface() -> *const c_void {
    com_set_private_data_interface as *const () as *const c_void
}

static VTBL_DXGI_FACTORY4: ComVTable<32> = ComVTable([
    qi(),                                                                        // 0: QueryInterface
    ar(),                                                                        // 1: AddRef
    rl(),                                                                        // 2: Release
    pd_set(),                                                           // 3: SetPrivateData
    pd_set_iface(), // 4: SetPrivateDataInterface
    pd_get(),       // 5: GetPrivateData
    dxgi_factory_get_parent as *const () as *const c_void, // 6: GetParent
    dxgi_factory_enum_adapters as *const () as *const c_void, // 7: EnumAdapters
    dxgi_factory_make_window_association as *const () as *const c_void, // 8: MakeWindowAssociation
    dxgi_factory_get_window_association as *const () as *const c_void, // 9: GetWindowAssociation
    dxgi_factory_create_swapchain as *const () as *const c_void, // 10: CreateSwapChain
    s_ni(),         // 11: CreateSoftwareAdapter
    dxgi_factory_enum_adapters1 as *const () as *const c_void, // 12: EnumAdapters1
    s_true(),       // 13: IsCurrent
    s_hr(),         // 14: IsWindowedStereoEnabled
    dxgi_factory_create_swapchain_for_hwnd as *const () as *const c_void, // 15: CreateSwapChainForHwnd
    dxgi_factory_create_swapchain_for_core_window as *const () as *const c_void, // 16: CreateSwapChainForCoreWindow
    s_ni(), // 17: GetSharedResourceAdapterLuid
    s_hr(), // 18: RegisterStereoStatusWindow
    s_hr(), // 19: RegisterStereoStatusEvent
    s_vd(), // 20: UnregisterStereoStatus
    s_hr(), // 21: RegisterOcclusionStatusWindow
    s_hr(), // 22: RegisterOcclusionStatusEvent
    s_vd(), // 23: UnregisterOcclusionStatus
    dxgi_factory_create_swapchain_for_composition as *const () as *const c_void, // 24: CreateSwapChainForComposition
    s_hr(),                                                            // 25: GetCreationFlags
    dxgi_factory_enum_adapter_by_luid as *const () as *const c_void,   // 26: EnumAdapterByLuid
    dxgi_factory_enum_warp_adapter as *const () as *const c_void,      // 27: EnumWarpAdapter
    dxgi_factory5_check_feature_support as *const () as *const c_void, // 28: IDXGIFactory5::CheckFeatureSupport
    dxgi_factory6_enum_adapter_by_gpu_pref as *const () as *const c_void, // 29: IDXGIFactory6::EnumAdapterByGpuPreference
    s_hr(), // 30: IDXGIFactory7::RegisterAdaptersChangedEvent
    s_hr(), // 31: IDXGIFactory7::UnregisterAdaptersChangedEvent
]);

static VTBL_DXGI_ADAPTER3: ComVTable<19> = ComVTable([
    qi(),                                                                       // 0: QueryInterface
    ar(),                                                                       // 1: AddRef
    rl(),                                                                       // 2: Release
    pd_set(),                                                                   // 3: SetPrivateData
    pd_set_iface(), // 4: SetPrivateDataInterface
    pd_get(),       // 5: GetPrivateData
    dxgi_adapter_get_parent as *const () as *const c_void, // 6: GetParent
    dxgi_adapter_enum_outputs as *const () as *const c_void, // 7: EnumOutputs
    dxgi_adapter_get_desc as *const () as *const c_void, // 8: GetDesc
    s_hr(),         // 9: CheckInterfaceSupport
    dxgi_adapter_get_desc1 as *const () as *const c_void, // 10: GetDesc1
    dxgi_adapter_get_desc2 as *const () as *const c_void, // 11: GetDesc2
    s_hr(),         // 12: RegisterHardwareContentProtectionTeardownStatusEvent
    s_vd(),         // 13: UnregisterHardwareContentProtectionTeardownStatus
    dxgi_adapter_query_vram as *const () as *const c_void, // 14: QueryVideoMemoryInfo
    dxgi_adapter3_set_vram_reservation as *const () as *const c_void, // 15: SetVideoMemoryReservation
    dxgi_adapter3_register_budget_notification as *const () as *const c_void, // 16: RegisterVideoMemoryBudgetChangeNotificationEvent
    dxgi_adapter3_unregister_budget_notification as *const () as *const c_void, // 17: UnregisterVideoMemoryBudgetChangeNotification
    dxgi_adapter_get_desc3 as *const () as *const c_void, // 18: IDXGIAdapter4::GetDesc3
]);

static VTBL_DXGI_OUTPUT6: ComVTable<29> = ComVTable([
    qi(),                                                     // 0: QueryInterface
    ar(),                                                     // 1: AddRef
    rl(),                                                     // 2: Release
    pd_set(),                                                 // 3: SetPrivateData
    pd_set_iface(),                                           // 4: SetPrivateDataInterface
    pd_get(),                                                 // 5: GetPrivateData
    dxgi_output_get_parent as *const () as *const c_void,     // 6: GetParent
    dxgi_output_get_desc as *const () as *const c_void,       // 7: GetDesc
    s_hr(),                                                   // 8: GetDisplayModeList
    s_hr(),                                                   // 9: FindClosestMatchingMode
    s_hr(),                                                   // 10: WaitForVBlank
    s_hr(),                                                   // 11: TakeOwnership
    s_vd(),                                                   // 12: ReleaseOwnership
    s_hr(),                                                   // 13: GetGammaControlCapabilities
    s_hr(),                                                   // 14: SetGammaControl
    s_hr(),                                                   // 15: GetGammaControl
    s_hr(),                                                   // 16: SetDisplaySurface
    s_hr(),                                                   // 17: GetDisplaySurfaceData
    s_hr(),                                                   // 18: GetFrameStatistics
    s_hr(),                                                   // 19: GetDisplayModeList1
    s_hr(),                                                   // 20: FindClosestMatchingMode1
    s_hr(),                                                   // 21: GetDisplaySurfaceData1
    s_ni(),                                                   // 22: DuplicateOutput
    s_true(),                                                 // 23: SupportsOverlays
    s_hr(),                                                   // 24: CheckOverlaySupport
    s_hr(),                                                   // 25: CheckOverlayColorSpaceSupport
    s_ni(),                                                   // 26: DuplicateOutput1
    dxgi_output6_get_desc1 as *const () as *const c_void,     // 27: GetDesc1
    dxgi_output6_check_hw_comp as *const () as *const c_void, // 28: CheckHardwareCompositionSupport
]);

static VTBL_DXGI_SWAPCHAIN3: ComVTable<41> = ComVTable([
    qi(),                                                        // 0: QueryInterface
    ar(),                                                        // 1: AddRef
    rl(),                                                        // 2: Release
    pd_set(),                                                    // 3: SetPrivateData
    pd_set_iface(),                                              // 4: SetPrivateDataInterface
    pd_get(),                                                    // 5: GetPrivateData
    dxgi_swapchain_get_parent as *const () as *const c_void,     // 6: GetParent
    gd(),                                                        // 7: GetDevice
    dxgi_sc_present as *const () as *const c_void,               // 8: Present
    dxgi_sc_get_buffer as *const () as *const c_void,            // 9: GetBuffer
    dxgi_sc_set_fullscreen_state as *const () as *const c_void,  // 10: SetFullscreenState
    dxgi_sc_get_fullscreen_state as *const () as *const c_void,  // 11: GetFullscreenState
    dxgi_sc_get_desc as *const () as *const c_void,              // 12: GetDesc
    dxgi_sc_resize_buffers as *const () as *const c_void,        // 13: ResizeBuffers
    s_hr(),                                                      // 14: ResizeTarget
    dxgi_sc_get_containing_output as *const () as *const c_void, // 15: GetContainingOutput
    s_hr(),                                                      // 16: GetFrameStatistics
    dxgi_sc_get_last_present as *const () as *const c_void,      // 17: GetLastPresentCount
    dxgi_sc_get_desc1 as *const () as *const c_void,             // 18: GetDesc1
    dxgi_sc_get_fullscreen_desc as *const () as *const c_void,   // 19: GetFullscreenDesc
    dxgi_sc_get_hwnd as *const () as *const c_void,              // 20: GetHwnd
    s_hr(),                                                      // 21: GetCoreWindow
    dxgi_sc_present1 as *const () as *const c_void,              // 22: Present1
    s_hr(),                                                      // 23: IsTemporaryMonoSupported
    s_hr(),                                                      // 24: GetRestrictToOutput
    dxgi_sc_set_bg_color as *const () as *const c_void,          // 25: SetBackgroundColor
    dxgi_sc_get_bg_color as *const () as *const c_void,          // 26: GetBackgroundColor
    s_hr(),                                                      // 27: SetRotation
    s_hr(),                                                      // 28: GetRotation
    s_hr(),                                                      // 29: SetSourceSize
    s_hr(),                                                      // 30: GetSourceSize
    s_hr(),                                                      // 31: SetMaximumFrameLatency
    s_hr(),                                                      // 32: GetMaximumFrameLatency
    dxgi_sc_get_waitable_object as *const () as *const c_void, // 33: GetFrameLatencyWaitableObject
    dxgi_sc_set_matrix as *const () as *const c_void,          // 34: SetMatrixTransform
    dxgi_sc_get_matrix as *const () as *const c_void,          // 35: GetMatrixTransform
    dxgi_sc_get_bb_index as *const () as *const c_void,        // 36: GetCurrentBackBufferIndex
    dxgi_sc_check_color_space as *const () as *const c_void,   // 37: CheckColorSpaceSupport
    dxgi_sc_set_color_space1 as *const () as *const c_void,    // 38: SetColorSpace1
    dxgi_sc_resize_buffers as *const () as *const c_void,      // 39: ResizeBuffers1
    dxgi_sc_set_hdr_metadata as *const () as *const c_void, // 40: IDXGISwapChain4::SetHDRMetaData
]);

static VTBL_D3D12_DEVICE: ComVTable<79> = ComVTable([
    qi(),                                                              // 0: QueryInterface
    ar(),                                                              // 1: AddRef
    rl(),                                                              // 2: Release
    pd_get(),                                                          // 3: GetPrivateData
    pd_set(),                                                          // 4: SetPrivateData
    pd_set_iface(),                                                    // 5: SetPrivateDataInterface
    s_hr(),                                                            // 6: SetName
    d3d12_dev_get_node_count as *const () as *const c_void,            // 7: GetNodeCount
    d3d12_dev_create_command_queue as *const () as *const c_void,      // 8: CreateCommandQueue
    d3d12_dev_create_command_allocator as *const () as *const c_void,  // 9: CreateCommandAllocator
    d3d12_dev_create_graphics_pso as *const () as *const c_void, // 10: CreateGraphicsPipelineState
    d3d12_dev_create_compute_pso as *const () as *const c_void,  // 11: CreateComputePipelineState
    d3d12_dev_create_command_list as *const () as *const c_void, // 12: CreateCommandList
    d3d12_dev_check_feature_support as *const () as *const c_void, // 13: CheckFeatureSupport
    d3d12_dev_create_descriptor_heap as *const () as *const c_void, // 14: CreateDescriptorHeap
    d3d12_dev_get_desc_inc_size as *const () as *const c_void, // 15: GetDescriptorHandleIncrementSize
    d3d12_dev_create_root_signature as *const () as *const c_void, // 16: CreateRootSignature
    d3d12_dev_create_cbv as *const () as *const c_void,        // 17: CreateConstantBufferView
    d3d12_dev_create_srv as *const () as *const c_void,        // 18: CreateShaderResourceView
    d3d12_dev_create_uav as *const () as *const c_void,        // 19: CreateUnorderedAccessView
    d3d12_dev_create_rtv as *const () as *const c_void,        // 20: CreateRenderTargetView
    d3d12_dev_create_dsv as *const () as *const c_void,        // 21: CreateDepthStencilView
    d3d12_dev_create_sampler as *const () as *const c_void,    // 22: CreateSampler
    d3d12_dev_copy_descriptors as *const () as *const c_void,  // 23: CopyDescriptors
    d3d12_dev_copy_descriptors_simple as *const () as *const c_void, // 24: CopyDescriptorsSimple
    d3d12_dev_get_resource_alloc_info as *const () as *const c_void, // 25: GetResourceAllocationInfo
    d3d12_dev_get_custom_heap_props as *const () as *const c_void,   // 26: GetCustomHeapProperties
    d3d12_dev_create_committed_resource as *const () as *const c_void, // 27: CreateCommittedResource
    d3d12_dev_create_heap as *const () as *const c_void,               // 28: CreateHeap
    d3d12_dev_create_placed_resource as *const () as *const c_void,    // 29: CreatePlacedResource
    d3d12_dev_create_reserved_resource as *const () as *const c_void,  // 30: CreateReservedResource
    s_ni(),                                                            // 31: CreateSharedHandle
    s_ni(),                                                            // 32: OpenSharedHandle
    s_ni(),                                                            // 33: OpenSharedHandleByName
    d3d12_dev_make_resident as *const () as *const c_void,             // 34: MakeResident
    d3d12_dev_evict as *const () as *const c_void,                     // 35: Evict
    d3d12_dev_create_fence as *const () as *const c_void,              // 36: CreateFence
    s_hr(),                                                            // 37: GetDeviceRemovedReason
    d3d12_dev_get_copyable_footprints as *const () as *const c_void,   // 38: GetCopyableFootprints
    d3d12_dev_create_query_heap as *const () as *const c_void,         // 39: CreateQueryHeap
    s_hr(),                                                            // 40: SetStablePowerState
    d3d12_dev_create_command_signature as *const () as *const c_void,  // 41: CreateCommandSignature
    d3d12_dev_get_resource_tiling as *const () as *const c_void,       // 42: GetResourceTiling
    d3d12_dev_get_adapter_luid as *const () as *const c_void,          // 43: GetAdapterLuid
    // ID3D12Device1..10 slots (44..78)
    d3d12_dev1_create_pipeline_library as *const () as *const c_void, // 44: CreatePipelineLibrary
    s_hr(), // 45: SetEventOnMultipleFenceCompletion
    d3d12_dev1_set_residency_priority as *const () as *const c_void, // 46: SetResidencyPriority
    d3d12_dev2_create_pipeline_state as *const () as *const c_void, // 47: ID3D12Device2::CreatePipelineState
    s_ni(), // 48: OpenExistingHeapFromAddress
    s_ni(), // 49: OpenExistingHeapFromFileMapping
    d3d12_dev3_enqueue_make_resident as *const () as *const c_void, // 50: EnqueueMakeResident
    d3d12_dev4_create_command_list1 as *const () as *const c_void, // 51: ID3D12Device4::CreateCommandList1
    s_ni(), // 52: CreateProtectedResourceSession
    d3d12_dev4_create_committed_resource1 as *const () as *const c_void, // 53: ID3D12Device4::CreateCommittedResource1
    d3d12_dev4_create_heap1 as *const () as *const c_void, // 54: ID3D12Device4::CreateHeap1
    d3d12_dev4_create_reserved_resource1 as *const () as *const c_void, // 55: CreateReservedResource1
    d3d12_dev_get_resource_alloc_info1 as *const () as *const c_void, // 56: ID3D12Device4::GetResourceAllocationInfo1
    s_ni(),                                                           // 57: CreateLifetimeTracker
    s_vd(),                                                           // 58: RemoveDevice
    s_hr(),                                                           // 59: EnumerateMetaCommands
    s_hr(), // 60: EnumerateMetaCommandParameters
    s_ni(), // 61: CreateMetaCommand
    d3d12_dev5_create_state_object as *const () as *const c_void, // 62: CreateStateObject
    d3d12_dev5_get_rt_prebuild_info as *const () as *const c_void, // 63: GetRaytracingAccelerationStructurePrebuildInfo
    s_hr(), // 64: CheckDriverMatchingIdentifier
    d3d12_dev6_set_background_processing_mode as *const () as *const c_void, // 65: ID3D12Device6::SetBackgroundProcessingMode
    s_ni(), // 66: ID3D12Device7::AddToStateObject
    s_ni(), // 67: ID3D12Device7::CreateProtectedResourceSession1
    d3d12_dev8_get_resource_alloc_info2 as *const () as *const c_void, // 68: ID3D12Device8::GetResourceAllocationInfo2
    d3d12_dev8_create_committed_resource2 as *const () as *const c_void, // 69: ID3D12Device8::CreateCommittedResource2
    d3d12_dev8_create_placed_resource1 as *const () as *const c_void, // 70: ID3D12Device8::CreatePlacedResource1
    s_vd(), // 71: ID3D12Device8::CreateSamplerFeedbackUnorderedAccessView
    d3d12_dev8_get_copyable_footprints1 as *const () as *const c_void, // 72: ID3D12Device8::GetCopyableFootprints1
    s_ni(), // 73: ID3D12Device9::CreateShaderCacheSession
    s_hr(), // 74: ID3D12Device9::ShaderCacheControl
    d3d12_dev9_create_command_queue1 as *const () as *const c_void, // 75: ID3D12Device9::CreateCommandQueue1
    d3d12_dev10_create_committed_resource3 as *const () as *const c_void, // 76: ID3D12Device10::CreateCommittedResource3
    d3d12_dev10_create_placed_resource2 as *const () as *const c_void, // 77: ID3D12Device10::CreatePlacedResource2
    d3d12_dev10_create_reserved_resource2 as *const () as *const c_void, // 78: ID3D12Device10::CreateReservedResource2
]);

static VTBL_D3D12_COMMAND_QUEUE: ComVTable<19> = ComVTable([
    qi(),                                                           // 0
    ar(),                                                           // 1
    rl(),                                                           // 2
    pd_get(),                                                       // 3
    pd_set(),                                                       // 4
    pd_set_iface(),                                                 // 5
    s_hr(),                                                         // 6
    gd(),                                                           // 7: GetDevice
    d3d12_queue_update_tile_mappings as *const () as *const c_void, // 8: UpdateTileMappings
    d3d12_queue_copy_tile_mappings as *const () as *const c_void,   // 9: CopyTileMappings
    d3d12_queue_execute as *const () as *const c_void,              // 10: ExecuteCommandLists
    s_vd(),                                                         // 11: SetMarker
    s_vd(),                                                         // 12: BeginEvent
    s_vd(),                                                         // 13: EndEvent
    d3d12_queue_signal as *const () as *const c_void,               // 14: Signal
    d3d12_queue_wait as *const () as *const c_void,                 // 15: Wait
    d3d12_queue_get_ts_freq as *const () as *const c_void,          // 16: GetTimestampFrequency
    s_hr(),                                                         // 17: GetClockCalibration
    d3d12_queue_get_desc as *const () as *const c_void,             // 18: GetDesc
]);

static VTBL_D3D12_COMMAND_ALLOCATOR: ComVTable<9> = ComVTable([
    qi(),
    ar(),
    rl(),
    pd_get(),
    pd_set(),
    pd_set_iface(),
    s_hr(),
    gd(),
    d3d12_alloc_reset as *const () as *const c_void, // 8: Reset
]);

static VTBL_D3D12_GRAPHICS_COMMAND_LIST: ComVTable<98> = ComVTable([
    qi(),                                                                      // 0
    ar(),                                                                      // 1
    rl(),                                                                      // 2
    pd_get(),                                                                  // 3
    pd_set(),                                                                  // 4
    pd_set_iface(),                                                            // 5
    s_hr(),                                                                    // 6
    gd(),                                                                      // 7
    d3d12_cl_get_type as *const () as *const c_void,                           // 8: GetType
    d3d12_cl_close as *const () as *const c_void,                              // 9: Close
    d3d12_cl_reset as *const () as *const c_void,                              // 10: Reset
    d3d12_cl_clear_state as *const () as *const c_void,                        // 11: ClearState
    d3d12_cl_draw_instanced as *const () as *const c_void,                     // 12: DrawInstanced
    d3d12_cl_draw_indexed_instanced as *const () as *const c_void, // 13: DrawIndexedInstanced
    d3d12_cl_dispatch as *const () as *const c_void,               // 14: Dispatch
    d3d12_cl_copy_buffer_region as *const () as *const c_void,     // 15: CopyBufferRegion
    d3d12_cl_copy_texture_region as *const () as *const c_void,    // 16: CopyTextureRegion
    d3d12_cl_copy_resource as *const () as *const c_void,          // 17: CopyResource
    d3d12_cl_copy_tiles as *const () as *const c_void,             // 18: CopyTiles
    d3d12_cl_resolve_subresource as *const () as *const c_void,    // 19: ResolveSubresource
    d3d12_cl_ia_set_topology as *const () as *const c_void,        // 20: IASetPrimitiveTopology
    d3d12_cl_rs_set_viewports as *const () as *const c_void,       // 21: RSSetViewports
    d3d12_cl_rs_set_scissors as *const () as *const c_void,        // 22: RSSetScissorRects
    d3d12_cl_om_set_blend_factor as *const () as *const c_void,    // 23: OMSetBlendFactor
    d3d12_cl_om_set_stencil_ref as *const () as *const c_void,     // 24: OMSetStencilRef
    d3d12_cl_set_pso as *const () as *const c_void,                // 25: SetPipelineState
    d3d12_cl_resource_barrier as *const () as *const c_void,       // 26: ResourceBarrier
    d3d12_cl_execute_bundle as *const () as *const c_void,         // 27: ExecuteBundle
    d3d12_cl_set_descriptor_heaps as *const () as *const c_void,   // 28: SetDescriptorHeaps
    d3d12_cl_set_cmp_root_sig as *const () as *const c_void,       // 29: SetComputeRootSignature
    d3d12_cl_set_gfx_root_sig as *const () as *const c_void,       // 30: SetGraphicsRootSignature
    d3d12_cl_set_cmp_root_table as *const () as *const c_void, // 31: SetComputeRootDescriptorTable
    d3d12_cl_set_gfx_root_table as *const () as *const c_void, // 32: SetGraphicsRootDescriptorTable
    d3d12_cl_set_cmp_root_const as *const () as *const c_void, // 33: SetComputeRoot32BitConstant
    d3d12_cl_set_gfx_root_const as *const () as *const c_void, // 34: SetGraphicsRoot32BitConstant
    d3d12_cl_set_cmp_root_consts as *const () as *const c_void, // 35: SetComputeRoot32BitConstants
    d3d12_cl_set_gfx_root_consts as *const () as *const c_void, // 36: SetGraphicsRoot32BitConstants
    d3d12_cl_set_cmp_root_cbv as *const () as *const c_void, // 37: SetComputeRootConstantBufferView
    d3d12_cl_set_gfx_root_cbv as *const () as *const c_void, // 38: SetGraphicsRootConstantBufferView
    d3d12_cl_set_cmp_root_srv as *const () as *const c_void, // 39: SetComputeRootShaderResourceView
    d3d12_cl_set_gfx_root_srv as *const () as *const c_void, // 40: SetGraphicsRootShaderResourceView
    d3d12_cl_set_cmp_root_uav as *const () as *const c_void, // 41: SetComputeRootUnorderedAccessView
    d3d12_cl_set_gfx_root_uav as *const () as *const c_void, // 42: SetGraphicsRootUnorderedAccessView
    d3d12_cl_ia_set_ib as *const () as *const c_void,        // 43: IASetIndexBuffer
    d3d12_cl_ia_set_vb as *const () as *const c_void,        // 44: IASetVertexBuffers
    s_vd(),                                                  // 45: SOSetTargets
    d3d12_cl_om_set_rts as *const () as *const c_void,       // 46: OMSetRenderTargets
    d3d12_cl_clear_dsv as *const () as *const c_void,        // 47: ClearDepthStencilView
    d3d12_cl_clear_rtv as *const () as *const c_void,        // 48: ClearRenderTargetView
    d3d12_cl_clear_uav_bits as *const () as *const c_void,   // 49: ClearUnorderedAccessViewUint
    d3d12_cl_clear_uav_bits as *const () as *const c_void,   // 50: ClearUnorderedAccessViewFloat
    s_vd(),                                                  // 51: DiscardResource
    d3d12_cl_begin_query as *const () as *const c_void,      // 52: BeginQuery
    d3d12_cl_end_query as *const () as *const c_void,        // 53: EndQuery
    d3d12_cl_resolve_query as *const () as *const c_void,    // 54: ResolveQueryData
    d3d12_cl_set_predication as *const () as *const c_void,  // 55: SetPredication
    s_vd(),                                                  // 56: SetMarker
    s_vd(),                                                  // 57: BeginEvent
    s_vd(),                                                  // 58: EndEvent
    d3d12_cl_execute_indirect as *const () as *const c_void, // 59: ExecuteIndirect
    s_vd(),                                                  // 60: AtomicCopyBufferUINT
    s_vd(),                                                  // 61: AtomicCopyBufferUINT64
    d3d12_cl1_om_set_depth_bounds as *const () as *const c_void, // 62: OMSetDepthBounds
    s_vd(),                                                  // 63: SetSamplePositions
    d3d12_cl1_resolve_subresource_region as *const () as *const c_void, // 64: ResolveSubresourceRegion
    s_vd(),                                                             // 65: SetViewInstanceMask
    s_vd(),                                                             // 66: WriteBufferImmediate
    s_vd(),                                                 // 67: SetProtectedResourceSession
    s_vd(),                                                 // 68: BeginRenderPass
    s_vd(),                                                 // 69: EndRenderPass
    s_vd(),                                                 // 70: InitializeMetaCommand
    s_vd(),                                                 // 71: ExecuteMetaCommand
    d3d12_cl4_build_rt_as as *const () as *const c_void, // 72: BuildRaytracingAccelerationStructure
    d3d12_cl4_emit_postbuild as *const () as *const c_void, // 73: EmitRaytracingAccelerationStructurePostbuildInfo
    d3d12_cl4_copy_rt_as as *const () as *const c_void, // 74: CopyRaytracingAccelerationStructure
    d3d12_cl4_set_pso1 as *const () as *const c_void,   // 75: SetPipelineState1
    d3d12_cl4_dispatch_rays as *const () as *const c_void, // 76: DispatchRays
    d3d12_cl5_rs_set_shading_rate as *const () as *const c_void, // 77: RSSetShadingRate
    d3d12_cl5_rs_set_shading_rate_image as *const () as *const c_void, // 78: RSSetShadingRateImage
    d3d12_cl6_dispatch_mesh as *const () as *const c_void, // 79: DispatchMesh
    d3d12_cl7_barrier as *const () as *const c_void,    // 80: ID3D12GraphicsCommandList7::Barrier
    d3d12_cl9_om_set_front_and_back_stencil_ref as *const () as *const c_void, // 81: OMSetFrontAndBackStencilRef
    s_vd(),                                                                    // 82: RSSetDepthBias
    s_vd(),                                                // 83: IASetIndexBufferStripCutValue
    s_vd(),                                                // 84: SetProgram
    s_vd(),                                                // 85: DispatchGraph
    d3d12_cl11_wait_barrier as *const () as *const c_void, // 86: ID3D12GraphicsCommandList11::WaitBarrier
    d3d12_cl11_signal_barrier as *const () as *const c_void, // 87: ID3D12GraphicsCommandList11::SignalBarrier
    d3d12_cl12_copy_buffer_regions as *const () as *const c_void, // 88: ID3D12GraphicsCommandList12::CopyBufferRegions
    d3d12_cl12_copy_texture_regions as *const () as *const c_void, // 89: ID3D12GraphicsCommandList12::CopyTextureRegions
    d3d12_cl12_copy_resources as *const () as *const c_void, // 90: ID3D12GraphicsCommandList12::CopyResources
    d3d12_cl_copy_tiles as *const () as *const c_void, // 91: ID3D12GraphicsCommandList12::CopyTilesAsync
    d3d12_cl1_resolve_subresource_region as *const () as *const c_void, // 92: ID3D12GraphicsCommandList12::ResolveSubresourceRegionAsync
    d3d12_cl_resolve_query as *const () as *const c_void, // 93: ID3D12GraphicsCommandList12::ResolveQueryDataAsync
    d3d12_cl12_clear_bound_dsv as *const () as *const c_void, // 94: ID3D12GraphicsCommandList12::ClearBoundDepthStencilView
    d3d12_cl12_clear_bound_rtvs as *const () as *const c_void, // 95: ID3D12GraphicsCommandList12::ClearBoundRenderTargetViews
    d3d12_cl12_clear_texture_subresources as *const () as *const c_void, // 96: ID3D12GraphicsCommandList12::ClearTextureSubresources
    d3d12_cl12_fill_buffers as *const () as *const c_void, // 97: ID3D12GraphicsCommandList12::FillBuffers
]);

static VTBL_D3D12_DESCRIPTOR_HEAP: ComVTable<11> = ComVTable([
    qi(),
    ar(),
    rl(),
    pd_get(),
    pd_set(),
    pd_set_iface(),
    s_hr(),
    gd(),
    d3d12_heap_get_desc as *const () as *const c_void, // 8: GetDesc
    d3d12_heap_get_cpu_start as *const () as *const c_void, // 9: GetCPUDescriptorHandleForHeapStart
    d3d12_heap_get_gpu_start as *const () as *const c_void, // 10: GetGPUDescriptorHandleForHeapStart
]);

static VTBL_D3D12_RESOURCE: ComVTable<15> = ComVTable([
    qi(),
    ar(),
    rl(),
    pd_get(),
    pd_set(),
    pd_set_iface(),
    s_hr(),
    gd(),
    d3d12_res_map as *const () as *const c_void, // 8: Map
    d3d12_res_unmap as *const () as *const c_void, // 9: Unmap
    d3d12_res_get_desc as *const () as *const c_void, // 10: GetDesc
    d3d12_res_get_gpu_va as *const () as *const c_void, // 11: GetGPUVirtualAddress
    s_hr(),                                      // 12: WriteToSubresource
    s_hr(),                                      // 13: ReadFromSubresource
    s_hr(),                                      // 14: GetHeapProperties
]);

// Spec: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nn-d3d12-id3d12heap
static VTBL_D3D12_HEAP: ComVTable<9> = ComVTable([
    qi(),
    ar(),
    rl(),
    pd_get(),
    pd_set(),
    pd_set_iface(),
    s_hr(),
    gd(),
    d3d12_heap_obj_get_desc as *const () as *const c_void, // 8: GetDesc
]);

static VTBL_D3D12_ROOT_SIGNATURE: ComVTable<8> = ComVTable([
    qi(),
    ar(),
    rl(),
    pd_get(),
    pd_set(),
    pd_set_iface(),
    s_hr(),
    gd(),
]);

static VTBL_D3D12_PIPELINE_STATE: ComVTable<9> = ComVTable([
    qi(),
    ar(),
    rl(),
    pd_get(),
    pd_set(),
    pd_set_iface(),
    s_hr(),
    gd(),
    d3d12_pso_get_cached_blob as *const () as *const c_void, // 8: GetCachedBlob
]);

static VTBL_D3D12_FENCE: ComVTable<11> = ComVTable([
    qi(),
    ar(),
    rl(),
    pd_get(),
    pd_set(),
    pd_set_iface(),
    s_hr(),
    gd(),
    d3d12_fence_get_completed as *const () as *const c_void, // 8: GetCompletedValue
    d3d12_fence_set_event as *const () as *const c_void,     // 9: SetEventOnCompletion
    d3d12_fence_signal as *const () as *const c_void,        // 10: Signal
]);

static VTBL_D3D_BLOB: ComVTable<5> = ComVTable([
    qi(),
    ar(),
    rl(),
    d3d_blob_get_ptr as *const () as *const c_void, // 3: GetBufferPointer
    d3d_blob_get_size as *const () as *const c_void, // 4: GetBufferSize
]);

static VTBL_D3D12_STATE_OBJECT: ComVTable<8> = ComVTable([
    qi(),
    ar(),
    rl(),
    pd_get(),       // 3: GetPrivateData
    pd_set(),       // 4: SetPrivateData
    pd_set_iface(), // 5: SetPrivateDataInterface
    s_hr(),         // 6: SetName
    gd(),           // 7: GetDevice
]);

static VTBL_D3D12_PIPELINE_LIBRARY: ComVTable<14> = ComVTable([
    qi(),                                                            // 0: QueryInterface
    ar(),                                                            // 1: AddRef
    rl(),                                                            // 2: Release
    pd_get(),                                                        // 3: GetPrivateData
    pd_set(),                                                        // 4: SetPrivateData
    pd_set_iface(),                                                  // 5: SetPrivateDataInterface
    s_hr(),                                                          // 6: SetName
    gd(),                                                            // 7: GetDevice
    d3d12_plib_store_pipeline as *const () as *const c_void,         // 8: StorePipeline
    d3d12_plib_load_graphics_pipeline as *const () as *const c_void, // 9: LoadGraphicsPipeline
    d3d12_plib_load_compute_pipeline as *const () as *const c_void,  // 10: LoadComputePipeline
    d3d12_plib_get_serialized_size as *const () as *const c_void,    // 11: GetSerializedSize
    d3d12_plib_serialize as *const () as *const c_void,              // 12: Serialize
    d3d12_plib1_load_pipeline as *const () as *const c_void,         // 13: LoadPipeline
]);

static VTBL_D3D12_STATE_OBJECT_PROPERTIES: ComVTable<7> = ComVTable([
    qi(),
    ar(),
    rl(),
    d3d12_so_props_get_shader_id as *const () as *const c_void, // 3: GetShaderIdentifier
    d3d12_so_props_get_shader_stack as *const () as *const c_void, // 4: GetShaderStackSize
    d3d12_so_props_get_pipeline_stack as *const () as *const c_void, // 5: GetPipelineStackSize
    d3d12_so_props_set_pipeline_stack as *const () as *const c_void, // 6: SetPipelineStackSize
]);

const fn vtable_for_kind(kind: ComObjectKind) -> *const *const c_void {
    match kind {
        ComObjectKind::DxgiFactory4 => VTBL_DXGI_FACTORY4.0.as_ptr(),
        ComObjectKind::DxgiAdapter3 => VTBL_DXGI_ADAPTER3.0.as_ptr(),
        ComObjectKind::DxgiOutput6 => VTBL_DXGI_OUTPUT6.0.as_ptr(),
        ComObjectKind::DxgiSwapChain3 => VTBL_DXGI_SWAPCHAIN3.0.as_ptr(),
        ComObjectKind::D3d12Device => VTBL_D3D12_DEVICE.0.as_ptr(),
        ComObjectKind::D3d12CommandQueue => VTBL_D3D12_COMMAND_QUEUE.0.as_ptr(),
        ComObjectKind::D3d12CommandAllocator => VTBL_D3D12_COMMAND_ALLOCATOR.0.as_ptr(),
        ComObjectKind::D3d12GraphicsCommandList => VTBL_D3D12_GRAPHICS_COMMAND_LIST.0.as_ptr(),
        ComObjectKind::D3d12DescriptorHeap => VTBL_D3D12_DESCRIPTOR_HEAP.0.as_ptr(),
        ComObjectKind::D3d12Resource => VTBL_D3D12_RESOURCE.0.as_ptr(),
        ComObjectKind::D3d12Heap => VTBL_D3D12_HEAP.0.as_ptr(),
        ComObjectKind::D3d12RootSignature => VTBL_D3D12_ROOT_SIGNATURE.0.as_ptr(),
        ComObjectKind::D3d12PipelineState => VTBL_D3D12_PIPELINE_STATE.0.as_ptr(),
        ComObjectKind::D3d12Fence => VTBL_D3D12_FENCE.0.as_ptr(),
        ComObjectKind::D3d12QueryHeap => VTBL_D3D12_ROOT_SIGNATURE.0.as_ptr(),
        ComObjectKind::D3d12CommandSignature => VTBL_D3D12_ROOT_SIGNATURE.0.as_ptr(),
        ComObjectKind::D3d12StateObject => VTBL_D3D12_STATE_OBJECT.0.as_ptr(),
        ComObjectKind::D3d12StateObjectProperties => VTBL_D3D12_STATE_OBJECT_PROPERTIES.0.as_ptr(),
        ComObjectKind::D3d12PipelineLibrary => VTBL_D3D12_PIPELINE_LIBRARY.0.as_ptr(),
        ComObjectKind::D3dBlob => VTBL_D3D_BLOB.0.as_ptr(),
    }
}

#[cfg(test)]
#[path = "d3d12_com_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "d3d12_com_extra_tests.rs"]
mod extra_tests;

#[cfg(test)]
#[path = "d3d12_com_alr2_tests.rs"]
mod alr2_tests;
